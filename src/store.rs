use anyhow::Result;
use chrono::{DateTime, Local};
use directories::ProjectDirs;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

static TMP_NONCE: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Entry {
    pub id: String,
    /// LLM-cleaned text
    pub text: String,
    /// Raw Whisper output (before cleanup)
    pub raw: String,
    pub timestamp: DateTime<Local>,
}

impl Entry {
    #[allow(dead_code)]
    pub fn new(text: String, raw: String) -> Self {
        Self::with_timestamp(text, raw, Local::now())
    }

    pub fn with_timestamp(text: String, raw: String, timestamp: DateTime<Local>) -> Self {
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            text,
            raw,
            timestamp,
        }
    }
}

fn initial_revision() -> u64 {
    1
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Store {
    pub entries: Vec<Entry>,
    #[serde(skip, default = "initial_revision")]
    revision: u64,
}

impl Default for Store {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            revision: initial_revision(),
        }
    }
}

const MAX_AUTO_RETRIES: u32 = 6;

struct WriterState {
    pending: Option<(u64, String)>,
    /// Highest revision ever successfully persisted to disk.
    last_written_rev: u64,
    /// Highest revision submitted by callers.
    target_rev: u64,
    /// Revision currently being written to disk (if any).
    in_flight_rev: Option<u64>,
    /// Consecutive write failures for the current pending revision.
    consecutive_failures: u32,
    /// Earliest instant the next automatic retry may run (`None` = immediately).
    next_retry_at: Option<Instant>,
    shutdown: bool,
}

struct StoreWriterInner {
    state: Mutex<WriterState>,
    cvar: Condvar,
    target_path: Option<PathBuf>,
}

/// Unified revision-ordered background persistence writer for `history.json`.
///
/// All mutations (pipeline pushes, UI deletes, Clear All) submit `(rev, json)`
/// to the same `StoreWriter`. Strictly monotonic revision ordering guarantees
/// out-of-order arrivals can never resurrect stale state, failed writes never
/// drop snapshots or block retries, and `flush()` returns `true` only when the
/// newest submitted revision has actually been persisted to disk.
#[derive(Clone)]
pub struct StoreWriter {
    inner: Arc<StoreWriterInner>,
}

impl StoreWriter {
    #[allow(dead_code)]
    pub fn new() -> Self {
        Self::spawn_with_target(None)
    }

    #[cfg(test)]
    pub(crate) fn with_path(path: PathBuf) -> Self {
        Self::spawn_with_target(Some(path))
    }

    fn spawn_with_target(target_path: Option<PathBuf>) -> Self {
        let inner = Arc::new(StoreWriterInner {
            state: Mutex::new(WriterState {
                pending: None,
                last_written_rev: 0,
                target_rev: 0,
                in_flight_rev: None,
                consecutive_failures: 0,
                next_retry_at: None,
                shutdown: false,
            }),
            cvar: Condvar::new(),
            target_path,
        });
        let worker = Arc::clone(&inner);
        std::thread::Builder::new()
            .name("phonix-store-writer".into())
            .spawn(move || loop {
                let (rev, json) = {
                    let mut st = worker.state.lock().unwrap();
                    loop {
                        if st.shutdown {
                            return;
                        }
                        if st.pending.is_none() {
                            st = worker.cvar.wait(st).unwrap();
                            continue;
                        }
                        if st.consecutive_failures >= MAX_AUTO_RETRIES {
                            // Keep pending intact for an explicit `flush()` or newer revision.
                            st = worker.cvar.wait(st).unwrap();
                            continue;
                        }
                        if let Some(retry_at) = st.next_retry_at {
                            let now = Instant::now();
                            if retry_at > now {
                                let (guard, _) =
                                    worker.cvar.wait_timeout(st, retry_at - now).unwrap();
                                st = guard;
                                continue;
                            }
                        }
                        let (rev, json) = st.pending.take().unwrap();
                        st.in_flight_rev = Some(rev);
                        st.next_retry_at = None;
                        break (rev, json);
                    }
                };

                let write_res = match worker.target_path.as_deref() {
                    Some(path) => Store::write_atomic_to_rev(path, rev, &json),
                    None => Store::write_snapshot_atomic_rev(rev, &json),
                };

                let mut st = worker.state.lock().unwrap();
                st.in_flight_rev = None;
                match write_res {
                    Ok(()) => {
                        st.last_written_rev = st.last_written_rev.max(rev);
                        if st.pending.is_none() {
                            st.consecutive_failures = 0;
                            st.next_retry_at = None;
                        }
                    }
                    Err(e) => {
                        eprintln!("[phonix/store] async write rev={rev} failed: {e}");
                        let newer_pending = st.pending.as_ref().is_some_and(|(r, _)| *r > rev);
                        if !newer_pending {
                            st.pending = Some((rev, json));
                            st.consecutive_failures = st.consecutive_failures.saturating_add(1);
                            let backoff_ms =
                                (50u64.saturating_mul(st.consecutive_failures as u64)).min(250);
                            st.next_retry_at =
                                Some(Instant::now() + Duration::from_millis(backoff_ms));
                        }
                    }
                }
                worker.cvar.notify_all();
            })
            .expect("failed to spawn store writer thread");

        Self { inner }
    }

    /// Enqueue `(rev, json)` if `rev` is strictly newer than already-written/targeted
    /// revisions, or trigger an immediate retry if `rev` equals an unpersisted `target_rev`.
    pub fn submit(&self, rev: u64, json: String) {
        let mut st = self.inner.state.lock().unwrap();
        if st.shutdown || rev <= st.last_written_rev || rev < st.target_rev {
            return;
        }
        if rev == st.target_rev {
            if st.pending.is_some() {
                st.consecutive_failures = 0;
                st.next_retry_at = None;
                self.inner.cvar.notify_all();
            } else if st.in_flight_rev != Some(rev) {
                st.pending = Some((rev, json));
                st.consecutive_failures = 0;
                st.next_retry_at = None;
                self.inner.cvar.notify_all();
            }
            return;
        }
        st.target_rev = rev;
        st.pending = Some((rev, json));
        st.consecutive_failures = 0;
        st.next_retry_at = None;
        self.inner.cvar.notify_all();
    }

    /// Block briefly (up to 2000ms) until all pending and in-flight writes finish.
    /// Wakes the writer immediately (resetting any retry backoff) and returns `true`
    /// ONLY if `last_written_rev >= target_rev`.
    pub fn flush(&self) -> bool {
        let deadline = Instant::now() + Duration::from_millis(2000);
        let mut st = self.inner.state.lock().unwrap();
        if st.pending.is_none()
            && st.in_flight_rev.is_none()
            && st.last_written_rev >= st.target_rev
        {
            return true;
        }
        if st.pending.is_some() || st.in_flight_rev.is_some() {
            st.consecutive_failures = 0;
            st.next_retry_at = None;
            self.inner.cvar.notify_all();
        }
        while !st.shutdown {
            if st.pending.is_none()
                && st.in_flight_rev.is_none()
                && st.last_written_rev >= st.target_rev
            {
                return true;
            }
            if st.in_flight_rev.is_none() && st.consecutive_failures >= MAX_AUTO_RETRIES {
                break;
            }
            if st.pending.is_none() && st.in_flight_rev.is_none() {
                break;
            }
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            if rem.is_zero() {
                break;
            }
            let (guard, timeout) = self.inner.cvar.wait_timeout(st, rem).unwrap();
            st = guard;
            if timeout.timed_out() {
                break;
            }
        }
        st.last_written_rev >= st.target_rev
    }

    #[cfg(test)]
    pub(crate) fn shutdown(&self) {
        let mut st = self.inner.state.lock().unwrap();
        st.shutdown = true;
        self.inner.cvar.notify_all();
    }
}

impl Store {
    fn path() -> Option<PathBuf> {
        ProjectDirs::from("io", "phonix", "Phonix")
            .map(|d| d.data_dir().join("history.json"))
    }

    pub fn load() -> Self {
        let Some(path) = Self::path() else {
            return Self::default();
        };
        if !path.exists() {
            return Self::default();
        }
        let content = std::fs::read_to_string(&path).unwrap_or_default();
        let mut store: Self = serde_json::from_str(&content).unwrap_or_default();
        store.revision = initial_revision();
        store
    }

    #[allow(dead_code)]
    pub fn revision(&self) -> u64 {
        self.revision
    }

    fn insert_entry(&mut self, entry: Entry) {
        // Insert newest-first by recording timestamp so concurrent transcriptions
        // always appear in exact recording order even if persisted immediately on completion.
        let pos = self
            .entries
            .iter()
            .position(|existing| entry.timestamp >= existing.timestamp)
            .unwrap_or(self.entries.len());
        self.entries.insert(pos, entry);
        self.entries.truncate(500);
        self.revision = self.revision.wrapping_add(1);
    }

    /// Insert `entry` newest-first, cap at 500, bump revision, and return `(revision, json)`
    /// WITHOUT performing disk I/O while the caller holds the store mutex.
    pub fn push_snapshot_with_rev(&mut self, entry: Entry) -> Result<(u64, String)> {
        self.insert_entry(entry);
        let json = serde_json::to_string(self)?;
        Ok((self.revision, json))
    }

    /// Backwards-compatible wrapper returning only the JSON snapshot.
    #[allow(dead_code)]
    pub fn push_and_snapshot(&mut self, entry: Entry) -> Result<String> {
        let (_, json) = self.push_snapshot_with_rev(entry)?;
        Ok(json)
    }

    /// Remove entry by `id`, bump revision, and return `(revision, json)`
    /// WITHOUT performing disk I/O while the caller holds the store mutex.
    pub fn remove_and_snapshot(&mut self, id: &str) -> Result<(u64, String)> {
        self.entries.retain(|e| e.id != id);
        self.revision = self.revision.wrapping_add(1);
        let json = serde_json::to_string(self)?;
        Ok((self.revision, json))
    }

    /// Clear all entries, bump revision, and return `(revision, json)`
    /// WITHOUT performing disk I/O while the caller holds the store mutex.
    pub fn clear_and_snapshot(&mut self) -> Result<(u64, String)> {
        self.entries.clear();
        self.revision = self.revision.wrapping_add(1);
        let json = serde_json::to_string(self)?;
        Ok((self.revision, json))
    }

    /// Write a serialized JSON snapshot atomically using a unique temp file for `rev`.
    pub fn write_snapshot_atomic_rev(rev: u64, json: &str) -> Result<()> {
        let path = Self::path().ok_or_else(|| anyhow::anyhow!("No data dir"))?;
        Self::write_atomic_to_rev(&path, rev, json)
    }

    /// Backwards-compatible atomic snapshot write.
    #[allow(dead_code)]
    pub fn write_snapshot_atomic(json: &str) -> Result<()> {
        Self::write_snapshot_atomic_rev(0, json)
    }

    /// Atomically replace `path` via a unique temp file (`<name>.<pid>.<rev>.<nonce>.tmp`)
    /// and retried atomic rename (on Windows, Rust's `std::fs::rename` uses
    /// `MoveFileExW(..., MOVEFILE_REPLACE_EXISTING)`). Never falls back to a partial
    /// in-place overwrite, and cleans up the temp file on error.
    pub(crate) fn write_atomic_to_rev(path: &Path, rev: u64, json: &str) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("history.json");
        let nonce = TMP_NONCE.fetch_add(1, Ordering::Relaxed);
        let tmp_path = path.with_file_name(format!(
            "{file_name}.{}.{rev}.{nonce}.tmp",
            std::process::id()
        ));

        if let Err(e) = std::fs::write(&tmp_path, json) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(e.into());
        }

        let mut last_err = None;
        for attempt in 0..3 {
            match std::fs::rename(&tmp_path, path) {
                Ok(()) => {
                    last_err = None;
                    break;
                }
                Err(e) => {
                    last_err = Some(e);
                    if attempt < 2 {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                }
            }
        }

        if let Some(err) = last_err {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(err.into());
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn write_atomic_to(path: &Path, json: &str) -> Result<()> {
        Self::write_atomic_to_rev(path, 0, json)
    }

    #[allow(dead_code)]
    pub fn save(&self) -> Result<()> {
        let json = serde_json::to_string(self)?;
        Self::write_snapshot_atomic_rev(self.revision, &json)
    }

    #[allow(dead_code)]
    pub fn push(&mut self, entry: Entry) -> Result<()> {
        let (rev, json) = self.push_snapshot_with_rev(entry)?;
        Self::write_snapshot_atomic_rev(rev, &json)
    }

    pub fn remove(&mut self, id: &str) {
        if let Ok((rev, json)) = self.remove_and_snapshot(id) {
            let _ = Self::write_snapshot_atomic_rev(rev, &json);
        }
    }

    pub fn clear(&mut self) {
        if let Ok((rev, json)) = self.clear_and_snapshot() {
            let _ = Self::write_snapshot_atomic_rev(rev, &json);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Duration as ChronoDuration;

    #[test]
    fn test_revision_and_snapshot_ordering_and_cap() {
        let mut store = Store::default();
        assert_eq!(store.revision(), 1);

        let base = Local::now();
        let older = Entry::with_timestamp("older".into(), "older".into(), base - ChronoDuration::seconds(10));
        let newer = Entry::with_timestamp("newer".into(), "newer".into(), base);

        let (rev1, json1) = store.push_snapshot_with_rev(older).unwrap();
        assert_eq!(rev1, 2);
        assert_eq!(store.revision(), 2);
        let (rev2, json2) = store.push_snapshot_with_rev(newer).unwrap();
        assert_eq!(rev2, 3);
        assert_eq!(store.revision(), 3);

        let parsed: Store = serde_json::from_str(&json2).unwrap();
        assert_eq!(parsed.entries.len(), 2);
        assert_eq!(parsed.entries[0].text, "newer");
        assert_eq!(parsed.entries[1].text, "older");
        assert_eq!(parsed.revision(), 1);
        assert!(!json1.contains('\n'));

        // Remove and clear bump revision cleanly
        let remove_id = store.entries[1].id.clone();
        let (rev3, json3) = store.remove_and_snapshot(&remove_id).unwrap();
        assert_eq!(rev3, 4);
        let parsed3: Store = serde_json::from_str(&json3).unwrap();
        assert_eq!(parsed3.entries.len(), 1);
        assert_eq!(parsed3.entries[0].text, "newer");

        let (rev4, json4) = store.clear_and_snapshot().unwrap();
        assert_eq!(rev4, 5);
        let parsed4: Store = serde_json::from_str(&json4).unwrap();
        assert!(parsed4.entries.is_empty());

        // Cap at 500
        for i in 0..505 {
            let e = Entry::with_timestamp(
                format!("msg-{i}"),
                format!("msg-{i}"),
                base + ChronoDuration::milliseconds(i as i64 + 1),
            );
            store.insert_entry(e);
        }
        assert_eq!(store.entries.len(), 500);
        assert_eq!(store.entries[0].text, "msg-504");
    }

    #[test]
    fn test_write_atomic_to_roundtrip() {
        let dir = std::env::temp_dir().join(format!("phonix-store-test-{}", std::process::id()));
        let path = dir.join("history.json");
        let _ = std::fs::remove_dir_all(&dir);

        let mut store = Store::default();
        let json = store.push_and_snapshot(Entry::new("hello".into(), "hello".into())).unwrap();
        Store::write_atomic_to(&path, &json).unwrap();

        let disk = std::fs::read_to_string(&path).unwrap();
        let loaded: Store = serde_json::from_str(&disk).unwrap();
        assert_eq!(loaded.entries.len(), 1);
        assert_eq!(loaded.entries[0].text, "hello");

        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty(), "temp files must be cleaned up");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_store_writer_monotonic_no_resurrection_and_flush() {
        let dir = std::env::temp_dir().join(format!(
            "phonix-store-writer-test-{}-{}",
            std::process::id(),
            TMP_NONCE.fetch_add(1, Ordering::Relaxed)
        ));
        let path = dir.join("history.json");
        let _ = std::fs::remove_dir_all(&dir);

        let writer = StoreWriter::with_path(path.clone());

        let mut store = Store::default();
        let (rev2, json_rev2) = store
            .push_snapshot_with_rev(Entry::new("first".into(), "first".into()))
            .unwrap();
        let (rev3, json_rev3) = store
            .push_snapshot_with_rev(Entry::new("second".into(), "second".into()))
            .unwrap();
        let (_rev4, _json_rev4) = store
            .push_snapshot_with_rev(Entry::new("third".into(), "third".into()))
            .unwrap();
        let (rev5, json_rev5) = store.clear_and_snapshot().unwrap();
        assert_eq!(rev2, 2);
        assert_eq!(rev3, 3);
        assert_eq!(rev5, 5);

        // Submit rev=5 FIRST, then stale rev=3 and rev=2 out of order.
        // Neither stale snapshot may ever overwrite rev=5.
        writer.submit(rev5, json_rev5);
        writer.submit(rev3, json_rev3.clone());
        writer.submit(rev2, json_rev2);
        assert!(writer.flush(), "flush must succeed when rev=5 persists");

        // Also submit stale rev=3 AFTER flush (post-write resurrection attempt).
        writer.submit(rev3, json_rev3);
        assert!(writer.flush());

        let disk = std::fs::read_to_string(&path).unwrap();
        let loaded: Store = serde_json::from_str(&disk).unwrap();
        assert!(
            loaded.entries.is_empty(),
            "rev=5 (cleared) must persist and stale rev=3 must never resurrect entries"
        );

        // Newer rev=6 after flush MUST persist cleanly.
        let (rev6, json_rev6) = store
            .push_snapshot_with_rev(Entry::new("after-clear".into(), "after-clear".into()))
            .unwrap();
        assert_eq!(rev6, 6);
        writer.submit(rev6, json_rev6);
        assert!(writer.flush());

        let disk2 = std::fs::read_to_string(&path).unwrap();
        let loaded2: Store = serde_json::from_str(&disk2).unwrap();
        assert_eq!(loaded2.entries.len(), 1);
        assert_eq!(loaded2.entries[0].text, "after-clear");

        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty(), "temp files must be cleaned up");

        writer.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_store_writer_transient_failure_retries_and_flush_reports_real_failure() {
        let dir = std::env::temp_dir().join(format!(
            "phonix-store-retry-test-{}-{}",
            std::process::id(),
            TMP_NONCE.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Part 1: Transient failure (parent path is initially a regular file, blocking create_dir_all).
        let transient_parent = dir.join("transient_parent");
        std::fs::write(&transient_parent, b"blocker").unwrap();
        let transient_path = transient_parent.join("history.json");

        let writer = StoreWriter::with_path(transient_path.clone());
        let mut store = Store::default();
        let (rev2, json_rev2) = store
            .push_snapshot_with_rev(Entry::new("must survive".into(), "must survive".into()))
            .unwrap();
        writer.submit(rev2, json_rev2);

        // Wait until at least one write attempt fails; snapshot must remain pending for retry.
        let wait_deadline = Instant::now() + Duration::from_secs(1);
        let saw_failure = loop {
            let st = writer.inner.state.lock().unwrap();
            if st.consecutive_failures >= 1 {
                assert_eq!(st.last_written_rev, 0);
                assert_eq!(st.pending.as_ref().map(|(r, _)| *r), Some(rev2));
                break true;
            }
            drop(st);
            if Instant::now() >= wait_deadline {
                break false;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        assert!(saw_failure, "expected initial write attempt to fail while parent is blocked");

        // Unblock the parent path: retry must persist rev=2 and flush() must return true.
        std::fs::remove_file(&transient_parent).unwrap();
        assert!(
            writer.flush(),
            "flush must return true once transient blocker clears and retry succeeds"
        );
        let disk = std::fs::read_to_string(&transient_path).unwrap();
        let loaded: Store = serde_json::from_str(&disk).unwrap();
        assert_eq!(loaded.entries.len(), 1);
        assert_eq!(loaded.entries[0].text, "must survive");
        writer.shutdown();

        // Part 2: Genuine persistent failure -> flush() MUST return false (never lie),
        // AND still keep the snapshot so a later flush after recovery succeeds!
        let perm_parent = dir.join("perm_parent");
        std::fs::write(&perm_parent, b"blocker").unwrap();
        let perm_path = perm_parent.join("history.json");

        let failing_writer = StoreWriter::with_path(perm_path.clone());
        let mut store2 = Store::default();
        let (rev_fail, json_fail) = store2
            .push_snapshot_with_rev(Entry::new("kept for recovery".into(), "kept for recovery".into()))
            .unwrap();
        failing_writer.submit(rev_fail, json_fail);
        assert!(
            !failing_writer.flush(),
            "flush must return false when persistence genuinely fails"
        );

        // Even after exhausted retries, snapshot must still be preserved for recovery.
        std::fs::remove_file(&perm_parent).unwrap();
        assert!(
            failing_writer.flush(),
            "flush must wake and persist preserved snapshot once disk becomes writable"
        );
        let recovered: Store =
            serde_json::from_str(&std::fs::read_to_string(&perm_path).unwrap()).unwrap();
        assert_eq!(recovered.entries.len(), 1);
        assert_eq!(recovered.entries[0].text, "kept for recovery");

        failing_writer.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
