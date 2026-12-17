//! Rolling on-disk queue of failed or partial recordings so a spoken thought is
//! never lost: audio is kept as 16 kHz PCM16 WAV next to a small `queue.json`
//! index and can be retried from History with one click.

use anyhow::{Context, Result};
use chrono::{DateTime, Local};
use directories::ProjectDirs;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

const MAX_RECOVERY_ITEMS: usize = 15;
const MAX_RECOVERY_AGE_DAYS: i64 = 7;
const MAX_RECOVERY_BYTES: u64 = 50 * 1024 * 1024;
const QUEUE_FILE: &str = "queue.json";

static ID_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FailedRecording {
    pub id: String,
    pub timestamp: DateTime<Local>,
    pub duration_secs: f32,
    pub error: String,
    /// True when a partial transcript was already delivered for this recording.
    #[serde(default)]
    pub partial: bool,
    #[serde(default)]
    pub for_long_dictate: bool,
    pub attempts: u32,
}

impl FailedRecording {
    pub fn audio_file(&self) -> String {
        format!("{}.wav", self.id)
    }
}

pub struct RecoveryQueue {
    /// None = in-memory only (headless UI tests); never touches user data.
    dir: Option<PathBuf>,
    /// Newest first.
    items: Vec<FailedRecording>,
}

/// IDs double as file stems, so they are strictly `[A-Za-z0-9_]`.
fn is_safe_id(id: &str) -> bool {
    !id.is_empty() && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn next_id() -> String {
    let ms = chrono::Utc::now().timestamp_millis().max(0);
    let seq = ID_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("rec_{ms}_{seq}")
}

/// Rename with short retries (Windows AV / indexers briefly lock new files);
/// removes `from` if every attempt fails.
fn rename_with_retry(from: &Path, to: &Path) -> Result<()> {
    let mut attempt = 0;
    loop {
        match std::fs::rename(from, to) {
            Ok(()) => return Ok(()),
            Err(_) if attempt < 2 => {
                attempt += 1;
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => {
                let _ = std::fs::remove_file(from);
                return Err(e.into());
            }
        }
    }
}

fn write_wav_pcm16(path: &Path, samples: &[f32], sample_rate: u32) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)?;
    for &s in samples {
        writer.write_sample((s.clamp(-1.0, 1.0) * 32767.0).round() as i16)?;
    }
    writer.finalize()?;
    Ok(())
}

fn wav_size(dir: Option<&Path>, item: &FailedRecording) -> Option<u64> {
    match dir {
        Some(dir) => std::fs::metadata(dir.join(item.audio_file())).ok().map(|m| m.len()),
        None => Some(0),
    }
}

/// Split newest-first `candidates` into `(kept, evicted)` by the count, age, and size
/// caps without touching disk state. The newest recording is always kept even if it
/// alone exceeds the size cap; entries whose WAV is missing are evicted.
fn plan_prune(
    candidates: Vec<FailedRecording>,
    dir: Option<&Path>,
) -> (Vec<FailedRecording>, Vec<FailedRecording>) {
    let cutoff = Local::now() - chrono::Duration::days(MAX_RECOVERY_AGE_DAYS);
    let (mut kept, mut evicted) = (Vec::new(), Vec::new());
    let mut total_bytes = 0u64;
    for item in candidates {
        let fits = |sz: u64| {
            item.timestamp >= cutoff
                && kept.len() < MAX_RECOVERY_ITEMS
                && (kept.is_empty() || total_bytes + sz <= MAX_RECOVERY_BYTES)
        };
        match wav_size(dir, &item) {
            Some(sz) if fits(sz) => {
                total_bytes += sz;
                kept.push(item);
            }
            _ => evicted.push(item),
        }
    }
    (kept, evicted)
}

/// Rebuild entries for readable `<id>.wav` files the index does not list (used after
/// an unreadable `queue.json` so a fresh index never strands prior audio).
fn salvage_wavs(dir: &Path, known: &HashSet<String>) -> Vec<FailedRecording> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    entries
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name().into_string().ok()?;
            let id = name.strip_suffix(".wav")?.to_string();
            if !is_safe_id(&id) || known.contains(&id) {
                return None;
            }
            let reader = hound::WavReader::open(entry.path()).ok()?;
            let rate = reader.spec().sample_rate;
            if rate == 0 {
                return None;
            }
            let modified = entry.metadata().ok()?.modified().ok()?;
            Some(FailedRecording {
                id,
                timestamp: DateTime::<Local>::from(modified),
                duration_secs: reader.duration() as f32 / rate as f32,
                error: "Recovered audio after index reset".into(),
                partial: false,
                for_long_dictate: false,
                attempts: 1,
            })
        })
        .collect()
}

impl RecoveryQueue {
    pub fn load() -> Self {
        match ProjectDirs::from("io", "phonix", "Phonix").map(|d| d.data_dir().join("recovery")) {
            Some(dir) => Self::load_from(dir),
            None => Self::empty(),
        }
    }

    /// Load `queue.json` from `dir`. With a readable index, drops expired/excess
    /// entries, entries whose WAV is missing, and orphaned `.wav` / temp files.
    /// If `queue.json` is corrupt or unreadable, leaves disk untouched and salvages
    /// readable `.wav` files into memory so prior recordings stay retryable immediately.
    pub fn load_from(dir: PathBuf) -> Self {
        let (mut items, healthy) = match std::fs::read_to_string(dir.join(QUEUE_FILE)) {
            Ok(raw) => match serde_json::from_str::<Vec<FailedRecording>>(&raw) {
                Ok(items) => (items, true),
                Err(e) => {
                    eprintln!("[phonix/recovery] queue.json is invalid ({e}); salvaging audio files");
                    (salvage_wavs(&dir, &HashSet::new()), false)
                }
            },
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (Vec::new(), true),
            Err(e) => {
                eprintln!("[phonix/recovery] queue.json unreadable ({e}); salvaging audio files");
                (salvage_wavs(&dir, &HashSet::new()), false)
            }
        };
        items.retain(|it| is_safe_id(&it.id));
        items.sort_by(|a, b| b.timestamp.cmp(&a.timestamp));

        let mut queue = Self {
            dir: Some(dir),
            items,
        };
        if !healthy {
            return queue;
        }
        let loaded = queue.items.len();
        let (kept, evicted) = plan_prune(std::mem::take(&mut queue.items), queue.dir.as_deref());
        queue.items = kept;
        queue.delete_audio(&evicted);
        queue.remove_orphans();
        if queue.items.len() != loaded {
            queue.persist_logged();
        }
        queue
    }

    pub fn empty() -> Self {
        Self {
            dir: None,
            items: Vec::new(),
        }
    }

    pub fn items(&self) -> &[FailedRecording] {
        &self.items
    }

    pub fn get(&self, id: &str) -> Option<&FailedRecording> {
        self.items.iter().find(|it| it.id == id)
    }

    /// Persist a failed or partial recording (16 kHz PCM16) at the front of the queue.
    /// Transactional: the new WAV is written first, the pruned index is persisted next,
    /// and only after that succeeds are in-memory state and evicted WAVs updated. On
    /// failure only the new WAV is removed and every prior recording stays intact.
    pub fn save_failed(
        &mut self,
        samples: &[f32],
        sample_rate: u32,
        recorded_at: DateTime<Local>,
        error: String,
        partial: bool,
        for_long_dictate: bool,
    ) -> Result<FailedRecording> {
        anyhow::ensure!(sample_rate > 0 && !samples.is_empty(), "No audio to save");
        let (pcm, rate) = crate::whisper::downsample_for_storage(samples, sample_rate);
        let item = FailedRecording {
            id: next_id(),
            timestamp: recorded_at,
            duration_secs: pcm.len() as f32 / rate as f32,
            error,
            partial,
            for_long_dictate,
            attempts: 1,
        };

        let mut candidates = self.items.clone();
        candidates.push(item.clone());
        let new_wav = match self.dir {
            Some(ref dir) => {
                std::fs::create_dir_all(dir)?;
                let wav = dir.join(item.audio_file());
                let tmp = dir.join(format!("{}.tmp", item.audio_file()));
                write_wav_pcm16(&tmp, &pcm, rate).inspect_err(|_| {
                    let _ = std::fs::remove_file(&tmp);
                })?;
                rename_with_retry(&tmp, &wav)?;
                Some(wav)
            }
            None => None,
        };
        candidates.sort_by(|a, b| b.timestamp.cmp(&a.timestamp));

        let (kept, evicted) = plan_prune(candidates, self.dir.as_deref());
        if let Err(e) = self.write_index(&kept) {
            if let Some(ref wav) = new_wav {
                let _ = std::fs::remove_file(wav);
            }
            return Err(e);
        }
        self.items = kept;
        self.delete_audio(&evicted);
        Ok(item)
    }

    pub fn load_audio(&self, id: &str) -> Result<(Vec<f32>, u32)> {
        let item = self.get(id).context("Saved recording not found")?;
        let dir = self.dir.as_ref().context("Recovery storage unavailable")?;
        let mut reader = hound::WavReader::open(dir.join(item.audio_file()))
            .context("Saved audio file is missing or unreadable")?;
        let rate = reader.spec().sample_rate;
        let samples = reader
            .samples::<i16>()
            .map(|s| s.map(|v| v as f32 / 32768.0))
            .collect::<std::result::Result<Vec<f32>, _>>()?;
        Ok((samples, rate))
    }

    pub fn record_retry_failure(&mut self, id: &str, new_error: String) {
        if let Some(item) = self.items.iter_mut().find(|it| it.id == id) {
            item.attempts = item.attempts.saturating_add(1);
            item.error = new_error;
            self.persist_logged();
        }
    }

    pub fn remove(&mut self, id: &str) -> bool {
        let Some(pos) = self.items.iter().position(|it| it.id == id) else {
            return false;
        };
        let item = self.items.remove(pos);
        self.persist_logged();
        self.delete_audio(&[item]);
        true
    }

    fn delete_audio(&self, items: &[FailedRecording]) {
        if let Some(ref dir) = self.dir {
            for item in items {
                let _ = std::fs::remove_file(dir.join(item.audio_file()));
            }
        }
    }

    fn remove_orphans(&self) {
        let Some(ref dir) = self.dir else { return };
        let Ok(entries) = std::fs::read_dir(dir) else { return };
        let tracked: HashSet<String> = self.items.iter().map(|it| it.audio_file()).collect();
        for entry in entries.flatten() {
            let Ok(name) = entry.file_name().into_string() else { continue };
            let orphan_wav = name.ends_with(".wav") && !tracked.contains(&name);
            if orphan_wav || name.ends_with(".tmp") {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }

    fn write_index(&self, items: &[FailedRecording]) -> Result<()> {
        let Some(ref dir) = self.dir else { return Ok(()) };
        let json = serde_json::to_string_pretty(items)?;
        crate::store::Store::write_atomic_to_rev(&dir.join(QUEUE_FILE), 0, &json)
    }

    fn persist_logged(&self) {
        if let Err(e) = self.write_index(&self.items) {
            eprintln!("[phonix/recovery] failed to persist queue: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("phonix-recovery-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    fn tone(secs: f32) -> Vec<f32> {
        (0..(16_000.0 * secs) as usize)
            .map(|i| 0.4 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 16_000.0).sin())
            .collect()
    }

    fn save(q: &mut RecoveryQueue, err: &str) -> String {
        q.save_failed(&tone(0.1), 16_000, Local::now(), err.into(), false, false)
            .unwrap()
            .id
    }

    fn wav_count(dir: &Path) -> usize {
        std::fs::read_dir(dir)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().ends_with(".wav"))
            .count()
    }

    #[test]
    fn test_save_reload_load_audio_roundtrip() {
        let dir = temp_dir("roundtrip");
        let samples = tone(1.0);
        let saved = RecoveryQueue::load_from(dir.clone())
            .save_failed(&samples, 16_000, Local::now(), "Timed out".into(), true, true)
            .unwrap();

        let q = RecoveryQueue::load_from(dir.clone());
        let item = q.get(&saved.id).expect("item survives reload");
        assert!(item.partial && item.for_long_dictate);
        assert!((item.duration_secs - 1.0).abs() < 0.01);

        let (audio, rate) = q.load_audio(&saved.id).unwrap();
        assert_eq!(rate, 16_000);
        assert_eq!(audio.len(), samples.len());
        let max_err = audio.iter().zip(&samples).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(max_err < 1e-3, "waveform drifted by {max_err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_prune_caps_items_and_remove_deletes_wav() {
        let dir = temp_dir("prune");
        let mut q = RecoveryQueue::load_from(dir.clone());
        let ids: Vec<String> = (0..MAX_RECOVERY_ITEMS + 2).map(|i| save(&mut q, &format!("err {i}"))).collect();

        assert_eq!(q.items().len(), MAX_RECOVERY_ITEMS);
        assert_eq!(q.items()[0].id, ids[ids.len() - 1], "newest first");
        for old in &ids[..2] {
            assert!(q.get(old).is_none());
            assert!(!dir.join(format!("{old}.wav")).exists(), "oldest WAV deleted");
        }

        let victim = ids[5].clone();
        assert!(q.remove(&victim));
        assert!(!dir.join(format!("{victim}.wav")).exists());
        assert_eq!(RecoveryQueue::load_from(dir.clone()).items().len(), MAX_RECOVERY_ITEMS - 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_reload_drops_missing_wav_and_orphans() {
        let dir = temp_dir("orphans");
        let (kept, lost) = {
            let mut q = RecoveryQueue::load_from(dir.clone());
            (save(&mut q, "a"), save(&mut q, "b"))
        };
        std::fs::remove_file(dir.join(format!("{lost}.wav"))).unwrap();
        std::fs::write(dir.join("rec_1_999.wav"), b"orphan").unwrap();

        let q = RecoveryQueue::load_from(dir.clone());
        assert_eq!(q.items().len(), 1);
        assert_eq!(q.items()[0].id, kept);
        assert!(!dir.join("rec_1_999.wav").exists(), "orphan WAV removed");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_unreadable_index_preserves_and_salvages_audio_on_load() {
        for (name, bytes) in [
            ("badjson", b"{ not json".as_slice()),
            ("badutf8", b"\xff\xfe\x00\x01".as_slice()),
        ] {
            let dir = temp_dir(name);
            let id = save(&mut RecoveryQueue::load_from(dir.clone()), "kept");
            std::fs::write(dir.join(QUEUE_FILE), bytes).unwrap();

            let q = RecoveryQueue::load_from(dir.clone());
            assert_eq!(q.items().len(), 1, "{name}: salvaged audio visible immediately");
            assert_eq!(q.items()[0].id, id);
            assert!(q.load_audio(&id).is_ok(), "{name}: salvaged audio is retryable");
            assert!(dir.join(format!("{id}.wav")).exists(), "{name}: WAV must survive load");
            assert_eq!(std::fs::read(dir.join(QUEUE_FILE)).unwrap(), bytes, "{name}: index untouched");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn test_corrupt_index_then_save_salvages_prior_audio() {
        let dir = temp_dir("salvage");
        let old = save(&mut RecoveryQueue::load_from(dir.clone()), "old failure");
        std::fs::write(dir.join(QUEUE_FILE), b"garbage").unwrap();

        let new = save(&mut RecoveryQueue::load_from(dir.clone()), "new failure");
        let q = RecoveryQueue::load_from(dir.clone());
        assert_eq!(q.items().len(), 2);
        assert_eq!(q.get(&old).unwrap().error, "Recovered audio after index reset");
        assert!(q.get(&new).is_some());
        assert!(q.load_audio(&old).is_ok(), "salvaged audio stays retryable");
        assert_eq!(wav_count(&dir), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_failed_persist_rolls_back_without_evicting() {
        let dir = temp_dir("rollback");
        let mut q = RecoveryQueue::load_from(dir.clone());
        for i in 0..MAX_RECOVERY_ITEMS {
            save(&mut q, &format!("err {i}"));
        }
        let before: Vec<String> = q.items().iter().map(|it| it.id.clone()).collect();

        // A directory where queue.json should be makes the atomic rename fail.
        std::fs::remove_file(dir.join(QUEUE_FILE)).unwrap();
        std::fs::create_dir(dir.join(QUEUE_FILE)).unwrap();
        let res = q.save_failed(&tone(0.1), 16_000, Local::now(), "x".into(), false, false);

        assert!(res.is_err());
        let after: Vec<String> = q.items().iter().map(|it| it.id.clone()).collect();
        assert_eq!(after, before, "in-memory items unchanged");
        assert_eq!(wav_count(&dir), MAX_RECOVERY_ITEMS, "no eviction and no orphaned new WAV");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
