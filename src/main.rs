// Hide the console window in release builds — it's a GUI app
#![cfg_attr(all(not(debug_assertions), windows), windows_subsystem = "windows")]

mod app;
mod audio;
mod cleanup;
mod config;
mod hotkey;
mod overlay;
mod paste;
mod server;
mod sound;
mod store;
mod sys_priority;
mod update;
mod whisper;

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

use app::{AppEvent, PhonixApp, PipelineCmd, SharedFlags};
use audio::AudioRecorder;
use config::Config;
use crossbeam_channel::{bounded, select, tick, Receiver, Sender};
use store::{Entry, Store, StoreWriter};
use tokio::runtime::Runtime;

const MAX_LOG_BYTES: u64 = 2 * 1024 * 1024;

fn debug_log_path() -> Option<std::path::PathBuf> {
    if let Ok(appdata) = std::env::var("APPDATA") {
        return Some(
            std::path::PathBuf::from(appdata)
                .join("phonix")
                .join("Phonix")
                .join("config")
                .join("debug.log"),
        );
    }
    directories::ProjectDirs::from("io", "phonix", "Phonix")
        .map(|d| d.config_dir().join("debug.log"))
}

/// Rotate debug.log on startup if it has grown past 2 MB.
fn rotate_debug_log_if_large() {
    if let Some(path) = debug_log_path() {
        if let Ok(meta) = std::fs::metadata(&path) {
            if meta.len() > MAX_LOG_BYTES {
                let backup = path.with_extension("log.old");
                let _ = std::fs::remove_file(&backup);
                let _ = std::fs::rename(&path, &backup);
            }
        }
    }
}

/// Non-blocking bounded async logger writing to `%APPDATA%/phonix/Phonix/config/debug.log`.
/// Keeps a single open file handle on a dedicated low-priority thread with runtime
/// size rotation so hot pipeline / Tokio threads NEVER block on disk I/O or AV scans
/// and concurrent log lines never interleave.
fn log_sender() -> &'static Sender<String> {
    static LOG_TX: OnceLock<Sender<String>> = OnceLock::new();
    LOG_TX.get_or_init(|| {
        let (tx, rx): (Sender<String>, Receiver<String>) = bounded(512);
        let _ = std::thread::Builder::new()
            .name("phonix-logger".into())
            .spawn(move || {
                use std::io::Write;
                let Some(path) = debug_log_path() else {
                    for _ in rx {}
                    return;
                };
                if let Some(parent) = path.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let open_log = |p: &std::path::Path| -> (Option<std::fs::File>, u64) {
                    let existing_len = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
                    let f = std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(p)
                        .ok();
                    (f, existing_len)
                };
                let (mut file_opt, mut written_bytes) = open_log(&path);

                for line in rx {
                    if written_bytes > MAX_LOG_BYTES {
                        drop(file_opt.take());
                        let backup = path.with_extension("log.old");
                        let _ = std::fs::remove_file(&backup);
                        let _ = std::fs::rename(&path, &backup);
                        let (f, len) = open_log(&path);
                        file_opt = f;
                        written_bytes = len;
                    }
                    if file_opt.is_none() {
                        let (f, len) = open_log(&path);
                        file_opt = f;
                        written_bytes = len;
                    }
                    if let Some(ref mut f) = file_opt {
                        let bytes = line.as_bytes();
                        if f.write_all(bytes).is_ok() && f.write_all(b"\n").is_ok() {
                            written_bytes = written_bytes.saturating_add(bytes.len() as u64 + 1);
                            let _ = f.flush();
                        } else {
                            file_opt = None;
                        }
                    }
                }
            });
        tx
    })
}

fn dbg_log(msg: &str) {
    let now = chrono::Local::now().format("%H:%M:%S%.3f");
    let _ = log_sender().try_send(format!("[{now}] {msg}"));
}

/// RAII guard tracking an in-flight recording/transcription that depends on the
/// managed local Whisper server. Admission and deferred stop decisions are
/// serialized under `LocalServerState` (acquired under `shared_config.read()`)
/// so Settings switching away/back can never race with teardown or admit a job
/// onto a stopped server.
struct LocalJobGuard {
    state: Arc<Mutex<app::LocalServerState>>,
    server: Option<Arc<Mutex<server::WhisperServer>>>,
}

impl LocalJobGuard {
    fn acquire(
        cfg: &Config,
        state: &Arc<Mutex<app::LocalServerState>>,
        server: &Option<Arc<Mutex<server::WhisperServer>>>,
    ) -> Option<Self> {
        let managed_local = cfg.whisper_provider == config::WhisperProvider::Local
            && cfg.whisper_url_override.trim().is_empty();
        if !managed_local || server.is_none() {
            return None;
        }
        let mut st = state.lock().unwrap();
        if st.stopped {
            return None;
        }
        st.active_jobs += 1;
        Some(Self {
            state: Arc::clone(state),
            server: server.clone(),
        })
    }
}

impl Drop for LocalJobGuard {
    fn drop(&mut self) {
        let should_stop = {
            let mut st = self.state.lock().unwrap();
            st.active_jobs = st.active_jobs.saturating_sub(1);
            if st.active_jobs == 0 && st.stop_when_idle && !st.stopped {
                st.stop_when_idle = false;
                st.stopped = true;
                true
            } else {
                false
            }
        };
        if should_stop {
            if let Some(ref srv) = self.server {
                if let Ok(mut s) = srv.lock() {
                    s.stop();
                }
            }
            dbg_log("stopped managed local Whisper server after final in-flight local job");
        }
    }
}

/// RAII guard tracking an in-flight transcription task that may still submit a
/// history snapshot to `StoreWriter`. Quit paths wait for this counter to hit 0
/// before calling `StoreWriter::flush()` so finished transcripts are never lost.
struct HistoryJobGuard {
    active: Arc<AtomicUsize>,
    released: bool,
}

impl HistoryJobGuard {
    fn try_acquire(
        shutting_down: &AtomicBool,
        active: &Arc<AtomicUsize>,
    ) -> Option<Self> {
        if shutting_down.load(Ordering::Acquire) {
            return None;
        }
        active.fetch_add(1, Ordering::AcqRel);
        if shutting_down.load(Ordering::Acquire) {
            active.fetch_sub(1, Ordering::AcqRel);
            return None;
        }
        Some(Self {
            active: Arc::clone(active),
            released: false,
        })
    }

    fn release(mut self) {
        if !self.released {
            self.released = true;
            self.active.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

impl Drop for HistoryJobGuard {
    fn drop(&mut self) {
        if !self.released {
            self.released = true;
            self.active.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

// ── Windows Single-Instance Mutex + Verified Activation Event ─────────────────

#[cfg(windows)]
struct SingleInstanceGuard {
    mutex: windows::Win32::Foundation::HANDLE,
    activate_event: Option<windows::Win32::Foundation::HANDLE>,
}

#[cfg(windows)]
impl SingleInstanceGuard {
    fn activate_handle_raw(&self) -> usize {
        self.activate_event.map(|h| h.0 as usize).unwrap_or(0)
    }
}

#[cfg(windows)]
impl Drop for SingleInstanceGuard {
    fn drop(&mut self) {
        unsafe {
            if let Some(ev) = self.activate_event.take() {
                let _ = windows::Win32::Foundation::CloseHandle(ev);
            }
            let _ = windows::Win32::Foundation::CloseHandle(self.mutex);
        }
    }
}

#[cfg(windows)]
enum SingleInstanceOutcome {
    Primary(SingleInstanceGuard),
    DuplicateSignaled,
    BlockedError(String),
}

#[cfg(windows)]
fn signal_existing_instance() -> bool {
    use windows::core::w;
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::System::Threading::{OpenEventW, SetEvent, EVENT_MODIFY_STATE};
    use windows::Win32::UI::WindowsAndMessaging::{AllowSetForegroundWindow, ASFW_ANY};

    unsafe {
        // Grant the running primary process foreground activation rights before waking it
        let _ = AllowSetForegroundWindow(ASFW_ANY);
        for _ in 0..20 {
            if let Ok(ev) = OpenEventW(EVENT_MODIFY_STATE, false, w!("Local\\PhonixActivateEvent")) {
                let _ = SetEvent(ev);
                let _ = CloseHandle(ev);
                return true;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        false
    }
}

/// Ensure only one Phonix instance runs at a time on Windows.
/// - Uses `CreateMutexW` plus least-access `OpenMutexW(SYNCHRONIZE)` fallback so an
///   `ERROR_ACCESS_DENIED` against an elevated primary is recognized as a duplicate
///   rather than launching a competing twin.
/// - Grants foreground activation via `AllowSetForegroundWindow(ASFW_ANY)` and signals
///   `Local\PhonixActivateEvent` so the verified running instance restores itself.
#[cfg(windows)]
fn acquire_single_instance() -> SingleInstanceOutcome {
    use windows::core::w;
    use windows::Win32::Foundation::{
        CloseHandle, GetLastError, ERROR_ACCESS_DENIED, ERROR_ALREADY_EXISTS,
    };
    use windows::Win32::System::Threading::{
        CreateEventW, CreateMutexW, OpenMutexW, SYNCHRONIZATION_ACCESS_RIGHTS,
    };

    const MUTEX_NAME: windows::core::PCWSTR = w!("Local\\PhonixSingleInstanceMutex");
    const SYNCHRONIZE_RIGHT: SYNCHRONIZATION_ACCESS_RIGHTS =
        SYNCHRONIZATION_ACCESS_RIGHTS(0x0010_0000);

    unsafe {
        match CreateMutexW(None, false, MUTEX_NAME) {
            Ok(handle) => {
                if GetLastError() == ERROR_ALREADY_EXISTS {
                    let _ = CloseHandle(handle);
                    let signaled = signal_existing_instance();
                    dbg_log(&format!(
                        "second instance prevented — existing Phonix window signaled={signaled}"
                    ));
                    return SingleInstanceOutcome::DuplicateSignaled;
                }
                let activate_event =
                    CreateEventW(None, false, false, w!("Local\\PhonixActivateEvent")).ok();
                SingleInstanceOutcome::Primary(SingleInstanceGuard {
                    mutex: handle,
                    activate_event,
                })
            }
            Err(e) => {
                // If an elevated primary already holds the mutex, CreateMutexW fails with
                // ERROR_ACCESS_DENIED. Probe with least-access SYNCHRONIZE too.
                let exists_probe = OpenMutexW(SYNCHRONIZE_RIGHT, false, MUTEX_NAME);
                let is_existing = if let Ok(h) = exists_probe {
                    let _ = CloseHandle(h);
                    true
                } else {
                    e.code() == ERROR_ACCESS_DENIED.to_hresult()
                };
                if is_existing {
                    let signaled = signal_existing_instance();
                    dbg_log(&format!(
                        "second instance prevented (access probe) — existing Phonix window signaled={signaled}"
                    ));
                    SingleInstanceOutcome::DuplicateSignaled
                } else {
                    let msg = format!("Could not establish Phonix single-instance lock: {e}");
                    dbg_log(&msg);
                    SingleInstanceOutcome::BlockedError(msg)
                }
            }
        }
    }
}

// ── Unified Pipeline Coordinator (recording / paste / ordering / overlay) ─────

struct CoordState {
    recording: bool,
    pasting: bool,
    /// Number of user recording starts waiting for a brief in-flight paste to end.
    /// Prevents another queued paste from jumping ahead of a user pressing record.
    pending_recording_starts: usize,
    /// Monotonically incremented on every recording start and stop; gates overlay/status updates.
    current_gen: u64,
    /// Monotonic delivery sequence assigned at RecordStop; guarantees in-order delivery.
    next_assign_seq: u64,
    next_delivery_seq: u64,
    /// Out-of-order skipped/failed sequences waiting to advance `next_delivery_seq`.
    completed_seqs: BTreeSet<u64>,
}

#[derive(Clone)]
struct PipelineCoord {
    inner: Arc<(Mutex<CoordState>, Condvar)>,
    async_notify: Arc<tokio::sync::Notify>,
}

/// RAII reservation held while checking/reopening the mic before `begin_recording()`
/// so a queued paste cannot jump in and arm `paste_guard` during a mic probe.
struct PendingRecordingGuard {
    coord: PipelineCoord,
    active: bool,
}

impl Drop for PendingRecordingGuard {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            let (lock, cvar) = &*self.coord.inner;
            let mut st = lock.lock().unwrap();
            st.pending_recording_starts = st.pending_recording_starts.saturating_sub(1);
            cvar.notify_all();
            self.coord.async_notify.notify_waiters();
        }
    }
}

impl PipelineCoord {
    fn new() -> Self {
        Self {
            inner: Arc::new((
                Mutex::new(CoordState {
                    recording: false,
                    pasting: false,
                    pending_recording_starts: 0,
                    current_gen: 0,
                    next_assign_seq: 1,
                    next_delivery_seq: 1,
                    completed_seqs: BTreeSet::new(),
                }),
                Condvar::new(),
            )),
            async_notify: Arc::new(tokio::sync::Notify::new()),
        }
    }

    /// Reserve recording priority immediately upon accepting a hotkey/UI start
    /// (BEFORE mic probing) so no queued paste can arm `paste_guard` meanwhile.
    fn reserve_recording_start(&self) -> PendingRecordingGuard {
        let (lock, _) = &*self.inner;
        let mut st = lock.lock().unwrap();
        st.pending_recording_starts += 1;
        PendingRecordingGuard {
            coord: self.clone(),
            active: true,
        }
    }

    /// Wait for any single in-flight paste (~100ms) to finish, then atomically enter
    /// recording state while consuming the `PendingRecordingGuard` reservation.
    fn begin_recording(
        &self,
        mut reservation: PendingRecordingGuard,
        ov: &OnceLock<overlay::Overlay>,
    ) -> u64 {
        let (lock, cvar) = &*self.inner;
        let mut st = lock.lock().unwrap();
        while st.pasting {
            st = cvar.wait(st).unwrap();
        }
        if reservation.active {
            reservation.active = false;
            st.pending_recording_starts = st.pending_recording_starts.saturating_sub(1);
        }
        st.recording = true;
        st.current_gen += 1;
        let gen = st.current_gen;
        if let Some(o) = ov.get() {
            o.set_state(overlay::STATE_RECORDING);
        }
        gen
    }

    /// Atomically leave recording state, switch overlay to Transcribing, and assign
    /// `(generation, delivery_seq)` for the new transcription job.
    fn end_recording(&self, ov: &OnceLock<overlay::Overlay>) -> (u64, u64) {
        let (lock, cvar) = &*self.inner;
        let mut st = lock.lock().unwrap();
        st.recording = false;
        st.current_gen += 1;
        let gen = st.current_gen;
        let seq = st.next_assign_seq;
        st.next_assign_seq += 1;
        if let Some(o) = ov.get() {
            o.set_state(overlay::STATE_TRANSCRIBING);
        }
        cvar.notify_all();
        self.async_notify.notify_waiters();
        (gen, seq)
    }

    /// Update overlay and UI status atomically ONLY if `my_gen` is still current
    /// and no new recording is active.
    fn update_display(
        &self,
        my_gen: u64,
        ov: &OnceLock<overlay::Overlay>,
        tx: &crossbeam_channel::Sender<AppEvent>,
        ov_state: Option<u8>,
        ov_error: Option<&str>,
        status: Option<String>,
    ) {
        let (lock, _) = &*self.inner;
        let st = lock.lock().unwrap();
        if st.current_gen != my_gen || st.recording {
            return;
        }
        if let Some(o) = ov.get() {
            if let Some(err) = ov_error {
                o.set_error(err);
            } else if let Some(s) = ov_state {
                o.set_state(s);
            }
        }
        if let Some(msg) = status {
            let _ = tx.try_send(AppEvent::StatusUpdate(msg));
        }
    }

    /// Atomically mark local server ready and clear any stale loading pill.
    fn mark_server_ready(
        &self,
        server_ready: &AtomicBool,
        ov: &OnceLock<overlay::Overlay>,
        tx: &crossbeam_channel::Sender<AppEvent>,
        ready_msg: String,
    ) {
        let (lock, _) = &*self.inner;
        let st = lock.lock().unwrap();
        server_ready.store(true, Ordering::Release);
        if !st.recording && !st.pasting {
            if let Some(o) = ov.get() {
                o.set_state(overlay::STATE_HIDDEN);
            }
        }
        let _ = tx.try_send(AppEvent::StatusUpdate(ready_msg));
    }

    /// Single atomic readiness check: returns `true` if server is ready, or displays
    /// the loading pill/status and returns `false` under the SAME coordinator lock.
    fn check_server_ready_or_show(
        &self,
        server_ready: &AtomicBool,
        ov: &OnceLock<overlay::Overlay>,
        tx: &crossbeam_channel::Sender<AppEvent>,
    ) -> bool {
        let (lock, _) = &*self.inner;
        let st = lock.lock().unwrap();
        if server_ready.load(Ordering::Acquire) {
            return true;
        }
        if !st.recording {
            if let Some(o) = ov.get() {
                o.set_error("Local server loading\u{2026}");
            }
        }
        let _ = tx.try_send(AppEvent::StatusUpdate(
            "Server still loading, please wait...".into(),
        ));
        false
    }

    /// Clear any non-recording overlay pill (e.g. local server early exit).
    fn clear_idle_overlay(&self, ov: &OnceLock<overlay::Overlay>) {
        let (lock, _) = &*self.inner;
        let st = lock.lock().unwrap();
        if !st.recording && !st.pasting {
            if let Some(o) = ov.get() {
                o.set_state(overlay::STATE_HIDDEN);
            }
        }
    }

    /// Show a brief non-job overlay message when idle (e.g. mic error).
    fn show_idle_error(&self, ov: &OnceLock<overlay::Overlay>, msg: &str) {
        let (lock, _) = &*self.inner;
        let st = lock.lock().unwrap();
        if !st.recording {
            if let Some(o) = ov.get() {
                o.set_error(msg);
            }
        }
    }

    /// Cancellation-safe async wait until it is `seq_guard.seq`'s turn, no recording
    /// or paste is active, and no user recording start is waiting; then atomically
    /// claim paste ownership and arm `paste_guard` on `seq_guard`.
    async fn acquire_paste_turn(&self, seq_guard: &mut SeqGuard, paste_guard: Arc<AtomicBool>) {
        loop {
            let notified = self.async_notify.notified();
            {
                let (lock, _) = &*self.inner;
                let mut st = lock.lock().unwrap();
                if st.next_delivery_seq == seq_guard.seq
                    && !st.recording
                    && !st.pasting
                    && st.pending_recording_starts == 0
                {
                    st.pasting = true;
                    paste_guard.store(true, Ordering::Release);
                    seq_guard.paste_guard = Some(paste_guard);
                    return;
                }
            }
            notified.await;
        }
    }

    /// Release paste ownership, clear `paste_guard`, and advance `next_delivery_seq`.
    fn release_paste_turn(&self, my_seq: u64, paste_guard: &AtomicBool) {
        let (lock, cvar) = &*self.inner;
        let mut st = lock.lock().unwrap();
        st.pasting = false;
        paste_guard.store(false, Ordering::Release);
        st.completed_seqs.insert(my_seq);
        loop {
            let next = st.next_delivery_seq;
            if !st.completed_seqs.remove(&next) {
                break;
            }
            st.next_delivery_seq += 1;
        }
        cvar.notify_all();
        self.async_notify.notify_waiters();
    }

    /// Cancellation-safe async wait until `seq` is at the head of the delivery queue.
    async fn wait_delivery_turn(&self, seq: u64) {
        loop {
            let notified = self.async_notify.notified();
            {
                let (lock, _) = &*self.inner;
                let st = lock.lock().unwrap();
                if st.next_delivery_seq == seq {
                    return;
                }
            }
            notified.await;
        }
    }

    /// Mark `my_seq` finished (advancing the delivery queue across any contiguous
    /// completed sequences) and wake waiting jobs.
    fn complete_seq(&self, my_seq: u64) {
        let (lock, cvar) = &*self.inner;
        let mut st = lock.lock().unwrap();
        st.completed_seqs.insert(my_seq);
        loop {
            let next = st.next_delivery_seq;
            if !st.completed_seqs.remove(&next) {
                break;
            }
            st.next_delivery_seq += 1;
        }
        cvar.notify_all();
        self.async_notify.notify_waiters();
    }
}

/// RAII guard guaranteeing a job's sequence slot (and paste guard if held) is
/// ALWAYS released on early return, error, cancellation, or panic.
struct SeqGuard {
    coord: PipelineCoord,
    seq: u64,
    paste_guard: Option<Arc<AtomicBool>>,
    done: bool,
}

impl SeqGuard {
    fn new(coord: PipelineCoord, seq: u64) -> Self {
        Self {
            coord,
            seq,
            paste_guard: None,
            done: false,
        }
    }

    fn finish(mut self) {
        self.done = true;
        if let Some(pg) = self.paste_guard.take() {
            self.coord.release_paste_turn(self.seq, &pg);
        } else {
            self.coord.complete_seq(self.seq);
        }
    }
}

impl Drop for SeqGuard {
    fn drop(&mut self) {
        if !self.done {
            self.done = true;
            if let Some(pg) = self.paste_guard.take() {
                self.coord.release_paste_turn(self.seq, &pg);
            } else {
                self.coord.complete_seq(self.seq);
            }
        }
    }
}

fn short_error_pill(err: &str) -> String {
    let lower = err.to_lowercase();
    if lower.contains("timed out") || lower.contains("timeout") {
        "Timed out — try again".into()
    } else if lower.contains("429") || lower.contains("rate limit") {
        "Rate limited — wait".into()
    } else if lower.contains("401") || lower.contains("403") || lower.contains("api key") {
        "Invalid API key".into()
    } else if lower.contains("connect") || lower.contains("reach") || lower.contains("dns") {
        "Network error".into()
    } else {
        "Transcription failed".into()
    }
}

fn main() -> eframe::Result<()> {
    #[cfg(windows)]
    let _single_instance = match acquire_single_instance() {
        SingleInstanceOutcome::Primary(g) => g,
        SingleInstanceOutcome::DuplicateSignaled => return Ok(()),
        SingleInstanceOutcome::BlockedError(msg) => {
            eprintln!("[phonix] {msg}");
            return Ok(());
        }
    };
    #[cfg(windows)]
    let activate_event_handle = _single_instance.activate_handle_raw();
    #[cfg(not(windows))]
    let activate_event_handle = 0usize;

    rotate_debug_log_if_large();
    let prio_diag = sys_priority::apply_process_priority();

    let config = Config::load();
    let shared_config = Arc::new(RwLock::new(config.clone()));
    dbg_log(&format!(
        "=== Phonix v{} starting (pid={}, {}, whisper={:?}/{}, cleanup={}({:?}/{}), hotkey={}) ===",
        env!("CARGO_PKG_VERSION"),
        std::process::id(),
        prio_diag,
        config.whisper_provider,
        config.whisper_model(),
        config.cleanup_enabled,
        config.cleanup_provider,
        config.cleanup_model(),
        config.record_key,
    ));

    let store = Arc::new(Mutex::new(Store::load()));
    let store_writer = StoreWriter::new();
    let local_server_state = Arc::new(Mutex::new(app::LocalServerState::default()));
    let shutting_down = Arc::new(AtomicBool::new(false));
    let active_history_jobs = Arc::new(AtomicUsize::new(0));

    let flags = Arc::new(Mutex::new(SharedFlags {
        long_dictate_active: false,
        auto_paste: config.auto_paste,
        paste_in_progress: false,
    }));

    // Channels
    let (event_tx, event_rx) = bounded::<AppEvent>(32);
    let (cmd_tx, cmd_rx) = bounded::<PipelineCmd>(8);
    let (hotkey_tx, hotkey_rx) = bounded::<hotkey::HotkeyEvent>(8);

    // ── Check for updates ───────────────────────────────────────────────────────
    update::check_for_updates(event_tx.clone());

    // ── Recording overlay (native always-on-top window) ─────────────────────
    let shared_overlay: Arc<OnceLock<overlay::Overlay>> = Arc::new(OnceLock::new());
    #[cfg(not(target_os = "macos"))]
    {
        if let Some(ov) = overlay::Overlay::new() {
            let _ = shared_overlay.set(ov);
        }
    }

    let coord = PipelineCoord::new();

    // ── Local Whisper server (auto-start when provider = Local and no custom URL override) ─
    let managed_local_server = config.whisper_provider == config::WhisperProvider::Local
        && config.whisper_url_override.is_empty();
    let server_ready = Arc::new(AtomicBool::new(!managed_local_server));
    let _whisper_server = maybe_start_local_server(
        &config,
        &event_tx,
        &server_ready,
        &shared_overlay,
        &coord,
    );
    let tray_whisper_server = _whisper_server.clone();
    let started_managed_local = _whisper_server.is_some();

    // ── macOS Accessibility permission check ─────────────────────────────────
    #[cfg(target_os = "macos")]
    {
        if !hotkey::check_accessibility() {
            hotkey::prompt_accessibility();
            let _ = event_tx.try_send(AppEvent::Error(
                "Accessibility permission required. Grant it in System Settings > Privacy & Security > Accessibility, then restart Phonix.".into(),
            ));
        }
    }

    // ── Paste guard ──────────────────────────────────────────────────────────
    let paste_guard = Arc::new(AtomicBool::new(false));

    // ── Hotkey polling thread ─────────────────────────────────────────────────
    hotkey::start_polling(
        config.record_key.clone(),
        hotkey_tx,
        Arc::clone(&paste_guard),
        Arc::clone(&server_ready),
    );

    // ── Pipeline thread ───────────────────────────────────────────────────────
    {
        let flags = Arc::clone(&flags);
        let event_tx = event_tx.clone();
        let cmd_rx = cmd_rx;
        let pipeline_overlay = Arc::clone(&shared_overlay);
        let server_ready = Arc::clone(&server_ready);
        let paste_guard = Arc::clone(&paste_guard);
        let store = Arc::clone(&store);
        let store_writer = store_writer.clone();
        let shared_config = Arc::clone(&shared_config);
        let local_server_state = Arc::clone(&local_server_state);
        let shutting_down = Arc::clone(&shutting_down);
        let active_history_jobs = Arc::clone(&active_history_jobs);
        let pipeline_whisper_server = _whisper_server.clone();
        let coord = coord.clone();
        std::thread::Builder::new()
            .name("phonix-pipeline".into())
            .spawn(move || {
                sys_priority::boost_current_thread();
                let rt = tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(4)
                    .enable_all()
                    .on_thread_start(|| {
                        sys_priority::boost_current_thread();
                    })
                    .build()
                    .expect("tokio runtime");
                let cloud_clients = whisper::CloudClients::new();
                let mut recorder = AudioRecorder::new();
                let (mic_swap_tx, mic_swap_rx) = bounded::<audio::ProbedStream>(2);
                {
                    let cfg = shared_config.read().unwrap().clone();
                    if !cfg.microphone.is_empty() {
                        recorder.set_device(&cfg.microphone);
                    }
                    // Pre-warm cloud TLS connection right at startup so even the
                    // very first dictation after launch avoids cold handshake lag.
                    let pw_client = cloud_clients.primary.clone();
                    rt.spawn(async move {
                        whisper::prewarm_cloud(&pw_client, &cfg).await;
                    });
                }
                let mut sample_rate = 44100u32;
                let mut recording = false;
                let mut target_hwnd: u64 = 0;
                let mut pre_roll_len: usize = 0;
                let mut long_dictate_at_start = false;
                let mut cfg_at_start: Option<Config> = None;
                let mut active_local_guard: Option<LocalJobGuard> = None;
                let mut active_chunks: Option<whisper::ChunkSession> = None;
                let mut last_health_check = Instant::now();

                match recorder.open() {
                    Ok(sr) => {
                        sample_rate = sr;
                        dbg_log(&format!(
                            "mic opened: '{}' @ {}Hz",
                            recorder.active_device_label(),
                            sr
                        ));
                    }
                    Err(e) => {
                        dbg_log(&format!("mic open error: {e}"));
                        let _ = event_tx.try_send(AppEvent::Error(format!("Mic error: {e}")));
                    }
                }

                let spawn_transcription = |rt: &Runtime,
                                           samples: Vec<f32>,
                                           sample_rate: u32,
                                           pre_roll_len: usize,
                                           target_hwnd: u64,
                                           long_dictate: bool,
                                           my_gen: u64,
                                           my_seq: u64,
                                           recorded_at: chrono::DateTime<chrono::Local>,
                                           cfg: Config,
                                           local_job_guard: Option<LocalJobGuard>,
                                           chunk_session: Option<whisper::ChunkSession>,
                                           event_tx: &crossbeam_channel::Sender<AppEvent>,
                                           flags: &Arc<Mutex<SharedFlags>>,
                                           overlay: &Arc<OnceLock<overlay::Overlay>>,
                                           clients: &whisper::CloudClients,
                                           paste_guard: &Arc<AtomicBool>,
                                           coord: &PipelineCoord| {
                    let tx = event_tx.clone();
                    let flags = Arc::clone(flags);
                    let ov = Arc::clone(overlay);
                    let paste_guard = Arc::clone(paste_guard);
                    let coord = coord.clone();
                    let store = Arc::clone(&store);
                    let store_writer = store_writer.clone();
                    let prl = pre_roll_len;
                    let hwnd = target_hwnd;
                    let for_ld = long_dictate;
                    let clients = clients.clone();
                    let Some(history_job_guard) =
                        HistoryJobGuard::try_acquire(&shutting_down, &active_history_jobs)
                    else {
                        coord.complete_seq(my_seq);
                        return;
                    };

                    rt.spawn(async move {
                        let _local_job_guard = local_job_guard;
                        let has_local_guard = _local_job_guard.is_some();
                        let t_total = Instant::now();
                        let seq_guard = SeqGuard::new(coord.clone(), my_seq);

                        let ready_msg = format!(
                            "Ready \u{2014} hold {} to dictate",
                            hotkey::format_hotkey_display(&cfg.record_key),
                        );

                        // 1. Guard: ignore clips where actual speech is shorter than 0.4s
                        let speech_samples = samples.len().saturating_sub(prl);
                        let min_samples = (sample_rate as usize * 2) / 5; // 0.4s
                        if speech_samples < min_samples {
                            dbg_log(&format!(
                                "job#{my_seq} skipped: too short (speech_samples={speech_samples} < {min_samples})"
                            ));
                            seq_guard.finish();
                            coord.update_display(
                                my_gen,
                                &ov,
                                &tx,
                                None,
                                Some("Too short"),
                                Some("Too short \u{2014} try again".into()),
                            );
                            tokio::time::sleep(Duration::from_millis(1400)).await;
                            coord.update_display(
                                my_gen,
                                &ov,
                                &tx,
                                Some(overlay::STATE_HIDDEN),
                                None,
                                Some(ready_msg),
                            );
                            return;
                        }

                        // 2. Guard: detect dead/muted mic (pure digital zero) before uploading
                        if audio::is_digital_silence(&samples[prl.min(samples.len())..]) {
                            dbg_log(&format!("job#{my_seq} skipped: mic digital silence"));
                            seq_guard.finish();
                            sound::play_error_with_preset(&cfg.sound_preset);
                            coord.update_display(
                                my_gen,
                                &ov,
                                &tx,
                                None,
                                Some("Mic silent — check input"),
                                None,
                            );
                            let _ = tx.try_send(AppEvent::Error(
                                "Microphone captured silence — check mute switch or input device"
                                    .into(),
                            ));
                            tokio::time::sleep(Duration::from_millis(2500)).await;
                            coord.update_display(
                                my_gen,
                                &ov,
                                &tx,
                                Some(overlay::STATE_HIDDEN),
                                None,
                                None,
                            );
                            return;
                        }

                        // Guard: if user switched Whisper to managed Local in Settings
                        // without restarting Phonix (or the managed server was already stopped),
                        // don't post audio to an unstarted/stopped port 8080.
                        if cfg.whisper_provider == config::WhisperProvider::Local
                            && cfg.whisper_url_override.is_empty()
                            && (!started_managed_local || !has_local_guard)
                        {
                            let msg = "Restart Phonix to start the local Whisper server.".to_string();
                            dbg_log(&format!("job#{my_seq} blocked: {msg}"));
                            seq_guard.finish();
                            sound::play_error_with_preset(&cfg.sound_preset);
                            coord.update_display(
                                my_gen,
                                &ov,
                                &tx,
                                None,
                                Some("Restart Phonix for Local GPU"),
                                None,
                            );
                            let _ = tx.try_send(AppEvent::Error(msg));
                            tokio::time::sleep(Duration::from_millis(2500)).await;
                            coord.update_display(
                                my_gen,
                                &ov,
                                &tx,
                                Some(overlay::STATE_HIDDEN),
                                None,
                                None,
                            );
                            return;
                        }

                        coord.update_display(
                            my_gen,
                            &ov,
                            &tx,
                            None,
                            None,
                            Some("Transcribing\u{2026}".into()),
                        );

                        let coord_retry = coord.clone();
                        let ov_retry = Arc::clone(&ov);
                        let tx_retry = tx.clone();
                        let on_retry = move |reason: &str| {
                            dbg_log(&format!(
                                "job#{my_seq} whisper retry/hedge ({reason})"
                            ));
                            coord_retry.update_display(
                                my_gen,
                                &ov_retry,
                                &tx_retry,
                                Some(overlay::STATE_RETRYING),
                                None,
                                Some("Retrying\u{2026}".into()),
                            );
                        };

                        let tr_res = match chunk_session {
                            Some(cs) if cs.chunks_dispatched() > 0 => {
                                cs.finalize(samples, on_retry).await
                            }
                            _ => {
                                whisper::transcribe(
                                    samples,
                                    sample_rate,
                                    &cfg,
                                    &clients,
                                    on_retry,
                                )
                                .await
                            }
                        };

                        let tr = match tr_res {
                            Ok(r) => r,
                            Err(e) => {
                                let err_str = e.to_string();
                                dbg_log(&format!("job#{my_seq} whisper FAILED: {err_str}"));
                                seq_guard.finish();
                                sound::play_error_with_preset(&cfg.sound_preset);
                                coord.update_display(
                                    my_gen,
                                    &ov,
                                    &tx,
                                    None,
                                    Some(&short_error_pill(&err_str)),
                                    None,
                                );
                                let _ = tx.try_send(AppEvent::Error(err_str));
                                tokio::time::sleep(Duration::from_millis(2500)).await;
                                coord.update_display(
                                    my_gen,
                                    &ov,
                                    &tx,
                                    Some(overlay::STATE_HIDDEN),
                                    None,
                                    None,
                                );
                                return;
                            }
                        };

                        let raw = tr.text;
                        let partial_warning = tr.partial_warning;
                        if let Some(ref warn) = partial_warning {
                            dbg_log(&format!("job#{my_seq} partial transcript warning: {warn}"));
                        }
                        if raw.is_empty() {
                            dbg_log(&format!(
                                "job#{my_seq} empty transcript (encode={}ms http={}ms bytes={} hedged={} chunks={} retried={})",
                                tr.encode_ms, tr.http_ms, tr.payload_bytes, tr.hedged, tr.chunks_used, tr.retried
                            ));
                            seq_guard.finish();
                            coord.update_display(
                                my_gen,
                                &ov,
                                &tx,
                                None,
                                Some("No speech detected"),
                                Some("No speech detected".into()),
                            );
                            tokio::time::sleep(Duration::from_millis(1600)).await;
                            coord.update_display(
                                my_gen,
                                &ov,
                                &tx,
                                Some(overlay::STATE_HIDDEN),
                                None,
                                Some(ready_msg),
                            );
                            return;
                        }

                        let (text, cleanup_ms) = if cfg.cleanup_enabled {
                            coord.update_display(
                                my_gen,
                                &ov,
                                &tx,
                                Some(overlay::STATE_CLEANING),
                                None,
                                Some("Cleaning up\u{2026}".into()),
                            );
                            let result = cleanup::cleanup(&raw, &cfg, &clients).await;
                            if let Some(err) = result.error {
                                dbg_log(&format!(
                                    "job#{my_seq} cleanup fallback ({}ms): {err}",
                                    result.elapsed_ms
                                ));
                            }
                            if let Some(warning) = result.warning {
                                coord.update_display(my_gen, &ov, &tx, None, None, Some(warning));
                            }
                            (result.text, result.elapsed_ms)
                        } else {
                            (raw.clone(), 0)
                        };

                        dbg_log(&format!(
                            "job#{my_seq} raw={:?} cleaned={:?} (trimmed={:.1}s bytes={} encode={}ms whisper={}ms hedged={} chunks={} retried={} cleanup={}ms)",
                            &raw,
                            &text,
                            tr.trimmed_secs,
                            tr.payload_bytes,
                            tr.encode_ms,
                            tr.http_ms,
                            tr.hedged,
                            tr.chunks_used,
                            tr.retried,
                            cleanup_ms,
                        ));

                        // Update History in memory immediately (~microseconds, zero disk I/O)
                        // and submit revision-ordered atomic persistence to the single
                        // unified StoreWriter so paste NEVER waits on disk I/O and UI
                        // deletes/clears can never race or resurrect older snapshots.
                        let history_saved = {
                            let entry = Entry::with_timestamp(text.clone(), raw, recorded_at);
                            match store.lock() {
                                Ok(mut s) => match s.push_snapshot_with_rev(entry) {
                                    Ok((rev, json)) => {
                                        store_writer.submit(rev, json);
                                        true
                                    }
                                    Err(e) => {
                                        dbg_log(&format!("job#{my_seq} history serialize error: {e}"));
                                        false
                                    }
                                },
                                Err(_) => {
                                    dbg_log(&format!("job#{my_seq} history store lock poisoned"));
                                    false
                                }
                            }
                        };
                        // History snapshot is now queued in StoreWriter; release producer guard.
                        history_job_guard.release();

                        let do_paste = {
                            let f = flags.lock().unwrap();
                            f.auto_paste
                        } && !for_ld;

                        let mut paste_failed_pill: Option<String> = None;
                        let mut seq_guard = seq_guard;

                        if do_paste {
                            // Cancellation-safe async wait + atomic paste_guard arming
                            coord
                                .acquire_paste_turn(&mut seq_guard, Arc::clone(&paste_guard))
                                .await;

                            {
                                let mut f = flags.lock().unwrap();
                                f.paste_in_progress = true;
                            }

                            let t_paste = Instant::now();
                            let paste_text = text.clone();
                            let paste_res =
                                tokio::task::spawn_blocking(move || paste::paste(&paste_text, hwnd))
                                    .await;

                            // Hide overlay as soon as Ctrl+V has fired so dictation feels instant
                            coord.update_display(
                                my_gen,
                                &ov,
                                &tx,
                                Some(overlay::STATE_HIDDEN),
                                None,
                                None,
                            );

                            let fail_pill = if history_saved {
                                "Paste failed — in History"
                            } else {
                                "Paste failed — save error"
                            };
                            match paste_res {
                                Ok(Ok(paste::PasteOutcome::Pasted)) => {
                                    dbg_log(&format!(
                                        "job#{my_seq} paste ok ({}ms, total={}ms)",
                                        t_paste.elapsed().as_millis(),
                                        t_total.elapsed().as_millis()
                                    ));
                                }
                                Ok(Ok(paste::PasteOutcome::CopiedToClipboard(reason))) => {
                                    dbg_log(&format!(
                                        "job#{my_seq} paste fallback (copied to clipboard): {reason}"
                                    ));
                                    sound::play_error_with_preset(&cfg.sound_preset);
                                    paste_failed_pill = Some(paste::manual_paste_pill().into());
                                }
                                Ok(Err(e)) => {
                                    dbg_log(&format!("job#{my_seq} paste failed: {e}"));
                                    sound::play_error_with_preset(&cfg.sound_preset);
                                    paste_failed_pill = Some(fail_pill.into());
                                }
                                Err(e) => {
                                    dbg_log(&format!("job#{my_seq} paste join error: {e}"));
                                    paste_failed_pill = Some(fail_pill.into());
                                }
                            }

                            // Brief 120ms settle for synthetic SendInput Ctrl+V key-up to drain
                            tokio::time::sleep(Duration::from_millis(120)).await;
                            {
                                let mut f = flags.lock().unwrap();
                                f.paste_in_progress = false;
                            }

                            let _ = tx.try_send(AppEvent::Transcribed {
                                text,
                                for_long_dictate: for_ld,
                            });
                            seq_guard.finish();
                        } else {
                            // Cancellation-safe async wait so Long Dictate appends in recording order
                            coord.wait_delivery_turn(my_seq).await;

                            coord.update_display(
                                my_gen,
                                &ov,
                                &tx,
                                Some(overlay::STATE_HIDDEN),
                                None,
                                None,
                            );
                            dbg_log(&format!(
                                "job#{my_seq} complete (no paste, total={}ms)",
                                t_total.elapsed().as_millis()
                            ));
                            let _ = tx.try_send(AppEvent::Transcribed {
                                text,
                                for_long_dictate: for_ld,
                            });
                            seq_guard.finish();
                        }

                        if let Some(pill_msg) = paste_failed_pill {
                            coord.update_display(
                                my_gen,
                                &ov,
                                &tx,
                                None,
                                Some(&pill_msg),
                                Some(pill_msg.clone()),
                            );
                            tokio::time::sleep(Duration::from_millis(2500)).await;
                            coord.update_display(
                                my_gen,
                                &ov,
                                &tx,
                                Some(overlay::STATE_HIDDEN),
                                None,
                                None,
                            );
                        } else if let Some(warn_msg) = partial_warning {
                            coord.update_display(
                                my_gen,
                                &ov,
                                &tx,
                                None,
                                Some("Partial — some audio missed"),
                                Some(warn_msg),
                            );
                            tokio::time::sleep(Duration::from_millis(2500)).await;
                            coord.update_display(
                                my_gen,
                                &ov,
                                &tx,
                                Some(overlay::STATE_HIDDEN),
                                None,
                                None,
                            );
                        }
                    });
                };

                let drain_tick = tick(Duration::from_millis(100));

                loop {
                    // Event-driven wait: wakes immediately (<1ms) on hotkey or UI command,
                    // or every 100ms to drain the lock-free audio ring / feed background chunking.
                    select! {
                        recv(hotkey_rx) -> msg => {
                            if let Ok(first_ev) = msg {
                                let mut pending = vec![first_ev];
                                while let Ok(ev) = hotkey_rx.try_recv() {
                                    pending.push(ev);
                                }
                                for ev in pending {
                                    match ev {
                                        hotkey::HotkeyEvent::ServerNotReady => {
                                            dbg_log("RecordStart blocked: local server still loading");
                                            let _ = coord.check_server_ready_or_show(
                                                &server_ready,
                                                &pipeline_overlay,
                                                &event_tx,
                                            );
                                        }
                                        hotkey::HotkeyEvent::RecordStart { target_hwnd: hwnd } if !recording => {
                                            let reservation = coord.reserve_recording_start();
                                            // Pin provider/config + local-server usage guard atomically
                                            // under shared_config.read() so chunked & single-shot use the
                                            // same provider and Settings can never tear down Local mid-job.
                                            let (cfg_now, local_guard) = {
                                                let g = shared_config.read().unwrap();
                                                let cfg = g.clone();
                                                let lg = LocalJobGuard::acquire(
                                                    &cfg,
                                                    &local_server_state,
                                                    &pipeline_whisper_server,
                                                );
                                                (cfg, lg)
                                            };
                                            match recorder.ensure_stream_fast() {
                                                Ok(Some((sr, reason))) => {
                                                    sample_rate = sr;
                                                    dbg_log(&format!(
                                                        "mic reopened ({reason}): '{}' @ {}Hz",
                                                        recorder.active_device_label(),
                                                        sr
                                                    ));
                                                }
                                                Ok(None) => {}
                                                Err(e) => {
                                                    drop(local_guard);
                                                    drop(reservation);
                                                    dbg_log(&format!("mic unavailable at RecordStart: {e}"));
                                                    sound::play_error_with_preset(&cfg_now.sound_preset);
                                                    coord.show_idle_error(&pipeline_overlay, "Mic unavailable");
                                                    let _ = event_tx.try_send(AppEvent::Error(format!(
                                                        "Mic error: {e}"
                                                    )));
                                                    continue;
                                                }
                                            }

                                            let _gen = coord.begin_recording(reservation, &pipeline_overlay);
                                            recording = true;
                                            target_hwnd = hwnd;
                                            pre_roll_len = recorder.start();
                                            long_dictate_at_start = flags.lock().unwrap().long_dictate_active;
                                            cfg_at_start = Some(cfg_now.clone());
                                            active_local_guard = local_guard;

                                            // Pre-warm cloud TLS socket while the user speaks (0ms handshake at release)
                                            let pw_client = cloud_clients.primary.clone();
                                            let pw_cfg = cfg_now.clone();
                                            rt.spawn(async move {
                                                whisper::prewarm_cloud(&pw_client, &pw_cfg).await;
                                            });

                                            active_chunks = if whisper::is_cloud_whisper(&cfg_now) {
                                                Some(whisper::ChunkSession::new(
                                                    sample_rate,
                                                    cfg_now.clone(),
                                                    cloud_clients.clone(),
                                                    rt.handle().clone(),
                                                ))
                                            } else {
                                                None
                                            };

                                            dbg_log(&format!("RecordStart hwnd={hwnd} pre_roll={pre_roll_len}"));
                                            sound::play_start_with_preset(&cfg_now.sound_preset);
                                            let _ = event_tx.try_send(AppEvent::RecordingStarted);
                                        }
                                        hotkey::HotkeyEvent::RecordStop if recording => {
                                            recording = false;
                                            let samples = recorder.stop();
                                            let chunk_session = active_chunks.take();
                                            let local_guard = active_local_guard.take();
                                            let recorded_at = chrono::Local::now();
                                            let (my_gen, my_seq) = coord.end_recording(&pipeline_overlay);
                                            let cfg_pinned = cfg_at_start
                                                .take()
                                                .unwrap_or_else(|| shared_config.read().unwrap().clone());
                                            dbg_log(&format!(
                                                "RecordStop job#{my_seq} samples={} pre_roll={pre_roll_len} bg_chunks={}",
                                                samples.len(),
                                                chunk_session.as_ref().map(|c| c.chunks_dispatched()).unwrap_or(0)
                                            ));
                                            sound::play_stop_with_preset(&cfg_pinned.sound_preset);
                                            let _ = event_tx.try_send(AppEvent::RecordingStopped);
                                            spawn_transcription(
                                                &rt,
                                                samples,
                                                sample_rate,
                                                pre_roll_len,
                                                target_hwnd,
                                                long_dictate_at_start,
                                                my_gen,
                                                my_seq,
                                                recorded_at,
                                                cfg_pinned,
                                                local_guard,
                                                chunk_session,
                                                &event_tx,
                                                &flags,
                                                &pipeline_overlay,
                                                &cloud_clients,
                                                &paste_guard,
                                                &coord,
                                            );
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                        recv(cmd_rx) -> msg => {
                            if let Ok(first_cmd) = msg {
                                let mut pending = vec![first_cmd];
                                while let Ok(cmd) = cmd_rx.try_recv() {
                                    pending.push(cmd);
                                }
                                for cmd in pending {
                                    match cmd {
                                        PipelineCmd::StartRecording if !recording => {
                                            if !coord.check_server_ready_or_show(
                                                &server_ready,
                                                &pipeline_overlay,
                                                &event_tx,
                                            ) {
                                                continue;
                                            }
                                            let reservation = coord.reserve_recording_start();
                                            let (cfg_now, local_guard) = {
                                                let g = shared_config.read().unwrap();
                                                let cfg = g.clone();
                                                let lg = LocalJobGuard::acquire(
                                                    &cfg,
                                                    &local_server_state,
                                                    &pipeline_whisper_server,
                                                );
                                                (cfg, lg)
                                            };
                                            match recorder.ensure_stream_fast() {
                                                Ok(Some((sr, reason))) => {
                                                    sample_rate = sr;
                                                    dbg_log(&format!("mic reopened ({reason}) @ {sr}Hz"));
                                                }
                                                Ok(None) => {}
                                                Err(e) => {
                                                    drop(local_guard);
                                                    drop(reservation);
                                                    dbg_log(&format!("mic unavailable at UI Start: {e}"));
                                                    sound::play_error_with_preset(&cfg_now.sound_preset);
                                                    coord.show_idle_error(&pipeline_overlay, "Mic unavailable");
                                                    let _ = event_tx.try_send(AppEvent::Error(format!(
                                                        "Mic error: {e}"
                                                    )));
                                                    continue;
                                                }
                                            }
                                            let _gen = coord.begin_recording(reservation, &pipeline_overlay);
                                            recording = true;
                                            target_hwnd = 0; // Long Dictate never pastes
                                            pre_roll_len = recorder.start();
                                            long_dictate_at_start = true;
                                            cfg_at_start = Some(cfg_now.clone());
                                            active_local_guard = local_guard;

                                            let pw_client = cloud_clients.primary.clone();
                                            let pw_cfg = cfg_now.clone();
                                            rt.spawn(async move {
                                                whisper::prewarm_cloud(&pw_client, &pw_cfg).await;
                                            });

                                            active_chunks = if whisper::is_cloud_whisper(&cfg_now) {
                                                Some(whisper::ChunkSession::new(
                                                    sample_rate,
                                                    cfg_now.clone(),
                                                    cloud_clients.clone(),
                                                    rt.handle().clone(),
                                                ))
                                            } else {
                                                None
                                            };

                                            sound::play_start_with_preset(&cfg_now.sound_preset);
                                            let _ = event_tx.try_send(AppEvent::RecordingStarted);
                                        }
                                        PipelineCmd::StopRecording if recording => {
                                            recording = false;
                                            let samples = recorder.stop();
                                            let chunk_session = active_chunks.take();
                                            let local_guard = active_local_guard.take();
                                            let recorded_at = chrono::Local::now();
                                            let (my_gen, my_seq) = coord.end_recording(&pipeline_overlay);
                                            let cfg_pinned = cfg_at_start
                                                .take()
                                                .unwrap_or_else(|| shared_config.read().unwrap().clone());
                                            sound::play_stop_with_preset(&cfg_pinned.sound_preset);
                                            let _ = event_tx.try_send(AppEvent::RecordingStopped);
                                            spawn_transcription(
                                                &rt,
                                                samples,
                                                sample_rate,
                                                pre_roll_len,
                                                target_hwnd,
                                                long_dictate_at_start,
                                                my_gen,
                                                my_seq,
                                                recorded_at,
                                                cfg_pinned,
                                                local_guard,
                                                chunk_session,
                                                &event_tx,
                                                &flags,
                                                &pipeline_overlay,
                                                &cloud_clients,
                                                &paste_guard,
                                                &coord,
                                            );
                                        }
                                        PipelineCmd::SwitchMic(ref name) if !recording => {
                                            recorder.set_device(name);
                                            match recorder.reopen() {
                                                Ok(sr) => {
                                                    sample_rate = sr;
                                                    let label = if name.is_empty() {
                                                        "System default"
                                                    } else {
                                                        name
                                                    };
                                                    dbg_log(&format!("mic switched to '{label}' @ {sr}Hz"));
                                                    let _ = event_tx.try_send(AppEvent::StatusUpdate(
                                                        format!("Switched mic: {label}"),
                                                    ));
                                                }
                                                Err(e) => {
                                                    dbg_log(&format!("mic switch failed: {e}"));
                                                    let _ = event_tx.try_send(AppEvent::Error(format!(
                                                        "Mic switch failed: {e}"
                                                    )));
                                                }
                                            }
                                        }
                                        PipelineCmd::SwitchMic(_) => {
                                            let _ = event_tx.try_send(AppEvent::StatusUpdate(
                                                "Can't switch mic while recording".into(),
                                            ));
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                        recv(mic_swap_rx) -> msg => {
                            if let Ok(probed) = msg {
                                if !recording && recorder.is_probe_compatible(&probed) {
                                    let (sr, reason) = recorder.install_probed_stream(probed);
                                    sample_rate = sr;
                                    dbg_log(&format!(
                                        "mic watchdog installed ({reason}): '{}' @ {}Hz",
                                        recorder.active_device_label(),
                                        sr
                                    ));
                                }
                            }
                        }
                        recv(drain_tick) -> _ => {
                            if recording {
                                let live = recorder.live_samples();
                                if let Some(ref mut cs) = active_chunks {
                                    cs.maybe_extract_chunk(live, pre_roll_len);
                                }
                            } else {
                                recorder.drain();
                                if last_health_check.elapsed() >= Duration::from_millis(2500) {
                                    last_health_check = Instant::now();
                                    recorder.maybe_spawn_background_probe(&mic_swap_tx);
                                }
                            }
                        }
                    }
                }
            })
            .expect("failed to spawn pipeline thread");
    }

    // ── egui window ───────────────────────────────────────────────────────────
    let store_for_app = Arc::clone(&store);
    let store_writer_for_app = store_writer.clone();
    let flags_for_app = Arc::clone(&flags);
    let config_for_app = config.clone();
    let shared_config_for_app = Arc::clone(&shared_config);
    let local_state_for_app = Arc::clone(&local_server_state);
    let shutting_down_for_app = Arc::clone(&shutting_down);
    let active_history_for_app = Arc::clone(&active_history_jobs);
    #[cfg(target_os = "macos")]
    let overlay_for_app = Arc::clone(&shared_overlay);
    let event_tx_for_app = event_tx.clone();

    let result = eframe::run_native(
        "Phonix",
        eframe::NativeOptions {
            viewport: egui::ViewportBuilder::default()
                .with_title("Phonix")
                .with_inner_size([500.0, 660.0])
                .with_min_inner_size([380.0, 440.0])
                .with_icon(load_icon()),
            ..Default::default()
        },
        Box::new(move |cc| {
            let (tray, tray_menu_ids) = build_tray();

            #[cfg(target_os = "macos")]
            {
                if let Some(ov) = overlay::Overlay::new() {
                    let _ = overlay_for_app.set(ov);
                }
            }

            let mut app = PhonixApp::new(
                cc,
                store_for_app,
                config_for_app,
                flags_for_app,
                event_rx,
                event_tx_for_app,
                cmd_tx,
                tray,
                tray_menu_ids,
                activate_event_handle,
                tray_whisper_server,
            );
            app.attach_shared_config(shared_config_for_app);
            app.attach_store_writer(store_writer_for_app);
            app.attach_local_server_state(local_state_for_app);
            app.attach_shutdown_quiesce(shutting_down_for_app, active_history_for_app);
            Ok(Box::new(app))
        }),
    );

    // Quiesce in-flight history producers before flushing the latest revision to disk.
    shutting_down.store(true, Ordering::Release);
    let quiesce_deadline = Instant::now() + Duration::from_millis(1500);
    while active_history_jobs.load(Ordering::Acquire) > 0 && Instant::now() < quiesce_deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    if !store_writer.flush() {
        dbg_log("warning: history flush did not confirm latest revision before exit");
    }

    // Ensure the managed local GPU server is stopped on normal window exit too
    // (when close_to_tray is disabled), even while the detached tray thread holds an Arc clone.
    if let Some(ref srv) = _whisper_server {
        if let Ok(mut s) = srv.lock() {
            s.stop();
        }
    }

    result
}

// ── Local server management ───────────────────────────────────────────────────

fn maybe_start_local_server(
    config: &Config,
    event_tx: &crossbeam_channel::Sender<AppEvent>,
    server_ready: &Arc<AtomicBool>,
    overlay: &Arc<OnceLock<overlay::Overlay>>,
    coord: &PipelineCoord,
) -> Option<Arc<Mutex<server::WhisperServer>>> {
    use config::WhisperProvider;

    if config.whisper_provider != WhisperProvider::Local || !config.whisper_url_override.is_empty() {
        return None;
    }

    let server_py = match server::find_server_py() {
        Some(p) => p,
        None => {
            let _ = event_tx.try_send(AppEvent::Error(
                "whisper-server/server.py not found next to phonix.exe".into(),
            ));
            return None;
        }
    };

    let _ = event_tx.try_send(AppEvent::StatusUpdate(
        "Starting local Whisper server…".into(),
    ));

    server::WhisperServer::kill_stale();
    std::thread::sleep(Duration::from_millis(500));

    let mut srv = server::WhisperServer::new();
    let launch_token = srv.launch_token().to_string();
    let model_arg = config.local_model_size.arg();
    dbg_log(&format!("starting local whisper server (model={model_arg})"));
    if let Err(e) = srv.start(&server_py, Some(model_arg)) {
        dbg_log(&format!("local whisper server start failed: {e}"));
        let _ = event_tx.try_send(AppEvent::Error(e));
        return None;
    }

    let srv = Arc::new(Mutex::new(srv));

    let tx = event_tx.clone();
    let srv_poll = Arc::clone(&srv);
    let model_label = config.local_model_size.arg().to_string();
    let ready_msg = format!(
        "Ready \u{2014} hold {} to dictate",
        hotkey::format_hotkey_display(&config.record_key),
    );
    let ready_flag = Arc::clone(server_ready);
    let ov_poll = Arc::clone(overlay);
    let coord_poll = coord.clone();
    std::thread::spawn(move || {
        let start = Instant::now();
        let mut last_status_secs = 0u64;
        let mut warned_slow = false;
        loop {
            if let Ok(mut s) = srv_poll.lock() {
                if let Some(err) = s.check_early_exit() {
                    dbg_log(&format!("local whisper server exited early: {err}"));
                    coord_poll.clear_idle_overlay(&ov_poll);
                    let _ = tx.try_send(AppEvent::Error(err));
                    return;
                }
            }
            if server::is_server_ready_public(&launch_token) {
                dbg_log(&format!(
                    "local whisper server ready ({model_label}) in {}ms",
                    start.elapsed().as_millis()
                ));
                coord_poll.mark_server_ready(&ready_flag, &ov_poll, &tx, ready_msg);
                return;
            }
            let elapsed = start.elapsed().as_secs();
            if elapsed > 300 {
                if let Ok(mut s) = srv_poll.lock() {
                    s.stop();
                }
                let err = format!(
                    "Local Whisper ({model_label}) did not become ready after 5 minutes. Check whisper-server/server.log."
                );
                dbg_log(&err);
                coord_poll.clear_idle_overlay(&ov_poll);
                let _ = tx.try_send(AppEvent::Error(err));
                return;
            }
            if elapsed > 120 && !warned_slow {
                warned_slow = true;
                let _ = tx.try_send(AppEvent::StatusUpdate(format!(
                    "Still loading Whisper ({model_label})... this may take a few minutes on first run"
                )));
            }
            if elapsed >= 5 && elapsed / 5 != last_status_secs / 5 {
                last_status_secs = elapsed;
                if !warned_slow {
                    let _ = tx.try_send(AppEvent::StatusUpdate(format!(
                        "Loading Whisper ({model_label})... {elapsed}s"
                    )));
                }
            }
            std::thread::sleep(Duration::from_millis(400));
        }
    });

    Some(srv)
}

// ── Tray icon ─────────────────────────────────────────────────────────────────

/// IDs returned alongside the tray icon so the app can match menu events.
pub struct TrayMenuIds {
    pub open: tray_icon::menu::MenuId,
    pub quit: tray_icon::menu::MenuId,
}

fn build_tray() -> (Option<tray_icon::TrayIcon>, Option<TrayMenuIds>) {
    use tray_icon::{
        menu::{Menu, MenuItem},
        TrayIconBuilder,
    };

    let menu = Menu::new();
    let open_item = MenuItem::new("Open Phonix", true, None);
    let quit_item = MenuItem::new("Quit", true, None);
    let _ = menu.append(&open_item);
    let _ = menu.append(&quit_item);

    let ids = TrayMenuIds {
        open: open_item.id().clone(),
        quit: quit_item.id().clone(),
    };

    match TrayIconBuilder::new()
        .with_tooltip("Phonix — voice dictation")
        .with_icon(make_tray_icon_rgb(100, 180, 255))
        .with_menu(Box::new(menu))
        .with_menu_on_left_click(false)
        .build()
        .ok()
    {
        Some(tray) => (Some(tray), Some(ids)),
        None => (None, None),
    }
}

/// Generate RGBA pixel data for a microphone-in-circle icon.
fn generate_mic_icon(bg_r: u8, bg_g: u8, bg_b: u8, size: u32) -> Vec<u8> {
    let mut rgba = vec![0u8; (size * size * 4) as usize];
    let s = size as f32 / 32.0;
    let center = size as f32 / 2.0;
    let circle_r = 13.0 * s;

    for y in 0..size {
        for x in 0..size {
            let px = x as f32 + 0.5;
            let py = y as f32 + 0.5;
            let dx = px - center;
            let dy = py - center;
            let dist = (dx * dx + dy * dy).sqrt();
            let i = ((y * size + x) * 4) as usize;

            let alpha = ((circle_r - dist + 0.5) * 255.0).clamp(0.0, 255.0) as u8;
            if alpha == 0 {
                continue;
            }

            let nx = dx / s;
            let ny = dy / s;

            let head_cy: f32 = -2.5;
            let head_hw: f32 = 2.5;
            let head_hh: f32 = 4.0;
            let in_head = {
                let rx = nx.abs();
                let ry = (ny - head_cy).abs();
                if ry <= head_hh - head_hw {
                    rx <= head_hw
                } else {
                    let oy = ry - (head_hh - head_hw);
                    rx * rx + oy * oy <= head_hw * head_hw
                }
            };

            let arc_cy: f32 = -0.5;
            let arc_r: f32 = 4.2;
            let arc_thick: f32 = 1.4;
            let arc_dist = (nx * nx + (ny - arc_cy).powi(2)).sqrt();
            let in_arc = (arc_dist - arc_r).abs() <= arc_thick / 2.0 && ny >= arc_cy;

            let stem_top = arc_cy + arc_r;
            let stem_bottom = stem_top + 2.5;
            let in_stem = nx.abs() <= 0.7 && ny >= stem_top && ny <= stem_bottom;

            let in_base = nx.abs() <= 2.8 && (ny - stem_bottom).abs() <= 0.7;

            if in_head || in_arc || in_stem || in_base {
                rgba[i] = 255;
                rgba[i + 1] = 255;
                rgba[i + 2] = 255;
                rgba[i + 3] = alpha;
            } else {
                rgba[i] = bg_r;
                rgba[i + 1] = bg_g;
                rgba[i + 2] = bg_b;
                rgba[i + 3] = alpha;
            }
        }
    }
    rgba
}

/// Tray icon: microphone in a colored circle.
pub fn make_tray_icon_rgb(r: u8, g: u8, b: u8) -> tray_icon::Icon {
    let size = 32u32;
    let rgba = generate_mic_icon(r, g, b, size);
    tray_icon::Icon::from_rgba(rgba, size, size).expect("tray icon")
}

/// Window icon: microphone in a blue circle.
fn load_icon() -> egui::IconData {
    let size = 64u32;
    let rgba = generate_mic_icon(100, 180, 255, size);
    egui::IconData {
        rgba,
        width: size,
        height: size,
    }
}
