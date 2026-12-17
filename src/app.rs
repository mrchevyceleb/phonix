use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crossbeam_channel::Sender;
use egui::{Align, Color32, Layout, RichText, ScrollArea, TextEdit, Vec2};

use crate::store::{Store, StoreWriter};
use crate::config::Config;
use crate::config::{SoundPreset, LocalModelSize};
use crate::hotkey;
use crate::recovery::{FailedRecording, RecoveryQueue};

// ── Theme ─────────────────────────────────────────────────────────────────────

struct Theme;

impl Theme {
    const BG_BASE:        Color32 = Color32::from_rgb(18, 18, 25);
    const BG_PANEL:       Color32 = Color32::from_rgb(22, 22, 30);
    const BG_CARD:        Color32 = Color32::from_rgb(28, 28, 38);
    const BG_ELEVATED:    Color32 = Color32::from_rgb(35, 35, 48);
    const BG_INPUT:       Color32 = Color32::from_rgb(20, 20, 28);
    const BORDER:         Color32 = Color32::from_rgb(45, 45, 60);
    const BORDER_SUBTLE:  Color32 = Color32::from_rgb(50, 50, 65);
    const TEXT_PRIMARY:    Color32 = Color32::from_rgb(220, 220, 235);
    const TEXT_SECONDARY:  Color32 = Color32::from_rgb(130, 130, 155);
    const TEXT_MUTED:      Color32 = Color32::from_rgb(80, 80, 100);
    const TEXT_HEADING:    Color32 = Color32::from_rgb(200, 200, 220);
    const ACCENT:         Color32 = Color32::from_rgb(100, 140, 255);
    const SUCCESS:        Color32 = Color32::from_rgb(80, 200, 120);
    const DANGER:         Color32 = Color32::from_rgb(255, 80, 80);
    const AMBER:          Color32 = Color32::from_rgb(255, 190, 60);
    const SOFT_RED:       Color32 = Color32::from_rgb(255, 120, 120);
}

// ── Events flowing FROM pipeline TO UI ────────────────────────────────────────

pub enum AppEvent {
    RecordingStarted,
    RecordingStopped,
    Transcribed { text: String, for_long_dictate: bool },
    StatusUpdate(String),
    Error(String),
    UpdateAvailable { version: String, url: String, download_url: String },
    UpdateDownloaded { installer_path: String },
    UpdateFailed(String),
    /// Recovery queue changed on disk; `Some(id)` offers that newly saved recording in the header.
    RecoveryUpdated(Option<String>),
    RetrySucceeded { id: String, text: String, for_long_dictate: bool, copied_to_clipboard: bool },
    RetryFailed { id: String, error: String },
}

// -- Commands flowing FROM UI TO pipeline -------------------------------------

pub enum PipelineCmd {
    StartRecording,
    StopRecording,
    /// Switch the input device. Empty string = system default.
    SwitchMic(String),
    /// Re-transcribe a saved failed/partial recording from the recovery queue.
    RetryFailed { id: String },
    /// Delete a saved recording (and its audio) from the recovery queue.
    DismissFailed { id: String },
    /// Hide any non-recording overlay pill (e.g. switching away from a loading local server).
    ClearIdleOverlay,
}

//── Shared state pipeline needs to read from UI ───────────────────────────────

pub struct SharedFlags {
    pub long_dictate_active: bool,
    pub auto_paste: bool,
    /// True while a paste operation is in progress. Blocks new recordings
    /// to prevent ghost hotkey triggers from SetForegroundWindow.
    pub paste_in_progress: bool,
}

// ── Shared Local Whisper Server Coordinator ───────────────────────────────────

/// Serialized state coordinating the managed local Whisper server between
/// Settings Save (UI thread) and in-flight local transcription jobs.
///
/// Always mutate under this single mutex so switching away from Local can never
/// race with a new job starting or the final job finishing.
#[derive(Debug, Default)]
pub struct LocalServerState {
    pub active_jobs: usize,
    pub stop_when_idle: bool,
    pub stopped: bool,
}

/// Coalesced inbox bridging `phonix-ui-waker` and `PhonixApp::update()`.
///
/// - Latest-only slots (`is_recording`, `latest_status`) overwrite in O(1).
/// - Dedicated update slot (`latest_update` + `pending_update_available`) is
///   NEVER evicted by transcriptions or errors.
/// - Dedicated Long Dictate queue (`long_dictate_texts`) preserves EVERY Long
///   Dictate append until the editor consumes it.
/// - Bounded general queue (`cap 256`) holds normal auto-paste `Transcribed`
///   and `Error` notifications.
const MAX_GENERAL_ONE_SHOT_EVENTS: usize = 256;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum LastOneshot {
    #[default]
    General,
    LongDictate,
    Retry,
}

#[derive(Default)]
struct UiEventInbox {
    is_recording: Option<bool>,
    latest_status: Option<String>,
    /// True when `latest_status` was written AFTER the latest status-bearing
    /// event (`Transcribed` / `Error` / `Retry*`) so `update()` applies status in order.
    status_after_oneshot: bool,
    /// Which one-shot queue received the latest status-bearing event so `drain_inbox`
    /// runs it last and preserves exact final status order.
    last_oneshot: LastOneshot,
    /// Dedicated update-availability metadata so a subsequent `UpdateDownloaded`
    /// or `UpdateFailed` before the next paint never loses `update_info`.
    pending_update_available: Option<(String, String, String)>,
    /// Dedicated latest update event (`UpdateAvailable` / `UpdateDownloaded` /
    /// `UpdateFailed`) - NEVER evicted by transcriptions or errors.
    latest_update: Option<AppEvent>,
    /// Dedicated Long Dictate append queue - NEVER evicted until consumed.
    long_dictate_texts: VecDeque<String>,
    /// Bounded general queue (cap 256) for normal auto-paste `Transcribed`
    /// (`for_long_dictate: false`) and `Error(String)`.
    general_events: VecDeque<AppEvent>,
    /// Coalesced "recovery queue changed" flag.
    recovery_updated: bool,
    /// Latest header Retry target update from this batch:
    /// `Some(Some(id))` offers `id`, `Some(None)` clears it, `None` leaves it alone.
    header_retry_update: Option<Option<String>>,
    /// Dedicated `RetrySucceeded` / `RetryFailed` queue: NEVER evicted, so the UI
    /// always learns when a retry finishes (clears its "Retrying..." state).
    retry_results: VecDeque<AppEvent>,
}

impl UiEventInbox {
    fn push(&mut self, event: AppEvent) {
        match event {
            AppEvent::RecordingStarted => {
                self.header_retry_update = Some(None);
                self.is_recording = Some(true);
                self.latest_status = Some("Recording...".into());
                self.status_after_oneshot = true;
            }
            AppEvent::RecordingStopped => {
                self.is_recording = Some(false);
                self.latest_status = Some("Transcribing...".into());
                self.status_after_oneshot = true;
            }
            AppEvent::StatusUpdate(s) => {
                self.latest_status = Some(s);
                self.status_after_oneshot = true;
            }
            AppEvent::Transcribed {
                text,
                for_long_dictate: true,
            } => {
                self.header_retry_update = Some(None);
                self.long_dictate_texts.push_back(text);
                self.status_after_oneshot = false;
                self.last_oneshot = LastOneshot::LongDictate;
            }
            ev @ (AppEvent::Transcribed {
                for_long_dictate: false,
                ..
            }
            | AppEvent::Error(_)) => {
                if matches!(ev, AppEvent::Transcribed { .. }) {
                    self.header_retry_update = Some(None);
                }
                if self.general_events.len() >= MAX_GENERAL_ONE_SHOT_EVENTS {
                    self.general_events.pop_front();
                }
                self.general_events.push_back(ev);
                self.status_after_oneshot = false;
                self.last_oneshot = LastOneshot::General;
            }
            AppEvent::UpdateAvailable {
                version,
                url,
                download_url,
            } => {
                self.pending_update_available =
                    Some((version.clone(), url.clone(), download_url.clone()));
                self.latest_update = Some(AppEvent::UpdateAvailable {
                    version,
                    url,
                    download_url,
                });
            }
            ev @ (AppEvent::UpdateDownloaded { .. } | AppEvent::UpdateFailed(_)) => {
                self.latest_update = Some(ev);
            }
            AppEvent::RecoveryUpdated(saved_id) => {
                self.recovery_updated = true;
                if let Some(id) = saved_id {
                    self.header_retry_update = Some(Some(id));
                }
            }
            ev @ (AppEvent::RetrySucceeded { .. } | AppEvent::RetryFailed { .. }) => {
                match &ev {
                    AppEvent::RetrySucceeded { id, .. } => {
                        if matches!(&self.header_retry_update, Some(Some(cur)) if cur == id) {
                            self.header_retry_update = Some(None);
                        }
                    }
                    AppEvent::RetryFailed { id, .. } => {
                        self.header_retry_update = Some(Some(id.clone()));
                    }
                    _ => {}
                }
                self.retry_results.push_back(ev);
                self.status_after_oneshot = false;
                self.last_oneshot = LastOneshot::Retry;
            }
        }
    }
}

/// Signal shutdown to history producers, wait briefly (up to 1500ms) for in-flight
/// history jobs to finish submitting, and flush `StoreWriter` to disk.
fn quiesce_and_flush_store(
    quiesce: &Arc<Mutex<Option<(Arc<AtomicBool>, Arc<AtomicUsize>)>>>,
    store_writer: &Arc<Mutex<Option<StoreWriter>>>,
) -> bool {
    if let Some((shutting_down, active_history_jobs)) =
        quiesce.lock().ok().and_then(|g| g.clone())
    {
        shutting_down.store(true, Ordering::Release);
        let deadline = Instant::now() + std::time::Duration::from_millis(1500);
        while active_history_jobs.load(Ordering::Acquire) > 0 && Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let remaining = active_history_jobs.load(Ordering::Acquire);
        if remaining > 0 {
            eprintln!(
                "[phonix/quit] timed out waiting for {remaining} active history job(s) before flush"
            );
        }
    }
    if let Some(writer) = store_writer.lock().ok().and_then(|g| g.clone()) {
        let flushed = writer.flush();
        if !flushed {
            eprintln!(
                "[phonix/quit] warning: StoreWriter::flush() did not persist the latest revision"
            );
        }
        return flushed;
    }
    true
}

struct CachedHistoryEntry {
    id: String,
    text: String,
    timestamp_label: String,
    preview: String,
}

// ── App ───────────────────────────────────────────────────────────────────────

pub struct PhonixApp {
    pub store: Arc<Mutex<Store>>,
    store_writer: Arc<Mutex<Option<StoreWriter>>>,
    shutdown_quiesce: Arc<Mutex<Option<(Arc<AtomicBool>, Arc<AtomicUsize>)>>>,
    pub config: Config,
    pub flags: Arc<Mutex<SharedFlags>>,
    shared_config: Option<Arc<std::sync::RwLock<Config>>>,

    // UI state
    status: String,
    is_recording: bool,
    active_tab: Tab,
    long_dictate_text: String,
    copy_flash: Option<(String, Instant)>, // entry id that was just copied
    settings_saved_flash: Option<Instant>,

    // Cached history view state (avoids cloning all entries every frame)
    cached_entries: Vec<CachedHistoryEntry>,
    cached_store_sig: (usize, Option<String>),
    history_dirty: bool,
    history_visible_limit: usize,

    // Saved failed/partial recordings (on-disk queue + per-frame cache)
    recovery: Arc<Mutex<RecoveryQueue>>,
    cached_recovery: Vec<FailedRecording>,
    recovery_dirty: bool,
    retrying_ids: HashSet<String>,
    /// Saved recording offered by the header Retry button (a fresh failure only).
    header_retry_id: Option<String>,
    /// Managed local Whisper answers health checks (primary or standby fallback).
    local_server_ready: Option<Arc<AtomicBool>>,
    /// Hotkeys may start recording (false only while a primary local server loads).
    hotkey_ready: Option<Arc<AtomicBool>>,

    // Split event inbox populated by `phonix-ui-waker`
    ui_inbox: Arc<Mutex<UiEventInbox>>,
    // Sender clone so UI can trigger background tasks (e.g. update downloads)
    event_tx: crossbeam_channel::Sender<AppEvent>,
    // Channel to send commands to the pipeline (e.g. Start/Stop from Long Dictate)
    cmd_tx: Sender<PipelineCmd>,

    // System tray (lives on the main thread)
    tray: Option<tray_icon::TrayIcon>,
    tray_idle_icon: Option<tray_icon::Icon>,
    tray_rec_icon: Option<tray_icon::Icon>,
    last_tray_recording: bool,

    // Managed local Whisper server handle (for stopping when switching away from Local)
    whisper_server: Option<Arc<Mutex<crate::server::WhisperServer>>>,
    local_server_state: Option<Arc<Mutex<LocalServerState>>>,
    active_local_jobs: Option<Arc<AtomicUsize>>,
    stop_local_when_idle: Option<Arc<AtomicBool>>,
    local_server_stopped: bool,

    // Track startup settings that require restart to take effect
    startup_record_key: String,
    startup_needs_managed_local: bool,
    startup_local_model_size: LocalModelSize,

    // Request focus on the Long Dictate text area after clicking Start
    focus_long_dictate_text: bool,

    // True when listening for a key press in Settings
    listening_for_key: bool,
    // Tracks the combo being held during "Record a key" (e.g. "LeftCtrl+LeftShift")
    pending_combo: Option<String>,

    // Cached list of audio input devices (name, is_default) populated off-thread
    input_devices: Vec<(String, bool)>,
    devices_refreshed: Option<Instant>,
    devices_pending: Arc<Mutex<Option<Vec<(String, bool)>>>>,
    devices_refresh_in_flight: Arc<AtomicBool>,

    // Update notification from GitHub releases: (version, url, download_url)
    update_info: Option<(String, String, String)>,
    update_dismissed: bool,
    update_downloading: bool,
    update_installer_path: Option<String>,
    update_error: Option<String>,

    // True when user explicitly clicked Quit in tray menu; bypasses close-to-tray
    force_quit: bool,

    // Set by the tray event thread when user clicks "Open" or left-clicks the tray icon
    tray_open_requested: Arc<AtomicBool>,
}

#[derive(PartialEq)]
enum Tab {
    History,
    LongDictate,
    Settings,
}

impl PhonixApp {
    pub fn new(
        cc: &eframe::CreationContext,
        store: Arc<Mutex<Store>>,
        config: Config,
        flags: Arc<Mutex<SharedFlags>>,
        event_rx: crossbeam_channel::Receiver<AppEvent>,
        event_tx: crossbeam_channel::Sender<AppEvent>,
        cmd_tx: Sender<PipelineCmd>,
        tray: Option<tray_icon::TrayIcon>,
        tray_menu_ids: Option<crate::TrayMenuIds>,
        activate_event_handle: usize,
        whisper_server: Option<Arc<Mutex<crate::server::WhisperServer>>>,
    ) -> Self {
        Self::setup_theme(&cc.egui_ctx);

        // Wake the UI only when the pipeline actually sends something, so an
        // idle app draws zero frames (it used to force 20 redraws/sec forever).
        // Split high-frequency latest-only events from preserved one-shot events so
        // recording/status churn while hidden in the tray NEVER evicts Long Dictate
        // transcriptions, errors, or update completions.
        let ui_inbox = Arc::new(Mutex::new(UiEventInbox::default()));
        {
            let inbox = Arc::clone(&ui_inbox);
            let ctx = cc.egui_ctx.clone();
            std::thread::Builder::new()
                .name("phonix-ui-waker".into())
                .spawn(move || {
                    for ev in event_rx {
                        if let Ok(mut guard) = inbox.lock() {
                            guard.push(ev);
                        }
                        ctx.request_repaint();
                    }
                })
                .expect("failed to spawn ui waker thread");
        }

        // Unified StoreWriter + shutdown quiesce slots shared with the tray Quit handler
        // so Quit quiesces active history producers and flushes before exiting.
        let store_writer: Arc<Mutex<Option<StoreWriter>>> = Arc::new(Mutex::new(None));
        let shutdown_quiesce: Arc<Mutex<Option<(Arc<AtomicBool>, Arc<AtomicUsize>)>>> =
            Arc::new(Mutex::new(None));

        // Pre-build both tray icons once at startup to avoid per-event rasterization.
        let (tray_idle_icon, tray_rec_icon) = if tray.is_some() {
            (
                Some(crate::make_tray_icon_rgb(100, 180, 255)),
                Some(crate::make_tray_icon_rgb(235, 65, 65)),
            )
        } else {
            (None, None)
        };

        // Shared flag: tray event thread sets this when "Open" is clicked.
        let tray_open_requested = Arc::new(AtomicBool::new(false));

        // Spawn a dedicated thread for tray events so they work even when
        // the egui window is hidden/minimized and update() isn't being called.
        {
            let ctx = cc.egui_ctx.clone();
            let open_flag = Arc::clone(&tray_open_requested);
            let quit_id = tray_menu_ids.as_ref().map(|ids| ids.quit.clone());
            let open_id = tray_menu_ids.as_ref().map(|ids| ids.open.clone());
            let native = native_window_handle(cc);
            // The tray window is minimized+hidden, and eframe ignores repaint
            // requests for minimized windows, so restore it natively first.
            let open_window = move || {
                restore_native_window(native);
                open_flag.store(true, Ordering::Relaxed);
                ctx.request_repaint();
            };

            let quit_server = whisper_server.clone();
            let quit_store_writer = Arc::clone(&store_writer);
            let quit_shutdown_quiesce = Arc::clone(&shutdown_quiesce);
            std::thread::Builder::new()
                .name("phonix-tray-events".into())
                .spawn(move || loop {
                    std::thread::sleep(std::time::Duration::from_millis(100));

                    // Tray icon clicks (left-click release only — never steal focus on right-click menu!)
                    while let Ok(event) = tray_icon::TrayIconEvent::receiver().try_recv() {
                        if matches!(
                            event,
                            tray_icon::TrayIconEvent::Click {
                                button: tray_icon::MouseButton::Left,
                                button_state: tray_icon::MouseButtonState::Up,
                                ..
                            }
                        ) {
                            open_window();
                        }
                    }

                    // Tray right-click menu
                    while let Ok(event) = tray_icon::menu::MenuEvent::receiver().try_recv() {
                        if let Some(ref qid) = quit_id {
                            if event.id == *qid {
                                // Quiesce active history producers, then flush pending revisions before exiting.
                                quiesce_and_flush_store(
                                    &quit_shutdown_quiesce,
                                    &quit_store_writer,
                                );
                                // Stop ONLY the exact child server this Phonix instance spawned.
                                if let Some(ref srv) = quit_server {
                                    if let Ok(mut s) = srv.lock() {
                                        s.stop();
                                    }
                                }
                                std::process::exit(0);
                            }
                        }
                        if let Some(ref oid) = open_id {
                            if event.id == *oid {
                                open_window();
                            }
                        }
                    }

                    // Activation signal from a duplicate launch (Windows single-instance)
                    if poll_activate_event(activate_event_handle) {
                        open_window();
                    }
                })
                .expect("failed to spawn tray event thread");
        }

        let startup_record_key = config.record_key.clone();
        let startup_needs_managed_local = config.needs_managed_local_server();
        let startup_local_model_size = config.local_model_size.clone();
        let initial_status = format!("Ready - hold {} to dictate", hotkey::format_hotkey_display(&config.record_key));
        let mut app = Self {
            store,
            store_writer,
            shutdown_quiesce,
            config,
            flags,
            shared_config: None,
            status: initial_status,
            is_recording: false,
            active_tab: Tab::History,
            long_dictate_text: String::new(),
            copy_flash: None,
            settings_saved_flash: None,
            cached_entries: Vec::new(),
            cached_store_sig: (0, None),
            history_dirty: true,
            history_visible_limit: 50,
            recovery: Arc::new(Mutex::new(RecoveryQueue::empty())),
            cached_recovery: Vec::new(),
            recovery_dirty: true,
            retrying_ids: HashSet::new(),
            header_retry_id: None,
            local_server_ready: None,
            hotkey_ready: None,
            ui_inbox,
            event_tx,
            cmd_tx,
            tray,
            tray_idle_icon,
            tray_rec_icon,
            last_tray_recording: false,
            whisper_server,
            local_server_state: None,
            active_local_jobs: None,
            stop_local_when_idle: None,
            local_server_stopped: false,
            startup_record_key,
            startup_needs_managed_local,
            startup_local_model_size,
            force_quit: false,
            focus_long_dictate_text: false,
            listening_for_key: false,
            pending_combo: None,
            input_devices: Vec::new(),
            devices_refreshed: None,
            devices_pending: Arc::new(Mutex::new(None)),
            devices_refresh_in_flight: Arc::new(AtomicBool::new(false)),
            update_info: None,
            update_dismissed: false,
            update_downloading: false,
            update_installer_path: None,
            update_error: None,
            tray_open_requested,
        };
        app.trigger_device_refresh(&cc.egui_ctx);
        app
    }

    /// Attach a shared in-memory config so Settings saves update the hot path
    /// immediately without requiring disk reloads on every recording.
    #[allow(dead_code)]
    pub fn attach_shared_config(&mut self, shared: Arc<std::sync::RwLock<Config>>) {
        self.shared_config = Some(shared);
    }

    /// Attach the unified revision-ordered `StoreWriter` so History deletes,
    /// Clear All, and tray Quit all route through the exact same writer.
    #[allow(dead_code)]
    pub fn attach_store_writer(&mut self, writer: StoreWriter) {
        if let Ok(mut slot) = self.store_writer.lock() {
            *slot = Some(writer);
        }
    }

    /// Attach serialized local-Whisper coordinator state so Settings Save and
    /// in-flight local dictations coordinate stop/resume under a single mutex.
    #[allow(dead_code)]
    pub fn attach_local_server_state(&mut self, state: Arc<Mutex<LocalServerState>>) {
        self.local_server_state = Some(state);
    }

    /// Attach the on-disk recovery queue of failed/partial recordings shown in History.
    pub fn attach_recovery(&mut self, recovery: Arc<Mutex<RecoveryQueue>>) {
        self.recovery = recovery;
        self.recovery_dirty = true;
    }

    /// Attach managed local Whisper readiness flags so Settings transitions keep the
    /// fallback flag and hotkey gate consistent with the running server.
    pub fn attach_local_readiness(
        &mut self,
        local_server_ready: Arc<AtomicBool>,
        hotkey_ready: Arc<AtomicBool>,
    ) {
        self.local_server_ready = Some(local_server_ready);
        self.hotkey_ready = Some(hotkey_ready);
    }

    /// Attach shutdown quiesce signals so tray Quit / exit drains active history
    /// producers before flushing `StoreWriter` to disk.
    #[allow(dead_code)]
    pub fn attach_shutdown_quiesce(
        &mut self,
        shutting_down: Arc<AtomicBool>,
        active_history_jobs: Arc<AtomicUsize>,
    ) {
        if let Ok(mut slot) = self.shutdown_quiesce.lock() {
            *slot = Some((shutting_down, active_history_jobs));
        }
    }

    /// Attach in-flight local-Whisper job guards so switching away from Local in
    /// Settings defers stopping the managed server until active dictations finish.
    #[allow(dead_code)]
    pub fn attach_local_job_guards(
        &mut self,
        active: Arc<AtomicUsize>,
        stop_when_idle: Arc<AtomicBool>,
    ) {
        self.active_local_jobs = Some(active);
        self.stop_local_when_idle = Some(stop_when_idle);
    }

    fn current_store_writer(&self) -> Option<StoreWriter> {
        self.store_writer.lock().ok().and_then(|g| g.clone())
    }

    fn clear_history_store(&self) {
        if let Some(writer) = self.current_store_writer() {
            let snap = {
                let mut store = self.store.lock().unwrap();
                store.clear_and_snapshot()
            };
            if let Ok((rev, json)) = snap {
                writer.submit(rev, json);
            }
        } else {
            self.store.lock().unwrap().clear();
        }
    }

    fn remove_history_entry(&self, id: &str) {
        if let Some(writer) = self.current_store_writer() {
            let snap = {
                let mut store = self.store.lock().unwrap();
                store.remove_and_snapshot(id)
            };
            if let Ok((rev, json)) = snap {
                writer.submit(rev, json);
            }
        } else {
            self.store.lock().unwrap().remove(id);
        }
    }

    fn sync_shared_config(&self, cfg: &Config) {
        if let Some(ref shared) = self.shared_config {
            if let Ok(mut w) = shared.write() {
                *w = cfg.clone();
            }
        }
    }

    fn trigger_device_refresh(&mut self, ctx: &egui::Context) {
        if self
            .devices_refresh_in_flight
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            return;
        }
        let pending = Arc::clone(&self.devices_pending);
        let in_flight = Arc::clone(&self.devices_refresh_in_flight);
        let ctx = ctx.clone();
        if std::thread::Builder::new()
            .name("phonix-audio-enum".into())
            .spawn(move || {
                let devices = crate::audio::list_input_devices();
                if let Ok(mut slot) = pending.lock() {
                    *slot = Some(devices);
                }
                in_flight.store(false, Ordering::Release);
                ctx.request_repaint();
            })
            .is_err()
        {
            self.devices_refresh_in_flight
                .store(false, Ordering::Release);
        }
    }

    fn setup_theme(ctx: &egui::Context) {
        let mut visuals = egui::Visuals::dark();

        // ── Base fills ───────────────────────────────────────────────
        visuals.panel_fill = Theme::BG_PANEL;
        visuals.window_fill = Theme::BG_PANEL;
        visuals.extreme_bg_color = Theme::BG_BASE;
        visuals.faint_bg_color = Theme::BG_CARD;

        // ── Widget styles ────────────────────────────────────────────
        visuals.widgets.noninteractive.bg_fill = Theme::BG_CARD;
        visuals.widgets.noninteractive.fg_stroke = egui::Stroke::new(1.0_f32, Theme::TEXT_SECONDARY);
        visuals.widgets.noninteractive.bg_stroke = egui::Stroke::new(0.5_f32, Theme::BORDER_SUBTLE);
        visuals.widgets.noninteractive.rounding = egui::Rounding::same(8.0);

        visuals.widgets.inactive.bg_fill = Color32::from_rgb(42, 42, 55);
        visuals.widgets.inactive.fg_stroke = egui::Stroke::new(1.0_f32, Theme::TEXT_PRIMARY);
        visuals.widgets.inactive.bg_stroke = egui::Stroke::new(0.5_f32, Theme::BORDER_SUBTLE);
        visuals.widgets.inactive.rounding = egui::Rounding::same(6.0);

        visuals.widgets.hovered.bg_fill = Color32::from_rgb(38, 38, 50);
        visuals.widgets.hovered.fg_stroke = egui::Stroke::new(1.0_f32, Theme::TEXT_PRIMARY);
        visuals.widgets.hovered.bg_stroke = egui::Stroke::new(1.0_f32, Theme::ACCENT);
        visuals.widgets.hovered.rounding = egui::Rounding::same(6.0);

        visuals.widgets.active.bg_fill = Theme::ACCENT;
        visuals.widgets.active.fg_stroke = egui::Stroke::new(1.0_f32, Color32::WHITE);
        visuals.widgets.active.bg_stroke = egui::Stroke::new(0.0_f32, Color32::TRANSPARENT);
        visuals.widgets.active.rounding = egui::Rounding::same(6.0);

        visuals.widgets.open.bg_fill = Color32::from_rgb(42, 42, 55);
        visuals.widgets.open.fg_stroke = egui::Stroke::new(1.0_f32, Theme::TEXT_PRIMARY);
        visuals.widgets.open.rounding = egui::Rounding::same(6.0);

        visuals.selection.bg_fill = Color32::from_rgba_premultiplied(100, 140, 255, 60);
        visuals.selection.stroke = egui::Stroke::new(1.0_f32, Theme::ACCENT);

        // ── Window chrome ────────────────────────────────────────────
        visuals.window_shadow = egui::epaint::Shadow {
            offset: egui::Vec2::new(0.0, 2.0),
            blur: 8.0,
            spread: 0.0,
            color: Color32::from_black_alpha(60),
        };
        visuals.window_rounding = egui::Rounding::same(10.0);

        ctx.set_visuals(visuals);

        // ── Typography + spacing ─────────────────────────────────────
        let mut style = (*ctx.style()).clone();

        style.text_styles.insert(
            egui::TextStyle::Heading,
            egui::FontId::new(18.0, egui::FontFamily::Proportional),
        );
        style.text_styles.insert(
            egui::TextStyle::Body,
            egui::FontId::new(14.0, egui::FontFamily::Proportional),
        );
        style.text_styles.insert(
            egui::TextStyle::Small,
            egui::FontId::new(11.5, egui::FontFamily::Proportional),
        );
        style.text_styles.insert(
            egui::TextStyle::Button,
            egui::FontId::new(13.0, egui::FontFamily::Proportional),
        );

        style.spacing.item_spacing = egui::Vec2::new(8.0, 6.0);
        style.spacing.window_margin = egui::Margin::same(16.0);
        style.spacing.button_padding = egui::Vec2::new(12.0, 6.0);

        // Slim scroll bars
        style.spacing.scroll.bar_width = 6.0;
        style.spacing.scroll.bar_inner_margin = 2.0;

        ctx.set_style(style);
    }
}

impl PhonixApp {
    fn drain_inbox(&mut self) {
        let (
            latest_rec,
            latest_status,
            status_after_oneshot,
            last_oneshot,
            pending_update_available,
            latest_update,
            long_dictate_texts,
            general_events,
            recovery_updated,
            header_retry_update,
            retry_results,
        ) = {
            let mut inbox = self.ui_inbox.lock().unwrap();
            (
                inbox.is_recording.take(),
                inbox.latest_status.take(),
                inbox.status_after_oneshot,
                inbox.last_oneshot,
                inbox.pending_update_available.take(),
                inbox.latest_update.take(),
                std::mem::take(&mut inbox.long_dictate_texts),
                std::mem::take(&mut inbox.general_events),
                std::mem::take(&mut inbox.recovery_updated),
                inbox.header_retry_update.take(),
                std::mem::take(&mut inbox.retry_results),
            )
        };
        if recovery_updated {
            self.recovery_dirty = true;
        }

        if let Some(rec) = latest_rec {
            self.is_recording = rec;
        }
        let latest_status = latest_status.filter(|s| {
            !(is_local_loading_status(s)
                && self
                    .hotkey_ready
                    .as_ref()
                    .is_some_and(|r| r.load(Ordering::Acquire)))
        });
        if !status_after_oneshot {
            if let Some(ref s) = latest_status {
                self.status = s.clone();
            }
        }

        if let Some(info) = pending_update_available {
            self.update_info = Some(info);
        }
        if let Some(update_ev) = latest_update {
            match update_ev {
                AppEvent::UpdateAvailable {
                    version,
                    url,
                    download_url,
                } => {
                    self.update_info = Some((version, url, download_url));
                }
                AppEvent::UpdateDownloaded { installer_path } => {
                    self.update_downloading = false;
                    self.update_error = None;
                    self.update_installer_path = Some(installer_path);
                }
                AppEvent::UpdateFailed(e) => {
                    eprintln!("[phonix/update] update failed: {e}");
                    self.update_downloading = false;
                    self.update_error = Some(e);
                }
                _ => {}
            }
        }

        let apply_general = |app: &mut Self, events: VecDeque<AppEvent>| {
            for event in events {
                match event {
                    AppEvent::Transcribed { .. } => {
                        app.history_dirty = true;
                        app.status = format!(
                            "Ready - hold {} to dictate",
                            hotkey::format_hotkey_display(&app.config.record_key)
                        );
                    }
                    AppEvent::Error(e) => {
                        app.status = format!("Error: {e}");
                    }
                    _ => {}
                }
            }
        };

        let apply_long_dictate = |app: &mut Self, texts: VecDeque<String>| {
            if texts.is_empty() {
                return;
            }
            app.history_dirty = true;
            app.status = format!(
                "Ready - hold {} to dictate",
                hotkey::format_hotkey_display(&app.config.record_key)
            );
            for text in texts {
                if !app.long_dictate_text.is_empty() {
                    app.long_dictate_text.push(' ');
                }
                app.long_dictate_text.push_str(&text);
            }
            app.active_tab = Tab::LongDictate;
        };

        let apply_retries = |app: &mut Self, results: VecDeque<AppEvent>| {
            for result in results {
                app.apply_retry_result(result);
            }
        };

        match last_oneshot {
            LastOneshot::General => {
                apply_long_dictate(self, long_dictate_texts);
                apply_retries(self, retry_results);
                apply_general(self, general_events);
            }
            LastOneshot::LongDictate => {
                apply_general(self, general_events);
                apply_retries(self, retry_results);
                apply_long_dictate(self, long_dictate_texts);
            }
            LastOneshot::Retry => {
                apply_general(self, general_events);
                apply_long_dictate(self, long_dictate_texts);
                apply_retries(self, retry_results);
            }
        }
        if let Some(target) = header_retry_update {
            self.header_retry_id = target;
        }

        if status_after_oneshot {
            if let Some(s) = latest_status {
                self.status = s;
            }
        }
    }

    fn apply_retry_result(&mut self, result: AppEvent) {
        self.recovery_dirty = true;
        match result {
            AppEvent::RetrySucceeded {
                id,
                text,
                for_long_dictate,
                copied_to_clipboard,
            } => {
                self.retrying_ids.remove(&id);
                if self.header_retry_id.as_deref() == Some(id.as_str()) {
                    self.header_retry_id = None;
                }
                self.history_dirty = true;
                self.status = if for_long_dictate {
                    if !self.long_dictate_text.is_empty() {
                        self.long_dictate_text.push(' ');
                    }
                    self.long_dictate_text.push_str(&text);
                    "Recovered - added to Long Dictate".into()
                } else if copied_to_clipboard {
                    "Recovered - saved to History and copied".into()
                } else {
                    "Recovered - saved to History".into()
                };
            }
            AppEvent::RetryFailed { id, error } => {
                self.retrying_ids.remove(&id);
                self.status = format!("Error: Retry failed - {error}");
            }
            _ => {}
        }
    }

    /// Re-read the recovery queue after it changed. Uses `try_lock` so a save in
    /// progress never stalls a UI frame; a busy lock just retries next frame.
    fn refresh_recovery_cache(&mut self, ctx: &egui::Context) {
        if !self.recovery_dirty {
            return;
        }
        let Ok(items) = self.recovery.try_lock().map(|q| q.items().to_vec()) else {
            ctx.request_repaint_after(std::time::Duration::from_millis(50));
            return;
        };
        self.cached_recovery = items;
        self.recovery_dirty = false;
        if let Some(ref id) = self.header_retry_id {
            if !self.cached_recovery.iter().any(|it| &it.id == id) {
                self.header_retry_id = None;
            }
        }
    }

    /// Saved recording the header Retry button targets, if it should show now.
    fn header_retry_target(&self) -> Option<String> {
        self.header_retry_id
            .clone()
            .filter(|_| !self.is_recording)
            .filter(|id| self.cached_recovery.iter().any(|it| &it.id == id))
            .filter(|id| !self.retrying_ids.contains(id))
    }

    fn request_retry(&mut self, id: String) {
        if self.retrying_ids.contains(&id) {
            return;
        }
        // Only mark busy once the pipeline accepted the command, so a full channel
        // can never leave the card stuck on "Retrying...".
        if self.cmd_tx.try_send(PipelineCmd::RetryFailed { id: id.clone() }).is_ok() {
            self.header_retry_id = None;
            self.retrying_ids.insert(id);
            self.status = "Retrying saved recording...".into();
        }
    }

    fn apply_local_server_transition(&mut self, using_managed_local: bool) {
        self.transition_local_server(using_managed_local);
        if self.sync_local_readiness() {
            let _ = self.cmd_tx.try_send(PipelineCmd::ClearIdleOverlay);
        }
        if !self.config.is_managed_local_primary() && is_local_loading_status(&self.status) {
            self.status = format!(
                "Ready - hold {} to dictate",
                hotkey::format_hotkey_display(&self.config.record_key)
            );
        }
    }

    fn is_local_server_stopped(&self) -> bool {
        self.local_server_stopped
            || self
                .local_server_state
                .as_ref()
                .is_some_and(|st| st.lock().map(|s| s.stopped).unwrap_or(false))
    }

    /// Keep readiness flags in step with the server after a Settings transition:
    /// hotkeys wait only while a still-running managed server is the primary provider
    /// and has not finished loading. Serialized under `local_server_state` with the
    /// background loader so ready/failure transitions can never wedge `hotkey_ready`.
    /// Returns `true` when `hotkey_ready` flipped from `false` to `true`.
    fn mark_local_not_ready(&self) {
        if let Some(ref ready) = self.local_server_ready {
            ready.store(false, Ordering::Release);
        }
    }

    fn sync_local_readiness(&mut self) -> bool {
        let Some(ref hotkey_ready) = self.hotkey_ready else {
            return false;
        };
        let is_primary = self.config.is_managed_local_primary();
        let read_local_ready = || {
            self.local_server_ready
                .as_ref()
                .is_some_and(|r| r.load(Ordering::Acquire))
        };
        if let Some(ref state_arc) = self.local_server_state {
            let st = state_arc.lock().unwrap();
            if st.stopped {
                self.local_server_stopped = true;
            }
            let gate_on_server =
                self.whisper_server.is_some() && !self.local_server_stopped && is_primary;
            let new_ready = !gate_on_server || read_local_ready();
            let prev = hotkey_ready.swap(new_ready, Ordering::AcqRel);
            !prev && new_ready
        } else {
            let gate_on_server =
                self.whisper_server.is_some() && !self.local_server_stopped && is_primary;
            let new_ready = !gate_on_server || read_local_ready();
            let prev = hotkey_ready.swap(new_ready, Ordering::AcqRel);
            !prev && new_ready
        }
    }

    fn transition_local_server(&mut self, using_managed_local: bool) {
        if let Some(ref state_arc) = self.local_server_state {
            if let Some(ref srv) = self.whisper_server {
                if !using_managed_local {
                    let (deferred, should_stop_now) = {
                        let mut st = state_arc.lock().unwrap();
                        if st.stopped {
                            (false, false)
                        } else if st.active_jobs > 0 {
                            st.stop_when_idle = true;
                            (true, false)
                        } else {
                            st.stop_when_idle = false;
                            st.stopped = true;
                            self.mark_local_not_ready();
                            (false, true)
                        }
                    };
                    self.local_server_stopped = true;
                    if deferred {
                        self.status =
                            "Saved - local server will stop after current dictation finishes."
                                .into();
                    } else if should_stop_now {
                        if let Ok(mut s) = srv.lock() {
                            s.stop();
                        }
                    }
                } else {
                    let resumed = {
                        let mut st = state_arc.lock().unwrap();
                        if !st.stopped {
                            st.stop_when_idle = false;
                            true
                        } else {
                            false
                        }
                    };
                    self.local_server_stopped = !resumed;
                }
            }
            return;
        }

        // Legacy fallback when only `attach_local_job_guards` is attached.
        if !using_managed_local {
            if let Some(ref srv) = self.whisper_server {
                let in_flight = self
                    .active_local_jobs
                    .as_ref()
                    .map(|c| c.load(Ordering::Acquire))
                    .unwrap_or(0);
                if in_flight > 0 {
                    if let Some(ref defer) = self.stop_local_when_idle {
                        defer.store(true, Ordering::Release);
                        let still_in_flight = self
                            .active_local_jobs
                            .as_ref()
                            .map(|c| c.load(Ordering::Acquire))
                            .unwrap_or(0);
                        if still_in_flight == 0 && defer.swap(false, Ordering::AcqRel) {
                            self.mark_local_not_ready();
                            if let Ok(mut s) = srv.lock() {
                                s.stop();
                            }
                            self.local_server_stopped = true;
                        } else {
                            self.local_server_stopped = true;
                            self.status =
                                "Saved - local server will stop after current dictation finishes."
                                    .into();
                        }
                    } else {
                        self.local_server_stopped = true;
                        self.status =
                            "Saved - local server will stop after current dictation finishes."
                                .into();
                    }
                } else {
                    if let Some(ref defer) = self.stop_local_when_idle {
                        defer.store(false, Ordering::Release);
                    }
                    self.mark_local_not_ready();
                    if let Ok(mut s) = srv.lock() {
                        s.stop();
                    }
                    self.local_server_stopped = true;
                }
            }
        } else if let Some(ref defer) = self.stop_local_when_idle {
            if defer.swap(false, Ordering::AcqRel) {
                self.local_server_stopped = false;
            }
        }
    }

    fn render_ui(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default()
            .frame(
                egui::Frame::none()
                    .fill(Theme::BG_BASE)
                    .inner_margin(egui::Margin::symmetric(16.0, 12.0)),
            )
            .show(ctx, |ui| {
                self.refresh_recovery_cache(ui.ctx());
                self.render_update_banner(ui);
                self.render_header(ui);
                ui.add_space(8.0);
                self.render_tabs(ui);
                ui.add_space(8.0);

                match self.active_tab {
                    Tab::History => self.render_history(ui),
                    Tab::LongDictate => self.render_long_dictate(ui),
                    Tab::Settings => self.render_settings(ui),
                }
            });
    }
}

impl eframe::App for PhonixApp {
    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        quiesce_and_flush_store(&self.shutdown_quiesce, &self.store_writer);
    }

    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // ── Drain coalesced latest state + preserved queues ──────────────────
        self.drain_inbox();

        // Update tray icon at most once per frame when recording state changes.
        if self.is_recording != self.last_tray_recording {
            self.last_tray_recording = self.is_recording;
            self.set_tray_recording(self.is_recording);
        }

        // Pick up completed off-thread audio device enumeration without blocking UI.
        if let Ok(mut slot) = self.devices_pending.try_lock() {
            if let Some(devices) = slot.take() {
                self.input_devices = devices;
                self.devices_refreshed = Some(Instant::now());
            }
        }

        // ── Check tray "Open" request (set by the tray event thread) ────────
        // Quit is handled directly by the tray event thread via process::exit.
        if self.tray_open_requested.swap(false, Ordering::Relaxed) {
            ctx.send_viewport_cmd(egui::ViewportCommand::Visible(true));
            ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(false));
            ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
        }

        // Intercept window close → hide to tray instead (if enabled).
        // Minimize before hiding: eframe 0.28 busy-loops at 100% CPU on a
        // hidden-but-not-minimized window whenever a repaint is requested,
        // and stops running update() entirely.
        if ctx.input(|i| i.viewport().close_requested()) && self.config.close_to_tray && !self.force_quit {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(true));
            ctx.send_viewport_cmd(egui::ViewportCommand::Visible(false));
        }

        // Keep repainting while recording so the status dot animates
        if self.is_recording {
            ctx.request_repaint_after(std::time::Duration::from_millis(50));
        }

        // Clear copy flash after 2s
        if let Some((_, t)) = &self.copy_flash {
            if t.elapsed().as_secs() >= 2 {
                self.copy_flash = None;
            } else {
                ctx.request_repaint_after(std::time::Duration::from_millis(200));
            }
        }

        // Clear settings-saved flash after 2s
        if let Some(t) = self.settings_saved_flash {
            if t.elapsed().as_secs() < 2 {
                ctx.request_repaint_after(std::time::Duration::from_millis(200));
            } else {
                self.settings_saved_flash = None;
            }
        }

        // ── Render ────────────────────────────────────────────────────────────
        self.render_ui(ctx);
    }
}

impl PhonixApp {
    // ── Header ────────────────────────────────────────────────────────────────

    fn dismiss_update(&mut self, version: &str) {
        self.update_dismissed = true;
        // Persist so this version isn't shown again on restart without saving
        // unrelated unconfirmed Settings tab edits.
        self.config.update_dismissed_version = version.to_string();
        let mut cfg = Config::load();
        cfg.update_dismissed_version = version.to_string();
        if cfg.save().is_ok() {
            self.sync_shared_config(&cfg);
        }
    }

    fn render_update_banner(&mut self, ui: &mut egui::Ui) {
        if self.update_dismissed {
            return;
        }
        let (version, release_url, download_url) = match &self.update_info {
            Some((v, u, d)) => (v.clone(), u.clone(), d.clone()),
            None => return,
        };

        egui::Frame::none()
            .fill(Color32::from_rgb(25, 35, 55))
            .rounding(egui::Rounding::same(8.0))
            .stroke(egui::Stroke::new(1.0_f32, Theme::ACCENT))
            .inner_margin(egui::Margin::symmetric(12.0, 8.0))
            .show(ui, |ui| {
                // Installer downloaded and ready to install
                if let Some(ref path) = self.update_installer_path {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!("v{} ready to install", version))
                                .size(13.0)
                                .color(Theme::SUCCESS),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let install_btn = egui::Button::new(
                                RichText::new("Install & Restart")
                                    .size(12.0)
                                    .color(Color32::WHITE),
                            )
                            .fill(Theme::SUCCESS)
                            .rounding(egui::Rounding::same(4.0));
                            if ui.add(install_btn).clicked() {
                                crate::update::install_and_restart(path);
                            }
                        });
                    });
                }
                // Download in progress
                else if self.update_downloading {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!("Downloading v{}...", version))
                                .size(13.0)
                                .color(Theme::ACCENT),
                        );
                        ui.spinner();
                    });
                    ui.ctx().request_repaint();
                }
                // Download failed
                else if self.update_error.is_some() {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("Couldn't install the update right now - try again later.")
                                .size(12.0)
                                .color(Theme::DANGER),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui.add(
                                egui::Button::new(
                                    RichText::new("Dismiss")
                                        .size(11.5)
                                        .color(Theme::TEXT_SECONDARY),
                                )
                                .fill(Color32::TRANSPARENT)
                                .rounding(egui::Rounding::same(4.0)),
                            ).clicked() {
                                self.dismiss_update(&version);
                            }
                            if ui.add(
                                egui::Button::new(
                                    RichText::new("Retry")
                                        .size(12.0)
                                        .color(Color32::WHITE),
                                )
                                .fill(Theme::ACCENT)
                                .rounding(egui::Rounding::same(4.0)),
                            ).clicked() {
                                self.update_error = None;
                                self.update_downloading = true;
                                crate::update::download_update(
                                    download_url.clone(),
                                    self.event_tx.clone(),
                                );
                            }
                        });
                    });
                }
                // Initial prompt: Update Now / Later
                else {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!("Update available: v{}", version))
                                .size(13.0)
                                .color(Theme::ACCENT),
                        );

                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new("Later")
                                            .size(11.5)
                                            .color(Theme::TEXT_SECONDARY),
                                    )
                                    .fill(Color32::TRANSPARENT)
                                    .rounding(egui::Rounding::same(4.0)),
                                )
                                .clicked()
                            {
                                self.dismiss_update(&version);
                            }

                            if !download_url.is_empty() {
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new("Update Now")
                                                .size(12.0)
                                                .color(Color32::WHITE),
                                        )
                                        .fill(Theme::ACCENT)
                                        .rounding(egui::Rounding::same(4.0)),
                                    )
                                    .clicked()
                                {
                                    self.update_downloading = true;
                                    crate::update::download_update(
                                        download_url.clone(),
                                        self.event_tx.clone(),
                                    );
                                }
                            } else if !release_url.is_empty() {
                                // No direct download URL found; link to release page
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new("View Release")
                                                .size(12.0)
                                                .color(Color32::WHITE),
                                        )
                                        .fill(Theme::ACCENT)
                                        .rounding(egui::Rounding::same(4.0)),
                                    )
                                    .clicked()
                                {
                                    crate::update::open_in_browser(&release_url);
                                }
                            }
                        });
                    });
                }
            });
        ui.add_space(6.0);
    }

    fn render_header(&mut self, ui: &mut egui::Ui) {
        let header_bg = if self.is_recording {
            Color32::from_rgba_premultiplied(255, 40, 40, 20)
        } else {
            Theme::BG_PANEL
        };

        egui::Frame::none()
            .fill(header_bg)
            .inner_margin(egui::Margin::symmetric(16.0, 12.0))
            .rounding(egui::Rounding::same(10.0))
            .stroke(egui::Stroke::new(0.5_f32, Theme::BORDER))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    // Animated status indicator
                    let (dot_color, dot_size) = if self.is_recording {
                        let t = ui.input(|i| i.time);
                        let pulse = (t * 3.0).sin() as f32 * 0.3 + 0.7;
                        (
                            Color32::from_rgb(
                                (255.0 * pulse) as u8,
                                (70.0 * pulse) as u8,
                                (70.0 * pulse) as u8,
                            ),
                            10.0,
                        )
                    } else {
                        (Theme::SUCCESS, 8.0)
                    };

                    let (rect, _) = ui.allocate_exact_size(
                        egui::Vec2::splat(dot_size),
                        egui::Sense::hover(),
                    );
                    ui.painter()
                        .circle_filled(rect.center(), dot_size / 2.0, dot_color);

                    ui.add_space(8.0);
                    let status = egui::Label::new(
                        RichText::new(&self.status)
                            .size(14.0)
                            .color(Theme::TEXT_PRIMARY)
                            .strong(),
                    );
                    // One-click Retry for a recording that just failed (fresh save or failed retry).
                    let retry_id = self.header_retry_target();
                    let Some(retry_id) = retry_id else {
                        ui.add(status);
                        return;
                    };
                    let btn_width = 58.0;
                    let label_width = (ui.available_width() - btn_width - 8.0).max(40.0);
                    ui.allocate_ui_with_layout(
                        Vec2::new(label_width, 20.0),
                        Layout::left_to_right(Align::Center),
                        |ui| ui.add(status.truncate()),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let btn = egui::Button::new(
                            RichText::new("Retry").size(12.0).color(Color32::WHITE),
                        )
                        .fill(Theme::ACCENT)
                        .rounding(egui::Rounding::same(6.0))
                        .min_size(Vec2::new(btn_width, 0.0));
                        if ui.add(btn).on_hover_text("Retry the saved recording").clicked() {
                            self.request_retry(retry_id);
                            self.active_tab = Tab::History;
                        }
                    });
                });
            });
    }

    // ── Tabs ──────────────────────────────────────────────────────────────────

    fn render_tabs(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;

            let history_label = if self.cached_recovery.is_empty() {
                "  History  ".to_string()
            } else {
                format!("  History ({})  ", self.cached_recovery.len())
            };
            for (tab, label) in [
                (Tab::History, history_label),
                (Tab::LongDictate, "  Long Dictate  ".to_string()),
                (Tab::Settings, "  Settings  ".to_string()),
            ] {
                let is_active = self.active_tab == tab;
                let text_color = if is_active {
                    Theme::TEXT_PRIMARY
                } else {
                    Theme::TEXT_SECONDARY
                };

                let btn = egui::Button::new(
                    RichText::new(label).color(text_color).size(13.0),
                )
                .fill(if is_active {
                    Color32::from_rgba_premultiplied(100, 140, 255, 35)
                } else {
                    Color32::TRANSPARENT
                })
                .stroke(if is_active {
                    egui::Stroke::new(1.0_f32, Color32::from_rgba_premultiplied(100, 140, 255, 90))
                } else {
                    egui::Stroke::NONE
                })
                .rounding(egui::Rounding::same(6.0));

                if ui.add(btn).clicked() {
                    if tab == Tab::Settings && self.active_tab != Tab::Settings {
                        self.trigger_device_refresh(ui.ctx());
                    }
                    self.active_tab = tab;
                }
            }
        });
    }

    // ── History ───────────────────────────────────────────────────────────────

    fn refresh_history_cache(&mut self) {
        let store = self.store.lock().unwrap();
        let first_id = store.entries.first().map(|e| e.id.as_str());
        let sig_matches = !self.history_dirty
            && self.cached_store_sig.0 == store.entries.len()
            && self.cached_store_sig.1.as_deref() == first_id;
        if sig_matches {
            return;
        }
        self.cached_store_sig = (store.entries.len(), first_id.map(str::to_owned));
        self.cached_entries = store
            .entries
            .iter()
            .map(|e| CachedHistoryEntry {
                id: e.id.clone(),
                text: e.text.clone(),
                timestamp_label: e.timestamp.format("%b %d  %H:%M").to_string(),
                preview: truncate(&e.text, 280),
            })
            .collect();
        self.history_dirty = false;
    }

    fn render_history(&mut self, ui: &mut egui::Ui) {
        self.refresh_history_cache();

        if self.cached_entries.is_empty() && self.cached_recovery.is_empty() {
            ui.add_space(80.0);
            ui.vertical_centered(|ui| {
                ui.label(
                    RichText::new("MIC")
                        .size(40.0)
                        .color(Color32::from_rgb(60, 60, 80)),
                );
                ui.add_space(12.0);
                ui.label(
                    RichText::new("No recordings yet")
                        .size(16.0)
                        .color(Color32::from_rgb(120, 120, 145)),
                );
                ui.add_space(4.0);
                ui.label(
                    RichText::new(format!("Hold {} and speak", hotkey::format_hotkey_display(&self.config.record_key)))
                        .size(13.0)
                        .color(Theme::TEXT_MUTED),
                );
            });
            return;
        }

        let total_entries = self.cached_entries.len();
        let mut cleared = false;

        // Toolbar
        if total_entries > 0 {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(format!("{total_entries} recordings"))
                        .size(12.0)
                        .color(Theme::TEXT_SECONDARY),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let clear_btn = egui::Button::new(
                        RichText::new("Clear all")
                            .size(12.0)
                            .color(Theme::TEXT_SECONDARY),
                    )
                    .fill(Color32::TRANSPARENT)
                    .stroke(egui::Stroke::NONE);
                    if ui.add(clear_btn).clicked() {
                        self.clear_history_store();
                        self.cached_entries.clear();
                        self.cached_store_sig = (0, None);
                        self.history_dirty = false;
                        self.history_visible_limit = 50;
                        cleared = true;
                    }
                });
            });
        }
        if cleared && self.cached_recovery.is_empty() {
            return;
        }
        ui.add_space(6.0);
        let mut recovery_action: Option<RecoveryAction> = None;

        let mut to_delete: Option<String> = None;
        let total = self.cached_entries.len();
        let visible_count = total.min(self.history_visible_limit);
        let mut load_more = false;

        ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                if !self.cached_recovery.is_empty() {
                    recovery_action =
                        render_recovery_section(ui, &self.cached_recovery, &self.retrying_ids);
                    ui.add_space(8.0);
                }
                for entry in &self.cached_entries[..visible_count] {
                    egui::Frame::none()
                        .fill(Theme::BG_CARD)
                        .rounding(egui::Rounding::same(10.0))
                        .stroke(egui::Stroke::new(0.5_f32, Theme::BORDER))
                        .inner_margin(egui::Margin::symmetric(14.0, 12.0))
                        .show(ui, |ui| {
                            // Header row: timestamp + action buttons
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(&entry.timestamp_label)
                                        .size(11.5)
                                        .color(Theme::TEXT_SECONDARY),
                                );
                                ui.with_layout(
                                    Layout::right_to_left(Align::Center),
                                    |ui| {
                                        // Delete button
                                        let del_resp = ui.allocate_ui(Vec2::new(24.0, 24.0), |ui| {
                                            let (rect, resp) = ui.allocate_exact_size(
                                                Vec2::splat(20.0),
                                                egui::Sense::click(),
                                            );
                                            let hovered = resp.hovered();
                                            let color = if hovered {
                                                Theme::DANGER
                                            } else {
                                                Theme::TEXT_MUTED
                                            };
                                            if hovered {
                                                ui.painter().rect_filled(
                                                    rect,
                                                    egui::Rounding::same(4.0),
                                                    Color32::from_rgba_premultiplied(255, 80, 80, 20),
                                                );
                                            }
                                            // Trash can icon (bin outline)
                                            let c = rect.center();
                                            let p = ui.painter();
                                            let s = egui::Stroke::new(1.4_f32, color);
                                            // Lid
                                            p.line_segment([c + egui::vec2(-5.0, -4.0), c + egui::vec2(5.0, -4.0)], s);
                                            // Handle
                                            p.line_segment([c + egui::vec2(-2.0, -6.0), c + egui::vec2(2.0, -6.0)], s);
                                            p.line_segment([c + egui::vec2(-2.0, -6.0), c + egui::vec2(-2.0, -4.0)], s);
                                            p.line_segment([c + egui::vec2(2.0, -6.0), c + egui::vec2(2.0, -4.0)], s);
                                            // Body
                                            p.line_segment([c + egui::vec2(-4.0, -3.0), c + egui::vec2(-3.0, 6.0)], s);
                                            p.line_segment([c + egui::vec2(4.0, -3.0), c + egui::vec2(3.0, 6.0)], s);
                                            p.line_segment([c + egui::vec2(-3.0, 6.0), c + egui::vec2(3.0, 6.0)], s);
                                            // Inner lines
                                            let thin = egui::Stroke::new(1.0_f32, color);
                                            p.line_segment([c + egui::vec2(-1.0, -2.0), c + egui::vec2(-1.0, 4.5)], thin);
                                            p.line_segment([c + egui::vec2(1.0, -2.0), c + egui::vec2(1.0, 4.5)], thin);
                                            resp
                                        });
                                        if del_resp.inner
                                            .on_hover_text("Delete")
                                            .clicked()
                                        {
                                            to_delete = Some(entry.id.clone());
                                        }

                                        // Copy button
                                        let flashing = self
                                            .copy_flash
                                            .as_ref()
                                            .map(|(id, _)| id == &entry.id)
                                            .unwrap_or(false);

                                        let (copy_label, copy_color) = if flashing {
                                            ("Copied", Theme::SUCCESS)
                                        } else {
                                            ("Copy", Theme::ACCENT)
                                        };

                                        let copy_btn = egui::Button::new(
                                            RichText::new(copy_label)
                                                .size(12.0)
                                                .color(copy_color),
                                        )
                                        .fill(Color32::TRANSPARENT)
                                        .stroke(egui::Stroke::NONE);

                                        if ui.add(copy_btn).clicked() {
                                            if let Ok(mut cb) = arboard::Clipboard::new()
                                            {
                                                let _ =
                                                    cb.set_text(entry.text.clone());
                                                self.copy_flash = Some((
                                                    entry.id.clone(),
                                                    Instant::now(),
                                                ));
                                            }
                                        }
                                    },
                                );
                            });

                            ui.add_space(6.0);

                            // Entry text
                            ui.label(
                                RichText::new(&entry.preview)
                                    .size(13.5)
                                    .color(Color32::from_rgb(210, 210, 225)),
                            );
                        });
                    ui.add_space(6.0);
                }

                if total > visible_count {
                    let remaining = total - visible_count;
                    ui.vertical_centered(|ui| {
                        let more_btn = egui::Button::new(
                            RichText::new(format!("Show older ({remaining} remaining)"))
                                .size(12.0)
                                .color(Theme::ACCENT),
                        )
                        .fill(Theme::BG_CARD)
                        .stroke(egui::Stroke::new(0.5_f32, Theme::BORDER_SUBTLE))
                        .rounding(egui::Rounding::same(6.0));
                        if ui.add(more_btn).clicked() {
                            load_more = true;
                        }
                    });
                    ui.add_space(6.0);
                }
            });

        if load_more {
            self.history_visible_limit = self.history_visible_limit.saturating_add(50);
        }

        match recovery_action {
            Some(RecoveryAction::Retry(id)) => self.request_retry(id),
            Some(RecoveryAction::Dismiss(id)) => {
                if self.cmd_tx.try_send(PipelineCmd::DismissFailed { id: id.clone() }).is_ok() {
                    self.cached_recovery.retain(|it| it.id != id);
                    if self.header_retry_id.as_deref() == Some(id.as_str()) {
                        self.header_retry_id = None;
                    }
                }
            }
            None => {}
        }

        if let Some(id) = to_delete {
            self.remove_history_entry(&id);
            self.cached_entries.retain(|e| e.id != id);
            self.cached_store_sig = (
                self.cached_entries.len(),
                self.cached_entries.first().map(|e| e.id.clone()),
            );
        }
    }

    // ── Long Dictate ──────────────────────────────────────────────────────────

    fn render_long_dictate(&mut self, ui: &mut egui::Ui) {
        ui.add_space(4.0);

        // Control bar
        egui::Frame::none()
            .fill(Color32::from_rgb(25, 25, 35))
            .rounding(egui::Rounding::same(8.0))
            .inner_margin(egui::Margin::symmetric(12.0, 10.0))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    let (btn_text, btn_color) = if self.is_recording {
                        ("Stop", Theme::DANGER)
                    } else {
                        ("Start", Theme::SUCCESS)
                    };

                    let start_btn = egui::Button::new(
                        RichText::new(btn_text)
                            .color(Color32::WHITE)
                            .size(13.0),
                    )
                    .fill(Color32::from_rgb(
                        (btn_color.r() as u16 * 200 / 255) as u8,
                        (btn_color.g() as u16 * 200 / 255) as u8,
                        (btn_color.b() as u16 * 200 / 255) as u8,
                    ))
                    .rounding(egui::Rounding::same(6.0));

                    if ui.add(start_btn).clicked() {
                        if self.is_recording {
                            self.flags.lock().unwrap().long_dictate_active = false;
                            let _ = self.cmd_tx.try_send(PipelineCmd::StopRecording);
                        } else {
                            self.flags.lock().unwrap().long_dictate_active = true;
                            let _ = self.cmd_tx.try_send(PipelineCmd::StartRecording);
                            self.focus_long_dictate_text = true;
                        }
                    }

                    ui.add_space(8.0);

                    let copy_btn = egui::Button::new(
                        RichText::new("Copy All")
                            .size(12.5)
                            .color(Theme::TEXT_SECONDARY),
                    )
                    .fill(Theme::BG_ELEVATED)
                    .rounding(egui::Rounding::same(6.0));
                    if ui.add(copy_btn).clicked() && !self.long_dictate_text.is_empty() {
                        if let Ok(mut cb) = arboard::Clipboard::new() {
                            let _ = cb.set_text(self.long_dictate_text.clone());
                        }
                    }

                    let clear_btn = egui::Button::new(
                        RichText::new("Clear")
                            .size(12.5)
                            .color(Theme::TEXT_SECONDARY),
                    )
                    .fill(Theme::BG_ELEVATED)
                    .rounding(egui::Rounding::same(6.0));
                    if ui.add(clear_btn).clicked() {
                        self.long_dictate_text.clear();
                    }

                    if self.is_recording {
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let t = ui.input(|i| i.time);
                            let pulse = (t * 3.0).sin() as f32 * 0.3 + 0.7;
                            let r = (255.0 * pulse) as u8;
                            let g = (80.0 * pulse) as u8;
                            let b = (80.0 * pulse) as u8;
                            ui.label(
                                RichText::new("Live")
                                    .size(12.0)
                                    .color(Color32::from_rgb(r, g, b)),
                            );
                        });
                    }
                });
            });

        ui.add_space(8.0);

        // Text area
        let available = ui.available_size();
        egui::Frame::none()
            .fill(Theme::BG_INPUT)
            .rounding(egui::Rounding::same(8.0))
            .stroke(egui::Stroke::new(0.5_f32, Theme::BORDER))
            .inner_margin(egui::Margin::same(12.0))
            .show(ui, |ui| {
                ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        let response = ui.add_sized(
                            Vec2::new(
                                (available.x - 28.0).max(100.0),
                                (available.y - 90.0).max(100.0),
                            ),
                            TextEdit::multiline(&mut self.long_dictate_text)
                                .hint_text(
                                    "Click Start to begin recording. \
                                     Text accumulates here - copy when done.",
                                )
                                .font(egui::TextStyle::Body)
                                .text_color(Color32::from_rgb(210, 210, 225)),
                        );
                        if self.focus_long_dictate_text {
                            if response.has_focus() {
                                self.focus_long_dictate_text = false;
                            } else {
                                response.request_focus();
                            }
                        }
                    });
            });
    }

    // ── Settings ──────────────────────────────────────────────────────────────

    fn render_settings(&mut self, ui: &mut egui::Ui) {
        ScrollArea::vertical().show(ui, |ui| {
            // ── Section: Recording ───────────────────────────────────────
            ui.add_space(4.0);
            egui::Frame::none()
                .fill(Theme::BG_CARD)
                .rounding(egui::Rounding::same(10.0))
                .stroke(egui::Stroke::new(0.5_f32, Theme::BORDER))
                .inner_margin(egui::Margin::symmetric(16.0, 14.0))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new("Recording")
                            .size(15.0)
                            .strong()
                            .color(Theme::TEXT_HEADING),
                    );
                    ui.add_space(8.0);
                    egui::Grid::new("g_rec")
                        .num_columns(2)
                        .spacing([16.0, 10.0])
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new("Record key")
                                    .color(Theme::TEXT_SECONDARY),
                            );
                            ui.vertical(|ui| {
                                // Key group buttons
                                for &(group_label, start, end) in hotkey::key_groups() {
                                    ui.horizontal(|ui| {
                                        ui.allocate_ui_with_layout(
                                            Vec2::new(55.0, 18.0),
                                            Layout::left_to_right(Align::Center),
                                            |ui| {
                                                ui.label(
                                                    RichText::new(group_label)
                                                        .size(11.0)
                                                        .color(Theme::TEXT_MUTED),
                                                );
                                            },
                                        );
                                        for &(config_name, display_label) in &hotkey::supported_keys()[start..end] {
                                            let selected = self.config.record_key == config_name;
                                            let text_color = if selected { Color32::WHITE } else { Theme::TEXT_SECONDARY };
                                            let btn = egui::Button::new(
                                                RichText::new(display_label).color(text_color).size(13.0),
                                            )
                                            .fill(if selected { Theme::ACCENT } else { Color32::TRANSPARENT })
                                            .stroke(if selected {
                                                egui::Stroke::new(1.0_f32, Theme::ACCENT)
                                            } else {
                                                egui::Stroke::new(0.5_f32, Theme::BORDER_SUBTLE)
                                            })
                                            .rounding(egui::Rounding::same(6.0));
                                            if ui.add(btn).clicked() {
                                                self.config.record_key = config_name.to_string();
                                                self.listening_for_key = false;
                                            }
                                        }
                                    });
                                }

                                // "Record a key" press-any-key button (supports combos)
                                ui.add_space(4.0);
                                if self.listening_for_key {
                                    let display_text = if let Some(ref combo) = self.pending_combo {
                                        hotkey::format_hotkey_display(combo)
                                    } else {
                                        "Press key(s)...".to_string()
                                    };
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new(&display_text)
                                                .size(12.0)
                                                .color(Theme::ACCENT)
                                                .strong(),
                                        );
                                        if ui.small_button("Cancel").clicked() {
                                            self.listening_for_key = false;
                                            self.pending_combo = None;
                                        }
                                    });
                                    // Poll for combo: track the widest set of keys held
                                    if let Some(combo) = crate::hotkey::detect_pressed_combo() {
                                        let new_count = combo.split('+').count();
                                        let old_count = self.pending_combo.as_ref()
                                            .map(|c| c.split('+').count())
                                            .unwrap_or(0);
                                        if new_count >= old_count {
                                            self.pending_combo = Some(combo);
                                        }
                                    } else if self.pending_combo.is_some() {
                                        // All keys released and we have a recorded combo: finalize
                                        self.config.record_key = self.pending_combo.take().unwrap();
                                        self.listening_for_key = false;
                                    }
                                    ui.ctx().request_repaint();
                                } else {
                                    ui.horizontal(|ui| {
                                        let record_btn = egui::Button::new(
                                            RichText::new("Record a combo")
                                                .size(11.0)
                                                .color(Theme::TEXT_SECONDARY),
                                        )
                                        .fill(Color32::TRANSPARENT)
                                        .stroke(egui::Stroke::new(0.5_f32, Theme::BORDER_SUBTLE))
                                        .rounding(egui::Rounding::same(6.0));
                                        if ui.add(record_btn).clicked() {
                                            self.listening_for_key = true;
                                            self.pending_combo = None;
                                        }
                                        ui.label(
                                            RichText::new(format!(
                                                "Current: {}",
                                                hotkey::format_hotkey_display(&self.config.record_key),
                                            ))
                                            .size(11.0)
                                            .color(Theme::TEXT_MUTED),
                                        );
                                    });
                                }
                            });
                            ui.end_row();

                            ui.label(
                                RichText::new("Microphone")
                                    .color(Theme::TEXT_SECONDARY),
                            );
                            ui.vertical(|ui| {
                                // Refresh device list off-thread every 10 seconds while Settings is open
                                if self
                                    .devices_refreshed
                                    .map(|t| t.elapsed().as_secs() >= 10)
                                    .unwrap_or(true)
                                {
                                    self.trigger_device_refresh(ui.ctx());
                                }
                                let refreshing = self.devices_refresh_in_flight.load(Ordering::Relaxed);
                                let device_missing = !self.config.microphone.is_empty()
                                    && self.devices_refreshed.is_some()
                                    && !self.input_devices.iter().any(|(n, _)| n == &self.config.microphone);
                                let current_label = if self.config.microphone.is_empty() {
                                    if self.devices_refreshed.is_none() && self.input_devices.is_empty() {
                                        "Detecting microphones...".to_string()
                                    } else {
                                        let default_name = self.input_devices.iter()
                                            .find(|(_, is_default)| *is_default)
                                            .map(|(name, _)| name.as_str())
                                            .unwrap_or("no device found");
                                        format!("System default ({default_name})")
                                    }
                                } else if device_missing {
                                    format!("{} (disconnected)", self.config.microphone)
                                } else {
                                    self.config.microphone.clone()
                                };
                                ui.horizontal(|ui| {
                                    let combo_width = (ui.available_width() - 72.0).max(120.0);
                                    ui.add_enabled_ui(!self.is_recording, |ui| {
                                    egui::ComboBox::from_id_source("mic_select")
                                        .selected_text(RichText::new(&current_label).size(12.0))
                                        .width(combo_width)
                                        .show_ui(ui, |ui| {
                                            // "System default" option
                                            let default_name = self.input_devices.iter()
                                                .find(|(_, is_default)| *is_default)
                                                .map(|(name, _)| name.as_str())
                                                .unwrap_or("None");
                                            let label = format!("System default ({default_name})");
                                            if ui.selectable_value(&mut self.config.microphone, String::new(), &label).changed() {
                                                let _ = self.cmd_tx.try_send(PipelineCmd::SwitchMic(String::new()));
                                            }
                                            // Each detected device
                                            for (name, _) in &self.input_devices {
                                                if ui.selectable_value(&mut self.config.microphone, name.clone(), name).changed() {
                                                    let _ = self.cmd_tx.try_send(PipelineCmd::SwitchMic(name.clone()));
                                                }
                                            }
                                        });
                                    }); // add_enabled_ui
                                    let refresh_label = if refreshing { "..." } else { "Refresh" };
                                    let refresh_btn = egui::Button::new(
                                        RichText::new(refresh_label)
                                            .size(11.5)
                                            .color(Theme::TEXT_SECONDARY),
                                    )
                                    .fill(Color32::TRANSPARENT)
                                    .stroke(egui::Stroke::new(0.5_f32, Theme::BORDER_SUBTLE))
                                    .rounding(egui::Rounding::same(6.0));
                                    if ui.add_enabled(!refreshing, refresh_btn).clicked() {
                                        self.trigger_device_refresh(ui.ctx());
                                    }
                                });
                            });
                            ui.end_row();

                            ui.label(
                                RichText::new("Auto-paste")
                                    .color(Theme::TEXT_SECONDARY),
                            );
                            ui.checkbox(
                                &mut self.config.auto_paste,
                                "Paste into active window on transcription",
                            );
                            ui.end_row();

                            ui.label(
                                RichText::new("Sound")
                                    .color(Theme::TEXT_SECONDARY),
                            );
                            ui.horizontal(|ui| {
                                for preset in SoundPreset::all() {
                                    let selected = self.config.sound_preset == *preset;
                                    let text_color = if selected { Color32::WHITE } else { Theme::TEXT_SECONDARY };
                                    let btn = egui::Button::new(
                                        RichText::new(preset.label()).color(text_color).size(12.0),
                                    )
                                    .fill(if selected { Theme::ACCENT } else { Color32::TRANSPARENT })
                                    .stroke(if selected {
                                        egui::Stroke::new(1.0_f32, Theme::ACCENT)
                                    } else {
                                        egui::Stroke::new(0.5_f32, Theme::BORDER_SUBTLE)
                                    })
                                    .rounding(egui::Rounding::same(6.0));
                                    if ui.add(btn).clicked() {
                                        self.config.sound_preset = preset.clone();
                                        crate::sound::play_preview(preset);
                                    }
                                }
                            });
                            ui.end_row();

                            ui.label(
                                RichText::new("Close to tray")
                                    .color(Theme::TEXT_SECONDARY),
                            );
                            ui.checkbox(
                                &mut self.config.close_to_tray,
                                "Hide to system tray instead of quitting",
                            );
                            ui.end_row();
                        });
                });

            // ── Section: Whisper ─────────────────────────────────────────
            ui.add_space(8.0);
            egui::Frame::none()
                .fill(Theme::BG_CARD)
                .rounding(egui::Rounding::same(10.0))
                .stroke(egui::Stroke::new(0.5_f32, Theme::BORDER))
                .inner_margin(egui::Margin::symmetric(16.0, 14.0))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new("Whisper (speech -> text)")
                            .size(15.0)
                            .strong()
                            .color(Theme::TEXT_HEADING),
                    );
                    ui.add_space(8.0);

                    egui::Grid::new("g_wh_provider")
                        .num_columns(2)
                        .spacing([16.0, 10.0])
                        .show(ui, |ui| {
                            use crate::config::WhisperProvider;

                            ui.label(
                                RichText::new("Provider")
                                    .color(Theme::TEXT_SECONDARY),
                            );
                            ui.horizontal(|ui| {
                                for provider in [
                                    WhisperProvider::Groq,
                                    WhisperProvider::OpenAI,
                                    WhisperProvider::Local,
                                ] {
                                    let selected =
                                        self.config.whisper_provider == provider;
                                    let label = provider.label();
                                    let text_color = if selected { Color32::WHITE } else { Theme::TEXT_SECONDARY };
                                    let btn = egui::Button::new(
                                        RichText::new(label).color(text_color).size(13.0),
                                    )
                                    .fill(if selected {
                                        Theme::ACCENT
                                    } else {
                                        Color32::TRANSPARENT
                                    })
                                    .stroke(if selected {
                                        egui::Stroke::new(1.0_f32, Theme::ACCENT)
                                    } else {
                                        egui::Stroke::new(0.5_f32, Theme::BORDER_SUBTLE)
                                    })
                                    .rounding(egui::Rounding::same(6.0));
                                    if ui.add(btn).clicked() {
                                        // Sync the CURRENT shared API key (including if cleared) into
                                        // Cleanup when Whisper leaves the same cloud provider so
                                        // Cleanup keeps working and never resurrects a revoked key.
                                        if self.config.cleanup_shares_whisper_key()
                                            && provider != self.config.whisper_provider
                                        {
                                            self.config.cleanup_api_key =
                                                self.config.whisper_api_key.clone();
                                        }
                                        // Prevent a Groq key from being forwarded to OpenAI (or vice versa),
                                        // including across Groq -> Local -> OpenAI, while still letting a
                                        // user toggle Groq <-> Local without losing their Groq key.
                                        let key_mismatches_provider = match (&self.config.whisper_provider, &provider) {
                                            (WhisperProvider::Groq, WhisperProvider::OpenAI)
                                            | (WhisperProvider::OpenAI, WhisperProvider::Groq) => true,
                                            (_, WhisperProvider::OpenAI) => self.config.whisper_api_key.starts_with("gsk_"),
                                            (_, WhisperProvider::Groq) => self.config.whisper_api_key.starts_with("sk-"),
                                            _ => false,
                                        };
                                        if key_mismatches_provider {
                                            self.config.whisper_api_key.clear();
                                        }
                                        self.config.whisper_provider = provider;
                                        self.config.whisper_url_override.clear();
                                        self.config.whisper_model_override.clear();
                                    }
                                }
                            });
                            ui.end_row();

                            if self.config.whisper_provider.needs_key() {
                                ui.label(
                                    RichText::new("API Key")
                                        .color(Theme::TEXT_SECONDARY),
                                );
                                ui.add(
                                    TextEdit::singleline(
                                        &mut self.config.whisper_api_key,
                                    )
                                    .password(true)
                                    .hint_text("paste your API key here"),
                                );
                                ui.end_row();
                            }

                            if self.config.whisper_provider != WhisperProvider::Local {
                                ui.label(
                                    RichText::new("Local fallback")
                                        .color(Theme::TEXT_SECONDARY),
                                );
                                ui.checkbox(
                                    &mut self.config.local_fallback,
                                    "Auto-retry on local GPU Whisper if cloud fails",
                                );
                                ui.end_row();
                            }

                            // Model size selector (Local provider or local cloud fallback)
                            if self.config.whisper_provider == WhisperProvider::Local
                                || self.config.local_fallback
                            {
                                ui.label(
                                    RichText::new("Model size")
                                        .color(Theme::TEXT_SECONDARY),
                                );
                                ui.horizontal_wrapped(|ui| {
                                    for size in LocalModelSize::all() {
                                        let selected = self.config.local_model_size == *size;
                                        let text_color = if selected { Color32::WHITE } else { Theme::TEXT_SECONDARY };
                                        let btn = egui::Button::new(
                                            RichText::new(size.label()).color(text_color).size(12.0),
                                        )
                                        .fill(if selected { Theme::ACCENT } else { Color32::TRANSPARENT })
                                        .stroke(if selected {
                                            egui::Stroke::new(1.0_f32, Theme::ACCENT)
                                        } else {
                                            egui::Stroke::new(0.5_f32, Theme::BORDER_SUBTLE)
                                        })
                                        .rounding(egui::Rounding::same(6.0));
                                        if ui.add(btn).clicked() {
                                            self.config.local_model_size = size.clone();
                                        }
                                    }
                                });
                                ui.end_row();
                            }

                            ui.label(
                                RichText::new("Endpoint")
                                    .color(Theme::TEXT_SECONDARY),
                            );
                            ui.label(
                                RichText::new(self.config.whisper_url())
                                    .small()
                                    .color(Theme::TEXT_MUTED),
                            );
                            ui.end_row();

                            ui.label(
                                RichText::new("Model").color(Theme::TEXT_SECONDARY),
                            );
                            let displayed_model = if self.config.whisper_provider
                                == crate::config::WhisperProvider::Local
                                && self.config.whisper_model_override.is_empty()
                            {
                                self.config.local_model_size.arg()
                            } else {
                                self.config.whisper_model()
                            };
                            ui.label(
                                RichText::new(displayed_model)
                                    .small()
                                    .color(Theme::TEXT_MUTED),
                            );
                            ui.end_row();
                        });

                    ui.add_space(4.0);

                    egui::CollapsingHeader::new(
                        RichText::new("Advanced - override URL / model")
                            .small()
                            .color(Theme::TEXT_SECONDARY),
                    )
                    .default_open(false)
                    .show(ui, |ui| {
                        egui::Grid::new("g_wh_adv")
                            .num_columns(2)
                            .spacing([16.0, 10.0])
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new("URL override")
                                        .color(Theme::TEXT_SECONDARY),
                                );
                                ui.add(
                                    TextEdit::singleline(
                                        &mut self.config.whisper_url_override,
                                    )
                                    .hint_text("leave blank to use provider default"),
                                );
                                ui.end_row();

                                ui.label(
                                    RichText::new("Model override")
                                        .color(Theme::TEXT_SECONDARY),
                                );
                                ui.add(
                                    TextEdit::singleline(
                                        &mut self.config.whisper_model_override,
                                    )
                                    .hint_text("leave blank to use provider default"),
                                );
                                ui.end_row();
                            });
                    });
                });

            // ── Section: Cleanup ─────────────────────────────────────────
            ui.add_space(8.0);
            egui::Frame::none()
                .fill(Theme::BG_CARD)
                .rounding(egui::Rounding::same(10.0))
                .stroke(egui::Stroke::new(0.5_f32, Theme::BORDER))
                .inner_margin(egui::Margin::symmetric(16.0, 14.0))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new("Cleanup (text -> polished text)")
                            .size(15.0)
                            .strong()
                            .color(Theme::TEXT_HEADING),
                    );
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(
                            "Removes filler words, fixes sentences. Uses same API key as Whisper when possible.",
                        )
                        .small()
                        .color(Theme::TEXT_MUTED),
                    );
                    ui.add_space(8.0);

                    egui::Grid::new("g_cl")
                        .num_columns(2)
                        .spacing([16.0, 10.0])
                        .show(ui, |ui| {
                            use crate::config::CleanupProvider;

                            ui.label(
                                RichText::new("Enable cleanup")
                                    .color(Theme::TEXT_SECONDARY),
                            );
                            ui.checkbox(&mut self.config.cleanup_enabled, "");
                            ui.end_row();

                            ui.label(
                                RichText::new("Provider")
                                    .color(Theme::TEXT_SECONDARY),
                            );
                            ui.horizontal(|ui| {
                                for provider in [
                                    CleanupProvider::Groq,
                                    CleanupProvider::OpenAI,
                                    CleanupProvider::Local,
                                ] {
                                    let selected =
                                        self.config.cleanup_provider == provider;
                                    let label = provider.label();
                                    let text_color = if selected { Color32::WHITE } else { Theme::TEXT_SECONDARY };
                                    let btn = egui::Button::new(
                                        RichText::new(label).color(text_color).size(13.0),
                                    )
                                    .fill(if selected {
                                        Theme::ACCENT
                                    } else {
                                        Color32::TRANSPARENT
                                    })
                                    .stroke(if selected {
                                        egui::Stroke::new(1.0_f32, Theme::ACCENT)
                                    } else {
                                        egui::Stroke::new(0.5_f32, Theme::BORDER_SUBTLE)
                                    })
                                    .rounding(egui::Rounding::same(6.0));
                                    if ui.add(btn).clicked() {
                                        if provider != self.config.cleanup_provider {
                                            // Prevent a key from one cloud provider leaking to another
                                            // (including across Groq -> Local -> OpenAI transitions).
                                            self.config.cleanup_api_key.clear();
                                        }
                                        self.config.cleanup_provider = provider;
                                        self.config.cleanup_url_override.clear();
                                        self.config.cleanup_model_override.clear();
                                    }
                                }
                            });
                            ui.end_row();

                            if self.config.cleanup_shares_whisper_key() {
                                ui.label(
                                    RichText::new("API Key")
                                        .color(Theme::TEXT_SECONDARY),
                                );
                                ui.label(
                                    RichText::new("Using Whisper API key above")
                                        .small()
                                        .color(Theme::SUCCESS),
                                );
                                ui.end_row();
                            } else if self.config.cleanup_provider
                                != CleanupProvider::Local
                            {
                                ui.label(
                                    RichText::new("API Key")
                                        .color(Theme::TEXT_SECONDARY),
                                );
                                ui.add(
                                    TextEdit::singleline(
                                        &mut self.config.cleanup_api_key,
                                    )
                                    .password(true)
                                    .hint_text("paste API key for this provider"),
                                );
                                ui.end_row();
                            }

                            ui.label(
                                RichText::new("Endpoint")
                                    .color(Theme::TEXT_SECONDARY),
                            );
                            ui.label(
                                RichText::new(self.config.cleanup_url())
                                    .small()
                                    .color(Theme::TEXT_MUTED),
                            );
                            ui.end_row();

                            ui.label(
                                RichText::new("Model").color(Theme::TEXT_SECONDARY),
                            );
                            ui.label(
                                RichText::new(self.config.cleanup_model())
                                    .small()
                                    .color(Theme::TEXT_MUTED),
                            );
                            ui.end_row();
                        });

                    ui.add_space(4.0);

                    egui::CollapsingHeader::new(
                        RichText::new("Advanced - override cleanup URL / model")
                            .small()
                            .color(Theme::TEXT_SECONDARY),
                    )
                    .default_open(false)
                    .show(ui, |ui| {
                        egui::Grid::new("g_cl_adv")
                            .num_columns(2)
                            .spacing([16.0, 10.0])
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new("URL override")
                                        .color(Theme::TEXT_SECONDARY),
                                );
                                ui.add(
                                    TextEdit::singleline(
                                        &mut self.config.cleanup_url_override,
                                    )
                                    .hint_text("leave blank to use provider default"),
                                );
                                ui.end_row();

                                ui.label(
                                    RichText::new("Model override")
                                        .color(Theme::TEXT_SECONDARY),
                                );
                                ui.add(
                                    TextEdit::singleline(
                                        &mut self.config.cleanup_model_override,
                                    )
                                    .hint_text("leave blank to use provider default"),
                                );
                                ui.end_row();
                            });
                    });
                });

            // ── Save button ──────────────────────────────────────────────
            ui.add_space(14.0);
            ui.horizontal(|ui| {
                let save_btn = egui::Button::new(
                    RichText::new("  💾  Save  ")
                        .color(Color32::WHITE)
                        .size(14.0),
                )
                .fill(Theme::ACCENT)
                .rounding(egui::Rounding::same(8.0));

                if ui.add(save_btn).clicked() {
                    match self.config.save() {
                        Ok(_) => {
                            self.settings_saved_flash = Some(Instant::now());
                            self.sync_shared_config(&self.config);
                            self.apply_local_server_transition(
                                self.config.needs_managed_local_server(),
                            );
                        }
                        Err(e) => self.status = format!("Save failed: {e}"),
                    }
                    self.flags.lock().unwrap().auto_paste = self.config.auto_paste;
                }

                if let Some(t) = self.settings_saved_flash {
                    if t.elapsed().as_secs() < 2 {
                        ui.add_space(8.0);
                        ui.label(
                            RichText::new("✓ Saved")
                                .color(Theme::SUCCESS)
                                .strong(),
                        );
                    }
                }
            });

            let needs_managed_local = self.config.needs_managed_local_server();
            let server_stopped = self.is_local_server_stopped();
            let leaving_local = self.startup_needs_managed_local
                && !needs_managed_local
                && !server_stopped;
            let entering_or_changing_local = needs_managed_local
                && (!self.startup_needs_managed_local
                    || self.config.local_model_size != self.startup_local_model_size
                    || server_stopped);
            let local_changed = leaving_local || entering_or_changing_local;

            if self.config.record_key != self.startup_record_key || local_changed {
                ui.add_space(8.0);
                let msg = if self.config.record_key != self.startup_record_key && local_changed {
                    "Note: record key and local Whisper changes take effect after restarting Phonix."
                        .to_string()
                } else if leaving_local {
                    "Note: local Whisper is no longer used. Save to stop the local GPU server."
                        .to_string()
                } else if entering_or_changing_local {
                    "Note: local Whisper changed. Save and restart Phonix to start or reload the local GPU server."
                        .to_string()
                } else {
                    format!(
                        "Note: record key changed to {}. Restart the app for it to take effect.",
                        hotkey::format_hotkey_display(&self.config.record_key),
                    )
                };
                ui.label(
                    RichText::new(msg)
                        .small()
                        .color(Color32::from_rgb(255, 190, 60)),
                );
            }
        });
    }

    // ── Tray icon ─────────────────────────────────────────────────────────

    fn set_tray_recording(&self, recording: bool) {
        if let Some(ref tray) = self.tray {
            let icon = if recording {
                self.tray_rec_icon.as_ref()
            } else {
                self.tray_idle_icon.as_ref()
            };
            if let Some(icon) = icon {
                let _ = tray.set_icon(Some(icon.clone()));
            }
        }
    }
}

/// Raw HWND of the main window (0 if unavailable / not Windows).
fn native_window_handle(cc: &eframe::CreationContext) -> isize {
    use raw_window_handle::{HasWindowHandle, RawWindowHandle};
    match cc.window_handle().map(|h| h.as_raw()) {
        Ok(RawWindowHandle::Win32(h)) => h.hwnd.get(),
        _ => 0,
    }
}

#[cfg(windows)]
fn restore_native_window(hwnd: isize) {
    use windows::Win32::Foundation::HWND;
    use windows::Win32::UI::WindowsAndMessaging::{
        IsIconic, SetForegroundWindow, ShowWindow, SW_RESTORE, SW_SHOW,
    };
    if hwnd == 0 {
        return;
    }
    let h = HWND(hwnd as *mut std::ffi::c_void);
    unsafe {
        // Only call SW_RESTORE if minimized — calling it on a maximized window
        // un-maximizes it. Use SW_SHOW for hidden normal/maximized windows.
        if IsIconic(h).as_bool() {
            let _ = ShowWindow(h, SW_RESTORE);
        } else {
            let _ = ShowWindow(h, SW_SHOW);
        }
        let _ = SetForegroundWindow(h);
    }
}

#[cfg(not(windows))]
fn restore_native_window(_hwnd: isize) {}

#[cfg(windows)]
fn poll_activate_event(handle: usize) -> bool {
    use windows::Win32::Foundation::{HANDLE, WAIT_OBJECT_0};
    use windows::Win32::System::Threading::WaitForSingleObject;
    if handle == 0 {
        return false;
    }
    let h = HANDLE(handle as *mut std::ffi::c_void);
    unsafe { WaitForSingleObject(h, 0) == WAIT_OBJECT_0 }
}

#[cfg(not(windows))]
fn poll_activate_event(_handle: usize) -> bool {
    false
}

enum RecoveryAction {
    Retry(String),
    Dismiss(String),
}

/// Warm amber "Saved for retry" card listing failed/partial recordings kept on disk.
fn render_recovery_section(
    ui: &mut egui::Ui,
    items: &[FailedRecording],
    retrying: &HashSet<String>,
) -> Option<RecoveryAction> {
    let mut action = None;
    egui::Frame::none()
        .fill(Color32::from_rgb(34, 30, 26))
        .rounding(egui::Rounding::same(10.0))
        .stroke(egui::Stroke::new(1.0_f32, Theme::AMBER.gamma_multiply(0.7)))
        .inner_margin(egui::Margin::symmetric(12.0, 10.0))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                RichText::new(format!("Saved for retry ({})", items.len()))
                    .size(13.5)
                    .strong()
                    .color(Theme::AMBER),
            );
            ui.label(
                RichText::new("Audio is kept on this device for 7 days so nothing you said is lost.")
                    .size(11.5)
                    .color(Theme::TEXT_SECONDARY),
            );
            for item in items {
                ui.add_space(6.0);
                egui::Frame::none()
                    .fill(Theme::BG_CARD)
                    .rounding(egui::Rounding::same(8.0))
                    .stroke(egui::Stroke::new(0.5_f32, Theme::BORDER))
                    .inner_margin(egui::Margin::symmetric(10.0, 8.0))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            let (badge, color) = if item.partial {
                                ("PARTIAL", Theme::AMBER)
                            } else {
                                ("FAILED", Theme::SOFT_RED)
                            };
                            egui::Frame::none()
                                .fill(color.gamma_multiply(0.15))
                                .rounding(egui::Rounding::same(4.0))
                                .inner_margin(egui::Margin::symmetric(5.0, 1.0))
                                .show(ui, |ui| {
                                    ui.label(RichText::new(badge).size(10.5).strong().color(color));
                                });
                            ui.label(
                                RichText::new(item.timestamp.format("%b %d  %H:%M").to_string())
                                    .size(11.5)
                                    .color(Theme::TEXT_SECONDARY),
                            );
                            ui.label(
                                RichText::new(format!("({:.1}s)", item.duration_secs))
                                    .size(11.5)
                                    .color(Theme::TEXT_MUTED),
                            );
                        });
                        let mut detail = truncate(&item.error, 160);
                        if item.attempts > 1 {
                            detail.push_str(&format!(" ({} attempts)", item.attempts));
                        }
                        ui.add(
                            egui::Label::new(
                                RichText::new(detail).size(12.0).color(Theme::TEXT_SECONDARY),
                            )
                            .wrap(),
                        );
                        ui.add_space(2.0);
                        ui.horizontal(|ui| {
                            let busy = retrying.contains(&item.id);
                            let retry_btn = egui::Button::new(
                                RichText::new(if busy { "Retrying..." } else { "Retry" })
                                    .size(12.0)
                                    .color(Color32::WHITE),
                            )
                            .fill(Theme::ACCENT)
                            .rounding(egui::Rounding::same(6.0));
                            if ui.add_enabled(!busy, retry_btn).clicked() {
                                action = Some(RecoveryAction::Retry(item.id.clone()));
                            }
                            let dismiss_btn = egui::Button::new(
                                RichText::new("Dismiss").size(12.0).color(Theme::TEXT_SECONDARY),
                            )
                            .fill(Color32::TRANSPARENT)
                            .stroke(egui::Stroke::new(0.5_f32, Theme::BORDER_SUBTLE))
                            .rounding(egui::Rounding::same(6.0));
                            if ui.add_enabled(!busy, dismiss_btn).clicked() {
                                action = Some(RecoveryAction::Dismiss(item.id.clone()));
                            }
                        });
                    });
            }
        });
    action
}

fn is_local_loading_status(s: &str) -> bool {
    s.starts_with("Starting local Whisper")
        || s.starts_with("Loading Whisper")
        || s.starts_with("Still loading Whisper")
        || s.starts_with("Server still loading")
}

fn truncate(s: &str, max: usize) -> String {
    if s.len() <= max {
        s.to_string()
    } else {
        let cut = s.floor_char_boundary(max);
        format!("{}…", &s[..cut])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::Entry;

    fn make_headless_app(store: Arc<Mutex<Store>>, config: Config) -> PhonixApp {
        let (event_tx, _event_rx) = crossbeam_channel::bounded(8);
        let (cmd_tx, _cmd_rx) = crossbeam_channel::bounded(8);
        let startup_record_key = config.record_key.clone();
        let startup_needs_managed_local = config.needs_managed_local_server();
        let startup_local_model_size = config.local_model_size.clone();
        let initial_status = format!(
            "Ready - hold {} to dictate",
            hotkey::format_hotkey_display(&config.record_key)
        );
        PhonixApp {
            store,
            store_writer: Arc::new(Mutex::new(None)),
            shutdown_quiesce: Arc::new(Mutex::new(None)),
            config,
            flags: Arc::new(Mutex::new(SharedFlags {
                long_dictate_active: false,
                auto_paste: true,
                paste_in_progress: false,
            })),
            shared_config: None,
            status: initial_status,
            is_recording: false,
            active_tab: Tab::History,
            long_dictate_text: String::new(),
            copy_flash: None,
            settings_saved_flash: None,
            cached_entries: Vec::new(),
            cached_store_sig: (0, None),
            history_dirty: true,
            history_visible_limit: 50,
            recovery: Arc::new(Mutex::new(RecoveryQueue::empty())),
            cached_recovery: Vec::new(),
            recovery_dirty: true,
            retrying_ids: HashSet::new(),
            header_retry_id: None,
            local_server_ready: None,
            hotkey_ready: None,
            ui_inbox: Arc::new(Mutex::new(UiEventInbox::default())),
            event_tx,
            cmd_tx,
            tray: None,
            tray_idle_icon: None,
            tray_rec_icon: None,
            last_tray_recording: false,
            whisper_server: None,
            local_server_state: None,
            active_local_jobs: None,
            stop_local_when_idle: None,
            local_server_stopped: false,
            startup_record_key,
            startup_needs_managed_local,
            startup_local_model_size,
            focus_long_dictate_text: false,
            listening_for_key: false,
            pending_combo: None,
            input_devices: vec![("Test Mic".into(), true)],
            devices_refreshed: Some(Instant::now()),
            devices_pending: Arc::new(Mutex::new(None)),
            devices_refresh_in_flight: Arc::new(AtomicBool::new(false)),
            update_info: None,
            update_dismissed: false,
            update_downloading: false,
            update_installer_path: None,
            update_error: None,
            force_quit: false,
            tray_open_requested: Arc::new(AtomicBool::new(false)),
        }
    }

    fn find_text_center(shapes: &[egui::epaint::ClippedShape], needle: &str) -> Option<egui::Pos2> {
        fn walk(shape: &egui::epaint::Shape, needle: &str) -> Option<egui::Pos2> {
            match shape {
                egui::epaint::Shape::Text(ts) if ts.galley.text() == needle => {
                    Some(ts.galley.rect.translate(ts.pos.to_vec2()).center())
                }
                egui::epaint::Shape::Vec(children) => children.iter().find_map(|c| walk(c, needle)),
                _ => None,
            }
        }
        shapes.iter().find_map(|cs| walk(&cs.shape, needle))
    }

    /// Minimal headless egui driver: renders frames and simulates clicks.
    struct Harness {
        ctx: egui::Context,
        time: f64,
    }

    impl Harness {
        fn new() -> Self {
            let ctx = egui::Context::default();
            PhonixApp::setup_theme(&ctx);
            Self { ctx, time: 0.0 }
        }

        fn frame(&mut self, app: &mut PhonixApp, size: Vec2, events: Vec<egui::Event>) -> egui::FullOutput {
            self.time += 0.05;
            let raw = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, size)),
                time: Some(self.time),
                events,
                ..Default::default()
            };
            self.ctx.run(raw, |ctx| app.render_ui(ctx))
        }

        /// Settle layout, then hover + press + release on the center of `label`.
        fn click_text(&mut self, app: &mut PhonixApp, size: Vec2, label: &str) -> egui::Pos2 {
            let _ = self.frame(app, size, Vec::new());
            let out = self.frame(app, size, Vec::new());
            let pos = find_text_center(&out.shapes, label)
                .unwrap_or_else(|| panic!("{label:?} should be rendered at {size:?}"));
            let _ = self.frame(app, size, vec![egui::Event::PointerMoved(pos)]);
            for pressed in [true, false] {
                let ev = egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: egui::Modifiers::NONE,
                };
                let _ = self.frame(app, size, vec![ev]);
            }
            pos
        }
    }

    #[test]
    fn test_history_saved_recording_card_retry_at_500_and_380() {
        let dir = std::env::temp_dir().join(format!("phonix-app-recovery-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut queue = RecoveryQueue::load_from(dir.clone());
        let item = queue
            .save_failed(
                &vec![0.1f32; 16_000 * 3],
                16_000,
                chrono::Local::now(),
                "Whisper request timed out after 12s".into(),
                false,
                false,
            )
            .unwrap();

        let mut app = make_headless_app(Arc::new(Mutex::new(Store::default())), Config::default());
        app.attach_recovery(Arc::new(Mutex::new(queue)));
        let (cmd_tx, cmd_rx) = crossbeam_channel::bounded(8);
        app.cmd_tx = cmd_tx;
        let mut h = Harness::new();

        for size in [Vec2::new(500.0, 660.0), Vec2::new(380.0, 440.0)] {
            app.retrying_ids.clear();
            let out = h.frame(&mut app, size, Vec::new());
            assert!(find_text_center(&out.shapes, "Saved for retry (1)").is_some());
            assert!(find_text_center(&out.shapes, "FAILED").is_some());
            assert!(find_text_center(&out.shapes, "  History (1)  ").is_some());
            assert!(find_text_center(&out.shapes, "No recordings yet").is_none());

            let pos = h.click_text(&mut app, size, "Retry");
            assert!(pos.x < size.x - 16.0, "Retry must fit inside {size:?}");
            match cmd_rx.try_recv() {
                Ok(PipelineCmd::RetryFailed { id }) => assert_eq!(id, item.id),
                _ => panic!("clicking Retry must emit PipelineCmd::RetryFailed at {size:?}"),
            }
            assert!(app.retrying_ids.contains(&item.id));
            let out = h.frame(&mut app, size, Vec::new());
            assert!(find_text_center(&out.shapes, "Retrying...").is_some());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_settings_local_fallback_reveals_model_size() {
        let mut app = make_headless_app(Arc::new(Mutex::new(Store::default())), Config::default());
        app.active_tab = Tab::Settings;
        let size = Vec2::new(500.0, 2400.0);
        let mut h = Harness::new();

        // egui Grids measure invisibly on their first frame, so settle one frame first.
        let _ = h.frame(&mut app, size, Vec::new());
        let out = h.frame(&mut app, size, Vec::new());
        assert!(find_text_center(&out.shapes, "Local fallback").is_some());
        assert!(find_text_center(&out.shapes, "Model size").is_none());

        h.click_text(&mut app, size, "Auto-retry on local GPU Whisper if cloud fails");
        assert!(app.config.local_fallback);
        let out = h.frame(&mut app, size, Vec::new());
        assert!(find_text_center(&out.shapes, "Model size").is_some());
        assert!(app.config.needs_managed_local_server());
    }

    #[test]
    fn test_header_retry_only_for_fresh_failures() {
        let dir = std::env::temp_dir().join(format!("phonix-app-header-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let queue = Arc::new(Mutex::new(RecoveryQueue::load_from(dir.clone())));
        let save = |q: &Arc<Mutex<RecoveryQueue>>| {
            q.lock()
                .unwrap()
                .save_failed(
                    &vec![0.1f32; 16_000],
                    16_000,
                    chrono::Local::now(),
                    "Whisper request timed out after 12s".into(),
                    false,
                    false,
                )
                .unwrap()
                .id
        };
        let older = save(&queue);

        let mut app = make_headless_app(Arc::new(Mutex::new(Store::default())), Config::default());
        app.attach_recovery(Arc::clone(&queue));
        let (cmd_tx, _cmd_rx) = crossbeam_channel::bounded(8);
        app.cmd_tx = cmd_tx;
        let size = Vec2::new(500.0, 660.0);
        let mut h = Harness::new();
        let push = |app: &mut PhonixApp, ev: AppEvent| {
            app.ui_inbox.lock().unwrap().push(ev);
            app.drain_inbox();
        };
        let _ = h.frame(&mut app, size, Vec::new());
        assert_eq!(app.header_retry_target(), None, "items loaded at startup never announce");

        // An unrelated error must not resurrect Retry for an older saved item.
        push(&mut app, AppEvent::Error("Mic error: device unplugged".into()));
        let _ = h.frame(&mut app, size, Vec::new());
        assert_eq!(app.header_retry_target(), None);
        assert!(app.status.starts_with("Error:"), "status={}", app.status);

        // A genuinely new saved recording announced by RecoveryUpdated(Some(id)) is offered.
        let newer = save(&queue);
        push(&mut app, AppEvent::RecoveryUpdated(Some(newer.clone())));
        let _ = h.frame(&mut app, size, Vec::new());
        assert_eq!(app.header_retry_target(), Some(newer.clone()));

        // A partial transcript that delivers Transcribed then RecoveryUpdated(Some(id))
        // in the same frame keeps the header Retry button visible with the partial banner.
        {
            let mut inbox = app.ui_inbox.lock().unwrap();
            inbox.push(AppEvent::Transcribed {
                text: "partial words".into(),
                for_long_dictate: false,
            });
            inbox.push(AppEvent::RecoveryUpdated(Some(newer.clone())));
        }
        app.drain_inbox();
        let _ = h.frame(&mut app, size, Vec::new());
        assert_eq!(app.header_retry_target(), Some(newer.clone()));

        // A new recording hides it.
        push(&mut app, AppEvent::RecordingStarted);
        push(&mut app, AppEvent::RecordingStopped);
        let _ = h.frame(&mut app, size, Vec::new());
        assert_eq!(app.header_retry_target(), None);

        // Stale RetrySucceeded before a newer failure must not wipe the newer header Retry
        // or its error status (e.g., while minimized to tray).
        {
            let mut inbox = app.ui_inbox.lock().unwrap();
            inbox.push(AppEvent::RetrySucceeded {
                id: older.clone(),
                text: "recovered old".into(),
                for_long_dictate: false,
                copied_to_clipboard: true,
            });
            inbox.push(AppEvent::RecoveryUpdated(Some(newer.clone())));
            inbox.push(AppEvent::Error("Timed out - saved, retry from History".into()));
        }
        app.drain_inbox();
        let _ = h.frame(&mut app, size, Vec::new());
        assert_eq!(app.header_retry_target(), Some(newer.clone()));
        assert_eq!(app.status, "Error: Timed out - saved, retry from History");

        // Stale RetryFailed before a newer successful dictation must not resurrect Retry
        // or clobber Ready status.
        {
            let mut inbox = app.ui_inbox.lock().unwrap();
            inbox.push(AppEvent::RetryFailed {
                id: older.clone(),
                error: "still offline".into(),
            });
            inbox.push(AppEvent::RecordingStarted);
            inbox.push(AppEvent::RecordingStopped);
            inbox.push(AppEvent::Transcribed {
                text: "clean dictation".into(),
                for_long_dictate: false,
            });
        }
        app.drain_inbox();
        let _ = h.frame(&mut app, size, Vec::new());
        assert_eq!(app.header_retry_target(), None);
        assert!(app.status.starts_with("Ready - hold "), "status={}", app.status);

        // A failed retry of the older item when it is the latest event offers it again.
        push(&mut app, AppEvent::RetryFailed { id: older.clone(), error: "still offline".into() });
        let _ = h.frame(&mut app, size, Vec::new());
        assert_eq!(app.header_retry_target(), Some(older.clone()));
        assert_eq!(app.status, "Error: Retry failed - still offline");

        // A refresh without a new arrival keeps the target; dismissing it clears it.
        push(&mut app, AppEvent::RecoveryUpdated(None));
        let _ = h.frame(&mut app, size, Vec::new());
        assert_eq!(app.header_retry_target(), Some(older.clone()));
        queue.lock().unwrap().remove(&older);
        push(&mut app, AppEvent::RecoveryUpdated(None));
        let _ = h.frame(&mut app, size, Vec::new());
        assert_eq!(app.header_retry_target(), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_local_transition_keeps_readiness_flags_consistent() {
        use crate::config::WhisperProvider;
        let mut cfg = Config::default();
        cfg.whisper_provider = WhisperProvider::Local;
        let (cmd_tx, cmd_rx) = crossbeam_channel::unbounded();
        let mut app = make_headless_app(Arc::new(Mutex::new(Store::default())), cfg);
        app.cmd_tx = cmd_tx;
        app.whisper_server = Some(Arc::new(Mutex::new(crate::server::WhisperServer::new())));
        let state = Arc::new(Mutex::new(LocalServerState::default()));
        app.attach_local_server_state(Arc::clone(&state));
        let local_ready = Arc::new(AtomicBool::new(true));
        let hotkey_ready = Arc::new(AtomicBool::new(true));
        app.attach_local_readiness(Arc::clone(&local_ready), Arc::clone(&hotkey_ready));
        let apply = |app: &mut PhonixApp, provider: WhisperProvider, fallback: bool| {
            app.config.whisper_provider = provider;
            app.config.local_fallback = fallback;
            let managed = app.config.needs_managed_local_server();
            app.apply_local_server_transition(managed);
        };

        // Local (ready) -> Cloud + fallback: the server keeps running as standby.
        apply(&mut app, WhisperProvider::Groq, true);
        assert!(local_ready.load(Ordering::Acquire));
        assert!(hotkey_ready.load(Ordering::Acquire));
        assert!(cmd_rx.try_recv().is_err());

        // Cloud + fallback while the standby is still loading -> Local: hotkeys wait.
        local_ready.store(false, Ordering::Release);
        apply(&mut app, WhisperProvider::Local, false);
        assert!(!hotkey_ready.load(Ordering::Acquire));

        // Switching away while loading clears both the sticky loading status and idle overlay.
        app.status = "Server still loading, please wait...".into();
        apply(&mut app, WhisperProvider::Groq, true);
        assert!(app.status.starts_with("Ready - hold "));
        assert!(hotkey_ready.load(Ordering::Acquire));
        assert!(matches!(cmd_rx.try_recv(), Ok(PipelineCmd::ClearIdleOverlay)));

        // Stale in-flight loading status after hotkey_ready is true must not clobber status.
        app.ui_inbox
            .lock()
            .unwrap()
            .push(AppEvent::StatusUpdate("Loading Whisper (large-v3)... 15s".into()));
        app.drain_inbox();
        assert!(app.status.starts_with("Ready - hold "));

        // If the standby server failed to launch (stopped = true), switching to Local
        // must NOT lock hotkeys on "Local server loading...".
        state.lock().unwrap().stopped = true;
        apply(&mut app, WhisperProvider::Local, false);
        assert!(app.local_server_stopped);
        assert!(hotkey_ready.load(Ordering::Acquire));

        // Reset to running, then Cloud only: server stops and hotkeys stay ready.
        state.lock().unwrap().stopped = false;
        app.local_server_stopped = false;
        local_ready.store(true, Ordering::Release);
        apply(&mut app, WhisperProvider::Groq, false);
        assert!(!local_ready.load(Ordering::Acquire));
        assert!(hotkey_ready.load(Ordering::Acquire));
    }

    #[test]
    fn test_ui_inbox_preserves_retry_events_across_1000_events() {
        let mut inbox = UiEventInbox::default();
        inbox.push(AppEvent::RecoveryUpdated(None));
        inbox.push(AppEvent::RetrySucceeded {
            id: "rec_a".into(),
            text: "recovered thought".into(),
            for_long_dictate: false,
            copied_to_clipboard: true,
        });
        inbox.push(AppEvent::RetryFailed {
            id: "rec_b".into(),
            error: "still offline".into(),
        });
        for i in 0..1000 {
            inbox.push(AppEvent::RecordingStarted);
            inbox.push(AppEvent::StatusUpdate(format!("status-{i}")));
            inbox.push(AppEvent::RecordingStopped);
            inbox.push(AppEvent::Transcribed {
                text: format!("auto-paste-{i}"),
                for_long_dictate: false,
            });
            inbox.push(AppEvent::Error(format!("transient-err-{i}")));
        }
        assert!(inbox.recovery_updated);
        assert_eq!(inbox.retry_results.len(), 2);

        let mut app = make_headless_app(Arc::new(Mutex::new(Store::default())), Config::default());
        app.retrying_ids.extend(["rec_a".to_string(), "rec_b".to_string()]);
        app.recovery_dirty = false;
        *app.ui_inbox.lock().unwrap() = inbox;
        app.drain_inbox();

        assert!(app.retrying_ids.is_empty(), "both retries must clear their busy state");
        assert!(app.recovery_dirty && app.history_dirty);
        assert_eq!(app.header_retry_id, None, "newer dictations supersede older RetryFailed");
        assert_eq!(app.status, "Error: transient-err-999");
    }

    #[test]
    fn test_ui_inbox_preserves_update_and_long_dictate_across_1000_normal_events() {
        let mut inbox = UiEventInbox::default();

        inbox.push(AppEvent::UpdateAvailable {
            version: "1.6.0".into(),
            url: "https://example.com/release".into(),
            download_url: "https://example.com/phonix.exe".into(),
        });
        inbox.push(AppEvent::UpdateDownloaded {
            installer_path: "C:\\tmp\\phonix.exe".into(),
        });
        inbox.push(AppEvent::Transcribed {
            text: "first paragraph".into(),
            for_long_dictate: true,
        });

        // Flood with 1000 normal auto-paste transcriptions, 1000 errors, and high-frequency status churn
        for i in 0..1000 {
            inbox.push(AppEvent::RecordingStarted);
            inbox.push(AppEvent::StatusUpdate(format!("status-{i}")));
            inbox.push(AppEvent::RecordingStopped);
            inbox.push(AppEvent::Transcribed {
                text: format!("auto-paste-{i}"),
                for_long_dictate: false,
            });
            inbox.push(AppEvent::Error(format!("transient-err-{i}")));
        }

        // Another Long Dictate append after the flood
        inbox.push(AppEvent::Transcribed {
            text: "second paragraph".into(),
            for_long_dictate: true,
        });

        assert_eq!(inbox.general_events.len(), MAX_GENERAL_ONE_SHOT_EVENTS);
        assert!(matches!(
            inbox.latest_update,
            Some(AppEvent::UpdateDownloaded { ref installer_path }) if installer_path == "C:\\tmp\\phonix.exe"
        ));
        assert_eq!(inbox.long_dictate_texts.len(), 2);
        assert_eq!(inbox.long_dictate_texts[0], "first paragraph");
        assert_eq!(inbox.long_dictate_texts[1], "second paragraph");
        assert_eq!(inbox.is_recording, Some(false));
        assert!(!inbox.status_after_oneshot);
        assert_eq!(inbox.last_oneshot, LastOneshot::LongDictate);

        // Drain into PhonixApp and verify all preserved state lands cleanly
        let mut app = make_headless_app(Arc::new(Mutex::new(Store::default())), Config::default());
        *app.ui_inbox.lock().unwrap() = inbox;
        app.drain_inbox();

        assert_eq!(
            app.update_info.as_ref().map(|(v, _, _)| v.as_str()),
            Some("1.6.0")
        );
        assert_eq!(
            app.update_installer_path.as_deref(),
            Some("C:\\tmp\\phonix.exe")
        );
        assert_eq!(app.long_dictate_text, "first paragraph second paragraph");
        assert!(app.active_tab == Tab::LongDictate);
        assert!(app.status.starts_with("Ready - hold "));
    }

    #[test]
    fn test_local_server_state_serialized_transitions() {
        let mut cfg = Config::default();
        cfg.whisper_provider = crate::config::WhisperProvider::Local;
        let mut app = make_headless_app(Arc::new(Mutex::new(Store::default())), cfg);
        app.whisper_server = Some(Arc::new(Mutex::new(crate::server::WhisperServer::new())));
        let state = Arc::new(Mutex::new(LocalServerState::default()));
        app.attach_local_server_state(Arc::clone(&state));

        // 1. Active job in flight -> switching away arms stop_when_idle, does NOT mark stopped
        state.lock().unwrap().active_jobs = 1;
        app.apply_local_server_transition(false);
        {
            let st = state.lock().unwrap();
            assert!(st.stop_when_idle);
            assert!(!st.stopped);
        }
        assert!(app.local_server_stopped);

        // 2. Switching BACK to managed Local before job finishes clears stop_when_idle cleanly
        app.apply_local_server_transition(true);
        {
            let st = state.lock().unwrap();
            assert!(!st.stop_when_idle);
            assert!(!st.stopped);
        }
        assert!(!app.local_server_stopped);

        // 3. Idle (active_jobs == 0) -> switching away marks stopped = true immediately
        state.lock().unwrap().active_jobs = 0;
        app.apply_local_server_transition(false);
        {
            let st = state.lock().unwrap();
            assert!(!st.stop_when_idle);
            assert!(st.stopped);
        }
        assert!(app.local_server_stopped);

        // 4. Switching BACK after already stopped keeps local_server_stopped = true (restart required)
        app.apply_local_server_transition(true);
        {
            let st = state.lock().unwrap();
            assert!(st.stopped);
        }
        assert!(app.local_server_stopped);
    }

    #[test]
    fn test_shutdown_quiesce_waits_for_active_history_job_then_flushes() {
        let dir = std::env::temp_dir().join(format!(
            "phonix-app-quiesce-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("history.json");

        let writer = StoreWriter::with_path(path.clone());
        let writer_slot = Arc::new(Mutex::new(Some(writer.clone())));
        let shutting_down = Arc::new(AtomicBool::new(false));
        let active_jobs = Arc::new(AtomicUsize::new(1));
        let quiesce_slot = Arc::new(Mutex::new(Some((
            Arc::clone(&shutting_down),
            Arc::clone(&active_jobs),
        ))));

        let writer_bg = writer.clone();
        let active_bg = Arc::clone(&active_jobs);
        let shutdown_bg = Arc::clone(&shutting_down);
        let producer = std::thread::spawn(move || {
            // Wait briefly until shutdown is signaled, then finish submitting the in-flight entry.
            while !shutdown_bg.load(Ordering::Acquire) {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            std::thread::sleep(std::time::Duration::from_millis(40));
            let mut st = Store::default();
            let (rev, json) = st
                .push_snapshot_with_rev(Entry::new("in-flight final".into(), "raw".into()))
                .unwrap();
            writer_bg.submit(rev, json);
            active_bg.fetch_sub(1, Ordering::AcqRel);
        });

        let flushed = quiesce_and_flush_store(&quiesce_slot, &writer_slot);
        producer.join().unwrap();

        assert!(shutting_down.load(Ordering::Acquire));
        assert_eq!(active_jobs.load(Ordering::Acquire), 0);
        assert!(flushed);

        let loaded: Store =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(loaded.entries.len(), 1);
        assert_eq!(loaded.entries[0].text, "in-flight final");

        writer.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_headless_egui_clear_all_and_responsive_layouts_no_panic() {
        let dir = std::env::temp_dir().join(format!(
            "phonix-app-egui-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("history.json");

        let mut initial_store = Store::default();
        for i in 0..5 {
            let text = if i == 0 {
                "Long dictation entry ".repeat(25)
            } else {
                format!("Recording number {i}")
            };
            let _ = initial_store.push_snapshot_with_rev(Entry::new(text.clone(), text));
        }
        let store = Arc::new(Mutex::new(initial_store));
        let writer = StoreWriter::with_path(path.clone());

        let mut app = make_headless_app(Arc::clone(&store), Config::default());
        app.attach_store_writer(writer.clone());
        app.update_info = Some((
            "1.6.0".into(),
            "https://example.com".into(),
            "https://example.com/setup.exe".into(),
        ));

        let ctx = egui::Context::default();
        PhonixApp::setup_theme(&ctx);

        let mut frame_time = 0.0_f64;
        let mut run_frame = |app: &mut PhonixApp, size: Vec2, events: Vec<egui::Event>| {
            frame_time += 0.05;
            let raw = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, size)),
                time: Some(frame_time),
                events,
                ..Default::default()
            };
            ctx.run(raw, |ctx| {
                app.render_ui(ctx);
            })
        };

        // Render all 3 tabs at both 500x660 (default) and 380x440 (minimum) with populated history.
        for size in [Vec2::new(500.0, 660.0), Vec2::new(380.0, 440.0)] {
            for tab in [Tab::History, Tab::LongDictate, Tab::Settings] {
                app.active_tab = tab;
                let _ = run_frame(&mut app, size, Vec::new());
            }
        }
        assert_eq!(app.cached_entries.len(), 5);

        // Settle History layout at 500x660, locate "Clear all", and click it through egui.
        app.active_tab = Tab::History;
        let _ = run_frame(&mut app, Vec2::new(500.0, 660.0), Vec::new());
        let out = run_frame(&mut app, Vec2::new(500.0, 660.0), Vec::new());

        let clear_pos = find_text_center(&out.shapes, "Clear all")
            .expect("Clear all button should be rendered on populated History tab");
        // Hover -> press -> release over the settled button center
        let _ = run_frame(
            &mut app,
            Vec2::new(500.0, 660.0),
            vec![egui::Event::PointerMoved(clear_pos)],
        );
        let _ = run_frame(
            &mut app,
            Vec2::new(500.0, 660.0),
            vec![egui::Event::PointerButton {
                pos: clear_pos,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            }],
        );
        let _ = run_frame(
            &mut app,
            Vec2::new(500.0, 660.0),
            vec![egui::Event::PointerButton {
                pos: clear_pos,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            }],
        );

        assert!(
            store.lock().unwrap().entries.is_empty(),
            "clicking Clear all in headless egui must clear Store"
        );
        assert!(app.cached_entries.is_empty());
        assert!(writer.flush());
        let disk_store: Store =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert!(disk_store.entries.is_empty());

        for size in [Vec2::new(500.0, 660.0), Vec2::new(380.0, 440.0)] {
            let _ = run_frame(&mut app, size, Vec::new());
        }

        writer.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }
}


