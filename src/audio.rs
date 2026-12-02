use anyhow::{Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::Stream;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// How many seconds of audio to keep in the pre-roll buffer.
/// 0.6s drops ~0.9s of dead air on short uploads while still never clipping
/// the first syllable when the user speaks as they press the hotkey.
const PRE_ROLL_SECS: f32 = 0.6;

/// If the audio callback count hasn't advanced in this many seconds, consider
/// the stream dead and reopen the mic.
const STREAM_STALE_SECS: u64 = 2;

/// Power-of-two capacity for the lock-free SPSC ring (~10.92s at 48kHz).
const RING_CAPACITY: usize = 524_288;

/// 100% safe lock-free single-producer / single-consumer ring buffer for f32 audio samples.
/// Producer runs inside the real-time OS audio callback with zero allocations and zero locks.
pub struct SpscSampleRing {
    buf: Box<[AtomicU32]>,
    mask: usize,
    write_idx: AtomicUsize,
    read_idx: AtomicUsize,
    dropped: AtomicU64,
}

impl SpscSampleRing {
    pub fn new() -> Self {
        Self::with_capacity_pow2(RING_CAPACITY)
    }

    pub fn with_capacity_pow2(cap: usize) -> Self {
        assert!(cap > 0 && cap.is_power_of_two(), "ring capacity must be power of two");
        let buf: Vec<AtomicU32> = (0..cap).map(|_| AtomicU32::new(0)).collect();
        Self {
            buf: buf.into_boxed_slice(),
            mask: cap - 1,
            write_idx: AtomicUsize::new(0),
            read_idx: AtomicUsize::new(0),
            dropped: AtomicU64::new(0),
        }
    }

    #[cfg(test)]
    #[inline]
    pub fn push(&self, sample: f32) -> bool {
        let w = self.write_idx.load(Ordering::Relaxed);
        let r = self.read_idx.load(Ordering::Acquire);
        if w.wrapping_sub(r) >= self.buf.len() {
            self.dropped.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        self.buf[w & self.mask].store(sample.to_bits(), Ordering::Relaxed);
        self.write_idx.store(w.wrapping_add(1), Ordering::Release);
        true
    }

    /// Downmix interleaved multi-channel frames to mono on the fly without allocating,
    /// pushing as many frames as fit in the ring. Returns number of frames pushed.
    pub fn push_interleaved(&self, data: &[f32], channels: usize) -> usize {
        let ch = channels.max(1);
        let mut w = self.write_idx.load(Ordering::Relaxed);
        let r = self.read_idx.load(Ordering::Acquire);
        let cap = self.buf.len();
        let mut free = cap.saturating_sub(w.wrapping_sub(r));
        let mut pushed = 0usize;

        if ch == 1 {
            let take = data.len().min(free);
            let dropped = data.len() - take;
            for &s in &data[..take] {
                self.buf[w & self.mask].store(s.to_bits(), Ordering::Relaxed);
                w = w.wrapping_add(1);
            }
            pushed = take;
            if dropped > 0 {
                self.dropped.fetch_add(dropped as u64, Ordering::Relaxed);
            }
        } else if ch == 2 {
            let frames = data.len() / 2;
            let take = frames.min(free);
            let dropped = frames - take;
            for pair in data[..take * 2].chunks_exact(2) {
                let mono = (pair[0] + pair[1]) * 0.5;
                self.buf[w & self.mask].store(mono.to_bits(), Ordering::Relaxed);
                w = w.wrapping_add(1);
            }
            pushed = take;
            if dropped > 0 {
                self.dropped.fetch_add(dropped as u64, Ordering::Relaxed);
            }
        } else {
            for frame in data.chunks(ch) {
                if free == 0 {
                    self.dropped.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                let mono = frame.iter().sum::<f32>() / frame.len() as f32;
                self.buf[w & self.mask].store(mono.to_bits(), Ordering::Relaxed);
                w = w.wrapping_add(1);
                free -= 1;
                pushed += 1;
            }
        }

        if pushed > 0 {
            self.write_idx.store(w, Ordering::Release);
        }
        pushed
    }

    /// Drain all currently available samples into `sink`. Returns the count drained.
    pub fn drain_into(&self, mut sink: impl FnMut(f32)) -> usize {
        let r = self.read_idx.load(Ordering::Relaxed);
        let w = self.write_idx.load(Ordering::Acquire);
        let avail = w.wrapping_sub(r).min(self.buf.len());
        for i in 0..avail {
            let bits = self.buf[r.wrapping_add(i) & self.mask].load(Ordering::Relaxed);
            sink(f32::from_bits(bits));
        }
        if avail > 0 {
            self.read_idx.store(r.wrapping_add(avail), Ordering::Release);
        }
        avail
    }

    #[cfg(test)]
    pub fn dropped_count(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }
}

/// List available audio input devices. Returns `(name, is_default)` pairs.
pub fn list_input_devices() -> Vec<(String, bool)> {
    let host = cpal::default_host();
    let default_name = host.default_input_device().and_then(|d| d.name().ok());
    let mut devices: Vec<(String, bool)> = Vec::new();
    if let Ok(iter) = host.input_devices() {
        for dev in iter {
            if let Ok(name) = dev.name() {
                let is_default = default_name.as_deref() == Some(&name);
                devices.push((name, is_default));
            }
        }
    }
    devices
}

/// Returns true if the audio buffer is pure digital silence (muted/dead mic).
pub fn is_digital_silence(samples: &[f32]) -> bool {
    samples.iter().all(|&s| s.abs() < 1e-5)
}

struct BuiltStream {
    stream: Stream,
    sample_rate: u32,
    channels: usize,
    resolved_name: String,
    ring: Arc<SpscSampleRing>,
    callback_count: Arc<AtomicU64>,
    stream_errored: Arc<AtomicBool>,
}

/// An already-verified, live replacement audio stream built and probed off the
/// pipeline thread so installing it takes <0.05ms with zero COM RPC or sleep.
pub struct ProbedStream {
    stream: Stream,
    sample_rate: u32,
    channels: usize,
    resolved_name: String,
    ring: Arc<SpscSampleRing>,
    callback_count: Arc<AtomicU64>,
    stream_errored: Arc<AtomicBool>,
    device_generation: u64,
    reason: &'static str,
}

// Safety: `cpal::Stream` is transferred exclusively from the probe thread to
// the pipeline thread and is never accessed concurrently.
unsafe impl Send for ProbedStream {}

struct SendStream(Stream);

// Safety: `cpal::Stream` is moved exclusively to the dedicated `phonix-audio-drop`
// teardown thread and is never accessed concurrently (matching `AudioRecorder`).
unsafe impl Send for SendStream {}

/// Offload CPAL `Stream` teardown onto a single lightweight background thread so
/// `phonix-pipeline` never blocks waiting on WASAPI capture thread shutdown.
fn drop_stream_async(stream: Option<Stream>) {
    let Some(stream) = stream else {
        return;
    };
    static DROP_TX: std::sync::OnceLock<crossbeam_channel::Sender<SendStream>> =
        std::sync::OnceLock::new();
    let tx = DROP_TX.get_or_init(|| {
        let (tx, rx) = crossbeam_channel::unbounded::<SendStream>();
        let _ = std::thread::Builder::new()
            .name("phonix-audio-drop".into())
            .spawn(move || {
                for old in rx {
                    drop(old.0);
                }
            });
        tx
    });
    if let Err(err) = tx.send(SendStream(stream)) {
        drop(err.into_inner().0);
    }
}

struct ProbeFlightGuard(Arc<AtomicBool>);

impl Drop for ProbeFlightGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

pub struct AudioRecorder {
    stream: Option<Stream>,
    ring: Arc<SpscSampleRing>,
    callback_count: Arc<AtomicU64>,
    stream_errored: Arc<AtomicBool>,
    last_seen_cb_count: u64,
    last_cb_advance_at: Instant,
    /// Rolling pre-roll buffer owned exclusively by the pipeline thread (capped at PRE_ROLL_SECS)
    pre_roll: VecDeque<f32>,
    /// Active recording buffer owned exclusively by the pipeline thread
    recording: Vec<f32>,
    is_recording: bool,
    pub sample_rate: u32,
    channels: usize,
    /// Configured device name (empty = follow system default)
    device_name: String,
    /// Actual OS device name currently opened (for detecting default-device switches)
    active_device_name: String,
    /// Incremented whenever the user explicitly changes or reopens the device so
    /// in-flight background probes targeting an older device config are ignored.
    device_generation: u64,
    /// True while a `phonix-mic-probe` background thread is running.
    probe_in_flight: Arc<AtomicBool>,
    last_default_check_at: Instant,
    last_dead_probe_at: Option<Instant>,
    /// Internal non-blocking channel used by `check_background_health()` so even
    /// callers not yet selecting on an external `swap_rx` never block the pipeline.
    internal_probe_tx: crossbeam_channel::Sender<ProbedStream>,
    internal_probe_rx: crossbeam_channel::Receiver<ProbedStream>,
}

unsafe impl Send for AudioRecorder {}

impl AudioRecorder {
    pub fn new() -> Self {
        let (internal_probe_tx, internal_probe_rx) = crossbeam_channel::bounded(1);
        Self {
            stream: None,
            ring: Arc::new(SpscSampleRing::new()),
            callback_count: Arc::new(AtomicU64::new(0)),
            stream_errored: Arc::new(AtomicBool::new(false)),
            last_seen_cb_count: 0,
            last_cb_advance_at: Instant::now(),
            pre_roll: VecDeque::new(),
            recording: Vec::new(),
            is_recording: false,
            sample_rate: 44100,
            channels: 1,
            device_name: String::new(),
            active_device_name: String::new(),
            device_generation: 0,
            probe_in_flight: Arc::new(AtomicBool::new(false)),
            last_default_check_at: Instant::now(),
            last_dead_probe_at: None,
            internal_probe_tx,
            internal_probe_rx,
        }
    }

    /// Set the desired input device by name. Empty string = system default.
    /// Call `reopen()` afterward to apply the change.
    pub fn set_device(&mut self, name: &str) {
        self.device_name = name.to_string();
        self.device_generation = self.device_generation.wrapping_add(1);
    }

    pub fn active_device_label(&self) -> &str {
        if self.active_device_name.is_empty() {
            "none"
        } else {
            &self.active_device_name
        }
    }

    /// Reopen the mic stream with the currently configured device.
    /// Offloads dropping the old stream so `phonix-pipeline` never blocks on WASAPI teardown.
    pub fn reopen(&mut self) -> Result<u32> {
        self.device_generation = self.device_generation.wrapping_add(1);
        drop_stream_async(self.stream.take());
        self.last_seen_cb_count = 0;
        self.active_device_name.clear();
        self.pre_roll.clear();
        self.open()
    }

    /// Build and start a CPAL stream for `device_name` (empty = system default)
    /// with its own independent SPSC ring, callback counter, and error flag so
    /// candidate replacement streams can be probed safely off the pipeline thread.
    fn build_stream_for(device_name: &str) -> Result<BuiltStream> {
        let host = cpal::default_host();
        let device = if device_name.is_empty() {
            host.default_input_device().context("No microphone found")?
        } else {
            host.input_devices()?
                .find(|d| d.name().ok().as_deref() == Some(device_name))
                .context(format!("Microphone '{device_name}' not found"))?
        };

        let resolved_name = device.name().unwrap_or_default();
        let supported = device.default_input_config()?;
        let sample_rate = supported.sample_rate().0;
        let channels = supported.channels() as usize;

        let ring = Arc::new(SpscSampleRing::new());
        let ring_for_stream = Arc::clone(&ring);
        let callback_count = Arc::new(AtomicU64::new(0));
        let cb_for_stream = Arc::clone(&callback_count);
        let stream_errored = Arc::new(AtomicBool::new(false));
        let err_for_stream = Arc::clone(&stream_errored);

        // Real-time audio callback: zero heap allocations, zero mutexes, zero syscalls.
        let stream = device.build_input_stream(
            &supported.into(),
            move |data: &[f32], _| {
                ring_for_stream.push_interleaved(data, channels);
                cb_for_stream.fetch_add(1, Ordering::Relaxed);
            },
            move |e| {
                err_for_stream.store(true, Ordering::Release);
                eprintln!("[phonix/audio] stream error: {e}");
            },
            None,
        )?;

        stream.play()?;
        Ok(BuiltStream {
            stream,
            sample_rate,
            channels,
            resolved_name,
            ring,
            callback_count,
            stream_errored,
        })
    }

    fn build_stream(&self) -> Result<BuiltStream> {
        Self::build_stream_for(&self.device_name)
    }

    fn install_built_stream(&mut self, built: BuiltStream) {
        let old = self.stream.replace(built.stream);
        drop_stream_async(old);
        self.ring = built.ring;
        self.callback_count = built.callback_count;
        self.stream_errored = built.stream_errored;
        self.last_seen_cb_count = 0;
        self.last_cb_advance_at = Instant::now();
        self.sample_rate = built.sample_rate;
        self.channels = built.channels;
        self.active_device_name = built.resolved_name;
    }

    /// Open the mic and start the always-on pre-roll buffer.
    pub fn open(&mut self) -> Result<u32> {
        let built = self.build_stream()?;
        self.install_built_stream(built);
        Ok(self.sample_rate)
    }

    fn pre_roll_cap(&self) -> usize {
        ((self.sample_rate as f32) * PRE_ROLL_SECS) as usize
    }

    fn refresh_callback_progress(&mut self) {
        let cur = self.callback_count.load(Ordering::Acquire);
        if cur != self.last_seen_cb_count {
            self.last_seen_cb_count = cur;
            self.last_cb_advance_at = Instant::now();
        }
    }

    /// Drain all pending samples from the lock-free SPSC ring into either
    /// `self.recording` (while active) or the capped `self.pre_roll` (while idle).
    pub fn drain(&mut self) {
        self.refresh_callback_progress();
        if self.is_recording {
            let recording = &mut self.recording;
            self.ring.drain_into(|s| recording.push(s));
        } else {
            let cap = self.pre_roll_cap();
            let pre_roll = &mut self.pre_roll;
            self.ring.drain_into(|s| {
                if cap == 0 {
                    return;
                }
                if pre_roll.len() >= cap {
                    pre_roll.pop_front();
                }
                pre_roll.push_back(s);
            });
        }
    }

    /// Returns true if the stream is open, has not errored, and callbacks have
    /// advanced within `STREAM_STALE_SECS`.
    pub fn is_stream_alive(&mut self) -> bool {
        if self.stream.is_none() || self.stream_errored.load(Ordering::Acquire) {
            return false;
        }
        self.refresh_callback_progress();
        self.last_cb_advance_at.elapsed() < Duration::from_secs(STREAM_STALE_SECS)
    }

    /// Check if the OS default microphone changed while using "System default".
    /// Runs ONLY on the background `phonix-mic-probe` thread, never on the pipeline thread.
    fn default_device_changed_for(device_name: &str, active_device_name: &str) -> bool {
        if !device_name.is_empty() || active_device_name.is_empty() {
            return false;
        }
        let current = cpal::default_host()
            .default_input_device()
            .and_then(|d| d.name().ok());
        matches!(current, Some(name) if name != active_device_name)
    }

    /// Fast hot-path check for `RecordStart`: ONLY reopens if `stream` is missing,
    /// errored, or callbacks stalled. Never performs synchronous WASAPI COM RPC
    /// (`default_device_changed`) on keypress.
    pub fn ensure_stream_fast(&mut self) -> Result<Option<(u32, &'static str)>> {
        if !self.is_stream_alive() {
            let reason = if self.stream_errored.load(Ordering::Acquire) {
                "stream error"
            } else {
                "stream stale"
            };
            eprintln!("[phonix/audio] {reason} — reopening mic");
            drop_stream_async(self.stream.take());
            self.last_seen_cb_count = 0;
            self.pre_roll.clear();
            let sr = self.open()?;
            return Ok(Some((sr, reason)));
        }
        Ok(None)
    }

    /// Compatibility wrapper delegating to `ensure_stream_fast()`.
    #[allow(dead_code)]
    pub fn ensure_stream(&mut self) -> Result<Option<(u32, &'static str)>> {
        self.ensure_stream_fast()
    }

    /// Non-blocking (<0.05ms) background health probe trigger for `phonix-pipeline`.
    ///
    /// If the current stream is dead/errored/stalled OR using system default and
    /// the periodic check interval (2.5s) has elapsed, spawns a lightweight
    /// `phonix-mic-probe` thread that checks `default_device_changed()`, builds
    /// and probes a candidate replacement stream (up to 250ms OFF the pipeline
    /// thread), and sends a verified `ProbedStream` on `swap_tx`.
    pub fn maybe_spawn_background_probe(&mut self, swap_tx: &crossbeam_channel::Sender<ProbedStream>) {
        if self.is_recording {
            return;
        }

        let alive = self.is_stream_alive();
        let dead_reason = if !alive {
            let dead_due = self
                .last_dead_probe_at
                .map_or(true, |t| t.elapsed() >= Duration::from_secs(2));
            if !dead_due {
                return;
            }
            Some(if self.stream_errored.load(Ordering::Acquire) {
                "stream error"
            } else {
                "stream stale"
            })
        } else {
            let default_due = self.device_name.is_empty()
                && self.last_default_check_at.elapsed() >= Duration::from_millis(2500);
            if !default_due {
                return;
            }
            None
        };

        if self
            .probe_in_flight
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            return;
        }

        if dead_reason.is_some() {
            self.last_dead_probe_at = Some(Instant::now());
        } else {
            self.last_default_check_at = Instant::now();
        }

        let device_name = self.device_name.clone();
        let active_device_name = self.active_device_name.clone();
        let device_generation = self.device_generation;
        let in_flight = Arc::clone(&self.probe_in_flight);
        let tx = swap_tx.clone();

        if std::thread::Builder::new()
            .name("phonix-mic-probe".into())
            .spawn(move || {
                let _guard = ProbeFlightGuard(in_flight);

                let reason = match dead_reason {
                    Some(r) => {
                        eprintln!("[phonix/audio] {r} — probing replacement mic in background");
                        r
                    }
                    None => {
                        if !Self::default_device_changed_for(&device_name, &active_device_name) {
                            return;
                        }
                        eprintln!("[phonix/audio] default mic changed — probing replacement");
                        "default mic changed"
                    }
                };

                match Self::build_stream_for(&device_name) {
                    Ok(candidate) => {
                        let mut delivered = false;
                        for _ in 0..10 {
                            if candidate.stream_errored.load(Ordering::Acquire) {
                                break;
                            }
                            if candidate.callback_count.load(Ordering::Acquire) != 0 {
                                delivered = true;
                                break;
                            }
                            std::thread::sleep(Duration::from_millis(25));
                        }
                        if delivered {
                            let probed = ProbedStream {
                                stream: candidate.stream,
                                sample_rate: candidate.sample_rate,
                                channels: candidate.channels,
                                resolved_name: candidate.resolved_name,
                                ring: candidate.ring,
                                callback_count: candidate.callback_count,
                                stream_errored: candidate.stream_errored,
                                device_generation,
                                reason,
                            };
                            let _ = tx.try_send(probed);
                        } else {
                            drop(candidate);
                            eprintln!(
                                "[phonix/audio] replacement mic delivered no frames; keeping existing mic"
                            );
                        }
                    }
                    Err(e) => {
                        eprintln!("[phonix/audio] background mic probe failed ({e}); keeping existing mic");
                    }
                }
            })
            .is_err()
        {
            self.probe_in_flight.store(false, Ordering::Release);
        }
    }

    /// Returns true if `probed` matches the current device configuration generation.
    pub fn is_probe_compatible(&self, probed: &ProbedStream) -> bool {
        probed.device_generation == self.device_generation
    }

    /// Install an already-verified live `ProbedStream` in <0.05ms, preserving any
    /// pre-roll samples already delivered into the candidate's ring during probing.
    /// Caller should only invoke while `!recording`; if recording is active or the
    /// user explicitly changed devices since the probe started, drops `probed`.
    pub fn install_probed_stream(&mut self, probed: ProbedStream) -> (u32, &'static str) {
        if self.is_recording || !self.is_probe_compatible(&probed) {
            drop_stream_async(Some(probed.stream));
            return (self.sample_rate, "stale probe ignored");
        }
        let reason = probed.reason;
        self.pre_roll.clear();
        self.install_built_stream(BuiltStream {
            stream: probed.stream,
            sample_rate: probed.sample_rate,
            channels: probed.channels,
            resolved_name: probed.resolved_name,
            ring: probed.ring,
            callback_count: probed.callback_count,
            stream_errored: probed.stream_errored,
        });
        // Immediately drain samples already captured during the background probe
        // into `self.pre_roll` so the first syllable is never clipped.
        self.drain();
        (self.sample_rate, reason)
    }

    /// Non-blocking idle-time watchdog wrapper (<0.05ms): installs any already-probed
    /// replacement stream from the internal channel and spawns a background probe
    /// when needed without ever blocking `phonix-pipeline` on COM RPC or sleep.
    #[allow(dead_code)]
    pub fn check_background_health(&mut self) -> Result<Option<(u32, &'static str)>> {
        if self.is_recording {
            return Ok(None);
        }
        while let Ok(probed) = self.internal_probe_rx.try_recv() {
            if self.is_probe_compatible(&probed) {
                return Ok(Some(self.install_probed_stream(probed)));
            }
            drop_stream_async(Some(probed.stream));
        }
        let tx = self.internal_probe_tx.clone();
        self.maybe_spawn_background_probe(&tx);
        Ok(None)
    }

    /// Begin an active recording. Drains the SPSC ring, seeds `recording` from
    /// `pre_roll`, and returns `pre_roll_len` in <0.1ms with zero locks/RPC.
    pub fn start(&mut self) -> usize {
        self.drain();
        self.recording.clear();
        let pre_roll_len = self.pre_roll.len();
        self.recording.extend(self.pre_roll.drain(..));
        self.is_recording = true;
        pre_roll_len
    }

    /// Drain pending samples from the ring and borrow the in-progress recording
    /// slice (e.g. for background chunked transcription while recording is active).
    #[allow(dead_code)]
    pub fn live_samples(&mut self) -> &[f32] {
        self.drain();
        &self.recording
    }

    /// Drain remaining samples, stop recording, and return the captured buffer.
    pub fn stop(&mut self) -> Vec<f32> {
        self.drain();
        self.is_recording = false;
        std::mem::take(&mut self.recording)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_spsc_ring_wrap_around_and_overflow() {
        let ring = SpscSampleRing::with_capacity_pow2(8);

        // Push 5, drain 5
        for i in 0..5 {
            assert!(ring.push(i as f32));
        }
        let mut out = Vec::new();
        assert_eq!(ring.drain_into(|s| out.push(s)), 5);
        assert_eq!(out, vec![0.0, 1.0, 2.0, 3.0, 4.0]);

        // Push 10 when capacity is 8 -> 8 succeed, 2 overflow dropped (wrapping indices!)
        for i in 10..20 {
            let ok = ring.push(i as f32);
            assert_eq!(ok, i < 18);
        }
        assert_eq!(ring.dropped_count(), 2);

        out.clear();
        assert_eq!(ring.drain_into(|s| out.push(s)), 8);
        assert_eq!(out, vec![10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0]);
    }

    #[test]
    fn test_spsc_ring_mono_downmix() {
        let ring = SpscSampleRing::with_capacity_pow2(16);

        // Stereo L/R -> average
        let stereo = [1.0_f32, 0.0, -0.5, 0.5, 0.2, 0.6];
        assert_eq!(ring.push_interleaved(&stereo, 2), 3);
        let mut out = Vec::new();
        ring.drain_into(|s| out.push(s));
        assert!((out[0] - 0.5).abs() < 1e-6);
        assert!((out[1] - 0.0).abs() < 1e-6);
        assert!((out[2] - 0.4).abs() < 1e-6);

        // 3-channel downmix
        let tri = [0.3_f32, 0.6, 0.9];
        assert_eq!(ring.push_interleaved(&tri, 3), 1);
        out.clear();
        ring.drain_into(|s| out.push(s));
        assert!((out[0] - 0.6).abs() < 1e-6);
    }

    #[test]
    fn test_pre_roll_seeding_live_snapshot_and_stop() {
        let mut rec = AudioRecorder::new();
        rec.sample_rate = 10; // PRE_ROLL_SECS (0.6) -> cap = 6 samples

        // Push 10 idle samples -> pre_roll should keep only newest 6: [4..10)
        for i in 0..10 {
            assert!(rec.ring.push(i as f32));
        }
        rec.drain();
        assert_eq!(rec.pre_roll.len(), 6);

        let pr_len = rec.start();
        assert_eq!(pr_len, 6);
        assert!(rec.pre_roll.is_empty());

        // Push live samples while recording
        rec.ring.push_interleaved(&[100.0, 101.0], 1);
        assert_eq!(rec.live_samples(), &[4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 100.0, 101.0]);

        rec.ring.push(102.0);
        let final_buf = rec.stop();
        assert_eq!(final_buf, vec![4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 100.0, 101.0, 102.0]);
        assert!(!rec.is_recording);
    }
}
