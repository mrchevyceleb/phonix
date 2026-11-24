use anyhow::{Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::Stream;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// How many seconds of audio to keep in the pre-roll buffer.
/// When the hotkey fires, we include this pre-roll so the first
/// syllable is never clipped even if the user starts speaking
/// the instant they press the key.
const PRE_ROLL_SECS: f32 = 1.5;

/// If the audio callback hasn't fired in this many seconds, consider the
/// stream dead and reopen the mic.
const STREAM_STALE_SECS: u64 = 2;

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

pub struct AudioRecorder {
    stream: Option<Stream>,
    /// Rolling ring buffer — always capturing, capped at PRE_ROLL_SECS
    pre_roll: Arc<Mutex<VecDeque<f32>>>,
    /// Active recording buffer — filled from the moment RecordStart fires
    recording: Arc<Mutex<Vec<f32>>>,
    active: Arc<Mutex<bool>>,
    /// Epoch millis of the last audio callback — used to detect dead streams
    last_callback: Arc<AtomicU64>,
    /// Epoch millis when the current stream was opened
    opened_at: u64,
    pub sample_rate: u32,
    channels: usize,
    /// Configured device name (empty = follow system default)
    device_name: String,
    /// Actual OS device name currently opened (for detecting default-device switches)
    active_device_name: String,
}

unsafe impl Send for AudioRecorder {}

impl AudioRecorder {
    pub fn new() -> Self {
        Self {
            stream: None,
            pre_roll: Arc::new(Mutex::new(VecDeque::new())),
            recording: Arc::new(Mutex::new(Vec::new())),
            active: Arc::new(Mutex::new(false)),
            last_callback: Arc::new(AtomicU64::new(0)),
            opened_at: 0,
            sample_rate: 44100,
            channels: 1,
            device_name: String::new(),
            active_device_name: String::new(),
        }
    }

    /// Set the desired input device by name. Empty string = system default.
    /// Call `reopen()` afterward to apply the change.
    pub fn set_device(&mut self, name: &str) {
        self.device_name = name.to_string();
    }

    pub fn active_device_label(&self) -> &str {
        if self.active_device_name.is_empty() {
            "none"
        } else {
            &self.active_device_name
        }
    }

    /// Reopen the mic stream with the currently configured device.
    /// Drops the old stream first so OS releases the device.
    pub fn reopen(&mut self) -> Result<u32> {
        self.stream = None;
        self.last_callback.store(0, Ordering::Relaxed);
        self.opened_at = 0;
        self.active_device_name.clear();
        self.pre_roll.lock().unwrap().clear();
        self.open()
    }

    /// Build and start a CPAL stream with its own independent pre-roll buffer and
    /// callback timestamp so a candidate replacement stream can be verified without
    /// touching or clearing the existing working stream's pre-roll.
    fn build_stream(
        &self,
    ) -> Result<(
        Stream,
        u32,
        usize,
        String,
        Arc<AtomicU64>,
        Arc<Mutex<VecDeque<f32>>>,
    )> {
        let host = cpal::default_host();
        let device = if self.device_name.is_empty() {
            host.default_input_device().context("No microphone found")?
        } else {
            host.input_devices()?
                .find(|d| d.name().ok().as_deref() == Some(&self.device_name))
                .context(format!("Microphone '{}' not found", self.device_name))?
        };

        let resolved_name = device.name().unwrap_or_default();
        let supported = device.default_input_config()?;
        let sample_rate = supported.sample_rate().0;
        let channels = supported.channels() as usize;

        let pre_roll = Arc::new(Mutex::new(VecDeque::new()));
        let pre_roll_for_stream = Arc::clone(&pre_roll);
        let recording = Arc::clone(&self.recording);
        let active = Arc::clone(&self.active);
        let last_cb = Arc::new(AtomicU64::new(0));
        let last_cb_for_stream = Arc::clone(&last_cb);
        let pre_roll_cap = (sample_rate as f32 * PRE_ROLL_SECS) as usize;

        let stream = device.build_input_stream(
            &supported.into(),
            move |data: &[f32], _| {
                last_cb_for_stream.store(epoch_millis(), Ordering::Relaxed);

                let mono: Vec<f32> = if channels > 1 {
                    data.chunks(channels)
                        .map(|c| c.iter().sum::<f32>() / channels as f32)
                        .collect()
                } else {
                    data.to_vec()
                };

                let is_active = *active.lock().unwrap();

                if is_active {
                    recording.lock().unwrap().extend_from_slice(&mono);
                } else {
                    let mut pr = pre_roll_for_stream.lock().unwrap();
                    pr.extend(mono.iter().copied());
                    while pr.len() > pre_roll_cap {
                        pr.pop_front();
                    }
                }
            },
            |e| eprintln!("[phonix/audio] stream error: {e}"),
            None,
        )?;

        stream.play()?;
        Ok((stream, sample_rate, channels, resolved_name, last_cb, pre_roll))
    }

    /// Open the mic and start the always-on pre-roll buffer.
    pub fn open(&mut self) -> Result<u32> {
        let (stream, sample_rate, channels, resolved_name, last_cb, pre_roll) =
            self.build_stream()?;
        self.stream = Some(stream);
        self.last_callback = last_cb;
        self.pre_roll = pre_roll;
        self.sample_rate = sample_rate;
        self.channels = channels;
        self.opened_at = epoch_millis();
        self.active_device_name = resolved_name;
        Ok(self.sample_rate)
    }

    /// Returns true if the audio callback has fired within STREAM_STALE_SECS
    /// (or was opened less than STREAM_STALE_SECS ago and is warming up).
    pub fn is_stream_alive(&self) -> bool {
        if self.stream.is_none() {
            return false;
        }
        let now = epoch_millis();
        let last = self.last_callback.load(Ordering::Relaxed);
        if last == 0 {
            return now.saturating_sub(self.opened_at) < STREAM_STALE_SECS * 1000;
        }
        now.saturating_sub(last) < STREAM_STALE_SECS * 1000
    }

    /// Check if the OS default microphone changed while using "System default".
    fn default_device_changed(&self) -> bool {
        if !self.device_name.is_empty() || self.active_device_name.is_empty() {
            return false;
        }
        let current = cpal::default_host()
            .default_input_device()
            .and_then(|d| d.name().ok());
        matches!(current, Some(name) if name != self.active_device_name)
    }

    /// Ensure the mic stream is healthy and on the current system default device.
    /// - If the existing stream is healthy and the default device changed, tries
    ///   opening the replacement BEFORE dropping the working stream so a failed
    ///   switch never destroys a working mic.
    /// - If the stream is dead and reopening fails, returns `Err` so the caller
    ///   does not announce recording on an empty buffer.
    pub fn ensure_stream(&mut self) -> Result<Option<(u32, &'static str)>> {
        if !self.is_stream_alive() {
            eprintln!("[phonix/audio] stream stale — reopening mic");
            self.stream = None;
            self.last_callback.store(0, Ordering::Relaxed);
            self.pre_roll.lock().unwrap().clear();
            let sr = self.open()?;
            return Ok(Some((sr, "stream stale")));
        }

        if self.default_device_changed() {
            eprintln!("[phonix/audio] default mic changed — probing replacement");
            match self.build_stream() {
                Ok((new_stream, sr, ch, name, candidate_cb, candidate_pre_roll)) => {
                    // Wait briefly for the candidate stream to prove it delivers live frames
                    // BEFORE dropping the still-healthy existing mic. Retain the candidate's
                    // own pre-roll buffer so opening speech captured during the probe is kept.
                    let mut delivered = false;
                    for _ in 0..12 {
                        if candidate_cb.load(Ordering::Relaxed) != 0 {
                            delivered = true;
                            break;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(25));
                    }
                    if delivered {
                        self.stream = Some(new_stream);
                        self.last_callback = candidate_cb;
                        self.pre_roll = candidate_pre_roll;
                        self.sample_rate = sr;
                        self.channels = ch;
                        self.opened_at = epoch_millis();
                        self.active_device_name = name;
                        return Ok(Some((sr, "default mic changed")));
                    } else {
                        drop(new_stream);
                        eprintln!("[phonix/audio] replacement mic delivered no frames; keeping existing mic");
                    }
                }
                Err(e) => {
                    eprintln!("[phonix/audio] default mic switch failed ({e}); keeping existing mic");
                }
            }
        }

        Ok(None)
    }

    /// Begin an active recording. Seeds the buffer with pre-roll so the
    /// first word is never clipped. Returns the number of pre-roll samples
    /// so the caller can distinguish pre-roll from real speech.
    pub fn start(&self) -> usize {
        *self.active.lock().unwrap() = true;

        let pre_roll_data: Vec<f32> = {
            let mut pr = self.pre_roll.lock().unwrap();
            let data: Vec<f32> = pr.iter().copied().collect();
            pr.clear();
            data
        };
        let pre_roll_len = pre_roll_data.len();

        let mut rec = self.recording.lock().unwrap();
        let live = rec.split_off(0);
        rec.extend_from_slice(&pre_roll_data);
        rec.extend_from_slice(&live);

        pre_roll_len
    }

    /// Stop the active recording and return the captured samples.
    pub fn stop(&self) -> Vec<f32> {
        *self.active.lock().unwrap() = false;
        let mut rec = self.recording.lock().unwrap();
        std::mem::take(&mut *rec)
    }
}

/// Current time as milliseconds since the Unix epoch.
fn epoch_millis() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}
