use anyhow::{Context, Result};
use hound::{SampleFormat, WavSpec, WavWriter};
use reqwest::multipart;
use std::io::Cursor;
use std::time::{Duration, Instant};

use crate::config::{Config, WhisperProvider};

const WHISPER_RATE: u32 = 16_000;
/// Maximum Retry-After delay we are willing to wait inside an interactive dictation.
const MAX_RETRY_AFTER_MS: u64 = 4_000;

/// Timing and transport diagnostics for a transcription call.
pub struct TranscribeResult {
    pub text: String,
    pub encode_ms: u64,
    pub http_ms: u64,
    pub payload_bytes: usize,
    pub retried: bool,
    pub trimmed_secs: f32,
}

/// Build a shared HTTP client configured so idle sockets are evicted well
/// before Cloudflare / NAT silently drops them (preventing 9-21s half-open
/// TCP hangs after 1-5 minute idle gaps).
pub fn build_http_client() -> reqwest::Client {
    reqwest::Client::builder()
        .http1_only()
        .connect_timeout(Duration::from_secs(5))
        .pool_idle_timeout(Some(Duration::from_secs(20)))
        .pool_max_idle_per_host(2)
        .tcp_keepalive(Some(Duration::from_secs(15)))
        .timeout(Duration::from_secs(60))
        .build()
        .expect("http client")
}

/// Build a single-use HTTP client guaranteed to open a fresh TCP+TLS socket.
pub fn build_fresh_http_client() -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .http1_only()
        .connect_timeout(Duration::from_secs(5))
        .pool_max_idle_per_host(0)
        .timeout(Duration::from_secs(60))
        .build()?)
}

/// Direct loopback HTTP client with system/env proxies explicitly disabled so
/// local `127.0.0.1` audio can never be routed through `HTTP_PROXY`.
fn local_http_client() -> &'static reqwest::Client {
    static CLIENT: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .no_proxy()
            .http1_only()
            .connect_timeout(Duration::from_secs(5))
            .pool_max_idle_per_host(0)
            .timeout(Duration::from_secs(120))
            .build()
            .expect("local http client")
    })
}

fn is_loopback_url(url: &str) -> bool {
    let lower = url.trim().to_ascii_lowercase();
    let rest = lower
        .strip_prefix("http://")
        .or_else(|| lower.strip_prefix("https://"))
        .unwrap_or(&lower);
    let host_port = rest.split('/').next().unwrap_or("");
    host_port == "127.0.0.1"
        || host_port.starts_with("127.0.0.1:")
        || host_port == "localhost"
        || host_port.starts_with("localhost:")
        || host_port == "[::1]"
        || host_port.starts_with("[::1]:")
}

/// Send audio samples to a Whisper-compatible API and return the transcript.
/// Compatible with: Groq, OpenAI, local faster-whisper / whisper.cpp server.
/// Automatically retries once on a brand-new connection if the first attempt
/// hits a stale socket, timeout, transient 5xx, or short rate-limit.
pub async fn transcribe<F>(
    samples: Vec<f32>,
    sample_rate: u32,
    config: &Config,
    client: &reqwest::Client,
    on_retry: F,
) -> Result<TranscribeResult>
where
    F: Fn(&str),
{
    if samples.is_empty() {
        return Ok(TranscribeResult {
            text: String::new(),
            encode_ms: 0,
            http_ms: 0,
            payload_bytes: 0,
            retried: false,
            trimmed_secs: 0.0,
        });
    }

    let t_encode = Instant::now();
    let trimmed = trim_silence(&samples, sample_rate);
    let trimmed_secs = trimmed.len() as f32 / sample_rate.max(1) as f32;
    let downsampled = downsample(trimmed, sample_rate, WHISPER_RATE);
    let out_rate = sample_rate.min(WHISPER_RATE);

    // Groq accepts IMA-ADPCM WAV (4:1 smaller than PCM16, ~2x faster end-to-end).
    // Local whisper-server and custom/OpenAI endpoints get standard PCM16 WAV for
    // broadest compatibility.
    let use_adpcm = config.whisper_provider == WhisperProvider::Groq
        && config.whisper_url_override.is_empty();
    let wav = if use_adpcm {
        encode_wav_ima_adpcm(&downsampled, out_rate)
    } else {
        encode_wav_pcm16(&downsampled, out_rate)?
    };
    let encode_ms = t_encode.elapsed().as_millis() as u64;
    let payload_bytes = wav.len();

    let url = format!("{}/audio/transcriptions", config.whisper_url().trim_end_matches('/'));
    let model = config.whisper_model().to_string();
    // Never send a retained cloud API key (Groq/OpenAI) when the selected
    // provider does not use an API key (e.g. Local, where the key field is hidden).
    let api_key = if !config.whisper_provider.needs_key() {
        String::new()
    } else {
        config.whisper_api_key.clone()
    };

    let is_local = config.whisper_provider == WhisperProvider::Local;
    let is_loopback = is_loopback_url(&url);
    let req_client = if is_loopback { local_http_client() } else { client };
    let first_timeout = if is_local {
        Duration::from_secs_f32((trimmed_secs * 2.0 + 25.0).clamp(25.0, 120.0))
    } else {
        Duration::from_secs_f32((trimmed_secs * 0.4 + 8.0).clamp(8.0, 35.0))
    };
    let retry_timeout = if is_local {
        Duration::from_secs_f32((trimmed_secs * 2.5 + 30.0).clamp(30.0, 120.0))
    } else {
        Duration::from_secs_f32((trimmed_secs * 0.6 + 14.0).clamp(15.0, 45.0))
    };

    let t_http = Instant::now();
    match post_audio(req_client, &url, &wav, &model, &api_key, first_timeout).await {
        Ok(text) => Ok(TranscribeResult {
            text,
            encode_ms,
            http_ms: t_http.elapsed().as_millis() as u64,
            payload_bytes,
            retried: false,
            trimmed_secs,
        }),
        Err(first_err) if first_err.retryable => {
            // Honor Retry-After strictly: if the server asks us to wait longer than
            // our interactive dictation budget, fail cleanly instead of firing early.
            if let Some(ra_ms) = first_err.retry_after_ms {
                if ra_ms > MAX_RETRY_AFTER_MS {
                    anyhow::bail!(
                        "Rate limited — wait {}s ({})",
                        ra_ms.saturating_add(999) / 1000,
                        first_err.message
                    );
                }
            }
            let wait_ms = first_err.retry_after_ms.unwrap_or(250).max(250);
            on_retry(&first_err.message);
            tokio::time::sleep(Duration::from_millis(wait_ms)).await;

            // Always use a brand-new connection on retry (and keep no_proxy on loopback)
            let fresh_owned;
            let retry_client: &reqwest::Client = if is_loopback {
                local_http_client()
            } else {
                fresh_owned = build_fresh_http_client().unwrap_or_else(|_| client.clone());
                &fresh_owned
            };
            match post_audio(retry_client, &url, &wav, &model, &api_key, retry_timeout).await {
                Ok(text) => Ok(TranscribeResult {
                    text,
                    encode_ms,
                    http_ms: t_http.elapsed().as_millis() as u64,
                    payload_bytes,
                    retried: true,
                    trimmed_secs,
                }),
                Err(second_err) => anyhow::bail!("{}", second_err.message),
            }
        }
        Err(err) => anyhow::bail!("{}", err.message),
    }
}

struct PostError {
    message: String,
    retryable: bool,
    retry_after_ms: Option<u64>,
}

/// Parse an RFC 9110 `Retry-After` header (either delta-seconds or HTTP-date).
fn parse_retry_after_ms(header: &str) -> Option<u64> {
    let trimmed = header.trim();
    if let Ok(secs) = trimmed.parse::<f64>() {
        if secs.is_finite() && secs >= 0.0 {
            let ms = (secs * 1000.0).ceil();
            // Cap well below u64::MAX so downstream arithmetic can never overflow
            return Some(ms.min(86_400_000.0) as u64);
        }
        return None;
    }
    if let Ok(dt) = chrono::DateTime::parse_from_rfc2822(trimmed) {
        let diff = dt.with_timezone(&chrono::Utc) - chrono::Utc::now();
        let ms = diff.num_milliseconds().clamp(0, 86_400_000) as u64;
        return Some(ms);
    }
    None
}

async fn post_audio(
    client: &reqwest::Client,
    url: &str,
    wav: &[u8],
    model: &str,
    api_key: &str,
    timeout: Duration,
) -> std::result::Result<String, PostError> {
    let file_part = multipart::Part::bytes(wav.to_vec())
        .file_name("audio.wav")
        .mime_str("audio/wav")
        .map_err(|e| PostError {
            message: format!("Failed to prepare audio upload: {e}"),
            retryable: false,
            retry_after_ms: None,
        })?;

    let form = multipart::Form::new()
        .part("file", file_part)
        .text("model", model.to_string())
        .text("language", "en")
        .text("response_format", "text");

    let mut req = client.post(url).multipart(form).timeout(timeout);
    if !api_key.is_empty() {
        req = req.bearer_auth(api_key);
    }

    let resp = req.send().await.map_err(|e| {
        let msg = if e.is_timeout() {
            format!("Whisper request timed out after {}s", timeout.as_secs())
        } else if e.is_connect() {
            format!("Could not connect to Whisper API ({url}): {e}")
        } else {
            format!("Whisper network error: {e}")
        };
        PostError {
            message: msg,
            retryable: true,
            retry_after_ms: None,
        }
    })?;

    let status = resp.status();
    if !status.is_success() {
        let has_retry_after = resp.headers().contains_key("retry-after");
        let retry_after_ms = resp
            .headers()
            .get("retry-after")
            .and_then(|v| v.to_str().ok())
            .and_then(parse_retry_after_ms);
        let body = resp.text().await.unwrap_or_default();
        let code = status.as_u16();
        // If 429 sent any Retry-After header we could not parse (including non-ASCII),
        // do not blindly retry early.
        let unparseable_429_ra = code == 429 && has_retry_after && retry_after_ms.is_none();
        let retryable = !unparseable_429_ra && matches!(code, 408 | 429 | 500 | 502 | 503 | 504);
        return Err(PostError {
            message: extract_error_message(&body, code),
            retryable,
            retry_after_ms,
        });
    }

    let text = resp
        .text()
        .await
        .context("Failed reading Whisper response")
        .map_err(|e| PostError {
            message: e.to_string(),
            retryable: true,
            retry_after_ms: None,
        })?;

    Ok(text.trim().to_string())
}

/// Trim ONLY confidently dead-silent leading and trailing spans (such as unused
/// digital/near-zero silence in the 1.5s pre-roll), using an ultra-low fixed floor
/// (~-70 dBFS) unaffected by loud clicks or transients. Always retains 400ms lead-in
/// and 300ms tail padding so even very quiet edge words are never clipped.
fn trim_silence(samples: &[f32], sample_rate: u32) -> &[f32] {
    if samples.is_empty() || sample_rate == 0 {
        return samples;
    }

    // Ultra-conservative near-digital silence floor (~-70 dBFS): well below quiet
    // speech (even ~0.001 RMS) and never scaled by peak transients.
    const SILENCE_RMS_FLOOR: f32 = 0.0003;
    let frame_len = ((sample_rate as usize) / 50).max(1); // 20ms frames
    let num_frames = (samples.len() + frame_len - 1) / frame_len;

    let frame_active = |idx: usize| -> bool {
        let start = idx * frame_len;
        let end = (start + frame_len).min(samples.len());
        let sum_sq: f32 = samples[start..end].iter().map(|&s| s * s).sum();
        let rms = (sum_sq / (end - start) as f32).sqrt();
        rms >= SILENCE_RMS_FLOOR
    };

    let first = (0..num_frames).find(|&i| frame_active(i));
    let last = (0..num_frames).rev().find(|&i| frame_active(i));

    match (first, last) {
        (Some(f), Some(l)) if f <= l => {
            let lead_pad = ((sample_rate as usize) * 4) / 10; // 400ms before first audio
            let tail_pad = ((sample_rate as usize) * 3) / 10; // 300ms after last audio
            let start = (f * frame_len).saturating_sub(lead_pad);
            let end = ((l + 1) * frame_len + tail_pad).min(samples.len());
            &samples[start..end]
        }
        // Ambiguous / very quiet clip: retain the entire recording unmodified
        _ => samples,
    }
}

/// Downsample by averaging each output sample's input window (box filter,
/// doubles as the anti-alias low-pass). No-op if already at or below `to`.
fn downsample(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from <= to {
        return samples.to_vec();
    }
    let ratio = from as f64 / to as f64;
    let out_len = (samples.len() as f64 / ratio) as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let start = (i as f64 * ratio) as usize;
        let end = (((i + 1) as f64 * ratio) as usize)
            .min(samples.len())
            .max(start + 1);
        let sum: f32 = samples[start..end].iter().sum();
        out.push(sum / (end - start) as f32);
    }
    out
}

/// Encode mono f32 samples as uncompressed 16-bit PCM WAV in memory.
fn encode_wav_pcm16(samples: &[f32], sample_rate: u32) -> Result<Vec<u8>> {
    let spec = WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };

    let mut buf = Vec::with_capacity(44 + samples.len() * 2);
    {
        let cursor = Cursor::new(&mut buf);
        let mut writer = WavWriter::new(cursor, spec)?;
        for &s in samples {
            writer.write_sample((s.clamp(-1.0, 1.0) * 32767.0) as i16)?;
        }
        writer.finalize()?;
    }
    Ok(buf)
}

// ── Pure-Rust IMA-ADPCM WAV encoder (4:1 compression, zero dependencies) ──────

const IMA_INDEX_TABLE: [i32; 16] = [
    -1, -1, -1, -1, 2, 4, 6, 8,
    -1, -1, -1, -1, 2, 4, 6, 8,
];

const IMA_STEP_TABLE: [i32; 89] = [
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45,
    50, 55, 60, 66, 73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230,
    253, 279, 307, 337, 371, 408, 449, 494, 544, 598, 658, 724, 796, 876, 963,
    1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272, 2499, 2749, 3024, 3327,
    3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493, 10442,
    11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794,
    32767,
];

/// Encode mono f32 samples as a Microsoft IMA-ADPCM WAV (`wFormatTag = 0x0011`).
/// Produces 256-byte blocks (505 samples/block = ~8.1 KB/sec at 16kHz, 4x smaller
/// than 16-bit PCM WAV). Uses exact single-shift reconstruction matching FFmpeg's
/// `adpcm_ima_expand_nibble` so predictor state never drifts across a block.
pub fn encode_wav_ima_adpcm(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    const BLOCK_ALIGN: usize = 256;
    const SAMPLES_PER_BLOCK: usize = (BLOCK_ALIGN - 4) * 2 + 1; // 505

    let pcm: Vec<i16> = samples
        .iter()
        .map(|&s| (s.clamp(-1.0, 1.0) * 32767.0) as i16)
        .collect();

    let total_samples = pcm.len();
    let num_blocks = if total_samples == 0 {
        0
    } else {
        (total_samples + SAMPLES_PER_BLOCK - 1) / SAMPLES_PER_BLOCK
    };
    let data_size = num_blocks * BLOCK_ALIGN;

    // RIFF(12) + fmt(28) + fact(12) + data(8 + data_size) = 60 + data_size
    let mut out = Vec::with_capacity(60 + data_size);
    let riff_size = (52 + data_size) as u32;
    let avg_bytes_per_sec =
        ((sample_rate as u64 * BLOCK_ALIGN as u64) / SAMPLES_PER_BLOCK as u64) as u32;

    // RIFF header
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");

    // fmt chunk (20 bytes body: 16 standard + cbSize(2) + wSamplesPerBlock(2))
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&20u32.to_le_bytes());
    out.extend_from_slice(&0x0011u16.to_le_bytes()); // WAVE_FORMAT_DVI_ADPCM
    out.extend_from_slice(&1u16.to_le_bytes());      // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&avg_bytes_per_sec.to_le_bytes());
    out.extend_from_slice(&(BLOCK_ALIGN as u16).to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes());      // 4 bits per sample
    out.extend_from_slice(&2u16.to_le_bytes());      // cbSize
    out.extend_from_slice(&(SAMPLES_PER_BLOCK as u16).to_le_bytes());

    // fact chunk (required by spec for non-PCM WAV)
    out.extend_from_slice(b"fact");
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&(total_samples as u32).to_le_bytes());

    // data chunk
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_size as u32).to_le_bytes());

    let mut step_index: i32 = 0;

    for b in 0..num_blocks {
        let base = b * SAMPLES_PER_BLOCK;
        let mut predictor: i32 = pcm[base] as i32;

        // 4-byte block header: initial predictor (i16 LE), step_index (u8), reserved (0)
        out.extend_from_slice(&(predictor as i16).to_le_bytes());
        out.push(step_index as u8);
        out.push(0);

        let mut encode_nibble = |sample: i16| -> u8 {
            let step = IMA_STEP_TABLE[step_index as usize];
            let mut diff = sample as i32 - predictor;
            let mut nibble: i32 = 0;
            if diff < 0 {
                nibble = 8;
                diff = -diff;
            }
            let mag = ((diff << 2) / step).min(7);
            nibble |= mag;

            // Exact single-shift MS IMA / FFmpeg `adpcm_ima_expand_nibble` reconstruction:
            // ((2 * (nibble & 7) + 1) * step) >> 3
            let vpdiff = ((2 * mag + 1) * step) >> 3;
            if (nibble & 8) != 0 {
                predictor = (predictor - vpdiff).clamp(-32768, 32767);
            } else {
                predictor = (predictor + vpdiff).clamp(-32768, 32767);
            }
            step_index = (step_index + IMA_INDEX_TABLE[nibble as usize]).clamp(0, 88);
            nibble as u8
        };

        // 252 packed bytes = 504 nibbles (samples 1..505 in the block)
        for pair in 0..(BLOCK_ALIGN - 4) {
            let idx1 = base + 1 + pair * 2;
            let idx2 = idx1 + 1;
            let s1 = pcm.get(idx1).copied().unwrap_or(0);
            let s2 = pcm.get(idx2).copied().unwrap_or(0);
            let lo = encode_nibble(s1);
            let hi = encode_nibble(s2);
            out.push((hi << 4) | (lo & 0x0F));
        }
    }

    out
}

/// Turn a potentially HTML error body into a readable message.
fn extract_error_message(body: &str, status: u16) -> String {
    if body.contains("<!doctype") || body.contains("<!DOCTYPE") || body.contains("<html") {
        if let Some(start) = body.find("<title>") {
            if let Some(end) = body[start..].find("</title>") {
                let title = body[start + 7..start + end].trim();
                if !title.is_empty() {
                    return format!("Whisper server error ({}): {}", status, title);
                }
            }
        }
        return match status {
            404 => "Whisper server responded but the transcription endpoint was not found. Check your whisper URL.".to_string(),
            405 => "Whisper server rejected the request method. The server may not be a Whisper API.".to_string(),
            500 => "Whisper server crashed while transcribing. Check the server logs.".to_string(),
            502 | 503 => "Whisper server is not available. It may still be loading the model.".to_string(),
            _ => format!("Whisper server returned HTTP {} (not a Whisper API?)", status),
        };
    }
    let trimmed = body.trim();
    if trimmed.len() > 200 {
        let truncated: String = trimmed.chars().take(200).collect();
        format!("Whisper API error ({}): {}...", status, truncated)
    } else {
        format!("Whisper API error ({}): {}", status, trimmed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact FFmpeg `adpcm_ima_expand_nibble` reference decoder for round-trip testing.
    fn decode_ima_adpcm_wav(wav: &[u8]) -> Vec<i16> {
        let total_samples = u32::from_le_bytes([wav[48], wav[49], wav[50], wav[51]]) as usize;
        let data = &wav[60..];
        let mut out = Vec::with_capacity(total_samples);
        for block in data.chunks_exact(256) {
            let mut predictor = i16::from_le_bytes([block[0], block[1]]) as i32;
            let mut step_index = (block[2] as i32).clamp(0, 88);
            out.push(predictor as i16);
            for &byte in &block[4..] {
                for nibble in [byte & 0x0F, byte >> 4] {
                    let step = IMA_STEP_TABLE[step_index as usize];
                    let vpdiff = ((2 * (nibble as i32 & 7) + 1) * step) >> 3;
                    if (nibble & 8) != 0 {
                        predictor = (predictor - vpdiff).clamp(-32768, 32767);
                    } else {
                        predictor = (predictor + vpdiff).clamp(-32768, 32767);
                    }
                    step_index = (step_index + IMA_INDEX_TABLE[nibble as usize]).clamp(0, 88);
                    out.push(predictor as i16);
                }
            }
        }
        out.truncate(total_samples);
        out
    }

    #[test]
    fn test_ima_adpcm_header_size_and_waveform_fidelity() {
        let samples: Vec<f32> = (0..16000)
            .map(|i| 0.5 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16000.0).sin())
            .collect();
        let wav = encode_wav_ima_adpcm(&samples, 16000);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[12..16], b"fmt ");
        assert_eq!(u16::from_le_bytes([wav[20], wav[21]]), 0x0011);
        assert_eq!(&wav[40..44], b"fact");
        assert_eq!(u32::from_le_bytes([wav[48], wav[49], wav[50], wav[51]]), 16000);
        assert_eq!(&wav[52..56], b"data");
        assert_eq!(wav.len(), 60 + 32 * 256);

        let decoded = decode_ima_adpcm_wav(&wav);
        assert_eq!(decoded.len(), samples.len());
        let mse: f64 = samples
            .iter()
            .zip(decoded.iter())
            .map(|(&orig, &dec)| {
                let d = (orig as f64) - (dec as f64 / 32767.0);
                d * d
            })
            .sum::<f64>()
            / samples.len() as f64;
        let rmse = mse.sqrt();
        assert!(rmse < 0.015, "IMA-ADPCM RMSE too high: {rmse}");
    }

    #[test]
    fn test_trim_silence_preserves_quiet_speech_around_loud_transient() {
        let sr = 16000;
        let mut samples = vec![0.0f32; sr]; // 1s dead silence
        // 0.5s very soft speech (~0.0017 amp -> ~0.0012 RMS)
        for i in 0..(sr / 2) {
            samples.push(0.0017 * (2.0 * std::f32::consts::PI * 250.0 * i as f32 / sr as f32).sin());
        }
        samples.extend(vec![0.0f32; sr / 2]); // 0.5s pause
        samples.push(0.95); // loud keyboard click transient
        samples.extend(vec![0.0f32; sr / 2]); // 0.5s pause
        // 0.5s very soft speech after click
        for i in 0..(sr / 2) {
            samples.push(0.0017 * (2.0 * std::f32::consts::PI * 300.0 * i as f32 / sr as f32).sin());
        }
        samples.extend(vec![0.0f32; sr]); // 1s trailing dead silence

        let trimmed = trim_silence(&samples, sr as u32);
        // Must preserve BOTH soft speech segments plus the middle gap (>= 2.0s) while trimming outer dead silence (< 3.4s)
        assert!(
            trimmed.len() >= sr * 2 && trimmed.len() <= (sr * 34) / 10,
            "unexpected trimmed len: {} (sr={sr})",
            trimmed.len()
        );
        // Verify BOTH the leading quiet segment AND the trailing quiet segment are present in the returned slice
        let start_offset = trimmed.as_ptr() as usize - samples.as_ptr() as usize;
        let start_idx = start_offset / std::mem::size_of::<f32>();
        let end_idx = start_idx + trimmed.len();
        assert!(start_idx <= sr, "clipped start of leading quiet speech (start_idx={start_idx})");
        assert!(
            end_idx >= sr * 3 + 1,
            "clipped end of trailing quiet speech (end_idx={end_idx})"
        );
    }

    #[test]
    fn test_parse_retry_after() {
        assert_eq!(parse_retry_after_ms("2"), Some(2000));
        assert_eq!(parse_retry_after_ms("1.5"), Some(1500));
        assert_eq!(parse_retry_after_ms("30"), Some(30000));
        // Huge values cap cleanly without overflowing downstream rounding
        assert_eq!(parse_retry_after_ms("1e30"), Some(86_400_000));
        assert_eq!(parse_retry_after_ms("not-a-date"), None);
    }
}
