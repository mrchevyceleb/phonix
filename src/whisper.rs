use anyhow::{Context, Result};
use hound::{SampleFormat, WavSpec, WavWriter};
use reqwest::multipart;
use std::io::Cursor;

use crate::config::Config;

/// Send audio samples to a Whisper-compatible API and return the transcript.
/// Compatible with: OpenAI, Groq, local whisper.cpp --server, LocalAI, etc.
pub async fn transcribe(samples: Vec<f32>, sample_rate: u32, config: &Config, client: &reqwest::Client) -> Result<String> {
    if samples.is_empty() {
        return Ok(String::new());
    }

    // Whisper works at 16kHz internally. Mics usually run at 44.1/48kHz, so
    // downsampling here cuts the upload ~3x, which is most of the latency.
    let wav = encode_wav(&downsample(&samples, sample_rate, WHISPER_RATE), sample_rate.min(WHISPER_RATE))?;
    let url = format!("{}/audio/transcriptions", config.whisper_url().trim_end_matches('/'));

    let file_part = multipart::Part::bytes(wav)
        .file_name("audio.wav")
        .mime_str("audio/wav")?;

    let form = multipart::Form::new()
        .part("file", file_part)
        .text("model", config.whisper_model().to_string())
        .text("language", "en")
        .text("response_format", "text");

    let mut req = client.post(&url).multipart(form);

    if !config.whisper_api_key.is_empty() {
        req = req.bearer_auth(&config.whisper_api_key);
    }

    let resp = req.send().await.context(
        format!("Could not reach Whisper server at {}. Is it running?", config.whisper_url())
    )?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        // Flask returns HTML error pages — extract the useful part
        let msg = extract_error_message(&body, status.as_u16());
        anyhow::bail!("{}", msg);
    }

    Ok(resp.text().await?.trim().to_string())
}

const WHISPER_RATE: u32 = 16_000;

/// Downsample by averaging each output sample's input window (box filter,
/// doubles as the anti-alias low-pass). No-op if already at or below `to`.
fn downsample(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from <= to {
        return samples.to_vec();
    }
    let ratio = from as f64 / to as f64;
    let out_len = (samples.len() as f64 / ratio) as usize;
    (0..out_len)
        .map(|i| {
            let start = (i as f64 * ratio) as usize;
            let end = (((i + 1) as f64 * ratio) as usize).min(samples.len()).max(start + 1);
            samples[start..end].iter().sum::<f32>() / (end - start) as f32
        })
        .collect()
}

/// Encode mono f32 samples as a WAV file in memory.
fn encode_wav(samples: &[f32], sample_rate: u32) -> Result<Vec<u8>> {
    let spec = WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };

    let mut buf = Vec::new();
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

/// Turn a potentially HTML error body into a readable message.
fn extract_error_message(body: &str, status: u16) -> String {
    // If the body contains HTML (Flask error pages), extract the title text
    if body.contains("<!doctype") || body.contains("<!DOCTYPE") || body.contains("<html") {
        // Try to pull the <title> content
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
    // Non-HTML body: use as-is but truncate if huge
    let trimmed = body.trim();
    if trimmed.len() > 200 {
        let truncated: String = trimmed.chars().take(200).collect();
        format!("Whisper API error ({}): {}...", status, truncated)
    } else {
        format!("Whisper API error ({}): {}", status, trimmed)
    }
}
