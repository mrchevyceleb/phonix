use serde_json::json;
use std::time::{Duration, Instant};

use crate::config::{CleanupProvider, Config};

const SYSTEM_PROMPT: &str = "\
Clean up this voice dictation. Remove filler words (um, uh, like, you know), \
fix repetitions, keep only the final version when the speaker corrects themselves, \
add proper punctuation and capitalization. Use plain ASCII punctuation (standard \
hyphens, straight quotes, normal spaces). Preserve the speaker's voice. \
Output ONLY the cleaned text, nothing else.";

/// Result of a cleanup call, including timing, warning, and any diagnostic error.
pub struct CleanupResult {
    pub text: String,
    /// If set, the local LLM failed and we fell back to another provider.
    pub warning: Option<String>,
    pub elapsed_ms: u64,
    /// Logged to debug.log if cleanup failed (since GUI apps have no stderr).
    pub error: Option<String>,
}

enum LmError {
    /// Transport failure or server/model unavailable (404/502/503/504) — eligible
    /// for local -> Groq fallback when configured.
    Unavailable(String),
    Transport(reqwest::Error),
    /// Server responded with policy/auth/validation rejection — return raw text
    /// directly without escalating a local dictation to a cloud provider.
    NoFallback(String),
}

impl std::fmt::Display for LmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LmError::Unavailable(s) => write!(f, "{s}"),
            LmError::Transport(e) => write!(f, "transport error: {e}"),
            LmError::NoFallback(s) => write!(f, "{s}"),
        }
    }
}

/// Send raw Whisper output to the LLM for Wispr-style cleanup.
/// If the local provider is unreachable/unloaded and a Groq API key is available,
/// falls back to Groq. On policy/auth/validation failures or total failure, returns
/// the raw text unmodified — never blocks the pipeline and never leaks a locally
/// processed dictation to cloud on policy/content rejection.
pub async fn cleanup(raw: &str, config: &Config, client: &reqwest::Client) -> CleanupResult {
    if !config.cleanup_enabled || raw.is_empty() {
        return CleanupResult {
            text: raw.to_string(),
            warning: None,
            elapsed_ms: 0,
            error: None,
        };
    }

    let t0 = Instant::now();
    match call_lm(raw, config, client).await {
        Ok(clean) => CleanupResult {
            text: clean,
            warning: None,
            elapsed_ms: t0.elapsed().as_millis() as u64,
            error: None,
        },
        Err(LmError::NoFallback(reason)) => {
            eprintln!("[phonix/cleanup] output/policy rejected: {reason}");
            CleanupResult {
                text: raw.to_string(),
                warning: None,
                elapsed_ms: t0.elapsed().as_millis() as u64,
                error: Some(reason),
            }
        }
        Err(e) => {
            let err_msg = format!("{e}");
            eprintln!("[phonix/cleanup] LLM unavailable: {err_msg}");

            // Only fall back to Groq when Local server is unreachable or has no model loaded
            if config.cleanup_provider == CleanupProvider::Local
                && !config.whisper_api_key.is_empty()
            {
                eprintln!("[phonix/cleanup] Falling back to Groq for cleanup");
                match call_lm_with(
                    raw,
                    CleanupProvider::Groq.url(),
                    CleanupProvider::Groq.model(),
                    &config.whisper_api_key,
                    Duration::from_secs(6),
                    client,
                )
                .await
                {
                    Ok(clean) => CleanupResult {
                        text: clean,
                        warning: Some("No local model loaded, cleaned up with Groq".into()),
                        elapsed_ms: t0.elapsed().as_millis() as u64,
                        error: Some(format!("local failed ({err_msg}); fell back to Groq")),
                    },
                    Err(e2) => {
                        eprintln!("[phonix/cleanup] Groq fallback also failed: {e2}");
                        CleanupResult {
                            text: raw.to_string(),
                            warning: Some("Cleanup failed (local + Groq), using raw text".into()),
                            elapsed_ms: t0.elapsed().as_millis() as u64,
                            error: Some(format!("local ({err_msg}) + Groq ({e2}) failed")),
                        }
                    }
                }
            } else {
                CleanupResult {
                    text: raw.to_string(),
                    warning: None,
                    elapsed_ms: t0.elapsed().as_millis() as u64,
                    error: Some(err_msg),
                }
            }
        }
    }
}

async fn call_lm(raw: &str, config: &Config, client: &reqwest::Client) -> Result<String, LmError> {
    // Tight shared deadline across attempt + optional stale-socket retry.
    let budget = if config.cleanup_provider == CleanupProvider::Local {
        Duration::from_secs(5)
    } else {
        Duration::from_secs(6)
    };
    let deadline = Instant::now() + budget;
    let url = config.cleanup_url();
    let model = config.cleanup_model();
    let key = config.cleanup_key();

    match call_lm_with(raw, url, model, key, budget, client).await {
        Ok(text) => Ok(text),
        Err(LmError::Transport(e))
            if e.is_connect() || e.is_request() || e.is_body() =>
        {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining < Duration::from_millis(1500) {
                return Err(LmError::Transport(e));
            }
            if let Ok(fresh) = crate::whisper::build_fresh_http_client() {
                return call_lm_with(raw, url, model, key, remaining, &fresh).await;
            }
            Err(LmError::Transport(e))
        }
        Err(other) => Err(other),
    }
}

async fn call_lm_with(
    raw: &str,
    base_url: &str,
    model: &str,
    api_key: &str,
    timeout: Duration,
    client: &reqwest::Client,
) -> Result<String, LmError> {
    let url = format!("{}/chat/completions", base_url.trim_end_matches('/'));

    // Scale token budget to input size so long dictations + reasoning tokens never truncate.
    let max_tokens = (raw.len()).clamp(512, 4096);

    let mut body = json!({
        "model": model,
        "messages": [
            { "role": "system", "content": SYSTEM_PROMPT },
            { "role": "user",   "content": raw }
        ],
        "temperature": 0.1,
        "max_tokens": max_tokens
    });

    // Reasoning models on Groq need low/no reasoning effort to stay <400ms.
    let model_lower = model.to_lowercase();
    if model_lower.contains("gpt-oss") {
        body["reasoning_effort"] = json!("low");
    } else if model_lower.contains("qwen3") {
        body["reasoning_effort"] = json!("none");
    }

    let mut req = client.post(&url).json(&body).timeout(timeout);
    if !api_key.is_empty() {
        req = req.bearer_auth(api_key);
    }

    let resp = req.send().await.map_err(LmError::Transport)?;
    if !resp.status().is_success() {
        let status = resp.status();
        let code = status.as_u16();
        let err_body = resp.text().await.unwrap_or_default();
        let msg = format!("Cleanup API {status} — {err_body}");
        // Only 404/502/503/504 mean local server/model is unavailable; policy/auth/other errors stay local
        if matches!(code, 404 | 502 | 503 | 504) {
            return Err(LmError::Unavailable(msg));
        }
        return Err(LmError::NoFallback(msg));
    }

    let json: serde_json::Value = resp.json().await.map_err(LmError::Transport)?;

    // Reject truncated or filtered completions so we NEVER silently discard part of a dictation.
    let finish_reason = json["choices"][0]["finish_reason"].as_str();
    if finish_reason != Some("stop") {
        return Err(LmError::NoFallback(format!(
            "Cleanup incomplete (finish_reason={finish_reason:?}), using raw"
        )));
    }

    let Some(raw_content) = json["choices"][0]["message"]["content"].as_str() else {
        return Err(LmError::NoFallback(
            "Cleanup returned missing content, using raw".into(),
        ));
    };
    let mut text = raw_content.trim().to_string();

    // Strip <think>...</think> blocks from reasoning models (DeepSeek, etc.)
    if let Some(end) = text.find("</think>") {
        text = text[end + 8..].trim().to_string();
    } else if text.contains("<think>") {
        return Err(LmError::NoFallback(
            "Cleanup truncated inside <think>, using raw".into(),
        ));
    }

    text = normalize_ascii_punctuation(&text);

    // Sanity check 1: cleanup should never make text significantly longer.
    if text.len() > raw.len() * 3 + 50 {
        return Err(LmError::NoFallback(format!(
            "Cleanup response too long ({}B vs {}B input), using raw",
            text.len(),
            raw.len()
        )));
    }

    // Sanity check 2: guard against accidental severe truncation on long dictations.
    if raw.len() > 80 && text.len() * 3 < raw.len() {
        return Err(LmError::NoFallback(format!(
            "Cleanup response suspiciously short ({}B vs {}B input), using raw",
            text.len(),
            raw.len()
        )));
    }

    if text.is_empty() {
        return Err(LmError::NoFallback(
            "Cleanup returned empty text, using raw".into(),
        ));
    }

    Ok(text)
}

/// Normalize look-alike Unicode punctuation (e.g. U+2011 non-breaking hyphen,
/// U+202F narrow no-break space, curly quotes) to plain ASCII so pasted text
/// never breaks grep, code editors, or terminals.
fn normalize_ascii_punctuation(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\u{2010}' | '\u{2011}' | '\u{2012}' | '\u{2013}' | '\u{2212}' => out.push('-'),
            '\u{2014}' => out.push_str(" - "),
            '\u{00A0}' | '\u{2007}' | '\u{202F}' => out.push(' '),
            '\u{2018}' | '\u{2019}' => out.push('\''),
            '\u{201C}' | '\u{201D}' => out.push('"'),
            _ => out.push(ch),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normalize_ascii_punctuation() {
        assert_eq!(
            normalize_ascii_punctuation("we have to load\u{2011}test the \u{201C}API\u{201D}\u{00A0}now"),
            "we have to load-test the \"API\" now"
        );
    }
}
