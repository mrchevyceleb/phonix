use anyhow::{Context, Result};
use hound::{SampleFormat, WavSpec, WavWriter};
use reqwest::multipart;
use std::io::Cursor;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

use crate::config::{CleanupProvider, Config, WhisperProvider};

const WHISPER_RATE: u32 = 16_000;
/// Maximum Retry-After delay we are willing to wait on local/custom endpoints.
const MAX_RETRY_AFTER_MS: u64 = 2_500;
/// Maximum Retry-After delay we are willing to wait on cloud Whisper 429s.
const MAX_CLOUD_429_RETRY_AFTER_MS: u64 = 2_500;
/// Per-attempt cloud Whisper timeout (primary and hedge). Generous enough to ride out
/// normal Groq latency spikes instead of abandoning a request that would have succeeded.
const CLOUD_ATTEMPT_TIMEOUT: Duration = Duration::from_millis(12_000);
/// Shared wall-clock deadline across encode + primary + hedge + final retry for cloud
/// Whisper clips up to 15s (longer single-shot clips scale up, see `cloud_deadline_for`).
const CLOUD_SHARED_DEADLINE: Duration = Duration::from_millis(24_000);
/// Upper bound for the scaled single-shot cloud deadline on long clips.
const MAX_CLOUD_SHARED_DEADLINE: Duration = Duration::from_millis(60_000);
/// Shared recovery budget for retrying failed background chunks and the tail during
/// `ChunkSession::finalize`.
const CHUNK_RECOVERY_BUDGET: Duration = Duration::from_millis(16_000);
/// Minimum remaining deadline required to launch one final fresh-socket attempt after
/// both the primary and hedge requests failed.
const FINAL_RETRY_MIN_REMAINING: Duration = Duration::from_millis(2_500);
/// Brief pause before that final attempt so a momentary upstream blip can clear.
const FINAL_RETRY_BACKOFF: Duration = Duration::from_millis(400);
/// Deadline for each background chunk. Strictly below the 12s chunk cadence so the
/// worker always keeps up with real time and can never build a backlog.
const CHUNK_BG_DEADLINE: Duration = Duration::from_millis(10_000);
/// Deadline for the post-release tail of a chunked session.
const CHUNK_TAIL_DEADLINE: Duration = Duration::from_millis(12_000);
/// Longest `finalize` waits for the background worker's in-flight chunk.
const CHUNK_FINALIZE_WORKER_WAIT: Duration = Duration::from_millis(12_000);
/// Pre-boundary acoustic overlap (ms) prepended to chunks > 0 and non-silent tails.
const CHUNK_OVERLAP_MS: usize = 300;
/// Minimum interval between `HEAD` pre-warm probes to the same cloud origin.
const PREWARM_THROTTLE_MS: u64 = 10_000;

/// Monotonic clock + atomic backoff deadline (ms since process epoch) for cloud Whisper 429s.
/// While `now_ms < WHISPER_BACKOFF_UNTIL_MS`, speculative hedging is suppressed to prevent
/// rate-limit amplification across dictations or concurrent chunks.
static WHISPER_BACKOFF_EPOCH: OnceLock<Instant> = OnceLock::new();
static WHISPER_BACKOFF_UNTIL_MS: AtomicU64 = AtomicU64::new(0);

fn whisper_monotonic_now_ms() -> u64 {
    let epoch = WHISPER_BACKOFF_EPOCH.get_or_init(Instant::now);
    epoch.elapsed().as_millis() as u64 + 1
}

fn record_whisper_429_backoff(retry_after_ms: Option<u64>) {
    let now = whisper_monotonic_now_ms();
    let backoff_ms = retry_after_ms.unwrap_or(2_000).min(10_000);
    let until = now.saturating_add(backoff_ms);
    WHISPER_BACKOFF_UNTIL_MS.fetch_max(until, Ordering::AcqRel);
}

fn is_whisper_backoff_active() -> bool {
    whisper_monotonic_now_ms() < WHISPER_BACKOFF_UNTIL_MS.load(Ordering::Acquire)
}

/// Timing and transport diagnostics for a transcription call.
pub struct TranscribeResult {
    pub text: String,
    pub encode_ms: u64,
    pub http_ms: u64,
    pub payload_bytes: usize,
    pub retried: bool,
    pub hedged: bool,
    pub chunks_used: usize,
    pub trimmed_secs: f32,
    /// Set when one or more chunks or the tail failed to transcribe/recover and `text`
    /// contains only the preserved partial transcript from the remaining completed spans.
    #[allow(dead_code)]
    pub partial_warning: Option<String>,
}

/// Pre-built HTTP clients for cloud Whisper and Cleanup requests.
/// Construct ONCE at startup and clone freely (cheap internal `Arc` clone).
#[derive(Clone)]
pub struct CloudClients {
    /// Pooled keep-alive client used for primary requests and `RecordStart` pre-warming.
    pub primary: reqwest::Client,
    /// Pool-disabled client (`pool_max_idle_per_host(0)`) pre-built once at startup so
    /// hedged/retry requests open a fresh TCP+TLS socket with zero `Client::builder().build()`
    /// latency on the hot path.
    pub hedge: reqwest::Client,
}

impl CloudClients {
    pub fn new() -> Self {
        Self {
            primary: build_http_client(),
            hedge: build_hedge_http_client(),
        }
    }
}

impl Default for CloudClients {
    fn default() -> Self {
        Self::new()
    }
}

/// Accepts either `&CloudClients` (preferred, explicit primary + pre-built hedge pair)
/// or `&reqwest::Client` (pairs the passed client with a process-wide pre-built hedge client).
pub trait ClientPair {
    fn primary_client(&self) -> &reqwest::Client;
    fn hedge_client(&self) -> &reqwest::Client;
}

impl ClientPair for CloudClients {
    fn primary_client(&self) -> &reqwest::Client {
        &self.primary
    }

    fn hedge_client(&self) -> &reqwest::Client {
        &self.hedge
    }
}

impl ClientPair for reqwest::Client {
    fn primary_client(&self) -> &reqwest::Client {
        self
    }

    fn hedge_client(&self) -> &reqwest::Client {
        shared_hedge_http_client()
    }
}

/// Build an HTTP/1.1 rustls pooled client tuned for low-latency cloud APIs.
/// Empirically faster than HTTP/2 on live Groq Whisper uploads (3s: 237ms vs 377ms,
/// 30s: 696ms vs 1045ms: avoids Cloudflare H2 receive-window flow-control RTTs).
/// Idle sockets expire after 25s so a connection the server or a NAT silently dropped
/// is never reused; `prewarm_cloud` reopens one while the user speaks.
fn build_http1_client() -> reqwest::Client {
    reqwest::Client::builder()
        .http1_only()
        .tcp_nodelay(true)
        .tcp_keepalive(Some(Duration::from_secs(15)))
        .pool_idle_timeout(Some(Duration::from_secs(25)))
        .pool_max_idle_per_host(4)
        .connect_timeout(Duration::from_millis(4000))
        .timeout(Duration::from_secs(60))
        .build()
        .expect("http1 client")
}

/// Build the primary shared cloud HTTP client (rustls + HTTP/1.1 + keep-alive + 25s idle pool).
pub fn build_http_client() -> reqwest::Client {
    build_http1_client()
}

/// Build a pre-initialized fresh-socket HTTP client (`pool_max_idle_per_host(0)`)
/// used for hedged and retry cloud requests so hot-path recovery never invokes
/// `Client::builder().build()`.
pub fn build_hedge_http_client() -> reqwest::Client {
    reqwest::Client::builder()
        .http1_only()
        .tcp_nodelay(true)
        .connect_timeout(Duration::from_millis(4000))
        .pool_max_idle_per_host(0)
        .timeout(Duration::from_secs(60))
        .build()
        .expect("hedge http client")
}

/// Process-wide pre-built hedge client fallback for callers passing a bare `&reqwest::Client`.
fn shared_hedge_http_client() -> &'static reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(build_hedge_http_client)
}

/// Direct loopback HTTP client with proxies explicitly disabled so local `127.0.0.1`
/// traffic can never be routed through `HTTP_PROXY` or hit HTTP/2 negotiation overhead.
pub(crate) fn local_http_client() -> &'static reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .no_proxy()
            .http1_only()
            .tcp_nodelay(true)
            .connect_timeout(Duration::from_secs(5))
            .pool_max_idle_per_host(0)
            .timeout(Duration::from_secs(120))
            .build()
            .expect("local http client")
    })
}

pub(crate) fn is_loopback_url(url: &str) -> bool {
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

/// Returns `true` when the active Whisper configuration targets a remote cloud API.
pub fn is_cloud_whisper(config: &Config) -> bool {
    config.whisper_provider != WhisperProvider::Local && !is_loopback_url(config.whisper_url())
}

/// Extract `scheme://host[:port]` from an API base URL. Returns `None` for invalid or
/// loopback URLs.
fn extract_cloud_origin(url: &str) -> Option<String> {
    let trimmed = url.trim();
    if is_loopback_url(trimmed) {
        return None;
    }
    let (scheme, rest) = if let Some(r) = trimmed.strip_prefix("https://") {
        ("https://", r)
    } else if let Some(r) = trimmed.strip_prefix("http://") {
        ("http://", r)
    } else {
        return None;
    };
    let host_port = rest.split('/').next()?.trim();
    if host_port.is_empty() {
        return None;
    }
    Some(format!("{scheme}{host_port}"))
}

fn fnv1a_64(s: &str) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in s.as_bytes() {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    // Reserve 0 to mean "empty slot"
    if hash == 0 {
        1
    } else {
        hash
    }
}

struct OriginThrottleSlot {
    origin_hash: AtomicU64,
    last_warm_ms: AtomicU64,
}

impl OriginThrottleSlot {
    const fn new() -> Self {
        Self {
            origin_hash: AtomicU64::new(0),
            last_warm_ms: AtomicU64::new(0),
        }
    }
}

static PREWARM_EPOCH: OnceLock<Instant> = OnceLock::new();
static PREWARM_SLOTS: [OriginThrottleSlot; 4] = [
    OriginThrottleSlot::new(),
    OriginThrottleSlot::new(),
    OriginThrottleSlot::new(),
    OriginThrottleSlot::new(),
];

/// Atomically check & record whether `origin` is due for a pre-warm probe
/// (throttled to at most once every `min_interval_ms` per origin).
fn should_prewarm_origin(
    slots: &[OriginThrottleSlot],
    origin: &str,
    now_ms: u64,
    min_interval_ms: u64,
) -> bool {
    let hash = fnv1a_64(origin);
    let now_nonzero = now_ms.max(1);

    for slot in slots {
        let cur_hash = slot.origin_hash.load(Ordering::Acquire);
        if cur_hash == hash {
            let prev = slot.last_warm_ms.load(Ordering::Acquire);
            if prev != 0 && now_nonzero.saturating_sub(prev) < min_interval_ms {
                return false;
            }
            return slot
                .last_warm_ms
                .compare_exchange(prev, now_nonzero, Ordering::AcqRel, Ordering::Acquire)
                .is_ok();
        }
        if cur_hash == 0
            && slot
                .origin_hash
                .compare_exchange(0, hash, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            slot.last_warm_ms.store(now_nonzero, Ordering::Release);
            return true;
        }
    }

    // All 4 slots occupied by distinct origins: fall back to slot 0 timestamp check
    let prev = slots[0].last_warm_ms.load(Ordering::Acquire);
    if prev != 0 && now_nonzero.saturating_sub(prev) < min_interval_ms {
        return false;
    }
    slots[0]
        .last_warm_ms
        .compare_exchange(prev, now_nonzero, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
}

async fn prewarm_origin(client: &reqwest::Client, origin: &str) {
    let url = format!("{origin}/");
    if let Ok(resp) = client
        .head(&url)
        .timeout(Duration::from_secs(2))
        .send()
        .await
    {
        // Drain body so hyper immediately returns the warm socket to the pool.
        let _ = resp.bytes().await;
    }
}

/// Fire lightweight unauthenticated `HEAD <origin>/` probes on `RecordStart` so DNS +
/// TCP + TLS handshakes complete while the user is speaking.
/// Throttled atomically to at most once every 10s per origin; never errors or panics.
pub async fn prewarm_cloud(client: &reqwest::Client, config: &Config) {
    let mut origins: Vec<String> = Vec::with_capacity(2);

    if config.whisper_provider != WhisperProvider::Local {
        if let Some(origin) = extract_cloud_origin(config.whisper_url()) {
            origins.push(origin);
        }
    }
    if config.cleanup_enabled && config.cleanup_provider != CleanupProvider::Local {
        if let Some(origin) = extract_cloud_origin(config.cleanup_url()) {
            if !origins.iter().any(|o| o == &origin) {
                origins.push(origin);
            }
        }
    }

    if origins.is_empty() {
        return;
    }

    let epoch = PREWARM_EPOCH.get_or_init(Instant::now);
    let now_ms = epoch.elapsed().as_millis() as u64 + 1;

    let due: Vec<String> = origins
        .into_iter()
        .filter(|origin| should_prewarm_origin(&PREWARM_SLOTS, origin, now_ms, PREWARM_THROTTLE_MS))
        .collect();

    match due.as_slice() {
        [] => {}
        [one] => prewarm_origin(client, one).await,
        [first, second, ..] => {
            tokio::join!(prewarm_origin(client, first), prewarm_origin(client, second));
        }
    }
}

struct EncodedAudio {
    wav: Vec<u8>,
    encode_ms: u64,
    trimmed_secs: f32,
}

/// Run silence trimming, downsampling, and WAV/IMA-ADPCM encoding on Tokio's blocking
/// thread pool so CPU work never blocks the async network reactor.
async fn encode_audio_off_reactor(
    samples: Arc<[f32]>,
    sample_rate: u32,
    use_adpcm: bool,
) -> Result<EncodedAudio> {
    tokio::task::spawn_blocking(move || -> Result<EncodedAudio> {
        let t_encode = Instant::now();
        let trimmed = trim_silence(&samples, sample_rate);
        let trimmed_secs = trimmed.len() as f32 / sample_rate.max(1) as f32;
        let downsampled = downsample(trimmed, sample_rate, WHISPER_RATE);
        let out_rate = sample_rate.min(WHISPER_RATE);

        let wav = if use_adpcm {
            encode_wav_ima_adpcm(&downsampled, out_rate)
        } else {
            encode_wav_pcm16(&downsampled, out_rate)?
        };
        let encode_ms = t_encode.elapsed().as_millis() as u64;
        Ok(EncodedAudio {
            wav,
            encode_ms,
            trimmed_secs,
        })
    })
    .await
    .context("Audio encode task failed")?
}

/// Send audio samples to a Whisper-compatible API and return the transcript.
/// Compatible with: Groq, OpenAI, local faster-whisper / whisper.cpp server.
/// For cloud providers, races a hedged backup request on a pre-built fresh-socket
/// client if Attempt 1 exceeds the hedge threshold (or immediately on stale-socket/5xx
/// failure) so tail spikes are cut well below 2.0s.
pub async fn transcribe<C, F>(
    samples: impl Into<Arc<[f32]>>,
    sample_rate: u32,
    config: &Config,
    clients: &C,
    on_retry: F,
) -> Result<TranscribeResult>
where
    C: ClientPair,
    F: Fn(&str),
{
    transcribe_with_prompt(samples, sample_rate, config, clients, None, on_retry).await
}

/// Same as `transcribe`, with an optional Whisper `prompt` for seamless chunked continuity.
pub async fn transcribe_with_prompt<C, F>(
    samples: impl Into<Arc<[f32]>>,
    sample_rate: u32,
    config: &Config,
    clients: &C,
    prompt: Option<&str>,
    on_retry: F,
) -> Result<TranscribeResult>
where
    C: ClientPair,
    F: Fn(&str),
{
    let samples: Arc<[f32]> = samples.into();
    let clip_secs = samples.len() as f32 / sample_rate.max(1) as f32;
    let t_release = Instant::now();
    let deadline = t_release + cloud_deadline_for(clip_secs);
    transcribe_with_prompt_budget(
        samples,
        sample_rate,
        config,
        clients,
        prompt,
        t_release,
        deadline,
        true,
        on_retry,
    )
    .await
}

/// Per-attempt cloud timeout for a total budget: half the budget (so the hedge and a
/// final retry still fit), never below `CLOUD_ATTEMPT_TIMEOUT`, never above the budget.
fn cloud_attempt_timeout(total_budget: Duration) -> Duration {
    (total_budget / 2).max(CLOUD_ATTEMPT_TIMEOUT).min(total_budget)
}

/// Shared cloud deadline for a single-shot clip: 24s up to 15s of audio, then +400ms
/// per extra second (longer uploads + inference), capped at 60s.
fn cloud_deadline_for(clip_secs: f32) -> Duration {
    let extra_ms = ((clip_secs - 15.0).max(0.0) * 400.0) as u64;
    (CLOUD_SHARED_DEADLINE + Duration::from_millis(extra_ms)).min(MAX_CLOUD_SHARED_DEADLINE)
}

#[allow(clippy::too_many_arguments)]
async fn transcribe_with_prompt_budget<C, F>(
    samples: impl Into<Arc<[f32]>>,
    sample_rate: u32,
    config: &Config,
    clients: &C,
    prompt: Option<&str>,
    t_release: Instant,
    cloud_deadline: Instant,
    allow_final_retry: bool,
    on_retry: F,
) -> Result<TranscribeResult>
where
    C: ClientPair,
    F: Fn(&str),
{
    let samples: Arc<[f32]> = samples.into();
    if samples.is_empty() {
        return Ok(TranscribeResult {
            text: String::new(),
            encode_ms: 0,
            http_ms: 0,
            payload_bytes: 0,
            retried: false,
            hedged: false,
            chunks_used: 0,
            trimmed_secs: 0.0,
            partial_warning: None,
        });
    }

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

    // Groq accepts IMA-ADPCM WAV (4:1 smaller than PCM16, ~2x faster end-to-end).
    // Local whisper-server and custom/OpenAI endpoints get standard PCM16 WAV for
    // broadest compatibility.
    let use_adpcm = config.whisper_provider == WhisperProvider::Groq
        && config.whisper_url_override.is_empty();
    // For cloud calls, cover `spawn_blocking` encoding inside the shared release-time deadline
    // so blocking-pool contention can never push post-release latency past `cloud_deadline`.
    let encoded = if is_local || is_loopback {
        encode_audio_off_reactor(samples, sample_rate, use_adpcm).await?
    } else {
        tokio::time::timeout_at(
            tokio::time::Instant::from_std(cloud_deadline),
            encode_audio_off_reactor(samples, sample_rate, use_adpcm),
        )
        .await
        .map_err(|_| anyhow::anyhow!("Whisper request exceeded shared deadline during encode"))??
    };
    let payload_bytes = encoded.wav.len();
    let trimmed_secs = encoded.trimmed_secs;
    let encode_ms = encoded.encode_ms;

    let t_http = Instant::now();
    if is_local || is_loopback {
        let req_client = if is_loopback {
            local_http_client()
        } else {
            clients.primary_client()
        };
        let first_timeout = Duration::from_secs_f32((trimmed_secs * 2.0 + 15.0).clamp(15.0, 60.0));
        let retry_timeout = Duration::from_secs_f32((trimmed_secs * 2.5 + 20.0).clamp(20.0, 60.0));

        match post_audio(
            req_client,
            &url,
            &encoded.wav,
            &model,
            &api_key,
            prompt,
            first_timeout,
        )
        .await
        {
            Ok(text) => Ok(TranscribeResult {
                text,
                encode_ms,
                http_ms: t_http.elapsed().as_millis() as u64,
                payload_bytes,
                retried: false,
                hedged: false,
                chunks_used: 1,
                trimmed_secs,
                partial_warning: None,
            }),
            Err(first_err) if first_err.retryable => {
                if let Some(ra_ms) = first_err.retry_after_ms {
                    if ra_ms > MAX_RETRY_AFTER_MS {
                        anyhow::bail!(
                            "Rate limited - wait {}s ({})",
                            ra_ms.saturating_add(999) / 1000,
                            first_err.message
                        );
                    }
                }
                on_retry(&first_err.message);
                if let Some(ra_ms) = first_err.retry_after_ms {
                    if ra_ms > 0 {
                        tokio::time::sleep(Duration::from_millis(ra_ms)).await;
                    }
                }
                let retry_client = if is_loopback {
                    local_http_client()
                } else {
                    clients.hedge_client()
                };
                match post_audio(
                    retry_client,
                    &url,
                    &encoded.wav,
                    &model,
                    &api_key,
                    prompt,
                    retry_timeout,
                )
                .await
                {
                    Ok(text) => Ok(TranscribeResult {
                        text,
                        encode_ms,
                        http_ms: t_http.elapsed().as_millis() as u64,
                        payload_bytes,
                        retried: true,
                        hedged: false,
                        chunks_used: 1,
                        trimmed_secs,
                        partial_warning: None,
                    }),
                    Err(second_err) => anyhow::bail!("{}", second_err.message),
                }
            }
            Err(err) => anyhow::bail!("{}", err.message),
        }
    } else {
        // Cloud Whisper: speculative hedged request aligned to release-time wall-clock `t_release`,
        // bounded by `cloud_deadline` with a budget-scaled per-attempt timeout and 429 backoff.
        let primary = clients.primary_client();
        let hedge = clients.hedge_client();
        let encode_elapsed_ms = t_release.elapsed().as_millis() as u64;
        let base_hedge_ms: u64 = if trimmed_secs <= 15.0 { 1_500 } else { 2_000 };
        let hedge_after = Duration::from_millis(
            base_hedge_ms.saturating_sub(encode_elapsed_ms).max(150),
        );

        let rem = cloud_deadline.saturating_duration_since(Instant::now());
        if rem < Duration::from_millis(100) {
            anyhow::bail!("Whisper request exceeded deadline before send");
        }
        let attempt_timeout =
            cloud_attempt_timeout(cloud_deadline.saturating_duration_since(t_release));

        let (text, retried, hedged) = tokio::time::timeout_at(
            tokio::time::Instant::from_std(cloud_deadline),
            post_audio_hedged_cloud(
                primary,
                hedge,
                &url,
                &encoded.wav,
                &model,
                &api_key,
                prompt,
                hedge_after,
                attempt_timeout,
                attempt_timeout,
                cloud_deadline,
                allow_final_retry,
                &on_retry,
            ),
        )
        .await
        .map_err(|_| anyhow::anyhow!("Whisper request exceeded shared deadline"))??;

        Ok(TranscribeResult {
            text,
            encode_ms,
            http_ms: t_http.elapsed().as_millis() as u64,
            payload_bytes,
            retried,
            hedged,
            chunks_used: 1,
            trimmed_secs,
            partial_warning: None,
        })
    }
}

#[allow(clippy::too_many_arguments)]
async fn handle_cloud_429<F>(
    err: PostError,
    client: &reqwest::Client,
    url: &str,
    wav: &[u8],
    model: &str,
    api_key: &str,
    prompt: Option<&str>,
    attempt_cap: Duration,
    deadline: Instant,
    on_retry: &F,
) -> Result<(String, bool, bool)>
where
    F: Fn(&str),
{
    record_whisper_429_backoff(err.retry_after_ms);
    match err.retry_after_ms {
        Some(ra_ms) if ra_ms <= MAX_CLOUD_429_RETRY_AFTER_MS => {
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem <= Duration::from_millis(ra_ms.saturating_add(500)) {
                anyhow::bail!("Rate limited ({})", err.message);
            }
            on_retry(&err.message);
            if ra_ms > 0 {
                tokio::time::sleep(Duration::from_millis(ra_ms)).await;
            }
            let after_wait_rem = deadline.saturating_duration_since(Instant::now());
            if after_wait_rem < Duration::from_millis(250) {
                anyhow::bail!("Rate limited ({})", err.message);
            }
            match post_audio(
                client,
                url,
                wav,
                model,
                api_key,
                prompt,
                attempt_cap.min(after_wait_rem),
            )
            .await
            {
                Ok(text) => Ok((text, true, false)),
                Err(err2) => {
                    if err2.status_code == Some(429) {
                        record_whisper_429_backoff(err2.retry_after_ms);
                    }
                    anyhow::bail!("{}", err2.message)
                }
            }
        }
        Some(ra_ms) => {
            anyhow::bail!(
                "Rate limited - wait {}s ({})",
                ra_ms.saturating_add(999) / 1000,
                err.message
            );
        }
        None => {
            anyhow::bail!("Rate limited ({})", err.message);
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn post_audio_hedged_cloud<F>(
    primary: &reqwest::Client,
    hedge: &reqwest::Client,
    url: &str,
    wav: &[u8],
    model: &str,
    api_key: &str,
    prompt: Option<&str>,
    hedge_after: Duration,
    first_timeout: Duration,
    hedge_timeout: Duration,
    deadline: Instant,
    allow_final_retry: bool,
    on_retry: &F,
) -> Result<(String, bool, bool)>
where
    F: Fn(&str),
{
    let initial_rem = deadline.saturating_duration_since(Instant::now());
    if initial_rem < Duration::from_millis(100) {
        anyhow::bail!("Whisper request deadline exhausted");
    }

    let primary_timeout = first_timeout.min(initial_rem);

    // While 429 backoff is active, suppress speculative hedging completely (single attempt only).
    if is_whisper_backoff_active() {
        return match post_audio(primary, url, wav, model, api_key, prompt, primary_timeout).await {
            Ok(text) => Ok((text, false, false)),
            Err(err1) if err1.status_code == Some(429) => {
                handle_cloud_429(
                    err1,
                    hedge,
                    url,
                    wav,
                    model,
                    api_key,
                    prompt,
                    hedge_timeout,
                    deadline,
                    on_retry,
                )
                .await
            }
            Err(err1) if !err1.retryable => anyhow::bail!("{}", err1.message),
            Err(err1) => {
                let rem = deadline.saturating_duration_since(Instant::now());
                if rem < Duration::from_millis(300) {
                    anyhow::bail!("{}", err1.message);
                }
                on_retry(&err1.message);
                match post_audio(
                    hedge,
                    url,
                    wav,
                    model,
                    api_key,
                    prompt,
                    hedge_timeout.min(rem),
                )
                .await
                {
                    Ok(text) => Ok((text, true, false)),
                    Err(err2) => {
                        if err2.status_code == Some(429) {
                            record_whisper_429_backoff(err2.retry_after_ms);
                        }
                        anyhow::bail!("{}", err2.message)
                    }
                }
            }
        };
    }

    enum HedgedPhaseOutcome {
        Done(Result<(String, bool, bool)>),
        RateLimited(PostError),
        /// Primary and hedge both failed with retryable non-429 errors.
        BothFailed { err: PostError, hedged: bool },
    }

    fn after_second_failure(err: PostError, hedged: bool) -> HedgedPhaseOutcome {
        if err.retryable {
            HedgedPhaseOutcome::BothFailed { err, hedged }
        } else {
            HedgedPhaseOutcome::Done(Err(anyhow::anyhow!("{}", err.message)))
        }
    }

    // Scope owns both `primary_fut` and `hedge_fut` so the losing future (and its upload socket)
    // is explicitly dropped BEFORE `handle_cloud_429` ever sleeps or launches a retry.
    let outcome = {
        let mut primary_fut = Box::pin(post_audio(
            primary,
            url,
            wav,
            model,
            api_key,
            prompt,
            primary_timeout,
        ));
        let hedge_timer = tokio::time::sleep(hedge_after);
        tokio::pin!(hedge_timer);

        tokio::select! {
            res1 = &mut primary_fut => {
                drop(primary_fut);
                match res1 {
                    Ok(text) => HedgedPhaseOutcome::Done(Ok((text, false, false))),
                    Err(err1) if err1.status_code == Some(429) => {
                        HedgedPhaseOutcome::RateLimited(err1)
                    }
                    Err(err1) if !err1.retryable => {
                        HedgedPhaseOutcome::Done(Err(anyhow::anyhow!("{}", err1.message)))
                    }
                    Err(err1) => {
                        // Stale socket / connection reset / 5xx: launch Attempt 2 immediately if budget allows.
                        let rem = deadline.saturating_duration_since(Instant::now());
                        if rem < Duration::from_millis(300) {
                            HedgedPhaseOutcome::Done(Err(anyhow::anyhow!("{}", err1.message)))
                        } else {
                            on_retry(&err1.message);
                            match post_audio(
                                hedge,
                                url,
                                wav,
                                model,
                                api_key,
                                prompt,
                                hedge_timeout.min(rem),
                            )
                            .await
                            {
                                Ok(text) => HedgedPhaseOutcome::Done(Ok((text, true, false))),
                                Err(err2) if err2.status_code == Some(429) => {
                                    record_whisper_429_backoff(err2.retry_after_ms);
                                    HedgedPhaseOutcome::Done(Err(anyhow::anyhow!("{}", err2.message)))
                                }
                                Err(err2) => after_second_failure(err2, false),
                            }
                        }
                    }
                }
            }
            _ = &mut hedge_timer => {
                let rem = deadline.saturating_duration_since(Instant::now());
                if is_whisper_backoff_active() || rem < Duration::from_millis(300) {
                    match primary_fut.await {
                        Ok(text) => HedgedPhaseOutcome::Done(Ok((text, false, false))),
                        Err(err1) if err1.status_code == Some(429) => {
                            HedgedPhaseOutcome::RateLimited(err1)
                        }
                        Err(err1) => {
                            HedgedPhaseOutcome::Done(Err(anyhow::anyhow!("{}", err1.message)))
                        }
                    }
                } else {
                    on_retry("slow response - hedging on fresh connection");
                    let mut hedge_fut = Box::pin(post_audio(
                        hedge,
                        url,
                        wav,
                        model,
                        api_key,
                        prompt,
                        hedge_timeout.min(rem),
                    ));

                    tokio::select! {
                        res1 = &mut primary_fut => {
                            match res1 {
                                Ok(text) => {
                                    drop(hedge_fut);
                                    HedgedPhaseOutcome::Done(Ok((text, false, true)))
                                }
                                // Drop the losing in-flight hedge future immediately BEFORE 429 retry!
                                Err(err1) if err1.status_code == Some(429) => {
                                    drop(hedge_fut);
                                    HedgedPhaseOutcome::RateLimited(err1)
                                }
                                Err(err1) if !err1.retryable => {
                                    drop(hedge_fut);
                                    HedgedPhaseOutcome::Done(Err(anyhow::anyhow!("{}", err1.message)))
                                }
                                Err(_) => {
                                    drop(primary_fut);
                                    match hedge_fut.await {
                                        Ok(text) => HedgedPhaseOutcome::Done(Ok((text, true, true))),
                                        Err(err2) if err2.status_code == Some(429) => {
                                            HedgedPhaseOutcome::RateLimited(err2)
                                        }
                                        Err(err2) => after_second_failure(err2, true),
                                    }
                                }
                            }
                        }
                        res2 = &mut hedge_fut => {
                            match res2 {
                                Ok(text) => {
                                    drop(primary_fut);
                                    HedgedPhaseOutcome::Done(Ok((text, true, true)))
                                }
                                // Drop the losing in-flight primary future immediately BEFORE 429 retry!
                                Err(err2) if err2.status_code == Some(429) => {
                                    drop(primary_fut);
                                    HedgedPhaseOutcome::RateLimited(err2)
                                }
                                Err(err2) if !err2.retryable => {
                                    drop(primary_fut);
                                    HedgedPhaseOutcome::Done(Err(anyhow::anyhow!("{}", err2.message)))
                                }
                                Err(_) => {
                                    drop(hedge_fut);
                                    match primary_fut.await {
                                        Ok(text) => HedgedPhaseOutcome::Done(Ok((text, false, true))),
                                        Err(err1) if err1.status_code == Some(429) => {
                                            HedgedPhaseOutcome::RateLimited(err1)
                                        }
                                        Err(err1) => after_second_failure(err1, true),
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    };

    match outcome {
        HedgedPhaseOutcome::Done(res) => res,
        HedgedPhaseOutcome::RateLimited(err) => {
            handle_cloud_429(
                err,
                hedge,
                url,
                wav,
                model,
                api_key,
                prompt,
                hedge_timeout,
                deadline,
                on_retry,
            )
            .await
        }
        HedgedPhaseOutcome::BothFailed { err, hedged } => {
            // Both futures (and their sockets) were dropped with the scope above, so this
            // final attempt runs alone on a brand-new connection after a brief backoff.
            let rem = deadline.saturating_duration_since(Instant::now());
            if !allow_final_retry
                || is_whisper_backoff_active()
                || rem < FINAL_RETRY_MIN_REMAINING + FINAL_RETRY_BACKOFF
            {
                anyhow::bail!("{}", err.message);
            }
            tokio::time::sleep(FINAL_RETRY_BACKOFF).await;
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem < FINAL_RETRY_MIN_REMAINING || is_whisper_backoff_active() {
                anyhow::bail!("{}", err.message);
            }
            on_retry(&err.message);
            match post_audio(hedge, url, wav, model, api_key, prompt, hedge_timeout.min(rem)).await {
                Ok(text) => Ok((text, true, hedged)),
                Err(err3) => {
                    if err3.status_code == Some(429) {
                        record_whisper_429_backoff(err3.retry_after_ms);
                    }
                    anyhow::bail!("{}", err3.message)
                }
            }
        }
    }
}

// ── Background Streaming Chunk Engine (for 12s–120s+ cloud dictations) ───────

struct ChunkJob {
    chunk_idx: usize,
    start_sample: usize,
    audio_start: usize,
    end_sample: usize,
    has_leading_overlap: bool,
    samples: Vec<f32>,
}

struct ChunkOutcome {
    chunk_idx: usize,
    start_sample: usize,
    audio_start: usize,
    end_sample: usize,
    has_leading_overlap: bool,
    result: Result<TranscribeResult>,
}

/// Slice `[logical_start..end]` with `CHUNK_OVERLAP_MS` (300ms) of acoustic context
/// prepended whenever `logical_start > 0`, clamped cleanly to valid slice bounds.
/// Returns `(audio_start, has_leading_overlap, samples)`.
fn slice_with_overlap(
    all_samples: &[f32],
    logical_start: usize,
    end: usize,
    sample_rate: u32,
) -> (usize, bool, Vec<f32>) {
    let clamped_end = end.min(all_samples.len());
    let clamped_start = logical_start.min(clamped_end);
    let overlap = if clamped_start > 0 {
        ((sample_rate as usize) * CHUNK_OVERLAP_MS) / 1000
    } else {
        0
    };
    let audio_start = clamped_start.saturating_sub(overlap);
    let has_leading_overlap = audio_start < clamped_start;
    (
        audio_start,
        has_leading_overlap,
        all_samples[audio_start..clamped_end].to_vec(),
    )
}

struct PreparedTail {
    start_sample: usize,
    audio_start: usize,
    end_sample: usize,
    has_leading_overlap: bool,
    samples: Vec<f32>,
}

/// Prepare the remaining tail after `dispatched_end` for transcription, preserving exact
/// sample coordinates and overlap metadata so assembly only deduplicates contiguous overlapping spans.
fn prepare_tail_span(
    all_samples: &[f32],
    dispatched_end: usize,
    sample_rate: u32,
) -> Option<PreparedTail> {
    if sample_rate == 0 {
        return None;
    }
    let tail_start = dispatched_end.min(all_samples.len());
    let tail_slice = &all_samples[tail_start..];
    let tail_secs = tail_slice.len() as f32 / sample_rate as f32;
    if tail_secs < 0.10 || is_silent_tail(tail_slice, sample_rate) {
        return None;
    }
    let (audio_start, has_leading_overlap, samples) =
        slice_with_overlap(all_samples, tail_start, all_samples.len(), sample_rate);
    Some(PreparedTail {
        start_sample: tail_start,
        audio_start,
        end_sample: all_samples.len(),
        has_leading_overlap,
        samples,
    })
}

/// Prepare the remaining tail after `dispatched_end` for transcription.
/// NEVER silently discards a spoken tail just because it is `< 350ms`:
/// only skips if `< 100ms` OR its max 20ms frame RMS is below the conservative silence floor.
/// Always prepends 300ms of overlap audio from before `dispatched_end` for full acoustic context.
#[cfg(test)]
fn prepare_tail_samples(
    all_samples: &[f32],
    dispatched_end: usize,
    sample_rate: u32,
) -> Option<Vec<f32>> {
    prepare_tail_span(all_samples, dispatched_end, sample_rate).map(|t| t.samples)
}

/// Incremental background chunk transcription session driven during active recording.
/// - Clips under 12s dispatch 0 chunks and fall straight through to single-shot `transcribe()`.
/// - Clips >= 12s slice on natural silence pauses (or lowest-RMS 40ms window by 18s) and
///   transcribe chunks sequentially in the background with trailing prompt context so
///   post-release wait is only the final tail (`~300-600ms`), even on 60–120s dictations.
pub struct ChunkSession {
    sample_rate: u32,
    config: Config,
    clients: CloudClients,
    rt_handle: tokio::runtime::Handle,
    enabled: bool,
    dispatched_end: usize,
    chunks_dispatched: usize,
    job_tx: Option<mpsc::UnboundedSender<ChunkJob>>,
    worker_handle: Option<JoinHandle<Vec<ChunkOutcome>>>,
}

impl ChunkSession {
    pub fn new(
        sample_rate: u32,
        config: Config,
        clients: CloudClients,
        rt_handle: tokio::runtime::Handle,
    ) -> Self {
        let enabled = is_cloud_whisper(&config) && sample_rate > 0;
        Self {
            sample_rate,
            config,
            clients,
            rt_handle,
            enabled,
            dispatched_end: 0,
            chunks_dispatched: 0,
            job_tx: None,
            worker_handle: None,
        }
    }

    pub fn chunks_dispatched(&self) -> usize {
        self.chunks_dispatched
    }

    /// Inspect accumulated recording samples and dispatch a background transcription chunk
    /// once un-dispatched speech reaches >= 12s (cutting at a natural pause or by 18s).
    pub fn maybe_extract_chunk(&mut self, all_samples: &[f32], pre_roll_len: usize) {
        if !self.enabled || self.sample_rate == 0 {
            return;
        }
        let sr = self.sample_rate as usize;
        let min_chunk = 12 * sr;
        let max_chunk = 18 * sr;

        // Keep short clips (< 12s of post-pre-roll speech) 100% single-shot.
        if self.dispatched_end == 0
            && all_samples.len().saturating_sub(pre_roll_len) < min_chunk
        {
            return;
        }

        let undispatched = all_samples.len().saturating_sub(self.dispatched_end);
        if undispatched < min_chunk {
            return;
        }

        let force_cut = undispatched >= max_chunk;
        let Some(split_idx) = find_chunk_split_point(
            all_samples,
            self.sample_rate,
            self.dispatched_end,
            force_cut,
        ) else {
            return;
        };

        if split_idx <= self.dispatched_end || split_idx > all_samples.len() {
            return;
        }

        let chunk_idx = self.chunks_dispatched;
        let start_sample = self.dispatched_end;
        let (audio_start, has_leading_overlap, chunk_samples) =
            slice_with_overlap(all_samples, start_sample, split_idx, self.sample_rate);
        let job = ChunkJob {
            chunk_idx,
            start_sample,
            audio_start,
            end_sample: split_idx,
            has_leading_overlap,
            samples: chunk_samples,
        };
        self.dispatched_end = split_idx;
        self.chunks_dispatched += 1;

        if self.job_tx.is_none() {
            let (tx, mut rx) = mpsc::unbounded_channel::<ChunkJob>();
            let sr_worker = self.sample_rate;
            let cfg_worker = self.config.clone();
            let clients_worker = self.clients.clone();

            let handle = self.rt_handle.spawn(async move {
                let mut prompt_tail = String::new();
                let mut last_text_span: Option<(usize, usize)> = None;
                let mut outcomes = Vec::new();
                while let Some(job) = rx.recv().await {
                    let prompt_arg = (!prompt_tail.is_empty()).then_some(prompt_tail.as_str());
                    let now = Instant::now();
                    let res = transcribe_with_prompt_budget(
                        job.samples,
                        sr_worker,
                        &cfg_worker,
                        &clients_worker,
                        prompt_arg,
                        now,
                        now + CHUNK_BG_DEADLINE,
                        false,
                        |_| {},
                    )
                    .await;
                    if let Ok(ref tr) = res {
                        if !tr.text.is_empty() {
                            prompt_tail = join_chunk_text(
                                &prompt_tail,
                                &tr.text,
                                last_text_span,
                                job.chunk_idx,
                                job.start_sample,
                                job.has_leading_overlap,
                            );
                            prompt_tail = tail_prompt(&prompt_tail, 140);
                            last_text_span = Some((job.chunk_idx, job.end_sample));
                        }
                    }
                    outcomes.push(ChunkOutcome {
                        chunk_idx: job.chunk_idx,
                        start_sample: job.start_sample,
                        audio_start: job.audio_start,
                        end_sample: job.end_sample,
                        has_leading_overlap: job.has_leading_overlap,
                        result: res,
                    });
                }
                outcomes
            });
            self.job_tx = Some(tx);
            self.worker_handle = Some(handle);
        }

        if let Some(ref tx) = self.job_tx {
            let _ = tx.send(job);
        }
    }

    /// Finish the recording session.
    /// - If 0 chunks were dispatched, runs normal single-shot `transcribe()` with shared release-time budget.
    /// - If >= 1 chunks were dispatched, transcribes any non-silent tail (`>= 100ms`, with 300ms
    ///   pre-boundary overlap) IN PARALLEL with awaiting the background chunk worker (`tokio::join!`),
    ///   recovers failed chunks AND a fast-failing tail within the shared recovery budget,
    ///   deduplicates overlap boundary words, and preserves completed chunks if any span still
    ///   cannot be recovered. Total post-release wait never exceeds `CLOUD_SHARED_DEADLINE`;
    ///   a stuck worker aborts with `Err` so the caller can fall back or save the audio.
    pub async fn finalize<F>(
        mut self,
        all_samples: impl Into<Arc<[f32]>>,
        on_retry: F,
    ) -> Result<TranscribeResult>
    where
        F: Fn(&str),
    {
        let all_samples: Arc<[f32]> = all_samples.into();
        if self.chunks_dispatched == 0 {
            return transcribe_with_prompt(
                all_samples,
                self.sample_rate,
                &self.config,
                &self.clients,
                None,
                on_retry,
            )
            .await;
        }
        let t_post_release = Instant::now();

        // Close job channel so the background worker exits as soon as its in-flight chunk finishes.
        drop(self.job_tx.take());
        let worker_handle = self.worker_handle.take();

        let tail_chunk_idx = self.chunks_dispatched;
        let tail_span = prepare_tail_span(&all_samples, self.dispatched_end, self.sample_rate);

        let sr = self.sample_rate;
        let cfg = &self.config;
        let clients = &self.clients;

        // Ok(None) = worker panicked; Err = worker still busy after the bounded wait.
        let worker_fut = async move {
            let Some(mut handle) = worker_handle else {
                return Ok(Some(Vec::new()));
            };
            match tokio::time::timeout(CHUNK_FINALIZE_WORKER_WAIT, &mut handle).await {
                Ok(joined) => Ok(joined.ok()),
                Err(_) => {
                    handle.abort();
                    Err(anyhow::anyhow!("Whisper chunk worker timed out"))
                }
            }
        };
        let tail_fut = async {
            let t = tail_span?;
            let tail_started = Instant::now();
            let res = transcribe_with_prompt_budget(
                t.samples,
                sr,
                cfg,
                clients,
                None,
                t_post_release,
                t_post_release + CHUNK_TAIL_DEADLINE,
                false,
                &on_retry,
            )
            .await;
            // A tail that already burned its whole primary + hedge budget is not re-requested.
            let exhausted =
                res.is_err() && tail_started.elapsed() >= Duration::from_millis(9_500);
            let outcome = ChunkOutcome {
                chunk_idx: tail_chunk_idx,
                start_sample: t.start_sample,
                audio_start: t.audio_start,
                end_sample: t.end_sample,
                has_leading_overlap: t.has_leading_overlap,
                result: res,
            };
            Some((outcome, exhausted))
        };

        let (worker_res, tail) = tokio::join!(worker_fut, tail_fut);

        let Some(outcomes) = worker_res? else {
            // Worker panicked unexpectedly: recover via full single-shot transcription.
            return transcribe(Arc::clone(&all_samples), sr, cfg, clients, on_retry).await;
        };
        let tail_exhausted = tail.as_ref().is_some_and(|(_, exhausted)| *exhausted);

        assemble_chunk_outcomes(
            outcomes,
            tail.map(|(outcome, _)| outcome),
            tail_exhausted,
            &all_samples,
            sr,
            cfg,
            clients,
            t_post_release,
            &on_retry,
        )
        .await
    }
}

/// Re-transcribe a failed span (background chunk or tail) straight from `all_samples`
/// within the shared `recovery_deadline`, using the completed preceding text as prompt.
/// Returns the original error when the span is unavailable or the budget is exhausted.
#[allow(clippy::too_many_arguments)]
async fn recover_failed_span<F>(
    span: std::ops::Range<usize>,
    err: anyhow::Error,
    all_samples: &[f32],
    sr: u32,
    cfg: &Config,
    clients: &CloudClients,
    prompt_tail: &str,
    recovery_deadline: Instant,
    on_retry: &F,
) -> Result<TranscribeResult>
where
    F: Fn(&str),
{
    let start = span.start.min(all_samples.len());
    let end = span.end.min(all_samples.len());
    let rem = recovery_deadline.saturating_duration_since(Instant::now());
    if end <= start || rem < Duration::from_millis(250) {
        eprintln!("[phonix/whisper] Span recovery skipped (preserving completed chunks): {err}");
        return Err(err);
    }
    let prompt_arg = (!prompt_tail.is_empty()).then_some(prompt_tail);
    transcribe_with_prompt_budget(
        &all_samples[start..end],
        sr,
        cfg,
        clients,
        prompt_arg,
        Instant::now(),
        recovery_deadline,
        false,
        on_retry,
    )
    .await
    .inspect_err(|e| {
        eprintln!("[phonix/whisper] Span recovery failed (preserving completed chunks): {e}");
    })
}

/// Join background chunk outcomes and the tail (in order) into one transcript.
/// Failed spans are recovered once via `recover_failed_span` (except a tail that already
/// exhausted its full budget); anything still missing sets `partial_warning` while every
/// completed span is preserved. Recovery never runs past `t_post_release + CLOUD_SHARED_DEADLINE`.
#[allow(clippy::too_many_arguments)]
async fn assemble_chunk_outcomes<F>(
    outcomes: Vec<ChunkOutcome>,
    tail_outcome: Option<ChunkOutcome>,
    tail_exhausted: bool,
    all_samples: &[f32],
    sr: u32,
    cfg: &Config,
    clients: &CloudClients,
    t_post_release: Instant,
    on_retry: &F,
) -> Result<TranscribeResult>
where
    F: Fn(&str),
{
    let mut combined_text = String::new();
    let mut total_bytes: usize = 0;
    let mut total_trimmed_secs: f32 = 0.0;
    let mut any_retried = false;
    let mut any_hedged = false;
    let mut chunks_used: usize = 0;
    let mut prompt_tail = String::new();
    let mut last_text_span: Option<(usize, usize)> = None;
    let mut first_err: Option<anyhow::Error> = None;
    let mut tail_encode_ms: u64 = 0;

    let recovery_deadline =
        (Instant::now() + CHUNK_RECOVERY_BUDGET).min(t_post_release + CLOUD_SHARED_DEADLINE);
    let n_chunks = outcomes.len();

    for (i, outcome) in outcomes.into_iter().chain(tail_outcome).enumerate() {
        let result = match outcome.result {
            Ok(tr) => Ok(tr),
            Err(err) if i >= n_chunks && tail_exhausted => {
                eprintln!("[phonix/whisper] Tail exhausted its budget; not re-requesting: {err}");
                Err(err)
            }
            Err(err) => recover_failed_span(
                outcome.audio_start..outcome.end_sample,
                err,
                all_samples,
                sr,
                cfg,
                clients,
                &prompt_tail,
                recovery_deadline,
                on_retry,
            )
            .await
            .map(|mut tr| {
                tr.retried = true;
                tr
            }),
        };
        match result {
            Ok(tr) => {
                if i >= n_chunks {
                    tail_encode_ms = tr.encode_ms;
                }
                total_bytes += tr.payload_bytes;
                total_trimmed_secs += tr.trimmed_secs;
                any_retried |= tr.retried;
                any_hedged |= tr.hedged;
                chunks_used += 1;
                if !tr.text.is_empty() {
                    combined_text = join_chunk_text(
                        &combined_text,
                        &tr.text,
                        last_text_span,
                        outcome.chunk_idx,
                        outcome.start_sample,
                        outcome.has_leading_overlap,
                    );
                    prompt_tail = tail_prompt(&combined_text, 140);
                    last_text_span = Some((outcome.chunk_idx, outcome.end_sample));
                }
            }
            Err(e) => {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
    }

    // Only return Err if ZERO text was transcribed across all spans!
    if combined_text.is_empty() {
        if let Some(err) = first_err {
            return Err(err);
        }
    }

    let partial_warning = first_err
        .is_some()
        .then(|| "Partial transcript - some audio could not be transcribed".to_string());

    Ok(TranscribeResult {
        text: combined_text,
        encode_ms: tail_encode_ms,
        http_ms: t_post_release.elapsed().as_millis() as u64,
        payload_bytes: total_bytes,
        retried: any_retried,
        hedged: any_hedged,
        chunks_used,
        trimmed_secs: total_trimmed_secs,
        partial_warning,
    })
}

/// Find a clean chunk boundary in `samples` after `dispatched_end`:
/// 1. Scans the last 2s for a natural silence pause (`>= 200ms` of low-RMS 20ms frames)
///    and returns the midpoint of that pause.
/// 2. If `force_cut` is true (e.g. `>= 18s` un-dispatched) and no 200ms pause was found,
///    scans the last 1.5s for the lowest-RMS 40ms window and cuts at its midpoint.
fn find_chunk_split_point(
    samples: &[f32],
    sample_rate: u32,
    dispatched_end: usize,
    force_cut: bool,
) -> Option<usize> {
    let sr = sample_rate as usize;
    if sr == 0 || samples.len() <= dispatched_end {
        return None;
    }

    let frame_len = (sr / 50).max(1); // 20ms
    let scan_end = samples.len();
    let min_cut = (dispatched_end + 8 * sr).min(scan_end);
    let scan_start = scan_end.saturating_sub(2 * sr).max(min_cut);
    if scan_end <= scan_start + frame_len {
        return None;
    }

    // Estimate ambient noise floor conservatively from the quietest 20% of 20ms frames
    // across the current un-dispatched span.
    let span = &samples[dispatched_end..scan_end];
    let span_frames = (span.len() + frame_len - 1) / frame_len;
    let mut all_rms: Vec<f32> = (0..span_frames)
        .map(|i| {
            let s = i * frame_len;
            let e = (s + frame_len).min(span.len());
            frame_rms(&span[s..e])
        })
        .collect();
    all_rms.sort_by(|a, b| a.total_cmp(b));
    let p10_idx = (all_rms.len() / 10).min(all_rms.len().saturating_sub(1));
    let noise_floor = all_rms[p10_idx].clamp(0.0003, 0.008);
    let pause_threshold = (noise_floor * 2.2).max(0.0012);

    // Search the last 2s for a contiguous run of >= 10 frames (200ms) below pause_threshold.
    let scan_slice = &samples[scan_start..scan_end];
    let num_scan_frames = scan_slice.len() / frame_len;
    const MIN_PAUSE_FRAMES: usize = 10; // 200ms

    let mut best_pause: Option<(usize, usize)> = None; // (run_start_frame, run_len)
    let mut cur_start: Option<usize> = None;
    let mut cur_len: usize = 0;

    for i in 0..num_scan_frames {
        let s = i * frame_len;
        let rms = frame_rms(&scan_slice[s..s + frame_len]);
        if rms < pause_threshold {
            if cur_start.is_none() {
                cur_start = Some(i);
                cur_len = 1;
            } else {
                cur_len += 1;
            }
        } else {
            if let Some(st) = cur_start.take() {
                if cur_len >= MIN_PAUSE_FRAMES
                    && best_pause.map_or(true, |(_, bl)| cur_len >= bl)
                {
                    best_pause = Some((st, cur_len));
                }
            }
            cur_len = 0;
        }
    }
    if let Some(st) = cur_start {
        if cur_len >= MIN_PAUSE_FRAMES && best_pause.map_or(true, |(_, bl)| cur_len >= bl) {
            best_pause = Some((st, cur_len));
        }
    }

    if let Some((st, len)) = best_pause {
        let mid_offset = st * frame_len + (len * frame_len) / 2;
        return Some((scan_start + mid_offset).min(scan_end));
    }

    if !force_cut {
        return None;
    }

    // Forced cut fallback at 18s: pick the lowest-RMS 40ms window in the last 1.5s.
    let win_len = (sr / 25).max(1); // 40ms
    let step = frame_len; // 20ms stride
    let force_start = scan_end.saturating_sub((sr * 3) / 2).max(min_cut);
    if scan_end <= force_start + win_len {
        return Some(scan_end);
    }

    let mut best_pos = force_start + win_len / 2;
    let mut best_rms = f32::INFINITY;
    let mut pos = force_start;
    while pos + win_len <= scan_end {
        let rms = frame_rms(&samples[pos..pos + win_len]);
        if rms < best_rms {
            best_rms = rms;
            best_pos = pos + win_len / 2;
        }
        pos += step;
    }
    Some(best_pos.min(scan_end))
}

fn is_silent_tail(samples: &[f32], sample_rate: u32) -> bool {
    if samples.is_empty() || sample_rate == 0 {
        return true;
    }
    let frame_len = ((sample_rate as usize) / 50).max(1);
    let mut max_rms = 0.0f32;
    for chunk in samples.chunks(frame_len) {
        let rms = frame_rms(chunk);
        if rms > max_rms {
            max_rms = rms;
        }
    }
    max_rms < 0.0004
}

fn tail_prompt(text: &str, max_chars: usize) -> String {
    let trimmed = text.trim();
    let total_chars = trimmed.chars().count();
    if total_chars <= max_chars {
        return trimmed.to_string();
    }
    let skip = total_chars - max_chars;
    let byte_start = trimmed
        .char_indices()
        .nth(skip)
        .map(|(idx, _)| idx)
        .unwrap_or(0);
    let slice = &trimmed[byte_start..];
    // Align forward to the next whitespace boundary if there is one in the first 30 chars.
    if let Some(ws) = slice.find(char::is_whitespace) {
        if ws < 30 && ws + 1 < slice.len() {
            return slice[ws..].trim_start().to_string();
        }
    }
    slice.trim_start().to_string()
}

fn norm_boundary_word(w: &str) -> String {
    w.trim_matches(|c: char| !c.is_alphanumeric())
        .to_ascii_lowercase()
}

fn join_verbatim(prev: &str, next: &str) -> String {
    let prev_t = prev.trim();
    let next_t = next.trim();
    if prev_t.is_empty() {
        next_t.to_string()
    } else if next_t.is_empty() {
        prev_t.to_string()
    } else {
        format!("{prev_t} {next_t}")
    }
}

/// Join two chunk transcripts, applying `join_with_overlap_dedup` ONLY when `next` had
/// leading overlap samples prepended AND is immediately contiguous with `prev` (no failed
/// or missing chunk gap in between). Otherwise joins verbatim so intentional repeats are kept.
fn join_chunk_text(
    prev: &str,
    next: &str,
    prev_span: Option<(usize, usize)>,
    next_chunk_idx: usize,
    next_start_sample: usize,
    next_has_leading_overlap: bool,
) -> String {
    let is_contiguous_overlap = next_has_leading_overlap
        && prev_span.is_some_and(|(prev_idx, prev_end)| {
            next_chunk_idx == prev_idx + 1 && prev_end == next_start_sample
        });
    if is_contiguous_overlap {
        join_with_overlap_dedup(prev, next)
    } else {
        join_verbatim(prev, next)
    }
}

/// Join two contiguous overlapping chunk transcripts while trimming duplicate boundary words
/// caused by the 300ms acoustic overlap window.
/// Requires EITHER a 2–3 word consecutive match OR (for a single-word match) a non-trivial
/// word of `len >= 4` so intentional short repeats (`"No"`, `"yes"`, `"so"`, `"and"`, `"or"`,
/// `"but"`) are never stripped at a boundary.
fn join_with_overlap_dedup(prev: &str, next: &str) -> String {
    let prev_t = prev.trim();
    let next_t = next.trim();
    if prev_t.is_empty() {
        return next_t.to_string();
    }
    if next_t.is_empty() {
        return prev_t.to_string();
    }

    let prev_words: Vec<&str> = prev_t.split_whitespace().collect();
    let next_words: Vec<&str> = next_t.split_whitespace().collect();
    let max_k = 3.min(prev_words.len()).min(next_words.len());

    let mut matched_k = 0usize;
    for k in (1..=max_k).rev() {
        let prev_tail = &prev_words[prev_words.len() - k..];
        let next_head = &next_words[..k];
        if k == 1 {
            let pn = norm_boundary_word(prev_tail[0]);
            let nn = norm_boundary_word(next_head[0]);
            if pn.chars().count() >= 4 && pn == nn {
                matched_k = 1;
                break;
            }
        } else {
            let all_match = prev_tail.iter().zip(next_head.iter()).all(|(pw, nw)| {
                let pn = norm_boundary_word(pw);
                let nn = norm_boundary_word(nw);
                !pn.is_empty() && pn == nn
            });
            if all_match {
                matched_k = k;
                break;
            }
        }
    }

    if matched_k == 0 {
        return format!("{prev_t} {next_t}");
    }
    if matched_k >= next_words.len() {
        return prev_t.to_string();
    }
    format!("{prev_t} {}", next_words[matched_k..].join(" "))
}

#[cfg(test)]
fn join_transcript_parts(parts: &[String]) -> String {
    let mut out = String::new();
    for p in parts {
        out = join_with_overlap_dedup(&out, p);
    }
    out
}

fn frame_rms(frame: &[f32]) -> f32 {
    if frame.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = frame.iter().map(|&s| s * s).sum();
    (sum_sq / frame.len() as f32).sqrt()
}

struct PostError {
    message: String,
    retryable: bool,
    status_code: Option<u16>,
    retry_after_ms: Option<u64>,
}

/// Parse an RFC 9110 `Retry-After` header (either delta-seconds or HTTP-date).
pub(crate) fn parse_retry_after_ms(header: &str) -> Option<u64> {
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

/// Human-readable duration for error strings: "12s" for whole seconds, "4.5s" otherwise.
fn format_secs(d: Duration) -> String {
    if d.subsec_millis() == 0 {
        format!("{}s", d.as_secs())
    } else {
        format!("{:.1}s", d.as_secs_f32())
    }
}

async fn post_audio(
    client: &reqwest::Client,
    url: &str,
    wav: &[u8],
    model: &str,
    api_key: &str,
    prompt: Option<&str>,
    timeout: Duration,
) -> std::result::Result<String, PostError> {
    let file_part = multipart::Part::bytes(wav.to_vec())
        .file_name("audio.wav")
        .mime_str("audio/wav")
        .map_err(|e| PostError {
            message: format!("Failed to prepare audio upload: {e}"),
            retryable: false,
            status_code: None,
            retry_after_ms: None,
        })?;

    let mut form = multipart::Form::new()
        .part("file", file_part)
        .text("model", model.to_string())
        .text("language", "en")
        .text("response_format", "text");

    if let Some(p) = prompt {
        let p_trimmed = p.trim();
        if !p_trimmed.is_empty() {
            form = form.text("prompt", p_trimmed.to_string());
        }
    }

    let mut req = client.post(url).multipart(form).timeout(timeout);
    if !api_key.is_empty() {
        req = req.bearer_auth(api_key);
    }

    let resp = req.send().await.map_err(|e| {
        let msg = if e.is_timeout() {
            format!("Whisper request timed out after {}", format_secs(timeout))
        } else if e.is_connect() {
            format!("Could not connect to Whisper API ({url}): {e}")
        } else {
            format!("Whisper network error: {e}")
        };
        PostError {
            message: msg,
            retryable: true,
            status_code: None,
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
            status_code: Some(code),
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
            status_code: None,
            retry_after_ms: None,
        })?;

    Ok(text.trim().to_string())
}

/// Adaptive noise-floor leading/trailing silence trimmer.
/// Estimates ambient noise floor conservatively from the quietest 20% of 20ms frames
/// (clamped to `[0.0003, 0.008]`), sets active threshold = `(noise_floor * 2.5).max(0.0008)`,
/// retains 350ms lead-in and 250ms tail padding, and falls back to untrimmed if ambiguous.
fn trim_silence(samples: &[f32], sample_rate: u32) -> &[f32] {
    if samples.is_empty() || sample_rate == 0 {
        return samples;
    }

    let frame_len = ((sample_rate as usize) / 50).max(1); // 20ms frames
    let num_frames = (samples.len() + frame_len - 1) / frame_len;
    if num_frames < 5 {
        return samples;
    }

    let frame_rms_vals: Vec<f32> = (0..num_frames)
        .map(|idx| {
            let start = idx * frame_len;
            let end = (start + frame_len).min(samples.len());
            frame_rms(&samples[start..end])
        })
        .collect();

    // Estimate ambient noise floor conservatively from the quietest 20% of 20ms frames
    // (using the median of that quietest 20% = 10th percentile so speech frames don't skew it).
    let mut sorted = frame_rms_vals.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let q20_len = (num_frames / 5).max(1);
    let noise_est = sorted[q20_len / 2];
    let p90_idx = ((num_frames * 9) / 10).min(num_frames.saturating_sub(1));
    let p90_rms = sorted[p90_idx];
    let noise_floor = noise_est.clamp(0.0003, 0.008);

    // Conservative edge protection: if noise floor is high or speech-to-noise ratio is low,
    // fall back to the safe low fixed floor (0.0005) so quiet speech at either edge is NEVER clipped.
    let active_threshold = if noise_floor > 0.005 || p90_rms < noise_floor * 3.0 {
        0.0005
    } else {
        (noise_floor * 2.5).max(0.0008)
    };

    let first = frame_rms_vals.iter().position(|&r| r >= active_threshold);
    let last = frame_rms_vals.iter().rposition(|&r| r >= active_threshold);

    match (first, last) {
        (Some(f), Some(l)) if f <= l => {
            // Ambiguity guard: if the noise floor estimate was elevated (e.g. continuous
            // quiet speech with no silence) and only a brief transient (< 250ms) crossed
            // the threshold, return untrimmed so we never clip out quiet speech.
            let active_samples = (l - f + 1) * frame_len;
            if noise_floor > 0.0015 && active_samples < (sample_rate as usize) / 4 {
                return samples;
            }

            let lead_pad = ((sample_rate as usize) * 40) / 100; // 400ms before first audio
            let tail_pad = ((sample_rate as usize) * 30) / 100; // 300ms after last audio
            let start = (f * frame_len).saturating_sub(lead_pad);
            let end = ((l + 1) * frame_len + tail_pad).min(samples.len());
            &samples[start..end]
        }
        // Ambiguous / uniformly quiet clip: retain the entire recording unmodified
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

/// Downsample to Whisper's 16 kHz (no-op at or below it) for compact on-disk storage.
pub(crate) fn downsample_for_storage(samples: &[f32], from_rate: u32) -> (Vec<f32>, u32) {
    (downsample(samples, from_rate, WHISPER_RATE), from_rate.min(WHISPER_RATE))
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
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&avg_bytes_per_sec.to_le_bytes());
    out.extend_from_slice(&(BLOCK_ALIGN as u16).to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes()); // 4 bits per sample
    out.extend_from_slice(&2u16.to_le_bytes()); // cbSize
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
            samples.push(
                0.0017 * (2.0 * std::f32::consts::PI * 250.0 * i as f32 / sr as f32).sin(),
            );
        }
        samples.extend(vec![0.0f32; sr / 2]); // 0.5s pause
        samples.push(0.95); // loud keyboard click transient
        samples.extend(vec![0.0f32; sr / 2]); // 0.5s pause
        // 0.5s very soft speech after click
        for i in 0..(sr / 2) {
            samples.push(
                0.0017 * (2.0 * std::f32::consts::PI * 300.0 * i as f32 / sr as f32).sin(),
            );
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
        assert!(
            start_idx <= sr,
            "clipped start of leading quiet speech (start_idx={start_idx})"
        );
        assert!(
            end_idx >= sr * 3 + 1,
            "clipped end of trailing quiet speech (end_idx={end_idx})"
        );
    }

    #[test]
    fn test_trim_silence_strips_desktop_mic_ambient_hum() {
        let sr = 16000;
        let mut samples = Vec::with_capacity(sr * 5);
        // 1.5s ambient desktop mic hum (~0.0028 amp -> ~0.0020 RMS)
        for i in 0..(sr * 3 / 2) {
            samples.push(
                0.0028 * (2.0 * std::f32::consts::PI * 60.0 * i as f32 / sr as f32).sin(),
            );
        }
        // 2.0s normal speech (~0.05 amp -> ~0.035 RMS)
        for i in 0..(sr * 2) {
            samples.push(
                0.05 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / sr as f32).sin(),
            );
        }
        // 1.5s trailing ambient desktop mic hum
        for i in 0..(sr * 3 / 2) {
            samples.push(
                0.0028 * (2.0 * std::f32::consts::PI * 60.0 * i as f32 / sr as f32).sin(),
            );
        }

        let trimmed = trim_silence(&samples, sr as u32);
        // Speech is 2.0s + 0.35s lead + 0.25s tail = ~2.6s (well below 5.0s untrimmed)
        assert!(
            trimmed.len() >= (sr * 24) / 10 && trimmed.len() <= (sr * 28) / 10,
            "expected ~2.6s trimmed, got {:.2}s",
            trimmed.len() as f32 / sr as f32
        );
    }

    #[test]
    fn test_trim_silence_continuous_quiet_speech_falls_back_untrimmed() {
        let sr = 16000;
        // 2.0s continuous quiet speech (~0.005 RMS) with zero leading/trailing silence
        let samples: Vec<f32> = (0..(sr * 2))
            .map(|i| 0.007 * (2.0 * std::f32::consts::PI * 240.0 * i as f32 / sr as f32).sin())
            .collect();
        let trimmed = trim_silence(&samples, sr as u32);
        assert_eq!(trimmed.len(), samples.len());
    }

    #[test]
    fn test_trim_silence_low_snr_high_noise_floor_preserves_quiet_edge_speech() {
        let sr = 16000;
        let mut samples = Vec::with_capacity(sr * 3);
        // 1.0s noisy fan (~0.006 RMS) + 1.0s quiet speech (~0.010 RMS, p90 < 3 * noise_floor) + 1.0s fan
        for i in 0..sr {
            samples.push(0.0085 * (2.0 * std::f32::consts::PI * 100.0 * i as f32 / sr as f32).sin());
        }
        for i in 0..sr {
            samples.push(0.014 * (2.0 * std::f32::consts::PI * 240.0 * i as f32 / sr as f32).sin());
        }
        for i in 0..sr {
            samples.push(0.0085 * (2.0 * std::f32::consts::PI * 100.0 * i as f32 / sr as f32).sin());
        }
        // Low SNR must fall back to the safe low fixed floor (0.0005) and NEVER clip speech
        let trimmed = trim_silence(&samples, sr as u32);
        assert_eq!(trimmed.len(), samples.len());
    }

    #[test]
    fn test_join_with_overlap_dedup() {
        assert_eq!(
            join_with_overlap_dedup(
                "We should ship the release today.",
                "Release today and monitor metrics."
            ),
            "We should ship the release today. and monitor metrics."
        );
        assert_eq!(
            join_with_overlap_dedup("Hello, world.", "World! How are you?"),
            "Hello, world. How are you?"
        );
        assert_eq!(
            join_with_overlap_dedup("Take a look at this", "look at this chart"),
            "Take a look at this chart"
        );
        assert_eq!(
            join_with_overlap_dedup("Stop right there.", "There."),
            "Stop right there."
        );
        assert_eq!(
            join_with_overlap_dedup("First sentence.", "Second sentence."),
            "First sentence. Second sentence."
        );

        // Intentional short single-word repeats (< 4 chars) MUST be preserved verbatim
        assert_eq!(
            join_with_overlap_dedup("Did you approve it? No.", "No, do not approve."),
            "Did you approve it? No. No, do not approve."
        );
        assert_eq!(join_with_overlap_dedup("No.", "No."), "No. No.");
        assert_eq!(join_with_overlap_dedup("Yes.", "Yes, please."), "Yes. Yes, please.");
        assert_eq!(join_with_overlap_dedup("So", "so we left."), "So so we left.");
        assert_eq!(join_with_overlap_dedup("red and", "and blue"), "red and and blue");
        assert_eq!(join_with_overlap_dedup("try or", "or fail"), "try or or fail");
        assert_eq!(join_with_overlap_dedup("wait but", "but why"), "wait but but why");
    }

    #[test]
    fn test_boundary_dedup_strictly_contiguous_overlapping_spans() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let clients = CloudClients::new();
        let cfg = Config::default();

        let mk_ok = |text: &str| {
            Ok(TranscribeResult {
                text: text.into(),
                encode_ms: 5,
                http_ms: 100,
                payload_bytes: 1024,
                retried: false,
                hedged: false,
                chunks_used: 1,
                trimmed_secs: 12.0,
                partial_warning: None,
            })
        };

        rt.block_on(async {
            // (a) Post-gap chunks (Chunk 1 failed & unrecoverable) MUST join verbatim without
            // stripping overlapping words or "No", and MUST set `partial_warning`.
            let c0 = ChunkOutcome {
                chunk_idx: 0,
                start_sample: 0,
                audio_start: 0,
                end_sample: 16000 * 12,
                has_leading_overlap: false,
                result: mk_ok("Release today. No."),
            };
            let c1_failed = ChunkOutcome {
                chunk_idx: 1,
                start_sample: 16000 * 12,
                audio_start: 16000 * 12 - 4800,
                end_sample: 16000 * 24,
                has_leading_overlap: true,
                result: Err(anyhow::anyhow!("chunk 1 failed")),
            };
            let c2 = ChunkOutcome {
                chunk_idx: 2,
                start_sample: 16000 * 24,
                audio_start: 16000 * 24 - 4800,
                end_sample: 16000 * 36,
                has_leading_overlap: true,
                result: mk_ok("No. Release today and monitor."),
            };
            // Pass empty `all_samples` so c1 recovery is skipped, creating a real missing-chunk gap.
            let post_gap = assemble_chunk_outcomes(
                vec![c0, c1_failed, c2],
                None,
                false,
                &[],
                16000,
                &cfg,
                &clients,
                Instant::now(),
                &|_| {},
            )
            .await
            .unwrap();
            assert_eq!(post_gap.text, "Release today. No. No. Release today and monitor.");
            assert_eq!(
                post_gap.partial_warning.as_deref(),
                Some("Partial transcript - some audio could not be transcribed")
            );

            // (b) Non-overlapping contiguous chunks (`has_leading_overlap: false`) MUST join
            // verbatim without stripping even a 2-word boundary match.
            let no_ov_0 = ChunkOutcome {
                chunk_idx: 0,
                start_sample: 0,
                audio_start: 0,
                end_sample: 16000 * 12,
                has_leading_overlap: false,
                result: mk_ok("Ship the release today."),
            };
            let no_ov_1 = ChunkOutcome {
                chunk_idx: 1,
                start_sample: 16000 * 12,
                audio_start: 16000 * 12,
                end_sample: 16000 * 24,
                has_leading_overlap: false,
                result: mk_ok("Release today and monitor."),
            };
            let non_overlapping = assemble_chunk_outcomes(
                vec![no_ov_0, no_ov_1],
                None,
                false,
                &[],
                16000,
                &cfg,
                &clients,
                Instant::now(),
                &|_| {},
            )
            .await
            .unwrap();
            assert_eq!(
                non_overlapping.text,
                "Ship the release today. Release today and monitor."
            );
            assert!(non_overlapping.partial_warning.is_none());

            // (c) Contiguous overlapping chunks (`has_leading_overlap: true`) cleanly deduplicate
            // a genuine 2-word overlap while preserving intentional single-word "No" repeat.
            let ov_0 = ChunkOutcome {
                chunk_idx: 0,
                start_sample: 0,
                audio_start: 0,
                end_sample: 16000 * 12,
                has_leading_overlap: false,
                result: mk_ok("We should ship the release today."),
            };
            let ov_1 = ChunkOutcome {
                chunk_idx: 1,
                start_sample: 16000 * 12,
                audio_start: 16000 * 12 - 4800,
                end_sample: 16000 * 24,
                has_leading_overlap: true,
                result: mk_ok("Release today and say no."),
            };
            let ov_tail = ChunkOutcome {
                chunk_idx: 2,
                start_sample: 16000 * 24,
                audio_start: 16000 * 24 - 4800,
                end_sample: 16000 * 25,
                has_leading_overlap: true,
                result: mk_ok("No."),
            };
            let contiguous = assemble_chunk_outcomes(
                vec![ov_0, ov_1],
                Some(ov_tail),
                false,
                &[],
                16000,
                &cfg,
                &clients,
                Instant::now(),
                &|_| {},
            )
            .await
            .unwrap();
            assert_eq!(
                contiguous.text,
                "We should ship the release today. and say no. No."
            );
            assert!(contiguous.partial_warning.is_none());
        });
    }

    #[test]
    fn test_short_spoken_tail_preserved_with_overlap() {
        let sr = 16000usize;
        // 12.0s chunk already dispatched + 200ms spoken tail ("no") -> MUST NOT be dropped!
        let dispatched_end = 12 * sr;
        let tail_len = (sr * 20) / 100; // 200ms (< 350ms!)
        let mut all_samples = vec![0.02f32; dispatched_end + tail_len];

        let prepared = prepare_tail_samples(&all_samples, dispatched_end, sr as u32)
            .expect("200ms spoken tail must be preserved");
        // Must include 300ms pre-boundary overlap + 200ms tail = 500ms total
        assert_eq!(prepared.len(), (sr * 50) / 100);

        // Purely silent 200ms tail -> skipped cleanly
        for s in &mut all_samples[dispatched_end..] {
            *s = 0.0001;
        }
        assert!(prepare_tail_samples(&all_samples, dispatched_end, sr as u32).is_none());

        // Very tiny < 100ms tail (50ms) -> skipped cleanly
        let tiny_samples = vec![0.02f32; dispatched_end + (sr * 5) / 100];
        assert!(prepare_tail_samples(&tiny_samples, dispatched_end, sr as u32).is_none());
    }

    #[test]
    fn test_partial_chunk_preservation_on_tail_error() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let clients = CloudClients::new();
        let cfg = Config::default();

        rt.block_on(async {
            let chunk0 = ChunkOutcome {
                chunk_idx: 0,
                start_sample: 0,
                audio_start: 0,
                end_sample: 16000 * 12,
                has_leading_overlap: false,
                result: Ok(TranscribeResult {
                    text: "This is sixty seconds of important dictation.".into(),
                    encode_ms: 10,
                    http_ms: 400,
                    payload_bytes: 96_000,
                    retried: false,
                    hedged: false,
                    chunks_used: 1,
                    trimmed_secs: 12.0,
                    partial_warning: None,
                }),
            };
            let tail_err = Some(ChunkOutcome {
                chunk_idx: 1,
                start_sample: 16000 * 12,
                audio_start: 16000 * 12 - 4800,
                end_sample: 16000 * 14,
                has_leading_overlap: true,
                result: Err(anyhow::anyhow!("transient tail network error")),
            });

            // Chunk 0 succeeded + tail failed -> MUST preserve Chunk 0's text AND set partial_warning!
            let res = assemble_chunk_outcomes(
                vec![chunk0],
                tail_err,
                false,
                &[],
                16000,
                &cfg,
                &clients,
                Instant::now(),
                &|_| {},
            )
            .await
            .expect("must preserve completed chunks when tail fails");
            assert_eq!(res.text, "This is sixty seconds of important dictation.");
            assert_eq!(res.chunks_used, 1);
            assert_eq!(
                res.partial_warning.as_deref(),
                Some("Partial transcript - some audio could not be transcribed")
            );

            // When ZERO text was transcribed across all spans and an error occurred -> Err
            let empty_res = assemble_chunk_outcomes(
                vec![],
                Some(ChunkOutcome {
                    chunk_idx: 0,
                    start_sample: 0,
                    audio_start: 0,
                    end_sample: 16000 * 2,
                    has_leading_overlap: false,
                    result: Err(anyhow::anyhow!("all spans failed")),
                }),
                false,
                &[],
                16000,
                &cfg,
                &clients,
                Instant::now(),
                &|_| {},
            )
            .await;
            assert!(empty_res.is_err());
        });
    }

    static BACKOFF_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn test_hedged_429_drops_losing_future_before_retry() {
        use std::sync::atomic::{AtomicBool, Ordering as AtmOrd};
        use std::sync::Arc;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let _backoff_guard = BACKOFF_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        rt.block_on(async {
            WHISPER_BACKOFF_UNTIL_MS.store(0, AtmOrd::Release);

            let primary_closed_before_retry = Arc::new(AtomicBool::new(false));
            let primary_closed = Arc::new(AtomicBool::new(false));
            let primary_closed_c1 = Arc::clone(&primary_closed);
            let primary_closed_c3 = Arc::clone(&primary_closed);
            let verified_flag = Arc::clone(&primary_closed_before_retry);

            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();

            let server = tokio::spawn(async move {
                // Connection 1 (primary): read request, then wait until client drops the socket.
                let (mut s1, _) = listener.accept().await.unwrap();
                tokio::spawn(async move {
                    let mut buf = [0u8; 4096];
                    let _ = s1.read(&mut buf).await;
                    // Keep reading until EOF / connection reset caused by `drop(primary_fut)`.
                    loop {
                        match s1.read(&mut buf).await {
                            Ok(0) | Err(_) => {
                                primary_closed_c1.store(true, AtmOrd::SeqCst);
                                break;
                            }
                            Ok(_) => {}
                        }
                    }
                });

                // Connection 2 (hedge): reply immediately with HTTP 429 Retry-After: 0.25.
                let (mut s2, _) = listener.accept().await.unwrap();
                let mut buf2 = [0u8; 4096];
                let _ = s2.read(&mut buf2).await;
                let resp2 =
                    "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 0.25\r\nContent-Length: 4\r\nConnection: close\r\n\r\nrate";
                let _ = s2.write_all(resp2.as_bytes()).await;
                drop(s2);

                // Connection 3 (429 retry): primary MUST ALREADY be dropped/closed before this arrives!
                let (mut s3, _) = listener.accept().await.unwrap();
                verified_flag.store(primary_closed_c3.load(AtmOrd::SeqCst), AtmOrd::SeqCst);
                let mut buf3 = [0u8; 4096];
                let _ = s3.read(&mut buf3).await;
                let resp3 = "HTTP/1.1 200 OK\r\nContent-Length: 9\r\nConnection: close\r\n\r\nrecovered";
                let _ = s3.write_all(resp3.as_bytes()).await;
            });

            let clients = CloudClients::new();
            let url = format!("http://{addr}/audio/transcriptions");
            let deadline = Instant::now() + Duration::from_secs(4);
            let (text, retried, _) = post_audio_hedged_cloud(
                &clients.primary,
                &clients.hedge,
                &url,
                b"RIFF",
                "whisper-large-v3-turbo",
                "",
                None,
                Duration::from_millis(80),
                Duration::from_secs(3),
                Duration::from_secs(3),
                deadline,
                true,
                &|_| {},
            )
            .await
            .expect("429 retry should succeed");

            WHISPER_BACKOFF_UNTIL_MS.store(0, AtmOrd::Release);
            let _ = server.await;

            assert_eq!(text, "recovered");
            assert!(retried);
            assert!(
                primary_closed_before_retry.load(AtmOrd::SeqCst),
                "losing primary future MUST be dropped/closed BEFORE 429 retry begins"
            );
        });
    }

    #[test]
    fn test_cloud_encode_covered_by_shared_deadline() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let clients = CloudClients::new();
        let mut cfg = Config::default();
        cfg.whisper_provider = WhisperProvider::Groq;
        cfg.whisper_url_override.clear();

        rt.block_on(async {
            // Large buffer + already-expired release-time deadline: timeout_at must abort during
            // encode without blowing past the deadline or attempting any network send.
            let samples = vec![0.05f32; 16000 * 30];
            let expired = Instant::now()
                .checked_sub(Duration::from_millis(10))
                .unwrap_or_else(Instant::now);
            let t0 = Instant::now();
            let res = transcribe_with_prompt_budget(
                samples,
                16000,
                &cfg,
                &clients,
                None,
                expired,
                expired,
                true,
                |_| {},
            )
            .await;
            assert!(res.is_err(), "expired deadline must fail fast");
            assert!(
                t0.elapsed() < Duration::from_millis(250),
                "expired cloud deadline should abort quickly during encode, took {:?}",
                t0.elapsed()
            );
            let msg = res.err().unwrap().to_string();
            assert!(
                msg.contains("deadline"),
                "expected deadline error message, got {msg:?}"
            );
        });
    }

    #[test]
    fn test_429_backoff_suppresses_speculative_hedging() {
        use std::sync::atomic::AtomicUsize;
        use std::sync::Arc;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let _backoff_guard = BACKOFF_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        rt.block_on(async {
            // Reset any prior state, then record a 2s 429 backoff
            WHISPER_BACKOFF_UNTIL_MS.store(0, Ordering::Release);
            assert!(!is_whisper_backoff_active());
            record_whisper_429_backoff(Some(2_000));
            assert!(is_whisper_backoff_active());

            let hits = Arc::new(AtomicUsize::new(0));
            let hits_server = Arc::clone(&hits);
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();

            let server = tokio::spawn(async move {
                // Accept up to 2 connections; during backoff only 1 should arrive even though
                // response takes 300ms (> hedge_after = 100ms).
                for _ in 0..2 {
                    let accept = tokio::time::timeout(Duration::from_millis(600), listener.accept())
                        .await;
                    let Ok(Ok((mut sock, _))) = accept else {
                        break;
                    };
                    hits_server.fetch_add(1, Ordering::SeqCst);
                    tokio::spawn(async move {
                        let mut buf = [0u8; 4096];
                        let _ = sock.read(&mut buf).await;
                        tokio::time::sleep(Duration::from_millis(300)).await;
                        let resp =
                            "HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nhello";
                        let _ = sock.write_all(resp.as_bytes()).await;
                    });
                }
            });

            let clients = CloudClients::new();
            let url = format!("http://{addr}/audio/transcriptions");
            let deadline = Instant::now() + Duration::from_secs(3);
            let (text, retried, hedged) = post_audio_hedged_cloud(
                &clients.primary,
                &clients.hedge,
                &url,
                b"RIFF",
                "whisper-large-v3-turbo",
                "",
                None,
                Duration::from_millis(100),
                Duration::from_secs(2),
                Duration::from_secs(2),
                deadline,
                true,
                &|_| {},
            )
            .await
            .expect("single attempt during backoff should succeed");

            // Clean up global backoff before assertions so other tests stay unaffected
            WHISPER_BACKOFF_UNTIL_MS.store(0, Ordering::Release);
            let _ = server.await;

            assert_eq!(text, "hello");
            assert!(!retried);
            assert!(!hedged, "hedging must be suppressed during 429 backoff");
            assert_eq!(
                hits.load(Ordering::SeqCst),
                1,
                "expected exactly 1 request during 429 backoff (zero hedge amplification)"
            );
        });
    }

    /// Minimal HTTP mock: serves `responses` in order, one per connection, draining each
    /// request (until 150ms idle) before replying. Returns its address and a hit counter;
    /// the server task simply dies with the test runtime.
    async fn spawn_mock_server(
        responses: Vec<(&'static str, &'static str)>,
    ) -> (std::net::SocketAddr, std::sync::Arc<std::sync::atomic::AtomicUsize>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let hits_server = std::sync::Arc::clone(&hits);
        tokio::spawn(async move {
            for (status, body) in responses {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                hits_server.fetch_add(1, Ordering::SeqCst);
                let mut buf = vec![0u8; 64 * 1024];
                while let Ok(Ok(n)) =
                    tokio::time::timeout(Duration::from_millis(150), sock.read(&mut buf)).await
                {
                    if n == 0 {
                        break;
                    }
                }
                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });
        (addr, hits)
    }

    fn ok_chunk(text: &str, end_sample: usize) -> ChunkOutcome {
        ChunkOutcome {
            chunk_idx: 0,
            start_sample: 0,
            audio_start: 0,
            end_sample,
            has_leading_overlap: false,
            result: Ok(TranscribeResult {
                text: text.into(),
                encode_ms: 5,
                http_ms: 300,
                payload_bytes: 1000,
                retried: false,
                hedged: false,
                chunks_used: 1,
                trimmed_secs: 12.0,
                partial_warning: None,
            }),
        }
    }

    fn failed_span(chunk_idx: usize, start_sample: usize, end_sample: usize) -> ChunkOutcome {
        ChunkOutcome {
            chunk_idx,
            start_sample,
            audio_start: start_sample - 4800,
            end_sample,
            has_leading_overlap: true,
            result: Err(anyhow::anyhow!("Whisper request timed out after 12s")),
        }
    }

    fn tone_16k(secs: usize) -> Vec<f32> {
        (0..16_000 * secs)
            .map(|i| 0.1 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 16_000.0).sin())
            .collect()
    }

    #[test]
    fn test_attempt_timeout_scaling_and_chunk_pacing_invariant() {
        let secs = |s: u64| Duration::from_secs(s);
        assert_eq!(cloud_attempt_timeout(secs(10)), secs(10));
        assert_eq!(cloud_attempt_timeout(secs(24)), secs(12));
        assert_eq!(cloud_attempt_timeout(secs(42)), secs(21));
        assert_eq!(cloud_attempt_timeout(secs(60)), secs(30));
        // Background chunks must finish faster than the 12s chunk cadence (no backlog).
        assert!(CHUNK_BG_DEADLINE < secs(12));
        assert_eq!(cloud_deadline_for(60.0), secs(42));
        assert_eq!(cloud_deadline_for(600.0), MAX_CLOUD_SHARED_DEADLINE);
    }

    #[test]
    fn test_hedged_dual_failure_runs_final_fresh_retry() {
        let _backoff_guard = BACKOFF_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        rt.block_on(async {
            WHISPER_BACKOFF_UNTIL_MS.store(0, Ordering::Release);
            let clients = CloudClients::new();
            let run = |addr: std::net::SocketAddr, allow_final_retry: bool| {
                let clients = clients.clone();
                async move {
                    let retries = std::cell::Cell::new(0);
                    let url = format!("http://{addr}/audio/transcriptions");
                    let res = post_audio_hedged_cloud(
                        &clients.primary,
                        &clients.hedge,
                        &url,
                        b"RIFF",
                        "whisper-large-v3-turbo",
                        "",
                        None,
                        Duration::from_secs(2),
                        Duration::from_secs(3),
                        Duration::from_secs(3),
                        Instant::now() + Duration::from_secs(8),
                        allow_final_retry,
                        &|_| retries.set(retries.get() + 1),
                    )
                    .await;
                    (res, retries.get())
                }
            };
            let responses = vec![
                ("503 Service Unavailable", "busy"),
                ("503 Service Unavailable", "busy"),
                ("200 OK", "third time lucky"),
            ];

            let (addr, hits) = spawn_mock_server(responses.clone()).await;
            let (res, retries) = run(addr, true).await;
            let (text, retried, _) =
                res.expect("final fresh-socket retry should recover after primary + hedge 503s");
            assert_eq!(text, "third time lucky");
            assert!(retried);
            assert_eq!(retries, 2, "one hedge retry + one final retry");
            assert_eq!(hits.load(Ordering::SeqCst), 3);

            // Chunk/tail callers disable the final retry: exactly 2 requests, then Err.
            let (addr, hits) = spawn_mock_server(responses).await;
            let (res, _) = run(addr, false).await;
            assert!(res.is_err());
            assert_eq!(hits.load(Ordering::SeqCst), 2);
        });
    }

    #[test]
    fn test_failed_tail_recovery_respects_exhausted_flag() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        rt.block_on(async {
            let (addr, hits) = spawn_mock_server(vec![("200 OK", "and this tail made it.")]).await;
            let mut cfg = Config::default();
            cfg.whisper_url_override = format!("http://{addr}");
            let clients = CloudClients::new();
            let sr = 16_000usize;
            let all_samples = tone_16k(14);
            let assemble = |tail_exhausted: bool| {
                assemble_chunk_outcomes(
                    vec![ok_chunk("The first twelve seconds landed.", sr * 12)],
                    Some(failed_span(1, sr * 12, sr * 14)),
                    tail_exhausted,
                    &all_samples,
                    sr as u32,
                    &cfg,
                    &clients,
                    Instant::now(),
                    &|_| {},
                )
            };

            // Tail already burned its whole budget: no re-request, completed chunk preserved.
            let res = assemble(true).await.expect("completed chunk must be preserved");
            assert_eq!(hits.load(Ordering::SeqCst), 0);
            assert_eq!(res.text, "The first twelve seconds landed.");
            assert!(res.partial_warning.is_some());

            // Fast tail failure (503/reset): recovered from `all_samples` with prompt context.
            let res = assemble(false).await.expect("tail recovery should succeed");
            assert_eq!(hits.load(Ordering::SeqCst), 1);
            assert_eq!(res.text, "The first twelve seconds landed. and this tail made it.");
            assert!(res.retried);
            assert_eq!(res.chunks_used, 2);
            assert!(res.partial_warning.is_none());
        });
    }

    #[test]
    fn test_chunk_recovery_capped_by_post_release_deadline() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        rt.block_on(async {
            let (addr, hits) = spawn_mock_server(vec![("200 OK", "too late")]).await;
            let mut cfg = Config::default();
            cfg.whisper_url_override = format!("http://{addr}");
            let sr = 16_000usize;
            let all_samples = tone_16k(26);
            let released_long_ago = Instant::now()
                .checked_sub(CLOUD_SHARED_DEADLINE)
                .expect("monotonic clock should allow subtraction");

            let t0 = Instant::now();
            let res = assemble_chunk_outcomes(
                vec![ok_chunk("Chunk zero survived.", sr * 12), failed_span(1, sr * 12, sr * 24)],
                None,
                false,
                &all_samples,
                sr as u32,
                &cfg,
                &CloudClients::new(),
                released_long_ago,
                &|_| {},
            )
            .await
            .expect("completed chunk must be preserved");

            assert!(t0.elapsed() < Duration::from_millis(200), "recovery must be skipped");
            assert_eq!(hits.load(Ordering::SeqCst), 0);
            assert_eq!(res.text, "Chunk zero survived.");
            assert!(res.partial_warning.is_some());
        });
    }

    #[test]
    fn test_find_chunk_split_point_prefers_natural_silence_pause() {
        let sr = 16000;
        let mut samples = Vec::with_capacity(sr * 13);
        // 11.4s speech
        for i in 0..(sr * 114 / 10) {
            samples.push(
                0.08 * (2.0 * std::f32::consts::PI * 200.0 * i as f32 / sr as f32).sin(),
            );
        }
        // 0.6s natural silence pause from 11.4s to 12.0s (midpoint = 11.7s)
        samples.extend(vec![0.0002f32; sr * 6 / 10]);
        // 1.0s more speech (12.0s to 13.0s)
        for i in 0..sr {
            samples.push(
                0.08 * (2.0 * std::f32::consts::PI * 250.0 * i as f32 / sr as f32).sin(),
            );
        }

        let split = find_chunk_split_point(&samples, sr as u32, 0, false)
            .expect("should detect 600ms pause in last 2s");
        let split_secs = split as f32 / sr as f32;
        assert!(
            (11.45..=11.95).contains(&split_secs),
            "expected split near midpoint of 11.4-12.0s pause, got {split_secs:.3}s"
        );
    }

    #[test]
    fn test_find_chunk_split_point_forces_lowest_rms_cut_at_18s() {
        let sr = 16000;
        let mut samples = Vec::with_capacity(sr * 18);
        // 18s continuous speech with a brief 80ms dip (too short for 200ms pause) at 17.0s
        for i in 0..(sr * 18) {
            let amp = if i >= sr * 17 && i < sr * 17 + (sr * 8) / 100 {
                0.005 // quiet syllable boundary
            } else {
                0.10
            };
            samples.push(amp * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / sr as f32).sin());
        }

        // Without force_cut, 80ms dip is < 200ms so no split yet
        assert_eq!(find_chunk_split_point(&samples, sr as u32, 0, false), None);

        // With force_cut at 18s, cuts cleanly inside the quietest 40ms window (~17.04s)
        let split = find_chunk_split_point(&samples, sr as u32, 0, true)
            .expect("force_cut must return lowest-RMS window");
        let split_secs = split as f32 / sr as f32;
        assert!(
            (16.98..=17.10).contains(&split_secs),
            "expected forced cut at quiet dip ~17.04s, got {split_secs:.3}s"
        );
    }

    #[test]
    fn test_chunk_session_noop_under_12s_and_finalize_helpers() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let clients = CloudClients::new();
        let mut cfg = Config::default();
        cfg.whisper_provider = WhisperProvider::Groq;
        let mut session = ChunkSession::new(16000, cfg, clients, rt.handle().clone());

        // 0.6s pre-roll + 11.5s speech = 12.1s total, but < 12s post-pre-roll speech
        let pre_roll = 9600;
        let samples = vec![0.0f32; pre_roll + 16000 * 11 + 8000];
        session.maybe_extract_chunk(&samples, pre_roll);
        assert_eq!(session.chunks_dispatched(), 0);

        // Finalize with 0 chunks dispatched + empty audio returns empty result cleanly
        rt.block_on(async {
            let res = session.finalize(Vec::new(), |_| {}).await.unwrap();
            assert_eq!(res.text, "");
            assert_eq!(res.chunks_used, 0);
        });

        // Verify tail silence detection & transcript joining
        assert!(is_silent_tail(&vec![0.0001f32; 8000], 16000));
        assert!(!is_silent_tail(&vec![0.01f32; 8000], 16000));
        assert_eq!(
            join_transcript_parts(&[
                "First sentence.".into(),
                "  ".into(),
                "Second sentence.".into()
            ]),
            "First sentence. Second sentence."
        );
    }

    #[test]
    fn test_tail_prompt_utf8_safe_and_word_aligned() {
        let text = "Hello world — this is a multi-byte UTF-8 café dictation with many words that should truncate cleanly at a word boundary without ever splitting a UTF-8 character or panicking on emojis.";
        let tail = tail_prompt(text, 60);
        assert!(tail.chars().count() <= 60);
        assert!(!tail.starts_with(' '));
        assert!(text.ends_with(&tail));
    }

    #[test]
    fn test_extract_origin_and_prewarm_throttle() {
        assert_eq!(
            extract_cloud_origin("https://api.groq.com/openai/v1"),
            Some("https://api.groq.com".to_string())
        );
        assert_eq!(extract_cloud_origin("http://127.0.0.1:8080"), None);
        assert_eq!(extract_cloud_origin("http://localhost:1234/v1"), None);

        let slots = [
            OriginThrottleSlot::new(),
            OriginThrottleSlot::new(),
            OriginThrottleSlot::new(),
            OriginThrottleSlot::new(),
        ];
        assert!(should_prewarm_origin(&slots, "https://api.groq.com", 1000, 10_000));
        assert!(!should_prewarm_origin(&slots, "https://api.groq.com", 5000, 10_000));
        assert!(should_prewarm_origin(&slots, "https://api.openai.com", 5000, 10_000));
        assert!(should_prewarm_origin(&slots, "https://api.groq.com", 11_000, 10_000));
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

    #[test]
    fn test_cloud_clients_and_prewarm_local_noop() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let clients = CloudClients::new();
        let mut cfg = Config::default();
        cfg.whisper_provider = WhisperProvider::Local;
        cfg.cleanup_provider = CleanupProvider::Local;
        rt.block_on(async {
            prewarm_cloud(&clients.primary, &cfg).await;
            let empty_res = transcribe(Vec::new(), 16000, &cfg, &clients, |_| {})
                .await
                .unwrap();
            assert_eq!(empty_res.text, "");
            assert!(!empty_res.hedged);
            assert_eq!(empty_res.chunks_used, 0);
        });
    }

    fn build_http2_client() -> reqwest::Client {
        reqwest::Client::builder()
            .tcp_nodelay(true)
            .tcp_keepalive(Some(Duration::from_secs(15)))
            .pool_idle_timeout(Some(Duration::from_secs(120)))
            .pool_max_idle_per_host(4)
            .connect_timeout(Duration::from_millis(2500))
            .http2_adaptive_window(true)
            .http2_initial_stream_window_size(2 * 1024 * 1024)
            .http2_initial_connection_window_size(4 * 1024 * 1024)
            .http2_keep_alive_interval(Some(Duration::from_secs(20)))
            .http2_keep_alive_timeout(Duration::from_secs(5))
            .http2_keep_alive_while_idle(true)
            .timeout(Duration::from_secs(60))
            .build()
            .expect("http2 client")
    }

    /// Live empirical benchmark comparing rustls HTTP/2 vs HTTP/1.1 against `https://api.groq.com`:
    /// - Verifies negotiated HTTP version
    /// - Verifies `HEAD https://api.groq.com/` warms the connection pool
    /// - Compares 3s / 10s / 30s IMA-ADPCM uploads on HTTP/2 vs HTTP/1.1
    /// - Verifies 25s idle keep-alive survival on both protocols
    /// Reads API key from `%APPDATA%\phonix\Phonix\config\config.toml`; NEVER prints/logs key.
    #[test]
    #[ignore]
    fn live_benchmark_http2_vs_http1_and_prewarm() {
        let cfg = Config::load();
        assert!(
            !cfg.whisper_api_key.is_empty(),
            "Groq API key not found in Phonix config.toml"
        );
        let api_key = cfg.whisper_api_key.clone();
        let url = "https://api.groq.com/openai/v1/audio/transcriptions";
        let model = "whisper-large-v3-turbo";

        // Generate synthetic speech-like modulated audio (3s, 10s, 30s at 16kHz IMA-ADPCM)
        let make_adpcm = |secs: usize| -> Vec<u8> {
            let n = secs * 16000;
            let samples: Vec<f32> = (0..n)
                .map(|i| {
                    let t = i as f32 / 16000.0;
                    let env = 0.5 * (1.0 + (2.0 * std::f32::consts::PI * 3.0 * t).sin());
                    0.15 * env
                        * ((2.0 * std::f32::consts::PI * 180.0 * t).sin()
                            + 0.5 * (2.0 * std::f32::consts::PI * 520.0 * t).sin())
                })
                .collect();
            encode_wav_ima_adpcm(&samples, 16000)
        };
        let wav_3s = make_adpcm(3);
        let wav_10s = make_adpcm(10);
        let wav_30s = make_adpcm(30);

        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();

        rt.block_on(async {
            async fn timed_post(
                client: &reqwest::Client,
                url: &str,
                wav: &[u8],
                model: &str,
                api_key: &str,
            ) -> (u64, reqwest::Version, u16) {
                let t0 = Instant::now();
                let part = multipart::Part::bytes(wav.to_vec())
                    .file_name("audio.wav")
                    .mime_str("audio/wav")
                    .unwrap();
                let form = multipart::Form::new()
                    .part("file", part)
                    .text("model", model.to_string())
                    .text("language", "en")
                    .text("response_format", "text");
                let resp = client
                    .post(url)
                    .bearer_auth(api_key)
                    .multipart(form)
                    .timeout(Duration::from_secs(15))
                    .send()
                    .await
                    .expect("groq post failed");
                let ver = resp.version();
                let status = resp.status().as_u16();
                let _ = resp.text().await.unwrap_or_default();
                (t0.elapsed().as_millis() as u64, ver, status)
            }

            async fn timed_head(client: &reqwest::Client) -> (u64, reqwest::Version, u16) {
                let t0 = Instant::now();
                let resp = client
                    .head("https://api.groq.com/")
                    .timeout(Duration::from_secs(5))
                    .send()
                    .await
                    .expect("groq head failed");
                let ver = resp.version();
                let status = resp.status().as_u16();
                let _ = resp.bytes().await;
                (t0.elapsed().as_millis() as u64, ver, status)
            }

            println!("\n=== LIVE GROQ RUSTLS HTTP/2 vs HTTP/1.1 BENCHMARK ===");

            for (label, use_h2) in [("HTTP/2", true), ("HTTP/1.1", false)] {
                // 1. Cold POST (brand-new client, no HEAD prewarm)
                let cold_client = if use_h2 {
                    build_http2_client()
                } else {
                    build_http1_client()
                };
                let (cold_ms, cold_ver, cold_st) =
                    timed_post(&cold_client, url, &wav_3s, model, &api_key).await;
                assert_eq!(cold_st, 200, "{label} cold POST failed: {cold_st}");

                tokio::time::sleep(Duration::from_secs(4)).await;

                // 2. HEAD prewarm -> immediate POST on a fresh client
                let prewarm_client = if use_h2 {
                    build_http2_client()
                } else {
                    build_http1_client()
                };
                let (head_ms, head_ver, head_st) = timed_head(&prewarm_client).await;
                let (after_head_ms, post_ver, post_st) =
                    timed_post(&prewarm_client, url, &wav_3s, model, &api_key).await;
                assert_eq!(post_st, 200, "{label} post-HEAD 3s failed: {post_st}");

                tokio::time::sleep(Duration::from_secs(4)).await;

                // 3. Second warm 3s POST on same client
                let (warm3_ms, _, st3) =
                    timed_post(&prewarm_client, url, &wav_3s, model, &api_key).await;
                assert_eq!(st3, 200);

                tokio::time::sleep(Duration::from_secs(4)).await;

                // 4. Warm 10s POST
                let (warm10_ms, _, st10) =
                    timed_post(&prewarm_client, url, &wav_10s, model, &api_key).await;
                assert_eq!(st10, 200);

                tokio::time::sleep(Duration::from_secs(4)).await;

                // 5. Warm 30s POST
                let (warm30_ms, _, st30) =
                    timed_post(&prewarm_client, url, &wav_30s, model, &api_key).await;
                assert_eq!(st30, 200);

                // 6. Idle survival test (25s idle gap, past the old 20s eviction cliff!)
                tokio::time::sleep(Duration::from_secs(25)).await;
                let (idle25_ms, idle_ver, st_idle) =
                    timed_post(&prewarm_client, url, &wav_3s, model, &api_key).await;
                assert_eq!(st_idle, 200, "{label} 25s-idle POST failed: {st_idle}");

                println!(
                    "[{label}] cold3s={cold_ms}ms ({cold_ver:?}) | HEAD={head_ms}ms ({head_ver:?} HTTP {head_st}) -> postHEAD3s={after_head_ms}ms ({post_ver:?}) | warm3s={warm3_ms}ms | warm10s={warm10_ms}ms | warm30s={warm30_ms}ms | idle25s_3s={idle25_ms}ms ({idle_ver:?})"
                );
                assert!(
                    after_head_ms < 2000 && warm10_ms < 2000 && warm30_ms < 2000 && idle25_ms < 2000,
                    "{label} exceeded 2000ms!"
                );

                tokio::time::sleep(Duration::from_secs(4)).await;
            }
        });
    }
}
