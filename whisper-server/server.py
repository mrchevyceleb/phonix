"""
Phonix local Whisper server
Wraps faster-whisper in an OpenAI-compatible /v1/audio/transcriptions endpoint.

Requirements:
    pip install faster-whisper flask

Usage:
    py -3.12 server.py                  # GPU (CUDA, auto-detect)
    py server.py --cpu                  # CPU only
    py server.py --model large-v3       # best GPU accuracy (~350ms on RTX 4090)
"""

import os
import sys
import time
import socket
import argparse
import tempfile

# Force UTF-8 line-buffered output so server.log on Windows never writes cp1252
# bytes that break Rust UTF-8 log reading, and always flushes live startup status.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)


def log(msg):
    print(msg, file=sys.stderr, flush=True)


# ── CUDA setup ────────────────────────────────────────────────────────────────
# ctranslate2 needs CUDA 12.x DLLs on PATH. We check common install locations
# and register whichever we find. Safe to skip if not on Windows or no CUDA.

def _add_dll_dir(path):
    # ctranslate2 loads cuBLAS/cuDNN lazily via LoadLibrary, which searches PATH,
    # so register both ways.
    os.add_dll_directory(path)
    os.environ["PATH"] = path + os.pathsep + os.environ.get("PATH", "")


def _register_cuda():
    """Returns True if CUDA 12.x DLLs were found and registered."""
    if sys.platform != "win32":
        return True
    # 1. pip-installed runtime (nvidia-cublas-cu12, nvidia-cudnn-cu12): site-packages/nvidia/*/bin
    import site
    pip_bins = []
    for sp in site.getsitepackages() + [site.getusersitepackages()]:
        nv = os.path.join(sp, "nvidia")
        if os.path.isdir(nv):
            pip_bins += [
                os.path.join(nv, d, "bin")
                for d in os.listdir(nv)
                if os.path.isdir(os.path.join(nv, d, "bin"))
            ]
    if any(os.path.exists(os.path.join(b, "cublas64_12.dll")) for b in pip_bins):
        for b in pip_bins:
            _add_dll_dir(b)
        log(f"[whisper-server] CUDA DLLs: pip nvidia packages ({len(pip_bins)} dirs)")
        return True

    # 2. CUDA_PATH env var or any directory on PATH containing cublas64_12.dll
    # (Don't use shutil.which for .dll: Windows PATHEXT excludes .DLL.)
    cuda_candidates = []
    cuda_env = os.environ.get("CUDA_PATH")
    if cuda_env:
        cuda_candidates.append(os.path.join(cuda_env, "bin"))
    for path_dir in os.environ.get("PATH", "").split(os.pathsep):
        if path_dir and os.path.exists(os.path.join(path_dir, "cublas64_12.dll")):
            cuda_candidates.append(path_dir)

    # 3. Standard NVIDIA CUDA Toolkit install paths
    cuda_candidates.extend([
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.5\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.2\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.0\bin",
    ])
    for path in cuda_candidates:
        if os.path.exists(os.path.join(path, "cublas64_12.dll")):
            _add_dll_dir(path)
            log(f"[whisper-server] CUDA DLLs: {path}")
            return True
    log("[whisper-server] No CUDA 12.x found -- falling back to CPU")
    return False


cuda_available = _register_cuda()

# ── Imports (after CUDA registration) ────────────────────────────────────────

import numpy as np
from faster_whisper import WhisperModel
from flask import Flask, request, Response
from werkzeug.serving import WSGIRequestHandler

# Intentionally keep Werkzeug's default HTTP/1.0 (Connection: close):
# Because app.run(..., threaded=False) is single-threaded to avoid ctranslate2
# per-thread CUDA context leaks, HTTP/1.1 keep-alive would block the single
# server thread waiting on an idle pooled client socket and stall /health polls
# or concurrent dictations. Fresh loopback TCP on 127.0.0.1 takes <0.3ms.
# Cap per-socket read timeout so a stalled/half-open client can never wedge the server.
WSGIRequestHandler.timeout = 10

# ── Args ──────────────────────────────────────────────────────────────────────

MODEL_CHOICES = [
    "tiny", "tiny.en",
    "base", "base.en",
    "small", "small.en",
    "medium", "medium.en",
    "large-v2", "large-v3", "large-v3-turbo",
]

parser = argparse.ArgumentParser(description="Phonix local Whisper server")
parser.add_argument("--model", default="small.en", choices=MODEL_CHOICES,
                    help="Whisper model size (default: small.en)")
parser.add_argument("--cpu", action="store_true",
                    help="Force CPU inference (default: auto-detect GPU)")
parser.add_argument("--port", type=int, default=8080,
                    help="Port to listen on (default: 8080)")
parser.add_argument("--token", default="",
                    help="Optional Phonix launch token echoed by /health for exact identity verification")
args = parser.parse_args()


def _check_port_available(host, port):
    """Fail fast before loading multi-GB GPU weights if another process already owns the port."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if sys.platform == "win32" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        probe.bind((host, port))
        return True
    except OSError as e:
        log(f"[whisper-server] FATAL: Port {port} on {host} is already in use by another application ({e}).")
        return False
    finally:
        probe.close()


if not _check_port_available("127.0.0.1", args.port):
    sys.exit(1)

device = "cpu" if args.cpu or not cuda_available else "cuda"
# Use int8_float16 for medium/large models on GPU: cuts VRAM ~50% (large-v3 ~2.2GB)
# while staying blazing fast on Tensor Cores. Smaller models fit easily in float16.
if device == "cpu":
    compute = "int8"
elif args.model.startswith(("medium", "large")):
    compute = "int8_float16"
else:
    compute = "float16"


# ── Load & warm up model ──────────────────────────────────────────────────────

def _warmup_model(m, label):
    """Run dummy passes so both CUDA cuBLAS/cuDNN kernels and Silero VAD ONNX
    initialize at startup rather than adding latency to the first real dictation."""
    t0 = time.perf_counter()
    dummy = np.zeros(8000, dtype=np.float32)  # 0.5s silence at 16kHz
    # 1. Warm up Whisper encoder/decoder kernels directly
    segs, _ = m.transcribe(dummy, language="en", beam_size=1, vad_filter=False)
    for _ in segs:
        pass
    # 2. Warm up Silero VAD ONNX runtime so first real request doesn't pay VAD init cost
    segs_vad, _ = m.transcribe(dummy, language="en", beam_size=1, vad_filter=True)
    for _ in segs_vad:
        pass
    log(f"[whisper-server] Warmed up {label} (+VAD) in {(time.perf_counter() - t0)*1000:.0f}ms")


def _smaller_fallbacks(model_name):
    """Return strictly smaller/equivalent fallback models (never fall back UP to a larger model)."""
    ladder = ["large-v3", "large-v3-turbo", "large-v2", "medium.en", "medium", "small.en", "small", "base.en", "base", "tiny.en", "tiny"]
    try:
        idx = ladder.index(model_name)
        return ladder[idx + 1:]
    except ValueError:
        return ["small", "base", "tiny"]


def _try_load_and_warmup(cand, dev, compute_type, local_only):
    mode = "cache" if local_only else "download"
    t0 = time.perf_counter()
    m = WhisperModel(cand, device=dev, compute_type=compute_type, local_files_only=local_only)
    if dev == "cpu":
        m._phonix_cpu = True
    log(f"[whisper-server] Loaded {cand} on {dev} ({compute_type}, {mode}) in {(time.perf_counter() - t0)*1000:.0f}ms")
    _warmup_model(m, f"{cand}/{dev}")
    return m


def load_model(model_name, dev, compute_type):
    """Try to load and warm up a Whisper model with cache-first loading (zero
    network calls when cached) and progressive offline-safe fallbacks."""
    # 1. Cache-first on requested device (zero HF Hub network calls when cached!)
    log(f"[whisper-server] Loading {model_name} on {dev} ({compute_type})...")
    try:
        m = _try_load_and_warmup(model_name, dev, compute_type, local_only=True)
        return m, dev, model_name
    except Exception as e:
        log(f"[whisper-server] Cache load for {model_name} on {dev} missed/failed ({e})")

    # 2. Not cached yet (or CUDA error): try downloading requested model if needed
    try:
        m = _try_load_and_warmup(model_name, dev, compute_type, local_only=False)
        return m, dev, model_name
    except Exception as e:
        log(f"[whisper-server] Failed {model_name} on {dev}: {e}")

    # 3. Offline upgrade fallback: if small.en/medium.en wasn't cached & offline,
    #    try legacy multilingual cache (e.g. small/medium) on the SAME device first.
    if model_name.endswith(".en"):
        legacy = model_name[:-3]
        try:
            m = _try_load_and_warmup(legacy, dev, compute_type, local_only=True)
            return m, dev, legacy
        except Exception as e:
            log(f"[whisper-server] Legacy cache {legacy} on {dev} failed: {e}")

    # 4. Try CPU if we weren't already (cache-first, then download)
    if dev != "cpu":
        log(f"[whisper-server] Retrying {model_name} on CPU (int8)...")
        for local_only in (True, False):
            try:
                m = _try_load_and_warmup(model_name, "cpu", "int8", local_only=local_only)
                return m, "cpu", model_name
            except Exception as e:
                log(f"[whisper-server] CPU load ({'cache' if local_only else 'download'}) failed: {e}")

    # 5. Try progressively smaller cached models on CPU as last resort
    for fallback in _smaller_fallbacks(model_name):
        log(f"[whisper-server] Trying smaller cached model: {fallback} on CPU...")
        try:
            m = _try_load_and_warmup(fallback, "cpu", "int8", local_only=True)
            return m, "cpu", fallback
        except Exception as e:
            log(f"[whisper-server] {fallback} cache failed: {e}")

    return None, "cpu", model_name


model, active_device, active_model = load_model(args.model, device, compute)
if model is None:
    log("[whisper-server] FATAL: Could not load any Whisper model.")
    log("[whisper-server] Try: pip install --force-reinstall faster-whisper ctranslate2")
    sys.exit(1)

log(f"[whisper-server] Ready ({active_model} on {active_device}) -- http://127.0.0.1:{args.port}")

# ── Flask app ─────────────────────────────────────────────────────────────────

app = Flask(__name__)


@app.route("/health")
def health():
    if args.token:
        return Response(f"phonix-whisper-ok:{args.token}", mimetype="text/plain")
    return Response("phonix-whisper-ok", mimetype="text/plain")


MAX_INMEM_WAV_BYTES = 64 * 1024 * 1024  # 64 MB (~35 min of 16kHz PCM16)


def _find_wav_data_chunk_size(raw_bytes):
    """Walk RIFF/WAVE subchunks and return (declared_data_size, available_data_bytes)
    or None if no data chunk is present."""
    import struct
    if len(raw_bytes) < 12 or raw_bytes[:4] != b"RIFF" or raw_bytes[8:12] != b"WAVE":
        return None
    pos = 12
    n = len(raw_bytes)
    while pos + 8 <= n:
        chunk_id = raw_bytes[pos:pos + 4]
        chunk_size = struct.unpack_from("<I", raw_bytes, pos + 4)[0]
        data_start = pos + 8
        if chunk_id == b"data":
            return chunk_size, max(0, n - data_start)
        pos = data_start + chunk_size + (chunk_size & 1)
    return None


def load_audio_bytes(raw_bytes):
    """Decode Phonix's 16-bit PCM WAV directly from memory (no temp file I/O).
    Returns `None` for non-PCM16 or non-WAV input, or raises `ValueError` for
    malformed, zero-frame, truncated, or misaligned PCM16 payloads."""
    import io
    import wave
    if not raw_bytes:
        return None
    try:
        with wave.open(io.BytesIO(raw_bytes), "rb") as w:
            if w.getsampwidth() != 2:
                return None
            rate, channels, nframes = w.getframerate(), w.getnchannels(), w.getnframes()
            if channels <= 0 or rate <= 0:
                raise ValueError("invalid WAV channels or sample rate")
            frame_stride = 2 * channels
            chunk_info = _find_wav_data_chunk_size(raw_bytes)
            if chunk_info is not None:
                declared, available = chunk_info
                if declared == 0 or declared % frame_stride != 0 or available < declared:
                    raise ValueError("malformed PCM16 WAV: invalid or truncated data chunk")
            if nframes <= 0:
                raise ValueError("malformed PCM16 WAV: zero frames")
            raw_frames = w.readframes(nframes)
    except (wave.Error, EOFError):
        return None
    if len(raw_frames) != nframes * frame_stride or len(raw_frames) % frame_stride != 0:
        raise ValueError("malformed PCM16 WAV: misaligned or truncated sample bytes")
    pcm = np.frombuffer(raw_frames, dtype=np.int16)
    audio = pcm.astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if rate != 16000 and len(audio):
        n_out = int(len(audio) * 16000 / rate)
        audio = np.interp(
            np.linspace(0, len(audio) - 1, n_out), np.arange(len(audio)), audio
        ).astype(np.float32)
    return audio


def run_transcribe(audio_in):
    # beam_size=1 + condition_on_previous_text=False is 2-3x faster on GPU and
    # avoids Whisper repetition loops while keeping high accuracy.
    segments, _ = model.transcribe(
        audio_in,
        language="en",
        beam_size=1,
        condition_on_previous_text=False,
        vad_filter=True,
        vad_parameters=dict(
            speech_pad_ms=400,
        ),
    )
    return " ".join(seg.text.strip() for seg in segments).strip()


def _is_gpu_runtime_error(exc):
    """Distinguish genuine CUDA/cuBLAS/cuDNN failures from non-GPU errors (e.g. VAD/input)."""
    msg = str(exc).lower()
    gpu_markers = ("cuda", "cublas", "cudnn", "gpu", "out of memory", "device-side", "curand", "cufft")
    return any(m in msg for m in gpu_markers)


def _decode_pcm16_file(path):
    """Decode large (>64 MiB) PCM16 WAV from disk without invoking PyAV."""
    import wave
    try:
        with wave.open(path, "rb") as w:
            if w.getsampwidth() != 2:
                return None
            rate, channels, nframes = w.getframerate(), w.getnchannels(), w.getnframes()
            if channels <= 0 or rate <= 0 or nframes <= 0:
                raise ValueError("malformed PCM16 WAV: invalid header or zero frames")
            frame_stride = 2 * channels
            raw_frames = w.readframes(nframes)
    except (wave.Error, EOFError):
        return None
    if len(raw_frames) != nframes * frame_stride or len(raw_frames) % frame_stride != 0:
        raise ValueError("malformed PCM16 WAV: misaligned or truncated sample bytes")
    pcm = np.frombuffer(raw_frames, dtype=np.int16)
    audio = pcm.astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if rate != 16000 and len(audio):
        n_out = int(len(audio) * 16000 / rate)
        audio = np.interp(
            np.linspace(0, len(audio) - 1, n_out), np.arange(len(audio)), audio
        ).astype(np.float32)
    return audio


@app.route("/v1/audio/transcriptions", methods=["POST"])
@app.route("/audio/transcriptions", methods=["POST"])
def transcribe():
    if "file" not in request.files:
        return {"error": "missing 'file' field"}, 400

    audio = request.files["file"]
    stream = audio.stream
    audio_in = None
    tmp_path = None

    global model, active_device, active_model
    t0 = time.perf_counter()
    try:
        # Peek the RIFF/WAVE header and bound in-memory reads to MAX_INMEM_WAV_BYTES
        # so large or non-PCM uploads stream directly to disk without unbounded RAM.
        header = stream.read(12)
        if not header:
            return {"error": "empty audio upload"}, 400
        is_wav_header = len(header) == 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE"
        if is_wav_header:
            rest = stream.read(MAX_INMEM_WAV_BYTES - len(header) + 1)
            if len(header) + len(rest) <= MAX_INMEM_WAV_BYTES:
                try:
                    audio_in = load_audio_bytes(header + rest)
                except ValueError as e:
                    return {"error": str(e)}, 400
                if audio_in is None:
                    suffix = os.path.splitext(audio.filename or ".wav")[1] or ".wav"
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp_path = tmp.name
                        tmp.write(header)
                        tmp.write(rest)
                    audio_in = tmp_path
            else:
                suffix = os.path.splitext(audio.filename or ".wav")[1] or ".wav"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp_path = tmp.name
                    tmp.write(header)
                    tmp.write(rest)
                    while True:
                        chunk = stream.read(65536)
                        if not chunk:
                            break
                        tmp.write(chunk)
                try:
                    decoded = _decode_pcm16_file(tmp_path)
                except ValueError as e:
                    return {"error": str(e)}, 400
                audio_in = decoded if decoded is not None else tmp_path
        else:
            suffix = os.path.splitext(audio.filename or ".wav")[1] or ".wav"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp_path = tmp.name
                tmp.write(header)
                while True:
                    chunk = stream.read(65536)
                    if not chunk:
                        break
                    tmp.write(chunk)
            audio_in = tmp_path

        try:
            text = run_transcribe(audio_in)
        except RuntimeError as e:
            if active_device == "cpu" or getattr(model, "_phonix_cpu", False) or not _is_gpu_runtime_error(e):
                raise
            log(f"[whisper-server] GPU inference failed ({e}) -- switching to CPU")
            model = WhisperModel(active_model, device="cpu", compute_type="int8")
            model._phonix_cpu = True
            active_device = "cpu"
            text = run_transcribe(audio_in)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    dur_ms = (time.perf_counter() - t0) * 1000
    audio_secs = len(audio_in) / 16000.0 if isinstance(audio_in, np.ndarray) else 0.0
    log(f"[whisper-server] Transcribed {audio_secs:.1f}s -> {len(text)} chars in {dur_ms:.0f}ms ({active_device})")

    # Phonix sends response_format=text — return plain text
    return Response(text, mimetype="text/plain")


if __name__ == "__main__":
    # Single-threaded: ctranslate2 allocates a CUDA context per thread.
    # With threaded=True, each Flask request thread creates a new context
    # that leaks VRAM even after the thread exits. Single-threaded mode
    # reuses one context for all requests, eliminating the leak.
    app.run(host="127.0.0.1", port=args.port, debug=False, threaded=False)
