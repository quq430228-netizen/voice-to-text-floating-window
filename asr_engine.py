from __future__ import annotations

import base64
import inspect
import json
import os
import re
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import sherpa_onnx

from config import (
    APP_DIR,
    ASR_MODE_SENSEVOICE,
    ASR_MODE_WHISPER_CPU,
    ASR_MODE_WHISPER_GPU_LAZY,
    DEFAULT_MODEL_DIR,
    GPU_IDLE_UNLOAD_SECONDS,
    MODELS_DIR,
    TARGET_SAMPLE_RATE,
    VALID_ASR_MODES,
    WHISPER_MODEL_DIR,
    build_whisper_prompt_and_hotwords,
    is_whisper_hallucination,
    load_hotwords,
    to_simplified_chinese,
)

_SPECIAL_TAG_RE = re.compile(r"<\|[^|]+\|>")

MODEL_ARCHIVE_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2"
)

WHISPER_REQUIRED_FILES = (
    "config.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "vocabulary.json",
    "model.bin",
)

WHISPER_MIRROR_BASES = (
    "https://huggingface.co/Zoont/faster-whisper-large-v3-turbo-int8-ct2/resolve/main",
    "https://hf-mirror.com/Zoont/faster-whisper-large-v3-turbo-int8-ct2/resolve/main",
)


def _prepare_audio(audio: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> Optional[np.ndarray]:
    if audio.size < int(sample_rate * 0.18):
        return None
    samples = np.ascontiguousarray(audio, dtype=np.float32)
    samples = samples - float(np.mean(samples))
    peak = float(np.max(np.abs(samples)))
    if peak < 0.0008:
        return None
    if peak < 0.35:
        gain = min(25.0, 0.45 / peak)
        samples = np.ascontiguousarray(np.clip(samples * gain, -1.0, 1.0), dtype=np.float32)
    return samples


def _scan_model_files(model_dir: Path = DEFAULT_MODEL_DIR) -> Optional[tuple[Path, Path]]:
    candidates = [model_dir]
    if MODELS_DIR.exists():
        candidates.extend(
            sorted(
                p
                for p in MODELS_DIR.iterdir()
                if p.is_dir() and p != WHISPER_MODEL_DIR
            )
        )

    for folder in candidates:
        if not folder.exists():
            continue
        tokens = folder / "tokens.txt"
        int8_model = folder / "model.int8.onnx"
        fp32_model = folder / "model.onnx"
        if tokens.exists() and int8_model.exists():
            return int8_model, tokens
        if tokens.exists() and fp32_model.exists():
            return fp32_model, tokens
    return None


def ensure_model_downloaded(model_dir: Path = DEFAULT_MODEL_DIR) -> tuple[Path, Path]:
    found = _scan_model_files(model_dir)
    if found is not None:
        return found

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    archive_path = MODELS_DIR / "sensevoice-int8.tar.bz2"
    try:
        req = urllib.request.Request(
            MODEL_ARCHIVE_URL,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp, open(archive_path, "wb") as out_f:
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                out_f.write(chunk)
        with tarfile.open(archive_path, "r:bz2") as tar:
            tar.extractall(path=MODELS_DIR)
    finally:
        if archive_path.exists():
            try:
                archive_path.unlink()
            except Exception:
                pass

    found = _scan_model_files(model_dir)
    if found is not None:
        return found
    raise FileNotFoundError(
        f"未找到 SenseVoice 模型文件，请确认模型已解压至：{model_dir}"
    )


def find_model_files(model_dir: Path = DEFAULT_MODEL_DIR) -> tuple[Path, Path]:
    return ensure_model_downloaded(model_dir)


def ensure_whisper_model_downloaded(model_dir: Path = WHISPER_MODEL_DIR) -> Path:
    if all((model_dir / fname).exists() for fname in WHISPER_REQUIRED_FILES):
        return model_dir

    model_dir.mkdir(parents=True, exist_ok=True)
    last_err: Optional[Exception] = None
    for base_url in WHISPER_MIRROR_BASES:
        try:
            for fname in WHISPER_REQUIRED_FILES:
                dest = model_dir / fname
                if dest.exists() and dest.stat().st_size > 0:
                    continue
                tmp = model_dir / f"{fname}.part"
                req = urllib.request.Request(
                    f"{base_url}/{fname}",
                    headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
                )
                with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out_f:
                    while True:
                        chunk = resp.read(1024 * 512)
                        if not chunk:
                            break
                        out_f.write(chunk)
                tmp.replace(dest)
            if all((model_dir / fname).exists() for fname in WHISPER_REQUIRED_FILES):
                return model_dir
        except Exception as exc:
            last_err = exc

    raise FileNotFoundError(
        f"未找到或无法下载 Whisper Large-v3-Turbo 模型 ({model_dir})：{last_err}"
    )


class SenseVoiceEngine:
    """Fast lightweight offline ASR engine powered by SenseVoice-Small via sherpa-onnx (CPU)."""

    def __init__(self, model_dir: Path = DEFAULT_MODEL_DIR) -> None:
        self._model_dir = model_dir
        self._recognizer: Optional[sherpa_onnx.OfflineRecognizer] = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._recognizer is not None

    def load(self) -> None:
        if self._recognizer is not None:
            return
        model_path, tokens_path = find_model_files(self._model_dir)
        recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(model_path),
            tokens=str(tokens_path),
            language="auto",
            use_itn=True,
            num_threads=2,
            provider="cpu",
            debug=False,
        )
        self._recognizer = recognizer

    def transcribe(self, audio: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> str:
        if self._recognizer is None:
            raise RuntimeError("语音识别模型尚未加载完成")
        samples = _prepare_audio(audio, sample_rate)
        if samples is None:
            return ""

        with self._lock:
            stream = self._recognizer.create_stream()
            stream.accept_waveform(sample_rate, samples)
            self._recognizer.decode_stream(stream)
            raw_text = str(stream.result.text)

        cleaned = _SPECIAL_TAG_RE.sub("", raw_text).strip()
        return to_simplified_chinese(cleaned)


class WhisperCpuEngine:
    """High-accuracy offline Chinese+English ASR engine via faster-whisper on CPU (0 MB GPU VRAM)."""

    def __init__(self, model_dir: Path = WHISPER_MODEL_DIR) -> None:
        self._model_dir = model_dir
        self._model = None
        self._supports_hotwords = False
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self._model is not None:
            return
        ensure_whisper_model_downloaded(self._model_dir)

        from faster_whisper import WhisperModel

        cpu_threads = max(4, min(8, os.cpu_count() or 8))
        model = WhisperModel(
            str(self._model_dir),
            device="cpu",
            compute_type="int8",
            cpu_threads=cpu_threads,
            num_workers=1,
            local_files_only=True,
        )
        try:
            sig = inspect.signature(model.transcribe)
            self._supports_hotwords = "hotwords" in sig.parameters
        except Exception:
            self._supports_hotwords = False
        self._model = model

    def transcribe(self, audio: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> str:
        if self._model is None:
            raise RuntimeError("高精度离线语音模型尚未加载完成")
        samples = _prepare_audio(audio, sample_rate)
        if samples is None:
            return ""

        duration_sec = float(samples.size) / float(sample_rate)
        rms = float(np.sqrt(np.mean(samples * samples)))

        hotwords_list = load_hotwords()
        initial_prompt, hotwords_str = build_whisper_prompt_and_hotwords(hotwords_list)

        kwargs: dict = {
            "language": "zh",
            "beam_size": 2,
            "best_of": 1,
            "vad_filter": True,
            "vad_parameters": {
                "min_silence_duration_ms": 400,
                "speech_pad_ms": 200,
            },
            "condition_on_previous_text": False,
            "initial_prompt": initial_prompt,
        }
        if self._supports_hotwords and hotwords_str:
            kwargs["hotwords"] = hotwords_str

        with self._lock:
            try:
                segments_gen, _info = self._model.transcribe(samples, **kwargs)
                segments = list(segments_gen)
            except TypeError:
                kwargs.pop("hotwords", None)
                segments_gen, _info = self._model.transcribe(samples, **kwargs)
                segments = list(segments_gen)

        raw_text = "".join(seg.text for seg in segments if seg.text).strip()
        if is_whisper_hallucination(raw_text, duration_sec, rms):
            return ""
        return to_simplified_chinese(raw_text)


class WhisperGpuLazyEngine:
    """
    On-demand CUDA Whisper Large-v3-Turbo worker subprocess:
    - 0 MB GPU VRAM when idle (worker process exits after `idle_unload_seconds` to reclaim CUDA context too).
    - Prewarms asynchronously when recording starts so recognition finishes in ~0.3-0.6s.
    - Automatically falls back to WhisperCpuEngine if GPU/CUDA is unavailable or VRAM is full.
    """

    def __init__(
        self,
        cpu_fallback: WhisperCpuEngine,
        model_dir: Path = WHISPER_MODEL_DIR,
        idle_unload_seconds: float = GPU_IDLE_UNLOAD_SECONDS,
        on_state_changed: Optional[Callable[[bool], None]] = None,
    ) -> None:
        self._cpu_fallback = cpu_fallback
        self._model_dir = model_dir
        self._idle_unload_seconds = float(idle_unload_seconds)
        self._on_state_changed = on_state_changed

        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[str]] = None
        self._ready = False
        self._idle_timer: Optional[threading.Timer] = None
        self._prewarm_thread: Optional[threading.Thread] = None
        self._last_used_at: float = 0.0
        self._last_used_cpu_fallback = False

    @property
    def is_gpu_active(self) -> bool:
        proc = self._proc
        return proc is not None and proc.poll() is None and self._ready

    @property
    def last_used_cpu_fallback(self) -> bool:
        return self._last_used_cpu_fallback

    def _notify_state(self, active: bool) -> None:
        if self._on_state_changed is not None:
            try:
                self._on_state_changed(active)
            except Exception:
                pass

    def _cancel_idle_timer(self) -> None:
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _reset_idle_timer(self) -> None:
        self._cancel_idle_timer()
        if self._idle_unload_seconds <= 0:
            return
        timer = threading.Timer(self._idle_unload_seconds, self._on_idle_timeout)
        timer.daemon = True
        timer.start()
        self._idle_timer = timer

    def _on_idle_timeout(self) -> None:
        with self._lock:
            if self._proc is None:
                return
            elapsed = time.monotonic() - self._last_used_at
            if elapsed + 0.1 < self._idle_unload_seconds:
                self._reset_idle_timer()
                return
        self.unload()

    def _ensure_worker_locked(self) -> bool:
        if self._proc is not None and self._proc.poll() is None and self._ready:
            return True

        self._terminate_worker_locked()
        ensure_whisper_model_downloaded(self._model_dir)

        worker_script = APP_DIR / "gpu_whisper_worker.py"
        if not worker_script.exists():
            return False

        creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        try:
            proc = subprocess.Popen(
                [sys.executable, str(worker_script)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                cwd=str(APP_DIR),
                creationflags=creationflags,
            )
        except Exception:
            return False

        assert proc.stdout is not None
        ready_line = proc.stdout.readline()
        if not ready_line:
            self._kill_proc(proc)
            return False

        try:
            resp = json.loads(ready_line.strip())
        except Exception:
            self._kill_proc(proc)
            return False

        if not resp.get("ok"):
            self._kill_proc(proc)
            return False

        self._proc = proc
        self._ready = True
        self._last_used_at = time.monotonic()
        self._notify_state(True)
        return True

    @staticmethod
    def _kill_proc(proc: subprocess.Popen[str]) -> None:
        try:
            proc.kill()
        except Exception:
            pass
        try:
            proc.wait(timeout=2.0)
        except Exception:
            pass

    def _terminate_worker_locked(self) -> None:
        self._cancel_idle_timer()
        proc = self._proc
        was_active = self._ready
        self._proc = None
        self._ready = False
        if proc is not None:
            try:
                if proc.poll() is None and proc.stdin is not None:
                    proc.stdin.write(json.dumps({"cmd": "exit"}) + "\n")
                    proc.stdin.flush()
                    proc.wait(timeout=1.5)
            except Exception:
                pass
            if proc.poll() is None:
                self._kill_proc(proc)
        if was_active:
            self._notify_state(False)

    def prewarm(self) -> None:
        """Start loading GPU worker asynchronously while the user begins speaking."""
        if self.is_gpu_active:
            with self._lock:
                self._last_used_at = time.monotonic()
                self._reset_idle_timer()
            return
        if self._prewarm_thread is not None and self._prewarm_thread.is_alive():
            return

        def _warm() -> None:
            with self._lock:
                if self._ensure_worker_locked():
                    self._reset_idle_timer()

        t = threading.Thread(target=_warm, daemon=True)
        self._prewarm_thread = t
        t.start()

    def unload(self) -> None:
        with self._lock:
            self._terminate_worker_locked()

    def _fallback_cpu(self, audio: np.ndarray, sample_rate: int) -> str:
        self._last_used_cpu_fallback = True
        if not self._cpu_fallback.is_loaded:
            self._cpu_fallback.load()
        return self._cpu_fallback.transcribe(audio, sample_rate)

    def transcribe(self, audio: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> str:
        samples = _prepare_audio(audio, sample_rate)
        if samples is None:
            return ""

        self._last_used_cpu_fallback = False
        audio_b64 = base64.b64encode(samples.tobytes()).decode("ascii")
        req_payload = {
            "cmd": "transcribe",
            "audio_b64": audio_b64,
            "sample_rate": sample_rate,
            "hotwords": load_hotwords(),
        }

        with self._lock:
            if not self._ensure_worker_locked():
                return self._fallback_cpu(samples, sample_rate)

            proc = self._proc
            assert proc is not None and proc.stdin is not None and proc.stdout is not None
            try:
                proc.stdin.write(json.dumps(req_payload, ensure_ascii=False) + "\n")
                proc.stdin.flush()
                raw_resp = proc.stdout.readline()
                if not raw_resp:
                    self._terminate_worker_locked()
                    return self._fallback_cpu(samples, sample_rate)
                resp = json.loads(raw_resp.strip())
            except Exception:
                self._terminate_worker_locked()
                return self._fallback_cpu(samples, sample_rate)

            if not resp.get("ok"):
                self._terminate_worker_locked()
                return self._fallback_cpu(samples, sample_rate)

            self._last_used_at = time.monotonic()
            self._reset_idle_timer()
            return str(resp.get("text", "")).strip()


class HybridOfflineASREngine:
    """
    Three-mode offline ASR engine:
    - whisper_gpu_lazy (default): 0 MB VRAM idle; prewarms GPU during speech, ~0.3-0.6s finalize, 60s idle auto-unload, CPU OOM fallback.
    - whisper_cpu: Pure CPU Whisper Large-v3-Turbo + SenseVoice live draft preview (always 0 MB VRAM).
    - sensevoice_fast: SenseVoice only for instant ~0.2s recognition (always 0 MB VRAM).
    """

    def __init__(
        self,
        mode: str = ASR_MODE_WHISPER_GPU_LAZY,
        on_gpu_state_changed: Optional[Callable[[bool], None]] = None,
    ) -> None:
        self._mode = mode if mode in VALID_ASR_MODES else ASR_MODE_WHISPER_GPU_LAZY
        self._whisper_cpu = WhisperCpuEngine()
        self._whisper_gpu = WhisperGpuLazyEngine(
            cpu_fallback=self._whisper_cpu,
            on_state_changed=on_gpu_state_changed,
        )
        self._sensevoice = SenseVoiceEngine()
        self._load_lock = threading.Lock()

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def is_gpu_active(self) -> bool:
        return self._whisper_gpu.is_gpu_active

    @property
    def last_used_cpu_fallback(self) -> bool:
        return self._whisper_gpu.last_used_cpu_fallback

    def set_mode(self, mode: str) -> None:
        if mode in VALID_ASR_MODES:
            if mode != ASR_MODE_WHISPER_GPU_LAZY:
                self._whisper_gpu.unload()
            self._mode = mode

    @property
    def is_loaded(self) -> bool:
        if self._mode == ASR_MODE_WHISPER_GPU_LAZY:
            return self._sensevoice.is_loaded or all(
                (WHISPER_MODEL_DIR / f).exists() for f in WHISPER_REQUIRED_FILES
            )
        if self._mode == ASR_MODE_WHISPER_CPU:
            return self._whisper_cpu.is_loaded
        return self._sensevoice.is_loaded

    def load(self) -> None:
        with self._load_lock:
            if self._mode == ASR_MODE_WHISPER_GPU_LAZY:
                ensure_whisper_model_downloaded()
                self._sensevoice.load()
            elif self._mode == ASR_MODE_WHISPER_CPU:
                self._whisper_cpu.load()
                try:
                    self._sensevoice.load()
                except Exception:
                    pass
            else:
                self._sensevoice.load()

    def prewarm_for_recording(self) -> None:
        if self._mode == ASR_MODE_WHISPER_GPU_LAZY:
            self._whisper_gpu.prewarm()

    def unload_gpu(self) -> None:
        self._whisper_gpu.unload()

    def shutdown(self) -> None:
        self._whisper_gpu.unload()

    def transcribe_preview(self, audio: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> str:
        if self._sensevoice.is_loaded:
            return self._sensevoice.transcribe(audio, sample_rate)
        return ""

    def transcribe_final(self, audio: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> str:
        if self._mode == ASR_MODE_WHISPER_GPU_LAZY:
            return self._whisper_gpu.transcribe(audio, sample_rate)
        if self._mode == ASR_MODE_WHISPER_CPU:
            return self._whisper_cpu.transcribe(audio, sample_rate)
        return self._sensevoice.transcribe(audio, sample_rate)

    def transcribe(self, audio: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> str:
        return self.transcribe_final(audio, sample_rate)
