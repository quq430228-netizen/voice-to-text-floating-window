from __future__ import annotations

import base64
import contextlib
import inspect
import json
import os
import sys

# Redirect standard output writes inside third-party libs to stderr so stdout stays pure JSON lines.
_PROTO_OUT = sys.stdout
if _PROTO_OUT is None:
    _PROTO_OUT = open(os.devnull, "w", encoding="utf-8")

from config import (
    TARGET_SAMPLE_RATE,
    WHISPER_MODEL_DIR,
    build_whisper_prompt_and_hotwords,
    is_whisper_hallucination,
    load_hotwords,
    register_nvidia_dll_dirs,
    to_simplified_chinese,
)

register_nvidia_dll_dirs()

import numpy as np  # noqa: E402


def _emit(payload: dict) -> None:
    _PROTO_OUT.write(json.dumps(payload, ensure_ascii=False) + "\n")
    _PROTO_OUT.flush()


def main() -> int:
    try:
        with contextlib.redirect_stdout(sys.stderr):
            from faster_whisper import WhisperModel

            model = WhisperModel(
                str(WHISPER_MODEL_DIR),
                device="cuda",
                compute_type="int8",
                local_files_only=True,
            )
            try:
                supports_hotwords = "hotwords" in inspect.signature(model.transcribe).parameters
            except Exception:
                supports_hotwords = False
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        is_oom = "out of memory" in err_msg.lower() or "cublas" in err_msg.lower() or "cuda" in err_msg.lower()
        _emit({"ok": False, "event": "ready", "oom": is_oom, "error": err_msg})
        return 1

    _emit({"ok": True, "event": "ready"})

    while True:
        raw_line = sys.stdin.readline()
        if not raw_line:
            break
        line = raw_line.strip()
        if not line:
            continue

        try:
            req = json.loads(line)
        except Exception as exc:
            _emit({"ok": False, "error": f"invalid JSON: {exc}"})
            continue

        cmd = req.get("cmd")
        if cmd == "ping":
            _emit({"ok": True})
            continue

        if cmd == "exit":
            _emit({"ok": True})
            break

        if cmd == "transcribe":
            try:
                raw_bytes = base64.b64decode(req["audio_b64"])
                samples = np.frombuffer(raw_bytes, dtype=np.float32).copy()
                sample_rate = int(req.get("sample_rate", TARGET_SAMPLE_RATE))
                hotwords_list = req.get("hotwords") or load_hotwords()
                initial_prompt, hotwords_str = build_whisper_prompt_and_hotwords(hotwords_list)

                duration_sec = float(samples.size) / float(sample_rate)
                rms = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0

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
                if supports_hotwords and hotwords_str:
                    kwargs["hotwords"] = hotwords_str

                with contextlib.redirect_stdout(sys.stderr):
                    try:
                        segments_gen, _info = model.transcribe(samples, **kwargs)
                        segments = list(segments_gen)
                    except TypeError:
                        kwargs.pop("hotwords", None)
                        segments_gen, _info = model.transcribe(samples, **kwargs)
                        segments = list(segments_gen)

                raw_text = "".join(seg.text for seg in segments if seg.text).strip()
                if is_whisper_hallucination(raw_text, duration_sec, rms):
                    _emit({"ok": True, "text": ""})
                else:
                    _emit({"ok": True, "text": to_simplified_chinese(raw_text)})
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                lower = err_msg.lower()
                is_oom = "out of memory" in lower or "cuda" in lower or "cublas" in lower or "alloc" in lower
                _emit({"ok": False, "oom": is_oom, "error": err_msg})
            continue

        _emit({"ok": False, "error": f"unknown command: {cmd}"})

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
