from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

APP_NAME = "语音转文字悬浮窗"
APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models"
BIN_DIR = APP_DIR / "bin"
FFMPEG_PATH = BIN_DIR / "ffmpeg.exe"
RECORDINGS_DIR = APP_DIR / "录音"
DEFAULT_MODEL_DIR = MODELS_DIR / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
WHISPER_MODEL_DIR = MODELS_DIR / "faster-whisper-large-v3-turbo"
HOTWORDS_PATH = APP_DIR / "hotwords.txt"
CONFIG_PATH = APP_DIR / "config.json"

ASR_MODE_WHISPER_GPU_LAZY = "whisper_gpu_lazy"
ASR_MODE_WHISPER_CPU = "whisper_cpu"
ASR_MODE_WHISPER = ASR_MODE_WHISPER_CPU
ASR_MODE_SENSEVOICE = "sensevoice_fast"
VALID_ASR_MODES = (
    ASR_MODE_WHISPER_GPU_LAZY,
    ASR_MODE_WHISPER_CPU,
    ASR_MODE_SENSEVOICE,
)

GPU_IDLE_UNLOAD_SECONDS = 60
TARGET_SAMPLE_RATE = 16000

HALLUCINATION_SUBSTRINGS = (
    "请不吝点赞",
    "订阅转发",
    "打赏支持",
    "字幕由",
    "字幕志愿者",
    "谢谢观看",
    "感謝觀看",
    "感谢观看",
    "Thanks for watching",
    "Thank you for watching",
    "Subscribe",
    "Amara.org",
)

DEFAULT_HOTWORDS = [
    # AI / 开发高频词
    "GitHub",
    "Skill",
    "Agent",
    "MCP",
    "Prompt",
    "API",
    "Claude",
    "Codex",
    "Antigravity",
    "ChatGPT",
    "Gemini",
    "DeepSeek",
    "Python",
    "Workflow",
    "Cursor",
    "Token",
    "Markdown",
    "JSON",
    "Bug",
    "Debug",
    # 设计 / 建筑 / 工程软件与常用缩写
    "PS",
    "CAD",
    "SU",
    "Photoshop",
    "AutoCAD",
    "SketchUp",
    "Premiere",
    "Audition",
    "InDesign",
    "PDF",
    "DXF",
    "3D",
    "4G",
    "CPU",
    "GPU",
    "WAV",
    "M4A",
    "MP3",
    "Windows",
]

_HOTWORDS_HEADER = """# 常用专业词 / 英文缩写热词表（一行一个，或用英文逗号分隔）
# 修改保存后，下次说话识别立即生效；以 # 开头的行会被忽略
# 可以随时把你常说的项目名、软件名、英文术语加在下面：

"""

_DLL_HANDLES: list[Any] = []


def register_nvidia_dll_dirs() -> list[Path]:
    """Register pip-installed NVIDIA CUDA DLL directories (e.g. nvidia/cublas/bin) on Windows."""
    added: list[Path] = []
    if sys.platform != "win32":
        return added

    search_roots: list[Path] = []
    for base in (Path(sys.prefix) / "Lib" / "site-packages" / "nvidia", APP_DIR / ".venv" / "Lib" / "site-packages" / "nvidia"):
        if base.exists() and base not in search_roots:
            search_roots.append(base)

    path_parts = os.environ.get("PATH", "").split(os.pathsep)
    for root in search_roots:
        for bin_dir in sorted(root.glob("*/bin")):
            if not bin_dir.is_dir():
                continue
            s_dir = str(bin_dir)
            if s_dir not in path_parts:
                path_parts.insert(0, s_dir)
            if hasattr(os, "add_dll_directory"):
                try:
                    _DLL_HANDLES.append(os.add_dll_directory(s_dir))
                except OSError:
                    pass
            added.append(bin_dir)

    if added:
        os.environ["PATH"] = os.pathsep.join(path_parts)
    return added


def ensure_hotwords_file() -> Path:
    if not HOTWORDS_PATH.exists():
        HOTWORDS_PATH.write_text(
            _HOTWORDS_HEADER + "\n".join(DEFAULT_HOTWORDS) + "\n",
            encoding="utf-8",
        )
    return HOTWORDS_PATH


def load_hotwords() -> list[str]:
    path = ensure_hotwords_file()
    terms: list[str] = []
    seen: set[str] = set()
    try:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            for part in line.replace("，", ",").split(","):
                word = part.strip()
                if word and word.lower() not in seen:
                    seen.add(word.lower())
                    terms.append(word)
    except Exception:
        return list(DEFAULT_HOTWORDS)
    return terms or list(DEFAULT_HOTWORDS)


def build_whisper_prompt_and_hotwords(hotwords_list: list[str]) -> tuple[str, str]:
    initial_prompt = (
        "以下是简体中文与英文夹杂的日常工作语音，请使用简体中文标点。常见词："
        + "、".join(hotwords_list[:40])
        + "。"
    )
    hotwords_str = " ".join(hotwords_list[:60])
    return initial_prompt, hotwords_str


def is_whisper_hallucination(text: str, duration_sec: float, rms: float) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    for marker in HALLUCINATION_SUBSTRINGS:
        if marker.lower() in stripped.lower():
            if duration_sec < 8.0 or rms < 0.03 or len(stripped) <= len(marker) + 12:
                return True
    return False


def to_simplified_chinese(text: str) -> str:
    clean = text.strip()
    if not clean:
        return ""
    import zhconv

    return zhconv.convert(clean, "zh-cn").strip()


def load_config() -> dict[str, Any]:
    if not CONFIG_PATH.exists():
        return {}
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {}


def save_config(cfg: dict[str, Any]) -> None:
    try:
        CONFIG_PATH.write_text(
            json.dumps(cfg, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass
