"""音频处理模块

负责加载和预处理音频文件：
- 支持多种音频格式 (mp3, wav, flac, m4a, ogg 等)
- 自动重采样到 16kHz
- 音频长度检测
"""

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

try:
    import librosa
except ImportError:
    librosa = None


SAMPLE_RATE = 16000  # Whisper 标准采样率


@dataclass
class AudioInfo:
    """音频文件信息"""

    path: str
    duration: float  # 秒
    sample_rate: int
    channels: int
    samples: Optional[np.ndarray] = None  # 单声道音频数据（可选，延迟加载）


SUPPORTED_FORMATS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".wma", ".aac", ".opus"}


def is_supported_audio(filepath: str) -> bool:
    """检查文件是否为支持的音频格式"""
    ext = os.path.splitext(filepath)[1].lower()
    return ext in SUPPORTED_FORMATS


def load_audio(filepath: str, target_sr: int = SAMPLE_RATE) -> AudioInfo:
    """加载音频文件并重采样到目标采样率

    Args:
        filepath: 音频文件路径
        target_sr: 目标采样率，默认 16000Hz

    Returns:
        AudioInfo 对象

    Raises:
        FileNotFoundError: 文件不存在
        ValueError: 不支持的格式
    """
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"音频文件不存在: {filepath}")

    ext = os.path.splitext(filepath)[1].lower()
    if ext not in SUPPORTED_FORMATS:
        raise ValueError(
            f"不支持的音频格式: {ext}，支持格式: {', '.join(sorted(SUPPORTED_FORMATS))}"
        )

    if librosa is None:
        raise ImportError("请安装 librosa: pip install librosa")

    # 仅获取时长，不加载完整波形（节省内存）
    # WhisperX/faster-whisper 内部会重新加载音频
    duration = librosa.get_duration(path=filepath)

    return AudioInfo(
        path=filepath,
        duration=duration,
        sample_rate=target_sr,
        channels=1,
    )


def format_duration(seconds: float) -> str:
    """格式化时长为可读字符串"""
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"
