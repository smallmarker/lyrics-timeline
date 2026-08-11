"""歌词时间轴生成工具

基于 Whisper 强制对齐技术，支持中英文混合歌词，同时生成 SRT 和 LRC 格式。
"""

__version__ = "0.1.0"
__author__ = "lyrics-timeline"

from .lyrics_cleaner import clean_lyrics, load_lyrics_file, LyricsLine, detect_language
from .aligner import align_with_whisperx, align_with_faster_whisper, AlignedWord, AlignedLine, AlignmentResult
from .srt_writer import write_srt, format_srt_time
from .lrc_writer import write_lrc, format_lrc_time
from .audio import load_audio, AudioInfo

__all__ = [
    "clean_lyrics",
    "load_lyrics_file",
    "LyricsLine",
    "detect_language",
    "align_with_whisperx",
    "align_with_faster_whisper",
    "AlignedWord",
    "AlignedLine",
    "AlignmentResult",
    "write_srt",
    "format_srt_time",
    "write_lrc",
    "format_lrc_time",
    "load_audio",
    "AudioInfo",
]
