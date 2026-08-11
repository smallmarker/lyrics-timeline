"""歌词清洗模块

负责清洗原始歌词文本：
- 移除 LRC 元数据标签（[ar:], [ti:], [al:] 等）
- 移除已有时间戳（[00:12.34] 格式）
- 清洗括号内的备注/和声标注
- 处理中英文混合歌词
- 规范化空白和空行
"""

import re
from typing import List
from dataclasses import dataclass


@dataclass
class LyricsLine:
    """清洗后的歌词行"""

    text: str  # 纯文本歌词
    original: str  # 原始行（保留用于调试）
    is_empty: bool = False  # 是否为空行/间奏


# ─── 正则模式 ─────────────────────────────────────────────

# LRC 元数据标签: [ar:artist], [ti:title], [al:album], [by:maker], [offset:0] 等
RE_META_TAG = re.compile(
    r"^\s*\[\s*(?:ar|ti|al|by|offset|hash|sign|qq|total|tool)\s*:[^\]]*\]\s*$",
    re.IGNORECASE,
)

# LRC 时间戳: [00:12.34] 或 [00:12] 或 [00:12.345]
RE_TIMESTAMP = re.compile(
    r"\[(\d{1,3}:\d{2}(?:\.\d{1,3})?)\]"
)

# 行首序号标记: "1.", "01.", "1)" 等
RE_LINE_NUMBER = re.compile(
    r"^\s*\d{1,3}[.)]\s*"
)

# 括号备注/和声: (和声), (backing vocal), （备注） 等
RE_PAREN_ANNOTATION = re.compile(
    r"[（(](?:和声|伴唱|合声|backing|harmony|ad[- ]?lib|chorus|echo|whisper|吟唱|间奏|尾奏|前奏)[^)）]*[)）]",
    re.IGNORECASE,
)

# 纯音乐标记行: ♪, ♫, 【间奏】, [间奏], (间奏) 等
RE_MUSIC_MARKER = re.compile(
    r"^\s*(?:[♪♫♬🎵🎶]+\s*|【[^】]*】\s*|\[[^\]]*间奏[^\]]*\]\s*|\([^\)]*间奏[^\)]*\)\s*)+$"
)

# 多余空白
RE_EXTRA_SPACE = re.compile(r"[ \t]+")


def clean_lyrics(raw_text: str, remove_annotations: bool = True) -> List[LyricsLine]:
    """清洗歌词文本，返回 LyricsLine 列表

    Args:
        raw_text: 原始歌词文本
        remove_annotations: 是否移除括号内的和声/备注标注

    Returns:
        清洗后的歌词行列表
    """
    lines = raw_text.splitlines()
    result: List[LyricsLine] = []

    for raw_line in lines:
        line = raw_line.strip()

        # 跳过空行（保留为间奏标记）
        if not line:
            if result and not result[-1].is_empty:
                result.append(LyricsLine(text="", original=raw_line, is_empty=True))
            continue

        # 跳过 LRC 元数据标签
        if RE_META_TAG.match(line):
            continue

        # 移除行内时间戳
        line = RE_TIMESTAMP.sub("", line).strip()
        if not line:
            continue

        # 跳过纯音乐标记行
        if RE_MUSIC_MARKER.match(line):
            if result and not result[-1].is_empty:
                result.append(LyricsLine(text="", original=raw_line, is_empty=True))
            continue

        # 移除行首序号
        line = RE_LINE_NUMBER.sub("", line)

        # 移除括号备注（可选）
        if remove_annotations:
            line = RE_PAREN_ANNOTATION.sub("", line).strip()

        # 规范化空白
        line = RE_EXTRA_SPACE.sub(" ", line).strip()

        if not line:
            continue

        result.append(LyricsLine(text=line, original=raw_line))

    # 移除首尾空行
    while result and result[0].is_empty:
        result.pop(0)
    while result and result[-1].is_empty:
        result.pop()

    return result


def detect_language(text: str) -> str:
    """粗略检测歌词的主要语言

    Returns:
        "zh" | "en" | "ja" | "ko" | "mixed"
    """
    chinese_chars = len(re.findall(r"[\u4e00-\u9fff]", text))
    english_words = len(re.findall(r"[a-zA-Z]+", text))
    japanese_chars = len(re.findall(r"[\u3040-\u309f\u30a0-\u30ff]", text))
    korean_chars = len(re.findall(r"[\uac00-\ud7af]", text))

    total = chinese_chars + english_words + japanese_chars + korean_chars
    if total == 0:
        return "en"

    zh_ratio = chinese_chars / total
    en_ratio = english_words / total
    ja_ratio = japanese_chars / total
    ko_ratio = korean_chars / total

    # 主要语言占比超过 60% 则判定为该语言
    if zh_ratio > 0.6:
        return "zh"
    elif en_ratio > 0.6:
        return "en"
    elif ja_ratio > 0.6:
        return "ja"
    elif ko_ratio > 0.6:
        return "ko"
    else:
        return "mixed"


def load_lyrics_file(filepath: str) -> str:
    """加载歌词文件，自动检测编码

    支持 UTF-8, GBK, UTF-16 等常见编码
    """
    encodings = ["utf-8", "utf-8-sig", "gbk", "gb2312", "utf-16", "latin-1"]

    for enc in encodings:
        try:
            with open(filepath, "r", encoding=enc) as f:
                return f.read()
        except (UnicodeDecodeError, UnicodeError):
            continue

    raise ValueError(f"无法检测文件编码: {filepath}")
