"""Whisper 强制对齐模块

核心对齐引擎，使用 WhisperX 实现：
1. Whisper 转录获取粗粒度分段
2. wav2vec2 强制对齐获取词级别时间戳
3. 将用户歌词行映射到词级别时间戳，生成行级别时间轴
"""

import re
import unicodedata
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple

import numpy as np

from .lyrics_cleaner import LyricsLine


@dataclass
class AlignedWord:
    """对齐后的单词"""

    word: str
    start: float
    end: float
    score: float = 0.0


@dataclass
class AlignedLine:
    """对齐后的歌词行"""

    text: str
    start: float
    end: float
    words: List[AlignedWord] = field(default_factory=list)


@dataclass
class AlignmentResult:
    """完整对齐结果"""

    lines: List[AlignedLine]
    language: str
    duration: float


# ─── WhisperX 对齐引擎 ─────────────────────────────────────


def align_with_whisperx(
    audio_path: str,
    lyrics_lines: List[LyricsLine],
    language: str = "auto",
    device: str = "auto",
    compute_type: str = "float16",
    whisper_model: str = "large-v2",
    batch_size: int = 16,
) -> AlignmentResult:
    """使用 WhisperX 进行强制对齐

    Args:
        audio_path: 音频文件路径
        lyrics_lines: 清洗后的歌词行列表
        language: 语言代码 ("zh", "en", "auto")
        device: 计算设备 ("auto", "cpu", "cuda")
        compute_type: 计算精度 ("float16", "int8", "float32")
        whisper_model: Whisper 模型名称
        batch_size: 批处理大小

    Returns:
        AlignmentResult 包含每行歌词的时间戳
    """
    try:
        import whisperx
        import torch
    except ImportError:
        raise ImportError(
            "请安装 whisperx: pip install whisperx\n"
            "详见: https://github.com/m-bain/whisperX"
        )

    # ── 设备选择 ──
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    if device == "cpu":
        compute_type = "int8"  # CPU 使用 int8 加速

    # ── 语言检测 ──
    if language == "auto":
        language = _detect_audio_language(whisperx, audio_path, device, compute_type)

    # ── 1. Whisper 转录 ──
    model = whisperx.load_model(
        whisper_model,
        device=device,
        compute_type=compute_type,
        language=language,
    )

    audio = whisperx.load_audio(audio_path)
    result = model.transcribe(audio, batch_size=batch_size, language=language)
    duration = len(audio) / 16000  # whisperx 加载的音频是 16kHz

    # ── 2. 强制对齐获取词级别时间戳 ──
    model_a, metadata = whisperx.load_align_model(
        language_code=language, device=device
    )
    aligned_result = whisperx.align(
        result["segments"],
        model_a,
        metadata,
        audio,
        device,
        return_char_alignments=False,
    )

    # ── 3. 提取词级别时间戳 ──
    words = _extract_words(aligned_result)

    # ── 4. 将用户歌词行映射到词级别时间戳 ──
    aligned_lines = _map_lyrics_to_words(lyrics_lines, words, language)

    # ── 5. 清理模型释放显存 ──
    del model, model_a
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return AlignmentResult(
        lines=aligned_lines,
        language=language,
        duration=duration,
    )


def align_with_faster_whisper(
    audio_path: str,
    lyrics_lines: List[LyricsLine],
    language: str = "auto",
    device: str = "auto",
    compute_type: str = "float16",
    model_size: str = "large-v2",
) -> AlignmentResult:
    """使用 faster-whisper 转录（回退方案，无词级别对齐）

    当 whisperX 不可用时，使用 faster-whisper 的 segment 级别时间戳，
    结合歌词行数进行时间均匀分配。精度较低但不依赖 wav2vec2。

    Args:
        audio_path: 音频文件路径
        lyrics_lines: 清洗后的歌词行列表
        language: 语言代码
        device: 计算设备
        compute_type: 计算精度
        model_size: 模型大小

    Returns:
        AlignmentResult
    """
    try:
        from faster_whisper import WhisperModel
        import torch
    except ImportError:
        raise ImportError("请安装 faster-whisper: pip install faster-whisper")

    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    if device == "cpu":
        compute_type = "int8"

    model = WhisperModel(model_size, device=device, compute_type=compute_type)

    lang = language if language != "auto" else None
    segments, info = model.transcribe(
        audio_path,
        language=lang,
        word_timestamps=True,
        vad_filter=False,  # 歌曲音频禁用 VAD，背景音乐会被误判为非语音
    )

    duration = info.duration
    detected_lang = info.language

    # 提取带词级别时间戳的结果，同时保留 segment 信息
    words = []
    segments_data = []  # 保留 segment 级别信息用于回退
    for seg in segments:
        segments_data.append({
            "start": seg.start,
            "end": seg.end,
            "text": seg.text.strip(),
        })
        if seg.words:
            for w in seg.words:
                words.append(AlignedWord(
                    word=w.word.strip(),
                    start=w.start,
                    end=w.end,
                    score=0.0,
                ))

    if words:
        aligned_lines = _map_lyrics_to_words(lyrics_lines, words, detected_lang)
    elif segments_data:
        # 回退：利用 segment 时间戳按文本长度比例分配
        aligned_lines = _fallback_segment_align_with_segments(
            lyrics_lines, segments_data
        )
    else:
        # 最终回退：均匀分配
        aligned_lines = _fallback_segment_align(lyrics_lines, duration)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return AlignmentResult(
        lines=aligned_lines,
        language=detected_lang,
        duration=duration,
    )


# ─── 内部工具函数 ──────────────────────────────────────────


def _detect_audio_language(whisperx, audio_path: str, device: str, compute_type: str) -> str:
    """检测音频语言"""
    try:
        audio = whisperx.load_audio(audio_path)
        # 取前 30 秒用于检测
        audio_sample = audio[:16000 * 30] if len(audio) > 16000 * 30 else audio

        model = whisperx.load_model("tiny", device=device, compute_type=compute_type)
        result = model.transcribe(audio_sample)

        # 根据检测到的语言映射
        lang = result.get("language", "en")
        lang_map = {
            "zh": "zh",
            "en": "en",
            "ja": "ja",
            "ko": "ko",
        }
        return lang_map.get(lang, "en")
    except Exception:
        return "en"


def _extract_words(aligned_result: dict) -> List[AlignedWord]:
    """从 WhisperX 对齐结果中提取词级别时间戳"""
    words = []

    segments = aligned_result.get("segments", [])
    for seg in segments:
        for w in seg.get("words", []):
            word_text = w.get("word", "").strip()
            if not word_text:
                continue

            start = w.get("start", 0.0)
            end = w.get("end", 0.0)
            score = w.get("score", 0.0)

            if start is None or end is None:
                continue

            words.append(AlignedWord(
                word=word_text,
                start=float(start),
                end=float(end),
                score=float(score) if score else 0.0,
            ))

    return words


def _normalize_text(text: str, language: str) -> str:
    """文本规范化，用于匹配对比

    移除标点、空格、大小写统一，方便进行文本对齐匹配
    """
    # Unicode 规范化
    text = unicodedata.normalize("NFKC", text)

    if language in ("en", "ja", "ko"):
        text = text.lower()

    # 移除所有标点符号和空白（保留 ASCII 单词字符 + 中日韩常用字符）
    text = re.sub(r"[^\w\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff\uac00-\ud7af]", "", text)

    return text


def _map_lyrics_to_words(
    lyrics_lines: List[LyricsLine],
    words: List[AlignedWord],
    language: str,
) -> List[AlignedLine]:
    """将用户歌词行映射到词级别时间戳

    策略：
    1. 将所有歌词行拼接为完整文本
    2. 将所有对齐词拼接为完整文本
    3. 使用字符级对齐将歌词行映射到词时间戳
    """
    if not words:
        return _fallback_segment_align(lyrics_lines, 0.0)

    # 过滤掉空行
    content_lines = [l for l in lyrics_lines if not l.is_empty]
    if not content_lines:
        return []

    # 构建歌词字符序列（记录每个字符属于哪一行）
    char_to_line: List[int] = []
    lyrics_chars = ""
    for i, line in enumerate(content_lines):
        norm = _normalize_text(line.text, language)
        lyrics_chars += norm
        char_to_line.extend([i] * len(norm))

    # 构建词字符序列（记录每个字符属于哪个词）
    word_chars = ""
    char_to_word: List[int] = []
    for j, w in enumerate(words):
        norm = _normalize_text(w.word, language)
        word_chars += norm
        char_to_word.extend([j] * len(norm))

    # 使用编辑距离进行字符级对齐
    line_timestamps = _greedy_char_align(
        lyrics_chars, char_to_line, word_chars, char_to_word, words, content_lines
    )

    return line_timestamps


def _levenshtein_align(
    lyrics_chars: str,
    word_chars: str,
) -> List[Tuple[int, int]]:
    """基于编辑距离的字符级对齐（DTW 思想简化版）

    构建歌词字符与词字符之间的编辑距离矩阵，
    回溯得到每个歌词字符对应的词字符位置映射。

    Returns:
        mapping: List[(lyrics_idx, word_idx)] 每个歌词字符对应的词字符索引
    """
    n = len(lyrics_chars)
    m = len(word_chars)

    if n == 0 or m == 0:
        return []

    # 限制矩阵大小，避免超长文本内存溢出
    # numpy int16 矩阵: 3000×3000 ≈ 18MB，可接受
    MAX_SIZE = 3000
    if n > MAX_SIZE or m > MAX_SIZE:
        return _ratio_mapping(lyrics_chars, word_chars)

    # 构建编辑距离矩阵（使用 numpy int16 减少内存占用）
    dp = np.zeros((n + 1, m + 1), dtype=np.int16)
    dp[:, 0] = np.arange(n + 1, dtype=np.int16)
    dp[0, :] = np.arange(m + 1, dtype=np.int16)

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if lyrics_chars[i - 1] == word_chars[j - 1]:
                cost = 0
            else:
                cost = 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,      # 删除
                dp[i][j - 1] + 1,      # 插入
                dp[i - 1][j - 1] + cost,  # 替换/匹配
            )

    # 回溯得到对齐路径
    mapping: List[Tuple[int, int]] = []
    i, j = n, m
    while i > 0 and j > 0:
        if lyrics_chars[i - 1] == word_chars[j - 1]:
            mapping.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif dp[i][j] == dp[i - 1][j - 1] + 1:
            # 替换：仍然建立映射
            mapping.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif dp[i][j] == dp[i - 1][j] + 1:
            # 删除歌词字符：映射到最近的词字符
            mapping.append((i - 1, min(j, m - 1)))
            i -= 1
        else:
            # 插入词字符：跳过
            j -= 1

    mapping.reverse()
    return mapping


def _ratio_mapping(
    lyrics_chars: str,
    word_chars: str,
) -> List[Tuple[int, int]]:
    """比例映射回退（用于超长文本）"""
    mapping: List[Tuple[int, int]] = []
    total_lyrics = max(len(lyrics_chars), 1)
    total_words = max(len(word_chars), 1)

    for i in range(len(lyrics_chars)):
        ratio = i / total_lyrics
        j = min(int(ratio * total_words), len(word_chars) - 1)
        mapping.append((i, j))

    return mapping


def _greedy_char_align(
    lyrics_chars: str,
    char_to_line: List[int],
    word_chars: str,
    char_to_word: List[int],
    words: List[AlignedWord],
    content_lines: List[LyricsLine],
) -> List[AlignedLine]:
    """基于编辑距离的字符级对齐

    使用 Levenshtein 编辑距离对齐歌词字符与词字符，
    从而精确确定每行歌词对应的词时间戳
    """
    result: List[AlignedLine] = []
    num_lines = len(content_lines)

    if num_lines == 0:
        return result

    # 使用编辑距离对齐获取歌词字符 → 词字符的映射
    char_mapping = _levenshtein_align(lyrics_chars, word_chars)

    # 建立歌词字符索引 → 词字符索引的查找表
    lyrics_to_word_idx: Dict[int, int] = {}
    for l_idx, w_idx in char_mapping:
        lyrics_to_word_idx[l_idx] = w_idx

    # 预计算每行歌词在 char_to_line 中的起止索引，避免重复遍历
    line_ranges: List[Tuple[int, int]] = []
    for line_idx in range(num_lines):
        start = None
        end = None
        for i, l in enumerate(char_to_line):
            if l == line_idx:
                if start is None:
                    start = i
                end = i
        line_ranges.append((start, end) if start is not None else (None, None))

    # 对每行歌词，找到其起止字符对应的词时间戳
    for line_idx in range(num_lines):
        line_char_start, line_char_end = line_ranges[line_idx]

        if line_char_start is None:
            # 该行没有字符（不应该出现），跳过
            result.append(AlignedLine(
                text=content_lines[line_idx].text,
                start=0.0,
                end=0.0,
            ))
            continue

        # 通过映射找到对应的词字符索引
        w_char_start = lyrics_to_word_idx.get(line_char_start, 0)
        w_char_end = lyrics_to_word_idx.get(line_char_end, len(word_chars) - 1 if word_chars else 0)

        # 从词字符索引映射到词索引
        if char_to_word and w_char_start < len(char_to_word):
            word_start_i = char_to_word[w_char_start]
        else:
            word_start_i = 0

        if char_to_word and w_char_end < len(char_to_word):
            word_end_i = char_to_word[w_char_end]
        else:
            word_end_i = len(words) - 1 if words else 0

        word_start_i = max(0, min(word_start_i, len(words) - 1)) if words else 0
        word_end_i = max(0, min(word_end_i, len(words) - 1)) if words else 0

        if word_start_i > word_end_i:
            word_start_i, word_end_i = word_end_i, word_start_i

        # 获取时间戳
        start_time = words[word_start_i].start if words else 0.0
        end_time = words[word_end_i].end if words else 0.0

        line_words = words[word_start_i: word_end_i + 1] if words else []

        result.append(AlignedLine(
            text=content_lines[line_idx].text,
            start=start_time,
            end=end_time,
            words=line_words,
        ))

    # 后处理：确保时间戳单调递增且无重叠
    result = _fix_overlapping(result)

    return result


def _fix_overlapping(lines: List[AlignedLine]) -> List[AlignedLine]:
    """修复时间戳重叠问题"""
    if len(lines) <= 1:
        return lines

    for i in range(1, len(lines)):
        prev = lines[i - 1]
        curr = lines[i]

        # 当前行的开始不能早于上一行的结束
        if curr.start < prev.end:
            curr.start = prev.end

        # 当前行的结束不能早于开始
        if curr.end < curr.start:
            curr.end = curr.start + 0.5  # 最少 0.5 秒

    return lines


def _fallback_segment_align(
    lyrics_lines: List[LyricsLine], duration: float
) -> List[AlignedLine]:
    """回退方案：按行数均匀分配时间"""
    content_lines = [l for l in lyrics_lines if not l.is_empty]
    if not content_lines:
        return []

    n = len(content_lines)
    segment_duration = duration / n if n > 0 else 0

    result = []
    for i, line in enumerate(content_lines):
        start = i * segment_duration
        end = (i + 1) * segment_duration
        result.append(AlignedLine(
            text=line.text,
            start=start,
            end=end,
        ))

    return result


def _fallback_segment_align_with_segments(
    lyrics_lines: List[LyricsLine],
    segments: List[Dict],
) -> List[AlignedLine]:
    """回退方案：利用 segment 时间戳按文本长度比例分配

    比均匀分配更精确，能反映歌曲中不同段落的实际节奏变化。
    将歌词行按字符数比例映射到 segment 的时间范围上。
    """
    content_lines = [l for l in lyrics_lines if not l.is_empty]
    if not content_lines:
        return []

    if not segments:
        return _fallback_segment_align(content_lines, 0.0)

    # 将所有 segment 拼接为完整时间线
    total_seg_chars = sum(len(s["text"]) for s in segments)
    if total_seg_chars == 0:
        duration = segments[-1]["end"] if segments else 0.0
        return _fallback_segment_align(content_lines, duration)

    # 计算每个歌词行的字符数
    total_lyrics_chars = sum(len(l.text) for l in content_lines)
    if total_lyrics_chars == 0:
        return _fallback_segment_align(content_lines, segments[-1]["end"])

    # 按字符比例将歌词行映射到 segment 时间线
    result: List[AlignedLine] = []
    lyrics_offset = 0  # 当前歌词行在总歌词字符中的偏移

    for line in content_lines:
        line_chars = len(line.text)
        # 该行歌词在总歌词中的起止比例
        ratio_start = lyrics_offset / total_lyrics_chars
        ratio_end = (lyrics_offset + line_chars) / total_lyrics_chars
        lyrics_offset += line_chars

        # 映射到 segment 时间线
        # 找到起止比例对应的 segment
        start_time = _ratio_to_time(segments, ratio_start, total_seg_chars)
        end_time = _ratio_to_time(segments, ratio_end, total_seg_chars)

        result.append(AlignedLine(
            text=line.text,
            start=start_time,
            end=end_time,
        ))

    return _fix_overlapping(result)


def _ratio_to_time(
    segments: List[Dict], ratio: float, total_chars: int
) -> float:
    """将字符比例映射到 segment 时间线上的具体时间点"""
    target_char = ratio * total_chars
    accumulated = 0

    for seg in segments:
        seg_chars = len(seg["text"])
        if accumulated + seg_chars >= target_char:
            # 在该 segment 内部线性插值
            inner_ratio = (target_char - accumulated) / max(seg_chars, 1)
            seg_duration = seg["end"] - seg["start"]
            return seg["start"] + inner_ratio * seg_duration
        accumulated += seg_chars

    # 超出范围，返回最后一个 segment 的结束时间
    return segments[-1]["end"]
