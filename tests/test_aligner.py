"""对齐模块单元测试（不依赖 whisperx/faster-whisper）"""

import pytest

from lyrics_timeline.lyrics_cleaner import LyricsLine
from lyrics_timeline.aligner import (
    AlignedWord,
    AlignedLine,
    AlignmentResult,
    _normalize_text,
    _extract_words,
    _map_lyrics_to_words,
    _fix_overlapping,
    _fallback_segment_align,
    _fallback_segment_align_with_segments,
    _ratio_to_time,
    _levenshtein_align,
    _greedy_char_align,
)


# ─── 文本规范化 ────────────────────────────────────────────


class TestNormalizeText:
    """测试文本规范化函数"""

    def test_remove_punctuation(self):
        result = _normalize_text("Hello, world!", "en")
        assert "," not in result
        assert "!" not in result

    def test_lowercase_english(self):
        result = _normalize_text("Hello World", "en")
        assert result == "helloworld"

    def test_chinese_no_lowercase(self):
        result = _normalize_text("天青色等烟雨", "zh")
        assert result == "天青色等烟雨"

    def test_unicode_normalization(self):
        # 全角字符 → 半角
        result = _normalize_text("Ｈｅｌｌｏ", "en")
        assert result == "hello"

    def test_remove_spaces(self):
        result = _normalize_text("I believe", "en")
        assert " " not in result

    def test_korean_preserved(self):
        """韩文字符在规范化后应被保留"""
        result = _normalize_text("봄날은 간다", "ko")
        assert "봄" in result
        assert "간다" in result


# ─── Levenshtein 对齐 ──────────────────────────────────────


class TestLevenshteinAlign:
    """测试编辑距离对齐算法"""

    def test_identical_texts(self):
        mapping = _levenshtein_align("abc", "abc")
        assert len(mapping) == 3
        assert mapping == [(0, 0), (1, 1), (2, 2)]

    def test_shorter_lyrics(self):
        """歌词比词少（部分词被省略）"""
        mapping = _levenshtein_align("abc", "abcdef")
        # 每个歌词字符都应该有映射
        assert len(mapping) == 3

    def test_longer_lyrics(self):
        """歌词比词多"""
        mapping = _levenshtein_align("abcdef", "abc")
        assert len(mapping) == 6

    def test_empty_lyrics(self):
        mapping = _levenshtein_align("", "abc")
        assert mapping == []

    def test_empty_words(self):
        mapping = _levenshtein_align("abc", "")
        assert mapping == []

    def test_chinese_text(self):
        mapping = _levenshtein_align("天青色等烟雨", "天青色等烟雨")
        assert len(mapping) == 6

    def test_mismatched_text(self):
        """文本完全不同时仍然能产生映射"""
        mapping = _levenshtein_align("abc", "xyz")
        assert len(mapping) == 3  # 替换操作仍产生映射


# ─── 词时间戳提取 ─────────────────────────────────────────


class TestExtractWords:
    """测试从 WhisperX 结果中提取词时间戳"""

    def test_basic_extraction(self):
        aligned_result = {
            "segments": [
                {
                    "words": [
                        {"word": "天青", "start": 1.0, "end": 2.0, "score": 0.9},
                        {"word": "色等", "start": 2.0, "end": 3.0, "score": 0.8},
                    ]
                }
            ]
        }
        words = _extract_words(aligned_result)
        assert len(words) == 2
        assert words[0].word == "天青"
        assert words[0].start == 1.0
        assert words[0].score == 0.9

    def test_skip_empty_words(self):
        aligned_result = {
            "segments": [
                {
                    "words": [
                        {"word": "", "start": 1.0, "end": 2.0},
                        {"word": "  ", "start": 2.0, "end": 3.0},
                        {"word": "天青", "start": 3.0, "end": 4.0},
                    ]
                }
            ]
        }
        words = _extract_words(aligned_result)
        assert len(words) == 1
        assert words[0].word == "天青"

    def test_skip_none_timestamps(self):
        aligned_result = {
            "segments": [
                {
                    "words": [
                        {"word": "天青", "start": None, "end": 2.0},
                        {"word": "色等", "start": 2.0, "end": 3.0},
                    ]
                }
            ]
        }
        words = _extract_words(aligned_result)
        assert len(words) == 1

    def test_empty_segments(self):
        words = _extract_words({"segments": []})
        assert words == []

    def test_no_segments_key(self):
        words = _extract_words({})
        assert words == []


# ─── 时间戳重叠修复 ────────────────────────────────────────


class TestFixOverlapping:
    """测试时间戳重叠修复"""

    def test_no_overlap(self):
        lines = [
            AlignedLine(text="A", start=0.0, end=1.0),
            AlignedLine(text="B", start=2.0, end=3.0),
        ]
        result = _fix_overlapping(lines)
        assert result[0].start == 0.0
        assert result[1].start == 2.0

    def test_fix_overlap(self):
        lines = [
            AlignedLine(text="A", start=0.0, end=3.0),
            AlignedLine(text="B", start=1.0, end=4.0),  # 重叠
        ]
        result = _fix_overlapping(lines)
        assert result[1].start >= result[0].end

    def test_fix_inverted(self):
        """结束早于开始"""
        lines = [
            AlignedLine(text="A", start=0.0, end=5.0),
            AlignedLine(text="B", start=6.0, end=3.0),  # 倒置
        ]
        result = _fix_overlapping(lines)
        assert result[1].end >= result[1].start

    def test_single_line(self):
        lines = [AlignedLine(text="A", start=0.0, end=1.0)]
        result = _fix_overlapping(lines)
        assert result == lines

    def test_empty(self):
        assert _fix_overlapping([]) == []


# ─── 回退均匀分配 ──────────────────────────────────────────


class TestFallbackSegmentAlign:
    """测试均匀分配回退方案"""

    def test_basic(self):
        lyrics = [
            LyricsLine(text="第一行", original=""),
            LyricsLine(text="第二行", original=""),
        ]
        result = _fallback_segment_align(lyrics, 10.0)
        assert len(result) == 2
        assert result[0].start == 0.0
        assert abs(result[0].end - 5.0) < 0.01
        assert abs(result[1].start - 5.0) < 0.01
        assert abs(result[1].end - 10.0) < 0.01

    def test_skip_empty_lines(self):
        lyrics = [
            LyricsLine(text="第一行", original=""),
            LyricsLine(text="", original="", is_empty=True),
            LyricsLine(text="第二行", original=""),
        ]
        result = _fallback_segment_align(lyrics, 10.0)
        assert len(result) == 2

    def test_empty_input(self):
        assert _fallback_segment_align([], 10.0) == []

    def test_zero_duration(self):
        lyrics = [LyricsLine(text="测试", original="")]
        result = _fallback_segment_align(lyrics, 0.0)
        assert len(result) == 1
        assert result[0].start == 0.0
        assert result[0].end == 0.0


# ─── Segment 回退分配 ─────────────────────────────────────


class TestFallbackSegmentAlignWithSegments:
    """测试基于 segment 时间戳的回退方案"""

    def test_basic(self):
        lyrics = [
            LyricsLine(text="短歌词", original=""),
            LyricsLine(text="这是一行比较长的歌词内容", original=""),
        ]
        segments = [
            {"start": 0.0, "end": 5.0, "text": "short"},
            {"start": 5.0, "end": 15.0, "text": "this is a much longer segment"},
        ]
        result = _fallback_segment_align_with_segments(lyrics, segments)
        assert len(result) == 2
        # 第一行短歌词应占较少时间
        assert result[0].start < result[1].start

    def test_empty_segments(self):
        lyrics = [LyricsLine(text="测试", original="")]
        result = _fallback_segment_align_with_segments(lyrics, [])
        assert len(result) == 1

    def test_empty_lyrics(self):
        segments = [{"start": 0.0, "end": 5.0, "text": "hello"}]
        result = _fallback_segment_align_with_segments([], segments)
        assert result == []


# ─── 比例到时间映射 ────────────────────────────────────────


class TestRatioToTime:
    """测试字符比例到时间的映射"""

    def test_start(self):
        segments = [{"start": 0.0, "end": 10.0, "text": "abcdefghij"}]
        t = _ratio_to_time(segments, 0.0, 10)
        assert abs(t - 0.0) < 0.01

    def test_end(self):
        segments = [{"start": 0.0, "end": 10.0, "text": "abcdefghij"}]
        t = _ratio_to_time(segments, 1.0, 10)
        assert abs(t - 10.0) < 0.01

    def test_middle(self):
        segments = [{"start": 0.0, "end": 10.0, "text": "abcdefghij"}]
        t = _ratio_to_time(segments, 0.5, 10)
        assert abs(t - 5.0) < 0.01

    def test_multiple_segments(self):
        segments = [
            {"start": 0.0, "end": 5.0, "text": "abcde"},
            {"start": 5.0, "end": 10.0, "text": "fghij"},
        ]
        # 50% 位置应该在第二个 segment 的开头
        t = _ratio_to_time(segments, 0.5, 10)
        assert abs(t - 5.0) < 0.01


# ─── 完整映射流程 ──────────────────────────────────────────


class TestMapLyricsToWords:
    """测试歌词行到词时间戳的完整映射"""

    def test_basic_mapping(self):
        lyrics = [
            LyricsLine(text="hello world", original=""),
            LyricsLine(text="goodbye world", original=""),
        ]
        words = [
            AlignedWord(word="hello", start=0.0, end=1.0),
            AlignedWord(word="world", start=1.0, end=2.0),
            AlignedWord(word="goodbye", start=3.0, end=4.0),
            AlignedWord(word="world", start=4.0, end=5.0),
        ]
        result = _map_lyrics_to_words(lyrics, words, "en")
        assert len(result) == 2
        assert result[0].text == "hello world"
        assert result[0].start >= 0.0
        assert result[1].text == "goodbye world"

    def test_empty_words(self):
        lyrics = [LyricsLine(text="测试歌词", original="")]
        result = _map_lyrics_to_words(lyrics, [], "zh")
        # 无词时回退到均匀分配
        assert len(result) == 1

    def test_empty_lyrics(self):
        words = [AlignedWord(word="hello", start=0.0, end=1.0)]
        result = _map_lyrics_to_words([], words, "en")
        assert result == []
