"""SRT/LRC 输出模块单元测试"""

import os
import tempfile
import pytest

from lyrics_timeline.aligner import AlignedLine, AlignedWord
from lyrics_timeline.srt_writer import format_srt_time, generate_srt, write_srt
from lyrics_timeline.lrc_writer import format_lrc_time, generate_lrc, write_lrc


# ─── SRT 时间格式化 ────────────────────────────────────────


class TestFormatSrtTime:
    """测试 SRT 时间格式化"""

    def test_zero(self):
        assert format_srt_time(0) == "00:00:00,000"

    def test_negative(self):
        assert format_srt_time(-5) == "00:00:00,000"

    def test_seconds(self):
        assert format_srt_time(12.5) == "00:00:12,500"

    def test_minutes(self):
        assert format_srt_time(90.123) == "00:01:30,123"

    def test_hours(self):
        assert format_srt_time(3661.5) == "01:01:01,500"

    def test_milliseconds_precision(self):
        assert format_srt_time(1.001) == "00:00:01,001"
        assert format_srt_time(1.500) == "00:00:01,500"
        assert format_srt_time(1.999) == "00:00:01,999"


# ─── SRT 生成 ──────────────────────────────────────────────


class TestGenerateSrt:
    """测试 SRT 内容生成"""

    def _make_lines(self):
        return [
            AlignedLine(text="天青色等烟雨", start=12.5, end=18.3),
            AlignedLine(text="炊烟袅袅升起", start=18.3, end=24.1),
            AlignedLine(text="在瓶底书汉隶", start=24.1, end=30.0),
        ]

    def test_basic_format(self):
        lines = self._make_lines()
        srt = generate_srt(lines)
        assert "1\n" in srt
        assert "2\n" in srt
        assert "3\n" in srt
        assert "00:00:12,500 --> 00:00:18,300" in srt
        assert "天青色等烟雨" in srt

    def test_min_duration(self):
        lines = [AlignedLine(text="短歌词", start=10.0, end=10.1)]
        srt = generate_srt(lines, min_duration=0.5)
        assert "00:00:10,000 --> 00:00:10,500" in srt

    def test_no_overlap(self):
        """当前行结束时间不能晚于下一行开始时间"""
        lines = [
            AlignedLine(text="第一行", start=0.0, end=5.0),
            AlignedLine(text="第二行", start=3.0, end=8.0),  # 开始早于上一行结束
        ]
        srt = generate_srt(lines, min_duration=0.0)
        # 第一行的 end 应被裁剪到 3.0 - 0.05 = 2.95
        assert "00:00:02,950" in srt

    def test_empty_lines(self):
        srt = generate_srt([])
        assert srt == "\n"


# ─── SRT 文件写入 ──────────────────────────────────────────


class TestWriteSrt:
    """测试 SRT 文件写入"""

    def test_write_and_read(self):
        lines = [AlignedLine(text="测试歌词", start=1.0, end=3.0)]
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.srt")
            result = write_srt(lines, path)
            assert result == path
            assert os.path.exists(path)
            with open(path, "r", encoding="utf-8-sig") as f:
                content = f.read()
            assert "测试歌词" in content

    def test_create_directory(self):
        lines = [AlignedLine(text="测试", start=0.0, end=1.0)]
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "subdir", "test.srt")
            write_srt(lines, path)
            assert os.path.exists(path)


# ─── LRC 时间格式化 ────────────────────────────────────────


class TestFormatLrcTime:
    """测试 LRC 时间格式化"""

    def test_zero(self):
        assert format_lrc_time(0) == "[00:00.00]"

    def test_negative(self):
        assert format_lrc_time(-5) == "[00:00.00]"

    def test_precision_2(self):
        assert format_lrc_time(12.5, precision=2) == "[00:12.50]"

    def test_precision_1(self):
        assert format_lrc_time(12.5, precision=1) == "[00:12.5]"

    def test_precision_3(self):
        assert format_lrc_time(12.5, precision=3) == "[00:12.500]"

    def test_minutes(self):
        assert format_lrc_time(90.25, precision=2) == "[01:30.25]"

    def test_long_duration(self):
        assert format_lrc_time(600.5, precision=2) == "[10:00.50]"


# ─── LRC 生成 ──────────────────────────────────────────────


class TestGenerateLrc:
    """测试 LRC 内容生成"""

    def _make_lines(self):
        return [
            AlignedLine(text="天青色等烟雨", start=12.5, end=18.3),
            AlignedLine(text="炊烟袅袅升起", start=18.3, end=24.1),
        ]

    def test_basic_format(self):
        lines = self._make_lines()
        lrc = generate_lrc(lines)
        assert "[00:12.50]天青色等烟雨" in lrc
        assert "[00:18.30]炊烟袅袅升起" in lrc

    def test_metadata(self):
        lines = self._make_lines()
        metadata = {"ti": "青花瓷", "ar": "周杰伦", "al": "我很忙"}
        lrc = generate_lrc(lines, metadata=metadata)
        assert "[ti:青花瓷]" in lrc
        assert "[ar:周杰伦]" in lrc
        assert "[al:我很忙]" in lrc

    def test_metadata_skips_empty_values(self):
        lines = self._make_lines()
        metadata = {"ti": "青花瓷", "ar": "", "al": None}
        lrc = generate_lrc(lines, metadata=metadata)
        assert "[ti:青花瓷]" in lrc
        assert "[ar:" not in lrc
        assert "[al:" not in lrc

    def test_enhanced_lrc(self):
        """增强 LRC 应使用逐字时间戳"""
        words = [
            AlignedWord(word="天青", start=12.5, end=13.5),
            AlignedWord(word="色等", start=13.5, end=14.5),
            AlignedWord(word="烟雨", start=14.5, end=15.5),
        ]
        lines = [AlignedLine(text="天青色等烟雨", start=12.5, end=18.3, words=words)]
        lrc = generate_lrc(lines, enhanced=True)
        # 增强格式应包含逐字时间标记
        assert "<13.50>" in lrc or "<13.5" in lrc
        assert "天青" in lrc

    def test_enhanced_lrc_without_words(self):
        """无词级别时间戳时回退到普通格式"""
        lines = [AlignedLine(text="天青色等烟雨", start=12.5, end=18.3, words=[])]
        lrc = generate_lrc(lines, enhanced=True)
        assert "[00:12.50]天青色等烟雨" in lrc


# ─── LRC 文件写入 ──────────────────────────────────────────


class TestWriteLrc:
    """测试 LRC 文件写入"""

    def test_write_and_read(self):
        lines = [AlignedLine(text="测试歌词", start=1.0, end=3.0)]
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.lrc")
            result = write_lrc(lines, path)
            assert result == path
            assert os.path.exists(path)
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            assert "测试歌词" in content

    def test_create_directory(self):
        lines = [AlignedLine(text="测试", start=0.0, end=1.0)]
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "subdir", "test.lrc")
            write_lrc(lines, path)
            assert os.path.exists(path)
