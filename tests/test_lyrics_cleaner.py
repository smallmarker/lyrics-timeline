"""歌词清洗模块单元测试"""

import pytest

from lyrics_timeline.lyrics_cleaner import (
    clean_lyrics,
    detect_language,
    load_lyrics_file,
    LyricsLine,
    RE_META_TAG,
    RE_TIMESTAMP,
    RE_PAREN_ANNOTATION,
    RE_MUSIC_MARKER,
)


# ─── 正则模式测试 ─────────────────────────────────────────


class TestRegexPatterns:
    """测试清洗正则表达式的匹配准确性"""

    def test_meta_tag_match(self):
        assert RE_META_TAG.match("[ar:周杰伦]")
        assert RE_META_TAG.match("[ti:青花瓷]")
        assert RE_META_TAG.match("[al:我很忙]")
        assert RE_META_TAG.match("[by:lyrics-timeline]")
        assert RE_META_TAG.match("[offset:+500]")
        assert RE_META_TAG.match("[hash:abc123]")
        assert RE_META_TAG.match("  [AR:test]  ")

    def test_meta_tag_no_match(self):
        assert not RE_META_TAG.match("[00:12.34]歌词内容")
        assert not RE_META_TAG.match("普通文本")
        assert not RE_META_TAG.match("[custom:value]")  # 不在白名单内

    def test_timestamp_match(self):
        assert RE_TIMESTAMP.search("[00:12.34]")
        assert RE_TIMESTAMP.search("[01:23]")
        assert RE_TIMESTAMP.search("[10:59.999]")
        result = RE_TIMESTAMP.sub("", "[00:12.50]天青色等烟雨")
        assert result == "天青色等烟雨"

    def test_timestamp_multiple(self):
        text = "[00:12.50][00:18.30]天青色等烟雨"
        result = RE_TIMESTAMP.sub("", text)
        assert result == "天青色等烟雨"

    def test_paren_annotation_match(self):
        assert RE_PAREN_ANNOTATION.search("(和声)")
        assert RE_PAREN_ANNOTATION.search("(backing vocal)")
        assert RE_PAREN_ANNOTATION.search("（伴唱）")
        assert RE_PAREN_ANNOTATION.search("(ad-lib)")
        assert RE_PAREN_ANNOTATION.search("(间奏)")
        assert RE_PAREN_ANNOTATION.search("(前奏)")
        assert RE_PAREN_ANNOTATION.search("(尾奏)")

    def test_paren_annotation_no_match(self):
        assert not RE_PAREN_ANNOTATION.search("(我相信)")
        assert not RE_PAREN_ANNOTATION.search("(you and me)")

    def test_music_marker_match(self):
        assert RE_MUSIC_MARKER.match("♪ ♫ ♪")
        assert RE_MUSIC_MARKER.match("【间奏】")
        assert RE_MUSIC_MARKER.match("[间奏]")
        assert RE_MUSIC_MARKER.match("(间奏)")
        assert RE_MUSIC_MARKER.match("🎵🎶")

    def test_music_marker_no_match(self):
        assert not RE_MUSIC_MARKER.match("天青色等烟雨")
        assert not RE_MUSIC_MARKER.match("I believe I can fly")


# ─── clean_lyrics 测试 ────────────────────────────────────


class TestCleanLyrics:
    """测试歌词清洗函数"""

    def test_basic_cleaning(self):
        raw = "天青色等烟雨\n炊烟袅袅升起\n在瓶底书汉隶仿前朝的飘逸"
        result = clean_lyrics(raw)
        assert len(result) == 3
        assert result[0].text == "天青色等烟雨"
        assert result[1].text == "炊烟袅袅升起"

    def test_remove_lrc_meta(self):
        raw = "[ti:青花瓷]\n[ar:周杰伦]\n[al:我很忙]\n天青色等烟雨"
        result = clean_lyrics(raw)
        assert len(result) == 1
        assert result[0].text == "天青色等烟雨"

    def test_remove_timestamps(self):
        raw = "[00:12.50]天青色等烟雨\n[00:18.30]炊烟袅袅升起"
        result = clean_lyrics(raw)
        assert len(result) == 2
        assert result[0].text == "天青色等烟雨"
        assert result[1].text == "炊烟袅袅升起"

    def test_remove_annotations(self):
        raw = "天青色等烟雨 (和声)\n炊烟袅袅升起"
        result = clean_lyrics(raw, remove_annotations=True)
        assert result[0].text == "天青色等烟雨"

    def test_keep_annotations(self):
        raw = "天青色等烟雨 (和声)\n炊烟袅袅升起"
        result = clean_lyrics(raw, remove_annotations=False)
        assert "(和声)" in result[0].text

    def test_empty_lines_as_interlude(self):
        raw = "第一行歌词\n\n第三行歌词"
        result = clean_lyrics(raw)
        assert len(result) == 3
        assert result[1].is_empty is True

    def test_skip_music_markers(self):
        raw = "天青色等烟雨\n♪ ♫ ♪\n炊烟袅袅升起"
        result = clean_lyrics(raw)
        # 音乐标记行变为空行（间奏）
        assert any(l.text == "天青色等烟雨" for l in result)
        assert any(l.text == "炊烟袅袅升起" for l in result)

    def test_trim_leading_trailing_empty(self):
        raw = "\n\n天青色等烟雨\n炊烟袅袅升起\n\n"
        result = clean_lyrics(raw)
        assert result[0].text == "天青色等烟雨"
        assert result[-1].text == "炊烟袅袅升起"

    def test_consecutive_empty_lines(self):
        raw = "第一行\n\n\n\n第二行"
        result = clean_lyrics(raw)
        # 连续空行只保留一个
        empty_count = sum(1 for l in result if l.is_empty)
        assert empty_count == 1

    def test_line_number_removal(self):
        raw = "1. 天青色等烟雨\n2. 炊烟袅袅升起"
        result = clean_lyrics(raw)
        assert result[0].text == "天青色等烟雨"
        assert result[1].text == "炊烟袅袅升起"

    def test_mixed_format(self):
        """综合测试：带 LRC 标签 + 时间戳 + 和声标注的歌词"""
        raw = (
            "[ti:青花瓷]\n"
            "[ar:周杰伦]\n"
            "[00:12.50]天青色等烟雨 而我在等你 (和声)\n"
            "[00:18.30]炊烟袅袅升起 隔江千万里\n"
            "\n"
            "♪ ♫ ♪\n"
            "\n"
            "[01:00.00]在瓶底书汉隶仿前朝的飘逸\n"
        )
        result = clean_lyrics(raw, remove_annotations=True)
        content = [l for l in result if not l.is_empty]
        assert len(content) == 3
        assert content[0].text == "天青色等烟雨 而我在等你"
        assert content[1].text == "炊烟袅袅升起 隔江千万里"
        assert content[2].text == "在瓶底书汉隶仿前朝的飘逸"


# ─── detect_language 测试 ─────────────────────────────────


class TestDetectLanguage:
    """测试语言检测函数"""

    def test_chinese(self):
        text = "天青色等烟雨\n炊烟袅袅升起\n在瓶底书汉隶仿前朝的飘逸"
        assert detect_language(text) == "zh"

    def test_english(self):
        text = "I believe I can fly\nI believe I can touch the sky"
        assert detect_language(text) == "en"

    def test_mixed(self):
        text = "I believe I can fly\n我相信我可以飞翔\nI believe I can touch the sky\n我相信我可以触摸天空"
        assert detect_language(text) == "mixed"

    def test_japanese(self):
        text = "さくらさくら\n野山も里も\n見渡す限り"
        assert detect_language(text) == "ja"

    def test_korean(self):
        text = "봄날은 간다\n꽃이 피는 봄날\n우리의 사랑"
        assert detect_language(text) == "ko"

    def test_empty(self):
        text = ""
        assert detect_language(text) == "en"

    def test_numbers_only(self):
        text = "123 456 789"
        assert detect_language(text) == "en"


# ─── LyricsLine 数据类测试 ────────────────────────────────


class TestLyricsLine:
    """测试 LyricsLine 数据类"""

    def test_basic_creation(self):
        line = LyricsLine(text="天青色等烟雨", original="[00:12.50]天青色等烟雨")
        assert line.text == "天青色等烟雨"
        assert line.original == "[00:12.50]天青色等烟雨"
        assert line.is_empty is False

    def test_empty_line(self):
        line = LyricsLine(text="", original="", is_empty=True)
        assert line.is_empty is True
