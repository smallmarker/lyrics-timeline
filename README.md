# 🎵 Lyrics Timeline Generator

基于 **Whisper 强制对齐**技术的歌词时间轴生成工具，支持中英文混合歌词，同时生成 **SRT** 和 **LRC** 格式。

## ✨ 特性

- **Whisper 强制对齐** — 使用 WhisperX（Whisper + wav2vec2）实现精确的词级别时间戳对齐
- **中英文混合歌词** — 自动检测并处理中英文混合歌词
- **歌词自动清洗** — 移除 LRC 元数据标签、时间戳、和声/备注标注、音乐符号等
- **双格式输出** — 同时生成标准 SRT 字幕和 LRC 歌词文件
- **多格式音频** — 支持 mp3、wav、flac、m4a、ogg、aac 等常见音频格式
- **多模型选择** — 支持 tiny / base / small / medium / large-v2 / large-v3 模型
- **GPU/CPU 自适应** — 自动检测并使用可用的 GPU 加速

## 📦 安装

### 前置要求

- Python >= 3.9
- [PyTorch](https://pytorch.org/) >= 2.0
- [ffmpeg](https://ffmpeg.org/)（音频解码）

### 安装依赖

```bash
# 克隆项目
git clone <repo-url>
cd lyrics-timeline

# 安装核心依赖
pip install -r requirements.txt

# 或者以开发模式安装
pip install -e .
```

> **注意**: whisperX 依赖 pyannote.audio，部分功能需要在 [Hugging Face](https://huggingface.co/pyannote/speaker-diarization-3.1) 接受模型使用协议并配置 token。

## 🚀 快速开始

### 基本用法

```bash
lyrics-timeline song.mp3 lyrics.txt
```

这将在音频文件同目录下生成 `song.srt` 和 `song.lrc` 两个文件。

### 指定输出目录

```bash
lyrics-timeline song.mp3 lyrics.txt -o output/
```

### 指定语言和模型

```bash
# 中文歌词 + medium 模型
lyrics-timeline song.mp3 lyrics.txt --language zh --model medium

# 英文歌词 + CPU 模式
lyrics-timeline song.mp3 lyrics.txt --language en --device cpu
```

### 使用回退模式（不需要 wav2vec2）

```bash
# 当 whisperX 的 wav2vec2 对齐模型不可用时
lyrics-timeline song.mp3 lyrics.txt --fallback
```

### 添加 LRC 元数据

```bash
lyrics-timeline song.mp3 lyrics.txt \
    --title "夜曲" \
    --artist "周杰伦" \
    --album "十一月的萧邦"
```

## 📖 命令行参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `AUDIO` | 音频文件路径 | *必填* |
| `LYRICS` | 歌词文件路径 | *必填* |
| `-o, --output` | 输出目录 | 音频同目录 |
| `-l, --language` | 语言: auto/zh/en/ja/ko | auto |
| `-m, --model` | Whisper 模型 | large-v2 |
| `-d, --device` | 设备: auto/cpu/cuda | auto |
| `--compute-type` | 精度: float16/float32/int8 | float16 |
| `--batch-size` | 批处理大小 | 16 |
| `--no-annotations` | 保留括号备注 | false |
| `--lrc-precision` | LRC 时间精度: 1/2/3 | 2 |
| `--srt-min-duration` | SRT 最小显示时长 | 0.5s |
| `--fallback` | 回退模式 | false |
| `--name` | 输出文件名前缀 | 音频名 |
| `--title` | LRC 标题 | - |
| `--artist` | LRC 艺术家 | - |
| `--album` | LRC 专辑 | - |

## 📁 歌词文件格式

支持的歌词输入格式：

### 纯文本歌词

```
天青色等烟雨 而我在等你
炊烟袅袅升起 隔江千万里
在瓶底书汉隶仿前朝的飘逸
就当我为遇见你伏笔
```

### 带标签的 LRC 歌词（自动清洗）

```
[ti:青花瓷]
[ar:周杰伦]
[al:我很忙]
[00:12.50]天青色等烟雨 而我在等你
[00:18.30]炊烟袅袅升起 隔江千万里
```

### 中英文混合歌词

```
I believe I can fly
我相信我可以飞翔
I believe I can touch the sky
我相信我可以触摸天空
```

工具会自动清洗元数据标签、已有时间戳、和声标注（如 `(和声)`）、音乐符号（`♪`）等。

## 📤 输出格式

### SRT 字幕

```srt
1
00:00:12,500 --> 00:00:18,300
天青色等烟雨 而我在等你

2
00:00:18,300 --> 00:00:24,100
炊烟袅袅升起 隔江千万里
```

### LRC 歌词

```lrc
[ti:青花瓷]
[ar:周杰伦]
[tool:lyrics-timeline v0.1.0]

[00:12.50]天青色等烟雨 而我在等你
[00:18.30]炊烟袅袅升起 隔江千万里
```

## 🏗️ 项目结构

```
lyrics-timeline/
├── lyrics_timeline/
│   ├── __init__.py          # 包初始化与公共 API
│   ├── cli.py               # CLI 命令行入口
│   ├── lyrics_cleaner.py    # 歌词清洗模块
│   ├── audio.py             # 音频处理模块
│   ├── aligner.py           # Whisper 强制对齐核心模块
│   ├── srt_writer.py        # SRT 字幕生成
│   └── lrc_writer.py        # LRC 歌词生成
├── pyproject.toml
├── requirements.txt
└── README.md
```

## 🔧 作为库使用

```python
from lyrics_timeline import (
    load_lyrics_file,
    clean_lyrics,
    align_with_whisperx,
    write_srt,
    write_lrc,
)

# 1. 加载并清洗歌词
raw = load_lyrics_file("lyrics.txt")
lines = clean_lyrics(raw)

# 2. 执行强制对齐
result = align_with_whisperx(
    audio_path="song.mp3",
    lyrics_lines=lines,
    language="zh",
    whisper_model="large-v2",
)

# 3. 生成 SRT 和 LRC
write_srt(result.lines, "output.srt")
write_lrc(result.lines, "output.lrc", metadata={"ti": "歌曲名", "ar": "艺术家"})
```

## ⚡ 性能参考

| 模型 | 设备 | 5分钟音频耗时 | 内存需求 |
|------|------|-------------|---------|
| tiny | CPU | ~30s | ~1 GB |
| base | CPU | ~1 min | ~1 GB |
| small | CPU | ~3 min | ~2 GB |
| medium | GPU (A100) | ~15s | ~5 GB |
| large-v2 | GPU (A100) | ~30s | ~10 GB |

> 实际耗时取决于硬件性能和音频长度

## 📜 License

MIT License
