"""CLI 命令行入口

歌词时间轴生成工具的命令行接口。

用法示例:
    lyrics-timeline song.mp3 lyrics.txt
    lyrics-timeline song.mp3 lyrics.txt -o output/
    lyrics-timeline song.mp3 lyrics.txt --language zh --model large-v2
    lyrics-timeline song.mp3 lyrics.txt --device cpu --no-annotations
"""

import os
import sys
import time
from typing import Optional

import click
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.table import Table

from . import __version__
from .lyrics_cleaner import clean_lyrics, load_lyrics_file, detect_language
from .aligner import align_with_whisperx, align_with_faster_whisper
from .srt_writer import write_srt
from .lrc_writer import write_lrc
from .audio import load_audio, format_duration, is_supported_audio

console = Console()


@click.command()
@click.argument("audio", type=click.Path(exists=True))
@click.argument("lyrics", type=click.Path(exists=True))
@click.option("-o", "--output", default=None, help="输出目录（默认与音频同目录）")
@click.option(
    "-l",
    "--language",
    default="auto",
    type=click.Choice(["auto", "zh", "en", "ja", "ko"]),
    help="歌词语言（默认自动检测）",
)
@click.option(
    "-m",
    "--model",
    default="large-v2",
    help="Whisper 模型: tiny/base/small/medium/large-v2/large-v3 (默认 large-v2)",
)
@click.option(
    "-d",
    "--device",
    default="auto",
    type=click.Choice(["auto", "cpu", "cuda"]),
    help="计算设备 (默认自动)",
)
@click.option(
    "--compute-type",
    default="float16",
    type=click.Choice(["float16", "float32", "int8"]),
    help="计算精度 (默认 float16)",
)
@click.option(
    "--batch-size",
    default=16,
    type=int,
    help="批处理大小 (默认 16)",
)
@click.option(
    "--no-annotations",
    is_flag=True,
    default=False,
    help="保留括号内的和声/备注标注（默认移除）",
)
@click.option(
    "--lrc-precision",
    default="2",
    type=click.Choice(["1", "2", "3"]),
    help="LRC 时间戳精度: 1=0.1s, 2=0.01s, 3=0.001s (默认 2)",
)
@click.option(
    "--srt-min-duration",
    default=0.5,
    type=float,
    help="SRT 每行最少显示时长（秒，默认 0.5）",
)
@click.option(
    "--fallback",
    is_flag=True,
    default=False,
    help="使用 faster-whisper 回退模式（不需要 wav2vec2）",
)
@click.option(
    "--name",
    default=None,
    help="输出文件名前缀（默认使用音频文件名）",
)
@click.option(
    "--title",
    default=None,
    help="LRC 元数据：歌曲标题",
)
@click.option(
    "--artist",
    default=None,
    help="LRC 元数据：艺术家",
)
@click.option(
    "--album",
    default=None,
    help="LRC 元数据：专辑",
)
@click.version_option(version=__version__, prog_name="lyrics-timeline")
def main(
    audio: str,
    lyrics: str,
    output: Optional[str],
    language: str,
    model: str,
    device: str,
    compute_type: str,
    batch_size: int,
    no_annotations: bool,
    lrc_precision: str,
    srt_min_duration: float,
    fallback: bool,
    name: Optional[str],
    title: Optional[str],
    artist: Optional[str],
    album: Optional[str],
):
    """歌词时间轴生成工具 — 基于 Whisper 强制对齐

    AUDIO: 音频文件路径 (mp3/wav/flac/m4a/ogg 等)
    LYRICS: 歌词文件路径 (txt/lrc 等文本文件)

    \b
    示例:
        lyrics-timeline song.mp3 lyrics.txt
        lyrics-timeline song.mp3 lyrics.txt -o output/ --language zh
        lyrics-timeline song.mp3 lyrics.txt --model medium --device cpu
    """
    start_time = time.time()

    console.print(
        Panel(
            f"[bold cyan]歌词时间轴生成工具[/] v{__version__}\n"
            "基于 Whisper 强制对齐 · 中英文混合 · SRT + LRC",
            expand=False,
        )
    )

    # ── 1. 加载歌词 ──────────────────────────────────────────
    console.print("\n[bold]📝 加载歌词...[/]")
    try:
        raw_lyrics = load_lyrics_file(lyrics)
    except ValueError as e:
        console.print(f"[red]错误: {e}[/]")
        sys.exit(1)

    lyrics_lines = clean_lyrics(raw_lyrics, remove_annotations=not no_annotations)
    content_lines = [l for l in lyrics_lines if not l.is_empty]

    if not content_lines:
        console.print("[red]错误: 歌词文件为空或无可识别的歌词内容[/]")
        sys.exit(1)

    detected_lang = detect_language("\n".join(l.text for l in content_lines))
    console.print(f"   歌词行数: [green]{len(content_lines)}[/] 行")
    console.print(f"   检测语言: [green]{detected_lang}[/]")

    # ── 2. 检查音频 ──────────────────────────────────────────
    console.print("\n[bold]🎵 检查音频...[/]")
    if not is_supported_audio(audio):
        console.print(f"[red]错误: 不支持的音频格式 — {audio}[/]")
        sys.exit(1)

    try:
        audio_info = load_audio(audio)
    except Exception as e:
        console.print(f"[red]错误: 无法加载音频 — {e}[/]")
        sys.exit(1)

    console.print(f"   时长: [green]{format_duration(audio_info.duration)}[/]")
    console.print(f"   采样率: [green]{audio_info.sample_rate} Hz[/]")

    # ── 3. 对齐 ─────────────────────────────────────────────
    console.print("\n[bold]🔬 执行强制对齐...[/]")
    console.print(f"   模型: [cyan]{model}[/]  设备: [cyan]{device}[/]  精度: [cyan]{compute_type}[/]")

    lang = language if language != "auto" else detected_lang
    # mixed 语言回退为 zh（中英文混合歌词以中文为主体时对齐效果更好）
    if lang == "mixed":
        lang = "zh"
        console.print(f"   [yellow]语言为混合语言，使用 zh 进行对齐[/]")

    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            console=console,
        ) as progress:
            task = progress.add_task("准备中...", total=100)

            progress.update(task, advance=5, description="加载模型...")

            if fallback:
                progress.update(task, advance=10, description="加载 faster-whisper...")
                result = align_with_faster_whisper(
                    audio_path=audio,
                    lyrics_lines=lyrics_lines,
                    language=lang,
                    device=device,
                    compute_type=compute_type,
                    model_size=model,
                )
            else:
                progress.update(task, advance=10, description="加载 WhisperX...")
                result = align_with_whisperx(
                    audio_path=audio,
                    lyrics_lines=lyrics_lines,
                    language=lang,
                    device=device,
                    compute_type=compute_type,
                    whisper_model=model,
                    batch_size=batch_size,
                )

            progress.update(task, advance=75, description="对齐完成")
            progress.update(task, advance=10, description="生成输出...")
            progress.update(task, completed=100)

    except ImportError as e:
        console.print(f"[red]依赖缺失: {e}[/]")
        console.print("[yellow]提示: 使用 --fallback 可跳过 whisperX 依赖[/]")
        sys.exit(1)
    except Exception as e:
        console.print(f"[red]对齐失败: {e}[/]")
        sys.exit(1)

    console.print(f"   对齐行数: [green]{len(result.lines)}[/]")

    # ── 4. 生成输出 ──────────────────────────────────────────
    console.print("\n[bold]💾 生成输出文件...[/]")

    # 确定输出目录和文件名前缀
    output_dir = output or os.path.dirname(os.path.abspath(audio))
    base_name = name or os.path.splitext(os.path.basename(audio))[0]

    srt_path = os.path.join(output_dir, f"{base_name}.srt")
    lrc_path = os.path.join(output_dir, f"{base_name}.lrc")

    # LRC 元数据
    metadata = {}
    if title:
        metadata["ti"] = title
    if artist:
        metadata["ar"] = artist
    if album:
        metadata["al"] = album
    metadata["tool"] = f"lyrics-timeline v{__version__}"

    srt_out = write_srt(result.lines, srt_path, min_duration=srt_min_duration)
    console.print(f"   SRT: [green]{srt_out}[/]")

    lrc_out = write_lrc(
        result.lines,
        lrc_path,
        metadata=metadata,
        precision=int(lrc_precision),
    )
    console.print(f"   LRC: [green]{lrc_out}[/]")

    # ── 5. 统计摘要 ──────────────────────────────────────────
    elapsed = time.time() - start_time

    console.print()
    table = Table(title="生成摘要", show_header=False, border_style="cyan")
    table.add_column("项目", style="bold")
    table.add_column("值", style="green")

    table.add_row("音频文件", os.path.basename(audio))
    table.add_row("歌词行数", str(len(result.lines)))
    table.add_row("音频时长", format_duration(result.duration))
    table.add_row("检测语言", result.language)
    table.add_row("SRT 文件", srt_out)
    table.add_row("LRC 文件", lrc_out)
    table.add_row("耗时", f"{elapsed:.1f}s")

    console.print(table)
    console.print("\n[bold green]✅ 完成![/]\n")


if __name__ == "__main__":
    main()
