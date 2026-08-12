"""SRT 字幕输出模块

生成标准 SRT 格式字幕文件：
- 标准 SRT 格式 (序号 + 时间轴 + 文本)
- 支持 UTF-8 BOM 编码（兼容 Windows 播放器）
- 时间戳精确到毫秒
"""

import os
from typing import List

from .aligner import AlignedLine


def format_srt_time(seconds: float) -> str:
    """将秒数格式化为 SRT 时间戳: HH:MM:SS,mmm"""
    if seconds < 0:
        seconds = 0

    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = round((seconds % 1) * 1000)

    # round 可能进位到 1000，需要处理
    if millis >= 1000:
        millis = 0
        secs += 1
        if secs >= 60:
            secs = 0
            minutes += 1
            if minutes >= 60:
                minutes = 0
                hours += 1

    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def generate_srt(lines: List[AlignedLine], min_duration: float = 0.5) -> str:
    """生成 SRT 格式字幕内容

    Args:
        lines: 对齐后的歌词行列表
        min_duration: 每行最少显示时长（秒）

    Returns:
        SRT 格式字符串
    """
    entries = []

    for i, line in enumerate(lines):
        start = line.start
        end = line.end

        # 避免与下一行重叠（优先于最小显示时长）
        if i + 1 < len(lines) and end > lines[i + 1].start:
            end = lines[i + 1].start - 0.05  # 留 50ms 间隔

        # 确保最少显示时长（在 overlap 检查之后）
        if end - start < min_duration:
            end = start + min_duration

        # 最终安全保底：end 不能早于 start
        if end < start:
            end = start + min_duration

        idx = i + 1
        time_range = f"{format_srt_time(start)} --> {format_srt_time(end)}"
        entries.append(f"{idx}\n{time_range}\n{line.text}\n")

    return "\n".join(entries) + "\n"


def write_srt(
    lines: List[AlignedLine],
    output_path: str,
    encoding: str = "utf-8-sig",
    min_duration: float = 0.5,
) -> str:
    """写入 SRT 字幕文件

    Args:
        lines: 对齐后的歌词行列表
        output_path: 输出文件路径
        encoding: 文件编码，默认 UTF-8 BOM 兼容 Windows
        min_duration: 每行最少显示时长

    Returns:
        输出文件路径
    """
    content = generate_srt(lines, min_duration)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    with open(output_path, "w", encoding=encoding) as f:
        f.write(content)

    return output_path
