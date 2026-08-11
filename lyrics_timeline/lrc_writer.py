"""LRC 歌词输出模块

生成标准 LRC 格式歌词文件：
- 标准 LRC 格式 [mm:ss.xx] 时间戳 + 歌词
- 支持元数据标签（标题、艺术家、专辑等）
- 支持增强 LRC（逐字时间戳，可选）
- 支持 UTF-8 编码
"""

import os
from typing import List, Optional, Dict

from .aligner import AlignedLine


def format_lrc_time(seconds: float, precision: int = 2) -> str:
    """将秒数格式化为 LRC 时间戳: [mm:ss.xx]

    Args:
        seconds: 秒数
        precision: 小数位数 (1=十分之一秒, 2=百分之一秒, 3=毫秒)

    Returns:
        LRC 时间标签字符串
    """
    if seconds < 0:
        seconds = 0

    minutes = int(seconds // 60)
    secs = seconds % 60

    if precision == 3:
        return f"[{minutes:02d}:{secs:06.3f}]"
    elif precision == 1:
        return f"[{minutes:02d}:{secs:04.1f}]"
    else:
        return f"[{minutes:02d}:{secs:05.2f}]"


def generate_lrc(
    lines: List[AlignedLine],
    metadata: Optional[Dict[str, str]] = None,
    precision: int = 2,
    enhanced: bool = False,
) -> str:
    """生成 LRC 格式歌词内容

    Args:
        lines: 对齐后的歌词行列表
        metadata: 元数据标签 {"ti": "标题", "ar": "艺术家", "al": "专辑", "by": "制作者"}
        precision: 时间戳精度 (1, 2, 3)
        enhanced: 是否生成增强 LRC（逐字时间戳）

    Returns:
        LRC 格式字符串
    """
    entries = []

    # 元数据标签
    if metadata:
        for key, value in metadata.items():
            if value:
                entries.append(f"[{key}:{value}]")
        entries.append("")  # 空行分隔

    # 歌词行
    for line in lines:
        time_tag = format_lrc_time(line.start, precision)

        if enhanced and line.words:
            # 增强 LRC：逐字时间戳
            # 格式: [mm:ss.xx]word1 <seconds>word2 <seconds>word3
            parts = []
            for w in line.words:
                if parts:
                    parts.append(f"<{w.start:.2f}>{w.word}")
                else:
                    parts.append(w.word)
            enhanced_text = " ".join(parts) if parts else line.text
            entries.append(f"{time_tag}{enhanced_text}")
        else:
            entries.append(f"{time_tag}{line.text}")

    return "\n".join(entries) + "\n"


def write_lrc(
    lines: List[AlignedLine],
    output_path: str,
    metadata: Optional[Dict[str, str]] = None,
    precision: int = 2,
    enhanced: bool = False,
) -> str:
    """写入 LRC 歌词文件

    Args:
        lines: 对齐后的歌词行列表
        output_path: 输出文件路径
        metadata: 元数据标签
        precision: 时间戳精度
        enhanced: 是否生成增强 LRC

    Returns:
        输出文件路径
    """
    content = generate_lrc(lines, metadata, precision, enhanced)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)

    return output_path
