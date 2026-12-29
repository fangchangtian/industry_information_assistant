"""
跨领域文本处理工具：
1. 离线 Token 估算 (`estimate_token_count`)；
2. 结构感知递归语义分块器 (`split_text_semantically`)。
"""

import re
from typing import List


def estimate_token_count(text: str) -> int:
    """轻量离线 Token 估算（无需联网下载 tiktoken 词表，中英文混合约 2~3 字符/token）"""
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii_chars = len(text) - ascii_chars
    return max(1, (ascii_chars // 4) + int(non_ascii_chars / 1.8))


def _split_long_segment(segment: str, max_len: int) -> List[str]:
    """将超过 max_len 的单个段落按换行与中英文句末标点逐级递归拆小"""
    if len(segment) <= max_len:
        return [segment]

    # 按优先级尝试自然语义边界切分
    patterns = [
        r"\n+",                          # 单行/表格行边界
        r"(?<=[。！？；])",               # 中文句末标点（保留标点在前一句末尾）
        r"(?<=[.!?;])\s+",               # 英文句末标点
        r"(?<=[，,、：:])\s*",            # 逗号/冒号次级子句边界
    ]

    for pattern in patterns:
        parts = [p.strip() for p in re.split(pattern, segment) if p and p.strip()]
        if len(parts) > 1:
            refined: List[str] = []
            for part in parts:
                if len(part) <= max_len:
                    refined.append(part)
                else:
                    refined.extend(_split_long_segment(part, max_len))
            return refined

    # 极端无标点超长串（如长 Base64 或连续日志）：严格步进硬切分，杜绝死循环
    step = max(1, max_len)
    return [segment[i : i + step] for i in range(0, len(segment), step)]


def split_text_semantically(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 60,
) -> List[str]:
    """
    将长文档切分为结构完整、带合理上下文重叠的语义块列表。
    """
    if not text or not text.strip():
        return []

    safe_size = max(50, int(chunk_size))
    # 强制重叠小于块长的一半，100% 保证游标严格递增不死循环
    safe_overlap = max(0, min(int(chunk_overlap), safe_size // 2 - 1))

    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    raw_paragraphs = [p.strip() for p in re.split(r"\n{2,}", normalized) if p and p.strip()]

    atomic_units: List[str] = []
    for para in raw_paragraphs:
        if len(para) <= safe_size:
            atomic_units.append(para)
        else:
            atomic_units.extend(_split_long_segment(para, safe_size))

    chunks: List[str] = []
    current_parts: List[str] = []
    current_len = 0

    for unit in atomic_units:
        sep_len = 1 if current_parts else 0
        if current_parts and (current_len + sep_len + len(unit) > safe_size):
            merged = "\n".join(current_parts).strip()
            if merged:
                chunks.append(merged)

            # 从上一个块尾部携带不超过 safe_overlap 的完整语义片段作为重叠前缀
            if safe_overlap > 0:
                overlap_parts: List[str] = []
                overlap_len = 0
                for prev_unit in reversed(current_parts):
                    if overlap_len + len(prev_unit) <= safe_overlap:
                        overlap_parts.insert(0, prev_unit)
                        overlap_len += len(prev_unit) + 1
                    elif not overlap_parts:
                        overlap_parts.append(prev_unit[-safe_overlap:])
                        overlap_len = len(overlap_parts[0])
                        break
                    else:
                        break
                current_parts = overlap_parts
                current_len = sum(len(x) for x in current_parts) + max(0, len(current_parts) - 1)
            else:
                current_parts = []
                current_len = 0

        current_parts.append(unit)
        current_len += (1 if len(current_parts) > 1 else 0) + len(unit)

    if current_parts:
        final_merged = "\n".join(current_parts).strip()
        if final_merged:
            chunks.append(final_merged)

    return chunks
