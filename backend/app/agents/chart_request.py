"""从用户对话 / extra_instructions 解析「需要几张图」。

基础分析模式必须严格按需出图；本模块提供可复用的数量解析，供 PlanAgent / ChartAgent 共用。
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional


_CN_NUM = "①②③④⑤⑥⑦⑧⑨⑩"


def _join_texts(*parts: Optional[str]) -> str:
    return "\n".join(p.strip() for p in parts if p and str(p).strip())


def count_numbered_requirements(text: str) -> int:
    """统计用户用编号列出的子任务条数，如（1）（2）或 ① ②。"""
    if not text:
        return 0
    cn = len(re.findall(f"[{_CN_NUM}]", text))
    paren = set(re.findall(r"[（(]\s*([1-9])\s*[）)]", text))
    line_dot = set(re.findall(r"(?:^|\n)\s*([1-9])\s*[.、．]\s*", text, flags=re.M))
    counts = [x for x in (cn, len(paren), len(line_dot)) if x > 0]
    return max(counts) if counts else 0


_CN_COUNT = {
    "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}


def _parse_count_token(tok: str) -> Optional[int]:
    tok = (tok or "").strip()
    if not tok:
        return None
    if tok.isdigit():
        n = int(tok)
        return n if 1 <= n <= 20 else None
    if tok in _CN_COUNT:
        return _CN_COUNT[tok]
    if tok == "十":
        return 10
    if len(tok) == 2 and tok[0] == "十" and tok[1] in _CN_COUNT:
        return 10 + _CN_COUNT[tok[1]]
    if len(tok) == 2 and tok[0] in _CN_COUNT and tok[1] == "十":
        return _CN_COUNT[tok[0]] * 10
    return None


def parse_explicit_chart_count(text: str) -> Optional[int]:
    """解析「画 2 张图」「画两张图」「共 3 张」等显式数量。"""
    if not text:
        return None
    patterns = [
        r"([一二两三四五六七八九十\d]{1,3})\s*张图",
        r"画\s*([一二两三四五六七八九十\d]{1,3})\s*张",
        r"绘[制画]\s*([一二两三四五六七八九十\d]{1,3})\s*张",
        r"出\s*([一二两三四五六七八九十\d]{1,3})\s*张图",
        r"只要\s*([一二两三四五六七八九十\d]{1,3})\s*张",
        r"共\s*([一二两三四五六七八九十\d]{1,3})\s*张图",
    ]
    for pat in patterns:
        m = re.search(pat, text, flags=re.I)
        if m:
            n = _parse_count_token(m.group(1))
            if n and 1 <= n <= 20:
                return n
    return None


def split_numbered_requirements(text: str) -> List[str]:
    """按（1）（2）或 1. 2. 等编号拆成多条用户需求。"""
    if not text or not text.strip():
        return []
    parts = re.split(
        r"(?:^|\n)\s*[（(]?\s*([1-9]|10)\s*[）).、．]\s*",
        text,
        flags=re.M,
    )
    # re.split 会保留捕获组，过滤纯编号 token
    out: List[str] = []
    for p in parts:
        p = (p or "").strip()
        if not p or re.fullmatch(r"[1-9]|10", p):
            continue
        if len(p) >= 4:
            out.append(p)
    if out:
        return out
    # 中文圈号分段
    chunks = re.split(r"([①②③④⑤⑥⑦⑧⑨⑩])", text)
    buf = ""
    for ch in chunks:
        if ch in _CN_NUM:
            if buf.strip():
                out.append(buf.strip())
            buf = ""
        else:
            buf += ch
    if buf.strip():
        out.append(buf.strip())
    return [x for x in out if len(x) >= 4]


def resolve_requested_chart_count(
    extra_instructions: Optional[str] = None,
    conversation_history: Optional[List[Dict[str, str]]] = None,
    topic: Optional[str] = None,
) -> Optional[int]:
    """综合用户诉求，返回应生成的图表张数上限；无法判断时返回 None。"""
    user_lines: List[str] = []
    for m in conversation_history or []:
        if (m.get("role") or "").lower() == "user" and m.get("content"):
            user_lines.append(str(m["content"]))
    blob = _join_texts(extra_instructions, topic, *user_lines[-8:])
    if not blob:
        return None

    explicit = parse_explicit_chart_count(blob)
    numbered = count_numbered_requirements(blob)
    segments_n = len(split_numbered_requirements(blob))
    if segments_n > numbered:
        numbered = segments_n

    # 用户列出（1）（2）（3）时，以编号条数为准，避免口误「两张图」压成 2 张
    if numbered >= 1:
        if explicit is not None and explicit != numbered:
            return min(numbered, 20)
        if explicit is not None:
            return min(max(explicit, numbered), 20)
        return min(numbered, 20)
    if explicit:
        return explicit
    return None


def enforce_basic_chart_count(
    extra_instructions: Optional[str] = None,
    conversation_history: Optional[List[Dict[str, str]]] = None,
    topic: Optional[str] = None,
    pending: Optional[Dict[str, Any]] = None,
) -> int:
    """基础分析专用：得到最终图表张数（至少 1，默认不超过 10）。编号条数优先于口头数量。"""
    pending = pending or {}
    n = pending.get("requested_chart_count")
    if n is not None:
        try:
            ni = int(n)
            if 1 <= ni <= 20:
                return ni
        except (TypeError, ValueError):
            pass
    n = resolve_requested_chart_count(extra_instructions, conversation_history, topic)
    if n and n >= 1:
        return int(n)
    blob = collect_requirement_blob(extra_instructions, conversation_history, topic)
    segs = split_numbered_requirements(blob)
    if segs:
        return min(len(segs), 20)
    return 3


def collect_requirement_blob(
    extra_instructions: Optional[str] = None,
    conversation_history: Optional[List[Dict[str, str]]] = None,
    topic: Optional[str] = None,
) -> str:
    """拼接用于 prompt 的用户需求全文。"""
    user_lines: List[str] = []
    for m in conversation_history or []:
        if (m.get("role") or "").lower() == "user" and m.get("content"):
            user_lines.append(str(m["content"]))
    return _join_texts(extra_instructions, topic, *user_lines[-10:])
