"""各 agent prompt 复用的小工具。

目前提供：
- format_conversation_block(history, limit, max_chars): 把多轮对话历史拼成一个干净的
  纯文本块，供 AnalysisAgent / Attribution / Insight / Outline / Writer / ChartAgent
  的 system / user prompt 里"用户对话历史"段落使用。
"""
from __future__ import annotations

from typing import Dict, List, Optional


_ROLE_LABEL = {
    "user": "用户",
    "assistant": "助手",
    "system": "系统",
}


def format_conversation_block(history: Optional[List[Dict[str, str]]],
                              *, limit: int = 12,
                              max_chars_per_msg: int = 400,
                              title: str = "用户对话历史（仅供参考，理解用户隐性诉求）") -> str:
    """把对话历史拼成一个易读的 prompt 段落。

    - 自动过滤 system 消息；
    - 每条消息截断到 max_chars_per_msg 字符，避免吃掉太多 token；
    - 末尾保留最近的 limit 条；
    - history 为空时返回空字符串（调用方据此判断是否在 prompt 里插这一段）。

    返回示例：

        ### 用户对话历史（仅供参考，理解用户隐性诉求）
        - [用户] 帮我分析各机构借贷风险勘测输出标识的占比
        - [助手] 收到，我会按机构分组并做时序对比
        - [用户] 输出图表

    """
    if not history:
        return ""

    cleaned: List[str] = []
    for m in history:
        role = (m or {}).get("role")
        content = (m or {}).get("content") or ""
        if role not in {"user", "assistant"}:
            continue
        content = content.strip()
        if not content:
            continue
        if len(content) > max_chars_per_msg:
            content = content[: max_chars_per_msg].rstrip() + "…"
        cleaned.append(f"- [{_ROLE_LABEL.get(role, role)}] {content}")

    if not cleaned:
        return ""

    cleaned = cleaned[-limit:]
    body = "\n".join(cleaned)
    return f"### {title}\n{body}"
