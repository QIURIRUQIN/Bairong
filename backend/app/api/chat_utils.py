"""聊天 API 的小工具：数据字典归一化、SSE 事件格式化、文本切块。

抽出到独立模块的目的：
- 让单元测试可以单独 import 这些函数，避免触发 chat_routes 顶部的 orchestrator/rag 加载链
  （rag_agent 会拉 sentence-transformers，在断网环境会很慢）。
- 方便其它路由文件复用。
"""
from __future__ import annotations

import json
from typing import Any, Dict, Iterable


# ──────────────────────────────────────────────────────────────
# 数据字典归一化
# ──────────────────────────────────────────────────────────────

def normalize_data_dictionary(payload: Any) -> Dict[str, str]:
    """把用户上传的 JSON 数据字典统一归一化为 {col: desc}。

    支持的输入形态：
      1) 扁平 dict        : {"col1": "说明", "col2": "说明"}
      2) 嵌套 dict        : {"col1": {"desc": "说明", "type": "..."}}
      3) 列表 of dict     : [{"field/col/column/name": "col1",
                              "desc/description/note/含义": "说明"}, ...]
      4) DataFrame 风格   : {"column": ["c1","c2"], "description": ["...","..."]}
    """
    if payload is None:
        return {}
    out: Dict[str, str] = {}

    def _val(d: Dict[str, Any]) -> str:
        for k in ("desc", "description", "note", "comment", "remark",
                   "含义", "说明", "描述", "label", "中文", "name_cn"):
            v = d.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
        return ", ".join(f"{k}={v}" for k, v in d.items() if v not in (None, ""))[:200]

    # 形态 4：DataFrame 风格（列对齐）
    if isinstance(payload, dict):
        keys_lower = {k.lower(): k for k in payload.keys()}
        col_key = next((keys_lower[k] for k in ("column", "columns", "field", "fields", "name") if k in keys_lower), None)
        desc_key = next((keys_lower[k] for k in ("description", "desc", "note", "comment", "含义", "说明") if k in keys_lower), None)
        if col_key and desc_key and isinstance(payload[col_key], list) and isinstance(payload[desc_key], list):
            cols = payload[col_key]
            descs = payload[desc_key]
            n = min(len(cols), len(descs))
            for i in range(n):
                c = str(cols[i]).strip()
                d = str(descs[i]).strip()
                if c and d:
                    out[c] = d
            if out:
                return out

        # 形态 1 / 2：扁平 / 嵌套 dict
        for k, v in payload.items():
            col = str(k).strip()
            if not col:
                continue
            if isinstance(v, str):
                if v.strip():
                    out[col] = v.strip()
            elif isinstance(v, dict):
                desc = _val(v)
                if desc:
                    out[col] = desc
            elif v is not None:
                out[col] = str(v)[:200]
        return out

    # 形态 3：列表
    if isinstance(payload, list):
        for item in payload:
            if not isinstance(item, dict):
                continue
            col = None
            for k in ("field", "column", "col", "name", "field_name", "字段", "列名"):
                if k in item and item[k]:
                    col = str(item[k]).strip()
                    break
            if not col:
                continue
            desc = _val(item)
            if desc:
                out[col] = desc
        return out

    return {}


# ──────────────────────────────────────────────────────────────
# SSE helpers
# ──────────────────────────────────────────────────────────────

def sse(event: str, data: Any) -> str:
    """格式化一条 SSE 事件。"""
    payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


def chunk_text(text: str, size: int = 12) -> Iterable[str]:
    """把长文本切成定长片段（中英文混合，按 unicode 字符数切；表情等多码点字符仍可能切开但不影响显示）。"""
    if not text:
        return
    for i in range(0, len(text), size):
        yield text[i: i + size]
