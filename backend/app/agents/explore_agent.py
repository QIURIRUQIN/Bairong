"""ExploreAgent：上传数据之后，让用户在多轮对话里发指令做轻量 EDA。

设计目标：
- 与「完整分析管线（orchestrator）」彻底解耦：本模块**不**生成报告、**不**生成 PPT。
- 完全本地计算（pandas + 已有 data_summary / analytics_library），不触发任何写盘动作。
- 返回值同时包含：
    - text  : 直接贴进聊天气泡的纯文本（含 ASCII 对齐表格）
    - blocks: 结构化结果（前端将来要做卡片渲染时使用）
    - title / task

支持的任务（task）：
    overview        数据概览（行列数 / 字段角色 / 缺失率 Top / 时间范围）
    numeric         数值列描述统计（均值/std/min/max/分位/缺失）
    categorical     类别列频数（每列 Top 值）
    missing         全列缺失率排行
    time            时间字段概览 + 时间桶计数
    roles           字段角色清单（target / entity / time / segment / ...）
    correlation     数值列相关性 Top 对
    column <col>    单列详细分布
    group <col>     按某列聚合主指标
任务路由器：优先 LLM 解析用户 query（容错错别字/口语），失败时回退关键词匹配（详见 `parse_explore_route`）。
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..core.config import settings
from ..core.conversation import ConversationState
from ..core.llm import llm
from . import analytics_library as al
from .data_utils import smart_read


logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# 数据结构
# ──────────────────────────────────────────────────────────────

@dataclass
class ExploreResult:
    task: str                                  # overview / numeric / ...
    title: str
    text: str                                  # 直接显示在聊天气泡里的纯文本
    blocks: List[Dict[str, Any]] = field(default_factory=list)
    ok: bool = True
    reason: Optional[str] = None

    def to_meta(self) -> Dict[str, Any]:
        return {
            "event": "explore_result",
            "task": self.task,
            "title": self.title,
            "ok": self.ok,
            "blocks": self.blocks,
        }


# ──────────────────────────────────────────────────────────────
# 关键词与命令解析
# ──────────────────────────────────────────────────────────────

_KW = {
    "overview": [
        "概览", "总览", "全貌", "看下数据", "看一下数据", "看看数据",
        "数据概况", "数据概况", "数据描述", "整体情况", "整体概况",
        "explore data", "data overview", "summary", "data summary",
    ],
    "numeric": [
        "描述性统计", "描述统计", "描述性统计分析", "统计分析",
        "数值统计", "数值列", "describe",
        "均值", "标准差", "分位", "数值字段", "数值列描述",
    ],
    "full_describe": [
        "每个字段", "各字段", "全部字段", "所有字段", "逐字段",
        "字段的描述", "各列描述", "全表描述",
    ],
    "categorical": [
        "类别", "枚举", "频数", "频次", "top 值", "top值", "value counts",
        "类别列", "类别字段", "分类列", "分类字段",
    ],
    "missing": [
        "缺失", "缺失率", "缺失值", "missing", "null 值", "空值",
    ],
    "time": [
        "时间范围", "时间跨度", "时序", "时间字段", "时间列",
        "时间分布", "时间桶", "按时间", "时间维度",
    ],
    "roles": [
        "字段角色", "字段分类", "字段类型", "字段含义", "字段说明",
        "field roles", "字段清单",
    ],
    "correlation": [
        "相关性", "相关系数", "相关分析", "correlation", "corr ",
        "正相关", "负相关", "强相关",
    ],
}

# 显式探索类指令开头（触发 explore 意图）
_EXPLORE_TRIGGERS = [
    "探索", "看下", "看一下", "看看", "描述", "解读", "了解", "查看",
    "summarize", "describe", "explore",
]

# 关键词匹配顺序：更具体的 task 优先
_KW_TASK_ORDER = [
    "full_describe", "column_stats", "numeric", "missing", "categorical",
    "correlation", "time", "roles", "overview",
]

_VALID_EXPLORE_TASKS = frozenset({
    "overview", "numeric", "full_describe", "categorical", "missing",
    "time", "roles", "correlation", "column_stats", "column",
})

# 明确属于「要画图/出报告」而非探索的表述（LLM 失败时辅助判断）
_CHART_ANALYSIS_HINTS = [
    "画", "绘", "出图", "图表", "可视化", "趋势图", "折线", "柱状", "饼图",
    "ppt", "报告", "归因",
]

_EXPLORER_LLM_SYSTEM = """你是「数据探索」意图解析器。用户在上传表格数据后，会用自然语言提问。
你的任务：判断用户是否在做**轻量数据探索**（只要统计表/分布/缺失/相关性等文字结果），并选出唯一 task。

【探索 task 枚举 —— 只能选一个】
- overview        : 数据整体概览（行列数、字段角色、样本概况）
- full_describe   : **每个/全部字段**的描述性统计（数值+类别+缺失，用户常写「各字段描述性分析」）
- numeric         : 数值列描述统计（均值/标准差/分位/缺失），未强调「每个字段」时用此条
- categorical     : 类别/文本列频数 Top
- missing         : 全表缺失率
- time            : 时间字段范围与分桶
- roles           : 字段角色分类（指标/维度/时间/ID）
- correlation     : 数值列相关性
- column_stats    : **单列**的最大/最小/平均值（需指定 column）
- column          : **单列**完整画像（分布+统计，需指定 column）
- none            : **不是探索** —— 用户要画图、出报告、做归因、闲聊、或一般业务分析出图

【重要区分】
- 「描述性统计 / 每个字段统计 / 看下缺失率」→ 探索（is_explore=true），**不要**选 none
- 「画两张图 / 占比图 / 趋势图 / 生成PPT / 开始分析出图」→ none（交给分析管线画图）
- 用户有错别字、口语、中英混写时，按**真实意图**归一化后选 task
- column / column_stats 必须在 column 字段填数据集中存在的列名；否则 column 留空并选更合适的 task

只输出严格 JSON，不要 markdown。"""


def _normalize_columns(available_columns: Optional[List[Any]]) -> List[str]:
    out: List[str] = []
    for c in available_columns or []:
        if isinstance(c, dict):
            n = c.get("name")
        else:
            n = str(c) if c is not None else ""
        if n:
            out.append(str(n))
    return out


def _llm_parse_explore_route(
    text: str,
    columns: List[str],
    data_summary: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """LLM 解析探索意图。返回 dict 或 None（失败时走关键词兜底）。"""
    if not llm.available or not (text or "").strip():
        return None
    cols = columns[:60]
    summary_snip = ""
    if data_summary:
        summary_snip = json.dumps({
            "rows": data_summary.get("rows"),
            "cols": data_summary.get("cols"),
            "numeric_columns": (data_summary.get("numeric_columns") or [])[:20],
            "categorical_columns": (data_summary.get("categorical_columns") or [])[:20],
        }, ensure_ascii=False)[:1200]
    prompt = f"""[用户原话]
{text.strip()}

[数据集列名（column 字段必须从中选取，勿编造）]
{json.dumps(cols, ensure_ascii=False)}

[数据摘要]
{summary_snip or "（无）"}

输出 JSON：
{{
  "is_explore": true,
  "task": "overview|numeric|full_describe|categorical|missing|time|roles|correlation|column_stats|column|none",
  "column": "可选，仅 column/column_stats 时填写，须为上述列名之一",
  "confidence": 0.0,
  "normalized_query": "≤40字：归一化后的用户意图",
  "reason": "≤30字：为何选此 task"
}}
"""
    try:
        obj = llm.chat_json(prompt, system=_EXPLORER_LLM_SYSTEM, temperature=0.1)
    except Exception as e:
        logger.warning("explore LLM route failed: %s", e)
        return None
    if not isinstance(obj, dict):
        return None
    task = str(obj.get("task") or "none").strip().lower()
    if task not in _VALID_EXPLORE_TASKS and task != "none":
        task = "none"
    col = obj.get("column")
    if col is not None:
        col = str(col).strip()
        if col and col not in cols:
            # 模糊匹配列名
            matched = _detect_column(col, cols) or _detect_column(text, cols)
            col = matched
    is_explore = bool(obj.get("is_explore")) and task != "none"
    if task != "none" and not is_explore:
        is_explore = True
    try:
        conf = float(obj.get("confidence") or 0.0)
    except (TypeError, ValueError):
        conf = 0.0
    return {
        "is_explore": is_explore,
        "task": task,
        "column": col or None,
        "confidence": conf,
        "normalized_query": str(obj.get("normalized_query") or "")[:80],
        "reason": str(obj.get("reason") or "")[:80],
        "source": "llm",
    }


def _keyword_parse_explore_route(
    text: str, columns: Optional[List[str]] = None,
) -> Optional[Dict[str, Any]]:
    """关键词 + 规则兜底（无 LLM 或 LLM 失败时使用）。"""
    t = (text or "").strip().lower()
    if not t:
        return None
    cols = _normalize_columns(columns)

    # 明确要画图 → 非探索
    if any(h in t for h in _CHART_ANALYSIS_HINTS) and not any(
        k in t for k in ("描述性统计", "描述统计", "缺失率", "相关性", "字段角色", "频数")
    ):
        return None

    task: Optional[str] = None
    if cols and any(k in t for k in ("最大", "最小", "平均", "均值", "max", "min", "mean")):
        if _detect_column(text, cols):
            task = "column_stats"

    if not task:
        for task_name in _KW_TASK_ORDER:
            for kw in _KW.get(task_name) or []:
                if kw.lower() in t:
                    task = task_name
                    break
            if task:
                break

    if not task and cols:
        verbs = ["看", "查看", "描述", "分布", "分析", "看下", "看一下", "解读", "了解", "统计"]
        if any(v in t for v in verbs):
            for c in cols:
                if len(c) >= 2 and c.lower() in t:
                    task = "column"
                    break

    if not task and any(tr in t for tr in _EXPLORE_TRIGGERS):
        if any(k in t for k in ("数据", "数据集", "数据情况", "data")):
            task = "overview"

    if not task:
        return None

    col = _detect_column(text, cols) if cols else None
    return {
        "is_explore": True,
        "task": task,
        "column": col,
        "confidence": 0.55,
        "normalized_query": text[:80],
        "reason": "keyword_match",
        "source": "keyword",
    }


def parse_explore_route(
    text: str,
    available_columns: Optional[List[Any]] = None,
    data_summary: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """解析探索路由：LLM 优先，关键词兜底。返回 None 表示非探索请求。"""
    cols = _normalize_columns(available_columns)
    routed = _llm_parse_explore_route(text, cols, data_summary)
    if routed is not None:
        if routed.get("task") == "none" or not routed.get("is_explore"):
            routed = None
        elif routed.get("task") not in _VALID_EXPLORE_TASKS:
            routed = None
    if routed is None:
        routed = _keyword_parse_explore_route(text, cols)
    if not routed or not routed.get("is_explore"):
        return None
    task = routed.get("task")
    if task not in _VALID_EXPLORE_TASKS:
        return None
    return routed


def is_explore_intent(text: str, available_columns: Optional[List[Any]] = None) -> Optional[str]:
    """是否属于轻量数据探索。返回 task 名；非探索返回 None。"""
    summary = None
    routed = parse_explore_route(text, available_columns, summary)
    if not routed:
        return None
    return str(routed.get("task"))


def is_explore_only_request(text: str, available_columns: Optional[List[Any]] = None) -> bool:
    """True = 仅要探索结果（统计表等），不应触发基础/深度分析出图。"""
    return parse_explore_route(text, available_columns) is not None


def _detect_column(text: str, columns: List[str]) -> Optional[str]:
    """从用户文字里找出一个出现在 columns 里的列名（大小写不敏感、最长优先）。"""
    t = (text or "").lower()
    hits: List[Tuple[int, str]] = []
    for c in columns or []:
        if not c:
            continue
        cs = str(c).strip()
        if not cs:
            continue
        if cs.lower() in t:
            hits.append((len(cs), cs))
    if not hits:
        return None
    hits.sort(reverse=True)
    return hits[0][1]


# ──────────────────────────────────────────────────────────────
# 文本工具：等宽对齐的 ASCII 表格
# ──────────────────────────────────────────────────────────────

def _dict_of(state: ConversationState) -> Dict[str, str]:
    return state.data_dictionary or {}


def _label(col: str, dd: Dict[str, str], with_brackets: bool = True) -> str:
    """给列名拼上数据字典释义。无字典时直接返回 col。"""
    desc = (dd or {}).get(col)
    if not desc:
        return col
    return f"{col}（{desc}）" if with_brackets else f"{col} {desc}"


def _wlen(s: Any) -> int:
    """考虑中文/全角等宽近似，East Asian Wide 视为 2。"""
    s = "" if s is None else str(s)
    n = 0
    for ch in s:
        if ord(ch) > 0x2E80:
            n += 2
        else:
            n += 1
    return n


def _pad(s: Any, width: int, align: str = "left") -> str:
    s = "" if s is None else str(s)
    diff = width - _wlen(s)
    if diff <= 0:
        return s
    pad = " " * diff
    if align == "right":
        return pad + s
    if align == "center":
        l = diff // 2
        return " " * l + s + " " * (diff - l)
    return s + pad


def _ascii_table(columns: List[str], rows: List[List[Any]],
                  aligns: Optional[List[str]] = None, max_rows: int = 20) -> str:
    """生成等宽 ASCII 表格。"""
    if not columns or not rows:
        return "（无数据）"
    rows = rows[:max_rows]
    aligns = aligns or (["left"] + ["right"] * (len(columns) - 1))
    widths = [max(_wlen(c), *(_wlen(r[i]) for r in rows if i < len(r))) for i, c in enumerate(columns)]
    sep = "  "
    head = sep.join(_pad(c, widths[i], "left") for i, c in enumerate(columns))
    line = sep.join("─" * widths[i] for i in range(len(columns)))
    body = "\n".join(
        sep.join(_pad(r[i] if i < len(r) else "", widths[i], aligns[i]) for i in range(len(columns)))
        for r in rows
    )
    return f"{head}\n{line}\n{body}"


def _fmt(v: Any, digits: int = 3) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, float):
        if abs(v) >= 1e6 or (0 < abs(v) < 1e-3):
            return f"{v:.3e}"
        return f"{v:,.{digits}f}"
    return str(v)


def _fmt_pct(v: float, digits: int = 1) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{v * 100:.{digits}f}%"


def _id_columns(summary: Dict[str, Any], df: pd.DataFrame) -> set:
    """不应参与描述性统计的列：field_roles.id + 近似唯一键。"""
    ids = set((summary.get("field_roles") or {}).get("id") or [])
    n = len(df)
    if n > 50:
        for c in df.columns:
            try:
                if df[c].nunique(dropna=True) > 0.95 * n:
                    ids.add(c)
            except Exception:
                pass
    return ids


def _analysis_numeric_cols(df: pd.DataFrame, summary: Dict[str, Any]) -> List[str]:
    skip = _id_columns(summary, df)
    out: List[str] = []
    for c in df.select_dtypes(include=["number"]).columns:
        if c in skip:
            continue
        out.append(c)
    return out


# ──────────────────────────────────────────────────────────────
# 任务实现
# ──────────────────────────────────────────────────────────────

def _task_overview(df: pd.DataFrame, summary: Dict[str, Any],
                   dd: Optional[Dict[str, str]] = None) -> ExploreResult:
    dd = dd or {}
    rows = int(df.shape[0])
    cols = int(df.shape[1])
    n_num = len(df.select_dtypes(include=["number"]).columns)
    n_cat = len([c for c in df.columns if df[c].dtype == "object"])
    miss_total = float(df.isna().sum().sum())
    miss_rate = miss_total / max(1, rows * cols)
    field_roles = summary.get("field_roles") or {}
    time_cols = summary.get("candidate_time_columns") or []
    time_info = summary.get("time_span_buckets") or {}

    blocks: List[Dict[str, Any]] = []
    lines: List[str] = []
    lines.append(f"数据规模：{rows:,} 行 × {cols} 列（数值列 {n_num}，类别列 {n_cat}）")
    lines.append(f"整体缺失率：{_fmt_pct(miss_rate)}（共 {int(miss_total):,} 个缺失单元）")
    if time_cols:
        if time_info.get("available"):
            lines.append(
                f"时间字段：{', '.join(time_cols[:3])}；范围 {time_info.get('min')} ~ {time_info.get('max')}"
                f"（{time_info.get('span_days')} 天，建议粒度={time_info.get('suggested_bucket')}）"
            )
        else:
            lines.append(f"时间字段（候选）：{', '.join(time_cols[:3])}")
    else:
        lines.append("时间字段：未识别到")

    # 字段角色
    role_lines: List[str] = []
    pretty_role = {
        "target_flag": "目标标签", "target_rate": "目标率", "entity": "主体维度",
        "time": "时间", "segment": "可分箱列", "frequency": "频次", "amount": "金额",
        "score": "评分", "id": "唯一键",
    }
    for r, cs in field_roles.items():
        if not cs:
            continue
        labels = [_label(c, dd) for c in cs[:6]]
        role_lines.append(f"  · {pretty_role.get(r, r)}：{', '.join(labels)}")
    if role_lines:
        lines.append("字段角色：")
        lines.extend(role_lines)
        blocks.append({"type": "roles", "roles": field_roles})

    # 缺失率 Top 5
    miss = df.isna().mean().sort_values(ascending=False)
    top_miss = [(c, float(v)) for c, v in miss.items() if v > 0][:5]
    if top_miss:
        lines.append("")
        lines.append("缺失率最高的列（Top 5）：")
        lines.append(_ascii_table(
            ["字段", "缺失率"],
            [[_label(c, dd), _fmt_pct(v)] for c, v in top_miss],
        ))
        blocks.append({"type": "missing_top", "rows": top_miss})

    if dd:
        lines.append("")
        lines.append(f"📘 已加载数据字典：{len(dd)} 个字段说明（已在角色清单与表头中应用）。")
    lines.append("")
    lines.append("继续可以问我：「描述性统计」「缺失率」「字段角色」「相关性」「看下 <列名>」")
    return ExploreResult(
        task="overview", title="数据概览",
        text="\n".join(lines), blocks=blocks,
    )


def _task_numeric(df: pd.DataFrame, summary: Dict[str, Any], max_cols: int = 12,
                  dd: Optional[Dict[str, str]] = None) -> ExploreResult:
    dd = dd or {}
    num_cols = _analysis_numeric_cols(df, summary)
    skipped = _id_columns(summary, df)
    if not num_cols:
        hint = f"（已排除 ID/主键列：{'、'.join(sorted(skipped)[:6])}）" if skipped else ""
        return ExploreResult(task="numeric", title="数值列描述统计",
                             text=f"未识别到可分析的数值列。{hint}", ok=False, reason="no_numeric_cols")
    cols = num_cols[:max_cols]
    desc = df[cols].describe(percentiles=[0.25, 0.5, 0.75]).T
    miss = df[cols].isna().mean()
    rows = []
    for c in cols:
        d = desc.loc[c]
        rows.append([
            _label(c, dd, with_brackets=False),
            _fmt(d.get("mean")),
            _fmt(d.get("std")),
            _fmt(d.get("min")),
            _fmt(d.get("25%")),
            _fmt(d.get("50%")),
            _fmt(d.get("75%")),
            _fmt(d.get("max")),
            _fmt_pct(float(miss[c])),
        ])
    header = ["字段", "均值", "标准差", "最小值", "P25", "中位数", "P75", "最大值", "缺失率"]
    skip_note = ""
    if skipped:
        skip_note = f"\n已排除 ID/主键类字段：{'、'.join(sorted(skipped)[:8])}" + (
            " 等" if len(skipped) > 8 else ""
        )
    text = f"共 {len(num_cols)} 个业务数值列，下表展示前 {len(cols)} 列。{skip_note}"
    if len(num_cols) > max_cols:
        text += f"\n另有 {len(num_cols) - max_cols} 列未展示，可说「看下 <列名>」查看单列详情。"
    blocks = [{"type": "describe_numeric", "columns": header, "rows": rows}]
    return ExploreResult(task="numeric", title="数值列描述统计", text=text, blocks=blocks)


def _task_full_describe(df: pd.DataFrame, summary: Dict[str, Any],
                        max_num: int = 40, max_cat: int = 20,
                        dd: Optional[Dict[str, str]] = None) -> ExploreResult:
    """全字段描述性统计：数值表 + 类别列摘要 + 全列缺失率。"""
    dd = dd or {}
    blocks: List[Dict[str, Any]] = []
    lines: List[str] = [
        f"数据集 {len(df):,} 行 × {len(df.columns)} 列，以下为各字段描述性统计（不含 ID/主键类字段）。",
    ]
    skipped = _id_columns(summary, df)
    if skipped:
        lines.append(f"已排除 ID/主键：{'、'.join(sorted(skipped)[:8])}" + (" 等" if len(skipped) > 8 else ""))

    num_cols = _analysis_numeric_cols(df, summary)
    if num_cols:
        cols = num_cols[:max_num]
        desc = df[cols].describe(percentiles=[0.25, 0.5, 0.75]).T
        miss = df[cols].isna().mean()
        rows = []
        for c in cols:
            d = desc.loc[c]
            rows.append([
                _label(c, dd, with_brackets=False),
                _fmt(d.get("mean")), _fmt(d.get("std")),
                _fmt(d.get("min")), _fmt(d.get("50%")), _fmt(d.get("max")),
                _fmt_pct(float(miss[c])),
            ])
        header = ["字段", "均值", "标准差", "最小值", "中位数", "最大值", "缺失率"]
        blocks.append({"type": "describe_numeric", "columns": header, "rows": rows})
        lines.append(f"\n数值列 {len(num_cols)} 个（展示 {len(cols)} 个）。")
        if len(num_cols) > max_num:
            lines.append(f"另有 {len(num_cols) - max_num} 个数值列未列出。")

    cat_cols = [
        c for c in df.columns
        if c not in skipped and not pd.api.types.is_numeric_dtype(df[c])
    ]
    cat_rows: List[List[str]] = []
    n_total = len(df)
    for c in cat_cols[:max_cat]:
        s = df[c]
        nun = int(s.nunique(dropna=True))
        miss_pct = _fmt_pct(float(s.isna().mean()))
        top_val, top_pct = "—", "—"
        try:
            vc = s.astype(str).value_counts(dropna=False)
            if len(vc):
                top_val = str(vc.index[0])[:24]
                top_pct = _fmt_pct(int(vc.iloc[0]) / max(1, n_total))
        except Exception:
            pass
        cat_rows.append([
            _label(c, dd, with_brackets=False),
            str(s.dtype),
            str(nun),
            top_val,
            top_pct,
            miss_pct,
        ])
    if cat_rows:
        blocks.append({
            "type": "describe_categorical",
            "columns": ["字段", "类型", "唯一值数", "Top1 取值", "Top1 占比", "缺失率"],
            "rows": cat_rows,
        })
        lines.append(f"\n类别/文本列 {len(cat_cols)} 个（展示 {len(cat_rows)} 个）。")

    miss_all = [
        [_label(c, dd, with_brackets=False), _fmt_pct(float(v))]
        for c, v in df.isna().mean().sort_values(ascending=False).items()
        if c not in skipped
    ]
    if miss_all:
        blocks.append({"type": "missing_rank", "rows": miss_all})

    if not blocks:
        return ExploreResult(
            task="full_describe", title="全字段描述统计",
            text="未识别到可分析的字段。", ok=False, reason="no_fields",
        )
    return ExploreResult(
        task="full_describe", title="全字段描述统计",
        text="\n".join(lines), blocks=blocks,
    )


def _task_column_stats(df: pd.DataFrame, summary: Dict[str, Any], col: str,
                       dd: Optional[Dict[str, str]] = None) -> ExploreResult:
    """回答「某列的最大/最小/平均值」类问题，用卡片展示。"""
    dd = dd or {}
    if col not in df.columns:
        return ExploreResult(task="column_stats", title=f"统计：{col}",
                             text=f"列 `{col}` 不存在。", ok=False)
    s = pd.to_numeric(df[col], errors="coerce")
    sn = s.dropna()
    if sn.empty:
        return ExploreResult(task="column_stats", title=f"统计：{col}",
                             text=f"{_label(col, dd)} 无可用数值。", ok=False)
    label = _label(col, dd, with_brackets=False)
    items = [
        {"name": "最大值", "value": _fmt(float(sn.max()))},
        {"name": "最小值", "value": _fmt(float(sn.min()))},
        {"name": "平均值", "value": _fmt(float(sn.mean()))},
        {"name": "中位数", "value": _fmt(float(sn.median()))},
        {"name": "标准差", "value": _fmt(float(sn.std()))},
        {"name": "缺失率", "value": _fmt_pct(float(s.isna().mean()))},
    ]
    text = (
        f"{label}（{col}）：最大值 {items[0]['value']}，"
        f"最小值 {items[1]['value']}，平均值 {items[2]['value']}。"
    )
    blocks = [{"type": "stat_cards", "col": col, "label": label, "items": items}]
    return ExploreResult(task="column_stats", title=f"统计：{label}", text=text, blocks=blocks)


def _task_categorical(df: pd.DataFrame, summary: Dict[str, Any],
                      max_cols: int = 6, top: int = 5,
                      dd: Optional[Dict[str, str]] = None) -> ExploreResult:
    dd = dd or {}
    cat_cols = [c for c in df.columns if df[c].dtype == "object"]
    if not cat_cols:
        return ExploreResult(task="categorical", title="类别列频数",
                             text="未识别到类别列。", ok=False, reason="no_cat_cols")
    parts: List[str] = []
    blocks: List[Dict[str, Any]] = []
    n_total = len(df)
    for c in cat_cols[:max_cols]:
        s = df[c].astype(str)
        vc = s.value_counts(dropna=False).head(top)
        nun = int(s.nunique(dropna=True))
        rows = [[k, f"{int(v):,}", _fmt_pct(int(v) / max(1, n_total))] for k, v in vc.items()]
        parts.append(
            f"【{_label(c, dd)}】唯一值 {nun}，Top {len(rows)}：\n" +
            _ascii_table(["值", "样本数", "占比"], rows, aligns=["left", "right", "right"])
        )
        blocks.append({"type": "value_counts", "col": c, "n_unique": nun, "rows": rows})
    if len(cat_cols) > max_cols:
        parts.append(f"\n（还有 {len(cat_cols) - max_cols} 个类别列未展示）")
    return ExploreResult(task="categorical", title="类别列频数",
                          text="\n\n".join(parts), blocks=blocks)


def _task_missing(df: pd.DataFrame, summary: Dict[str, Any],
                  dd: Optional[Dict[str, str]] = None) -> ExploreResult:
    dd = dd or {}
    miss = df.isna().mean().sort_values(ascending=False)
    rows = [[_label(c, dd), _fmt_pct(float(v))] for c, v in miss.items() if v > 0][:25]
    if not rows:
        return ExploreResult(task="missing", title="缺失值统计",
                             text="所有列都没有缺失值 ✓", blocks=[])
    total = df.isna().sum().sum()
    text = (
        f"全表缺失单元：{int(total):,} 个，平均缺失率 {_fmt_pct(float(miss.mean()))}\n\n"
        f"按列缺失率排序（Top {len(rows)}）：\n" + _ascii_table(["字段", "缺失率"], rows)
    )
    return ExploreResult(task="missing", title="缺失值统计", text=text,
                          blocks=[{"type": "missing_rank", "rows": rows}])


def _task_time(df: pd.DataFrame, summary: Dict[str, Any],
               dd: Optional[Dict[str, str]] = None) -> ExploreResult:
    dd = dd or {}
    time_cols = summary.get("candidate_time_columns") or []
    if not time_cols:
        return ExploreResult(task="time", title="时间字段概览",
                             text="未识别到时间字段。可手动确认是否存在「日期/时间」相关列。",
                             ok=False, reason="no_time")
    tcol = time_cols[0]
    s = pd.to_datetime(df[tcol], errors="coerce").dropna()
    if s.empty:
        return ExploreResult(task="time", title="时间字段概览",
                             text=f"时间列 `{tcol}` 解析后为空，可能格式异常。",
                             ok=False, reason="parse_empty")
    span_days = int((s.max() - s.min()).days)
    bucket = "Q" if span_days >= 730 else ("M" if span_days >= 90 else ("W" if span_days >= 14 else "D"))
    buckets, _ = al._to_time_buckets(df[tcol])
    counts = buckets.value_counts().sort_index()
    head_rows = [[str(k), f"{int(v):,}"] for k, v in counts.head(15).items()]
    text = (
        f"时间列：`{_label(tcol, dd)}`\n"
        f"范围：{s.min().date()} ~ {s.max().date()}（{span_days} 天）\n"
        f"建议聚合粒度：{bucket}（Q=季 / M=月 / W=周 / D=日）\n"
        f"非空时间样本：{len(s):,} 行，覆盖 {counts.shape[0]} 个时间桶\n\n"
        f"前 {len(head_rows)} 个时间桶样本量：\n" + _ascii_table(["时间桶", "样本数"], head_rows)
    )
    return ExploreResult(task="time", title="时间字段概览", text=text,
                          blocks=[{"type": "time_buckets", "col": tcol, "bucket": bucket,
                                   "min": str(s.min().date()), "max": str(s.max().date()),
                                   "rows": head_rows}])


def _task_roles(df: pd.DataFrame, summary: Dict[str, Any],
                dd: Optional[Dict[str, str]] = None) -> ExploreResult:
    dd = dd or {}
    roles = summary.get("field_roles") or {}
    pretty = {
        "target_flag": "目标标签（0/1 风险/逾期）",
        "target_rate": "目标率（[0,1] 之间的率/占比）",
        "entity": "主体维度（机构 / 客户 / 产品 / 渠道）",
        "time": "时间维度",
        "segment": "可分箱列（适合做分层）",
        "frequency": "频次类（申请次数 / 查询次数）",
        "amount": "金额类",
        "score": "评分类",
        "id": "唯一键（id / cus_num / 客户号）",
    }
    parts: List[str] = []
    has_any = False
    for r, label in pretty.items():
        cs = roles.get(r) or []
        if not cs:
            continue
        has_any = True
        parts.append(f"【{label}】\n  " + "、".join(_label(c, dd) for c in cs[:8]))
    if not has_any:
        return ExploreResult(task="roles", title="字段角色清单",
                             text="未识别到任何明确角色字段，可能数据缺少风险标签 / 时间 / 主体维度等。",
                             ok=False)
    text = "字段角色清单（用于自动决定下一步分析）\n\n" + "\n\n".join(parts)
    return ExploreResult(task="roles", title="字段角色清单", text=text,
                          blocks=[{"type": "roles", "roles": roles}])


def _task_correlation(df: pd.DataFrame, summary: Dict[str, Any],
                      dd: Optional[Dict[str, str]] = None) -> ExploreResult:
    dd = dd or {}
    num_cols = df.select_dtypes(include=["number"]).columns.tolist()[:15]
    if len(num_cols) < 2:
        return ExploreResult(task="correlation", title="相关性 Top",
                             text="数值列不足 2 个，无法做相关性分析。",
                             ok=False, reason="not_enough_numeric")
    r = al.correlation_analysis(df, cols=num_cols, threshold=0.3)
    if not r.get("ok"):
        return ExploreResult(task="correlation", title="相关性 Top",
                             text=str(r.get("reason") or "相关性分析失败"), ok=False)
    pairs = r.get("table") or []
    if not pairs:
        return ExploreResult(task="correlation", title="相关性 Top",
                             text="未发现 |r| ≥ 0.3 的显著相关对。",
                             blocks=[{"type": "corr_pairs", "rows": []}])
    rows = [[_label(p["a"], dd), _label(p["b"], dd), f"{p['r']:+.2f}"] for p in pairs[:15]]
    text = (
        f"数值列两两相关性（Spearman，阈值 |r|≥0.3，按强度排序）\n\n"
        + _ascii_table(["列 A", "列 B", "r"], rows,
                        aligns=["left", "left", "right"])
    )
    return ExploreResult(task="correlation", title="相关性 Top", text=text,
                          blocks=[{"type": "corr_pairs", "rows": rows}])


def _task_column(df: pd.DataFrame, summary: Dict[str, Any], col: str,
                 dd: Optional[Dict[str, str]] = None) -> ExploreResult:
    dd = dd or {}
    if col not in df.columns:
        return ExploreResult(task="column", title=f"列分析：{col}",
                             text=f"列 `{col}` 不存在。", ok=False)
    s = df[col]
    miss = float(s.isna().mean())
    label = _label(col, dd)
    parts: List[str] = [f"列 `{label}`：dtype={s.dtype}，非空 {int(s.notna().sum()):,}，缺失率 {_fmt_pct(miss)}"]
    if pd.api.types.is_numeric_dtype(s):
        sn = pd.to_numeric(s, errors="coerce").dropna()
        if not sn.empty:
            q = sn.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).to_dict()
            parts.append(
                f"数值统计：\n"
                f"  均值={_fmt(sn.mean())}  std={_fmt(sn.std())}\n"
                f"  min={_fmt(sn.min())}  P5={_fmt(q.get(0.05))}  P25={_fmt(q.get(0.25))}\n"
                f"  中位={_fmt(q.get(0.5))}  P75={_fmt(q.get(0.75))}  P95={_fmt(q.get(0.95))}  max={_fmt(sn.max())}"
            )
            # 直方图（10 桶，文本柱）
            try:
                bins = np.histogram_bin_edges(sn, bins=10)
                hist, _ = np.histogram(sn, bins=bins)
                hmax = hist.max() or 1
                lines = ["简易分布直方图（10 桶）："]
                for i in range(len(hist)):
                    bar_len = int(hist[i] / hmax * 24)
                    lines.append(f"  [{bins[i]:>8.2f}, {bins[i+1]:>8.2f})  {'█' * bar_len}  {int(hist[i]):,}")
                parts.append("\n".join(lines))
            except Exception:
                pass
    else:
        ss = s.astype(str)
        vc = ss.value_counts(dropna=False).head(10)
        nun = int(ss.nunique(dropna=True))
        rows = [[k, f"{int(v):,}", _fmt_pct(int(v) / max(1, len(df)))] for k, v in vc.items()]
        parts.append(
            f"类别统计：唯一值 {nun}\n" +
            _ascii_table(["值", "样本数", "占比"], rows, aligns=["left", "right", "right"])
        )
    return ExploreResult(task="column", title=f"列分析：{col}",
                          text="\n\n".join(parts),
                          blocks=[{"type": "column_detail", "col": col}])


# ──────────────────────────────────────────────────────────────
# 主入口
# ──────────────────────────────────────────────────────────────

def _load_df(state: ConversationState) -> Optional[pd.DataFrame]:
    fname = (state.pending_params or {}).get("data_file")
    if not fname:
        return None
    p = Path(settings.UPLOAD_DIR) / fname
    if not p.exists():
        return None
    try:
        df = smart_read(p)
        if df is None or df.empty:
            return None
        return df
    except Exception as e:
        logger.warning("explore_agent load df failed: %s", e)
        return None


def route_task(text: str, state: ConversationState) -> Optional[Tuple[str, Dict[str, Any]]]:
    """根据用户原始文本确定要执行的探索 task。LLM 优先，关键词兜底。"""
    summary = state.data_summary or {}
    cols = summary.get("columns") or []
    routed = parse_explore_route(text, cols, summary)
    if not routed:
        return None
    task = str(routed.get("task") or "")
    if task not in _VALID_EXPLORE_TASKS:
        return None
    args: Dict[str, Any] = {"route_source": routed.get("source"), "route_confidence": routed.get("confidence")}
    col = routed.get("column") or _detect_column(text, _normalize_columns(cols))
    if task in ("column_stats", "column"):
        if not col:
            if task == "column_stats":
                return None
            task = "overview"
        else:
            args["col"] = col
    return task, args


def run_task(state: ConversationState, task: str,
              args: Optional[Dict[str, Any]] = None) -> ExploreResult:
    """执行一个探索 task。不写盘、不联网、不调用 LLM。"""
    args = args or {}
    df = _load_df(state)
    if df is None:
        return ExploreResult(
            task=task, title="未找到数据",
            text="还没有上传可用的数据文件。请先在对话框上传 CSV / Excel，再发送探索指令。",
            ok=False, reason="no_data",
        )
    summary: Dict[str, Any] = state.data_summary or {}
    dd = _dict_of(state)

    try:
        if task == "overview":
            return _task_overview(df, summary, dd=dd)
        if task == "numeric":
            return _task_numeric(df, summary, dd=dd)
        if task == "full_describe":
            return _task_full_describe(df, summary, dd=dd)
        if task == "categorical":
            return _task_categorical(df, summary, dd=dd)
        if task == "missing":
            return _task_missing(df, summary, dd=dd)
        if task == "time":
            return _task_time(df, summary, dd=dd)
        if task == "roles":
            return _task_roles(df, summary, dd=dd)
        if task == "correlation":
            return _task_correlation(df, summary, dd=dd)
        if task == "column_stats":
            col = args.get("col") or ""
            return _task_column_stats(df, summary, col, dd=dd)
        if task == "column":
            col = args.get("col") or ""
            return _task_column(df, summary, col, dd=dd)
    except Exception as e:
        logger.warning("explore task %s failed: %s", task, e, exc_info=True)
        return ExploreResult(task=task, title="探索失败",
                              text=f"探索过程出错：{e}", ok=False, reason=str(e))
    return ExploreResult(task=task, title="未知任务",
                          text=f"不支持的探索任务：{task}", ok=False, reason="unknown_task")


# 单例（与其他 agent 命名一致）
class ExploreAgent:
    name = "explore"
    description = "轻量数据探索：上传数据后用对话指令直接出描述统计 / 缺失 / 相关性 / 单列分析，不触发完整报告 PPT 流水线。"

    @staticmethod
    def maybe_route(state: ConversationState, user_text: str) -> Optional[Tuple[str, Dict[str, Any]]]:
        return route_task(user_text, state)

    @staticmethod
    def run(state: ConversationState, task: str,
            args: Optional[Dict[str, Any]] = None) -> ExploreResult:
        return run_task(state, task, args)


explore_agent = ExploreAgent()
