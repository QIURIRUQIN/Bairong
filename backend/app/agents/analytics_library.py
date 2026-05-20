"""统计算子库（借鉴 credit_workflow_ljx/analytics_library.py 与 dynamic_analyzer.py）

设计目标：
    在 LLM 之前先用 pandas 跑硬计算，把"具体数字"沉淀为结构化结果，
    再交给 LLM 把这些数字"翻译"为高质量的中文 finding。
    这样杜绝了 LLM 编造未经验证的精确数值（这是金融分析的红线）。

主要算子（保持与 ljx 命名一致）：
    - time_series_analysis     时序分析（含 MoM 环比、YoY 同比、Z-score、峰值定位）
    - cross_section_analysis   横截面对比（多分组指标差异 + 均值偏离）
    - segment_risk_analysis    客群分箱风险分层（quantile 5 箱 + lift）
    - attribution_analysis     Rate vs Volume 归因分解（变化拆解）
    - frequency_analysis       频次分析（行为次数 vs 风险率）
    - correlation_analysis     相关性矩阵（Spearman/Pearson + 强相关对）

每个算子返回结构化字典，关键字段统一：
    {
        "ok": bool,
        "metric": str,                  # 主要指标名
        "stats": dict,                  # 关键统计量（数字）
        "findings_text": list[str],     # 已经成句的发现，可直接给 LLM 引用
        "table": list[dict],            # 行级数据（前端可用）
        "chart_hint": dict,             # {chart_type, x, y, group}
    }
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ────────────── 通用辅助 ──────────────

def _safe_pct_rank(series: pd.Series, value: float) -> float:
    if len(series) == 0:
        return 50.0
    return float((series < value).mean() * 100)


def _z(value: float, mean: float, std: float) -> float:
    return (value - mean) / std if std > 1e-10 else 0.0


def _strength(z: float) -> Tuple[str, str]:
    az = abs(z)
    if az >= 2.0:
        return "剧烈", "高度统计显著"
    if az >= 1.0:
        return "显著", "具有统计显著性"
    if az >= 0.5:
        return "中等", "有一定意义"
    return "轻微", "趋势不显著"


def _is_binary(s: pd.Series) -> bool:
    u = set(pd.to_numeric(s, errors="coerce").dropna().unique().tolist())
    return u.issubset({0, 1, 0.0, 1.0})


def _to_time_buckets(s: pd.Series) -> Tuple[pd.Series, str]:
    """把日期序列转成时间桶字符串，返回 (buckets, granularity)"""
    s = pd.to_datetime(s, errors="coerce")
    valid = s.dropna()
    if valid.empty:
        return pd.Series([""] * len(s), index=s.index), "?"
    span_days = (valid.max() - valid.min()).days
    if span_days >= 730:
        return s.dt.to_period("Q").astype(str), "Q"
    if span_days >= 90:
        return s.dt.to_period("M").astype(str), "M"
    if span_days >= 14:
        return s.dt.to_period("W").astype(str), "W"
    return s.dt.strftime("%Y-%m-%d"), "D"


# ────────────── 算子 1: 时序分析 ──────────────

def time_series_analysis(
    df: pd.DataFrame,
    time_col: str,
    value_col: str,
    entity_col: Optional[str] = None,
    *,
    is_rate: Optional[bool] = None,
) -> Dict[str, Any]:
    """时序分析：当前值/历史均值/分位/MoM/YoY/趋势方向。

    若给 entity_col，则按主体分别计算并对比。
    """
    if time_col not in df.columns or value_col not in df.columns:
        return {"ok": False, "reason": f"缺少列 {time_col} 或 {value_col}"}

    sub = df[[c for c in [time_col, value_col, entity_col] if c]].copy()
    sub[value_col] = pd.to_numeric(sub[value_col], errors="coerce")
    sub = sub.dropna(subset=[time_col, value_col])
    if sub.empty:
        return {"ok": False, "reason": "时间或数值列为空"}

    # 自动判断是 binary 还是 pre-aggregated rate
    if is_rate is None:
        is_rate = not _is_binary(sub[value_col])

    buckets, gran = _to_time_buckets(sub[time_col])
    sub["_bk"] = buckets

    findings_text: List[str] = []
    stats: Dict[str, Any] = {"granularity": gran}
    table: List[Dict[str, Any]] = []

    def _series_metrics(series: pd.Series, label: str = "") -> Dict[str, Any]:
        s = series.astype(float).dropna().sort_index()
        if len(s) < 2:
            return {}
        cur = float(s.iloc[-1])
        prev = float(s.iloc[-2])
        mean = float(s.mean())
        std = float(s.std()) if len(s) > 1 else 0.0
        peak_idx = s.idxmax()
        peak_val = float(s.max())
        pct_rank = _safe_pct_rank(s, cur)
        z = _z(cur, mean, std)
        st_label, st_sig = _strength(z)
        slope = float((s.iloc[-min(4, len(s)):].mean() - s.iloc[:min(4, len(s))].mean())) if len(s) >= 2 else 0.0
        # MoM
        mom = (cur - prev) / abs(prev) * 100 if abs(prev) > 1e-9 else None
        # YoY 估算（按 12 个 bucket 偏移）
        yoy = None
        if len(s) >= 13:
            yoy_val = float(s.iloc[-13])
            if abs(yoy_val) > 1e-9:
                yoy = (cur - yoy_val) / abs(yoy_val) * 100
        return {
            "label": label,
            "cur": cur,
            "prev": prev,
            "mean": mean,
            "std": std,
            "pct_rank": pct_rank,
            "z": z,
            "strength": st_label,
            "significance": st_sig,
            "slope": slope,
            "mom": mom,
            "yoy": yoy,
            "peak_period": str(peak_idx),
            "peak_value": peak_val,
            "n_periods": int(len(s)),
        }

    def _fmt(v: float) -> str:
        return f"{v*100:.2f}%" if (is_rate and abs(v) <= 1) else f"{v:,.4f}"

    if entity_col and entity_col in sub.columns:
        # 多主体时序
        agg = sub.groupby(["_bk", entity_col])[value_col].mean().reset_index()
        pivot = agg.pivot(index="_bk", columns=entity_col, values=value_col).sort_index()
        for ent in pivot.columns:
            m = _series_metrics(pivot[ent], label=str(ent))
            if not m:
                continue
            stats[f"entity::{ent}"] = m
            table.append({"entity": str(ent), **{k: m[k] for k in ("cur", "mean", "mom", "yoy", "pct_rank", "strength", "peak_period")}})
            mom_str = f"环比{m['mom']:+.1f}%" if m["mom"] is not None else "环比缺失"
            yoy_str = f"，同比{m['yoy']:+.1f}%" if m["yoy"] is not None else ""
            findings_text.append(
                f"【{ent}】当期 {_fmt(m['cur'])}，历史均值 {_fmt(m['mean'])}，"
                f"处于历史 {m['pct_rank']:.0f}% 分位（{m['strength']}），"
                f"{mom_str}{yoy_str}；峰值 {m['peak_period']}={_fmt(m['peak_value'])}。"
            )
        # 同步分化判断
        slopes = [m["slope"] for k, m in stats.items() if k.startswith("entity::") and isinstance(m, dict)]
        if slopes:
            up = sum(1 for s in slopes if s > 1e-5)
            dn = sum(1 for s in slopes if s < -1e-5)
            if up == len(slopes):
                findings_text.append(f"全部 {len(slopes)} 个主体同步上升，呈系统性恶化趋势。")
            elif dn == len(slopes):
                findings_text.append(f"全部 {len(slopes)} 个主体同步下降，整体改善。")
            elif up >= len(slopes) - 1:
                findings_text.append(f"多数主体（{up}/{len(slopes)}）上升，系统性风险扩大。")
            elif dn >= len(slopes) - 1:
                findings_text.append(f"多数主体（{dn}/{len(slopes)}）下降，系统性改善中。")
            else:
                findings_text.append(f"主体间趋势分化（{up}↑ / {dn}↓），需分别诊断。")
    else:
        agg_s = sub.groupby("_bk")[value_col].mean().sort_index()
        m = _series_metrics(agg_s, label="整体")
        if m:
            stats["overall"] = m
            mom_str = f"环比{m['mom']:+.1f}%" if m["mom"] is not None else "环比缺失"
            yoy_str = f"，同比{m['yoy']:+.1f}%" if m["yoy"] is not None else ""
            findings_text.append(
                f"整体当期 {_fmt(m['cur'])}，历史均值 {_fmt(m['mean'])}，"
                f"历史 {m['pct_rank']:.0f}% 分位（{m['strength']}），"
                f"{mom_str}{yoy_str}；峰值 {m['peak_period']}={_fmt(m['peak_value'])}。"
            )
            table.append({"period": str(agg_s.index[-1]), **{k: m[k] for k in ("cur", "mean", "mom", "yoy", "pct_rank")}})

    return {
        "ok": True,
        "metric": value_col,
        "stats": stats,
        "findings_text": findings_text,
        "table": table[:30],
        "chart_hint": {
            "chart_type": "multi_line" if entity_col else "line",
            "x": time_col, "y": value_col, "group": entity_col,
        },
    }


# ────────────── 算子 2: 横截面对比 ──────────────

def cross_section_analysis(
    df: pd.DataFrame,
    group_col: str,
    value_col: str,
    *,
    is_rate: Optional[bool] = None,
    top_n: int = 8,
) -> Dict[str, Any]:
    """横截面对比：多组的均值/总量差异。"""
    if group_col not in df.columns or value_col not in df.columns:
        return {"ok": False, "reason": f"缺少列 {group_col} / {value_col}"}

    sub = df[[group_col, value_col]].copy()
    sub[value_col] = pd.to_numeric(sub[value_col], errors="coerce")
    sub = sub.dropna()
    if sub.empty:
        return {"ok": False, "reason": "数据为空"}

    if is_rate is None:
        is_rate = not _is_binary(sub[value_col])

    g = sub.groupby(group_col)[value_col]
    grouped = pd.DataFrame({
        "n": g.size(),
        "mean": g.mean(),
        "sum": g.sum(),
        "std": g.std(),
    })
    grouped["share"] = grouped["sum"] / grouped["sum"].sum()
    overall_mean = float(sub[value_col].mean())

    grouped = grouped.sort_values("mean", ascending=False).head(top_n)

    def _fmt(v: float) -> str:
        return f"{v*100:.2f}%" if (is_rate and abs(v) <= 1) else f"{v:,.4f}"

    findings_text: List[str] = []
    table: List[Dict[str, Any]] = []
    for name, row in grouped.iterrows():
        deviation = (row["mean"] - overall_mean) / max(abs(overall_mean), 1e-9) * 100
        findings_text.append(
            f"【{name}】均值 {_fmt(row['mean'])}（n={int(row['n'])}），"
            f"较整体均值 {_fmt(overall_mean)} 偏离 {deviation:+.1f}%，占总量 {row['share']*100:.1f}%。"
        )
        table.append({
            "group": str(name),
            "n": int(row["n"]),
            "mean": float(row["mean"]),
            "sum": float(row["sum"]),
            "share": float(row["share"]),
            "deviation_pct": float(deviation),
        })

    # Top-1 vs Bot-1 倍数
    if len(grouped) >= 2:
        top = float(grouped["mean"].iloc[0])
        bot = float(grouped["mean"].iloc[-1])
        if abs(bot) > 1e-9:
            spread = top / bot
            findings_text.append(
                f"分组差异：「{grouped.index[0]}」({_fmt(top)}) 是「{grouped.index[-1]}」({_fmt(bot)}) 的 {spread:.1f} 倍。"
            )

    return {
        "ok": True,
        "metric": value_col,
        "stats": {
            "overall_mean": overall_mean,
            "n_groups": int(grouped.shape[0]),
            "top_group": str(grouped.index[0]),
            "bottom_group": str(grouped.index[-1]),
        },
        "findings_text": findings_text,
        "table": table,
        "chart_hint": {"chart_type": "bar", "x": group_col, "y": value_col},
    }


# ────────────── 算子 3: 客群风险分层 ──────────────

def segment_risk_analysis(
    df: pd.DataFrame,
    segment_col: str,
    target_col: str,
    *,
    n_bins: int = 5,
) -> Dict[str, Any]:
    """对 segment_col 分箱（quantile），每个箱算 target_col 的均值（=风险率）。

    输出 lift（最高箱 / 最低箱）等关键风险指标。
    """
    if segment_col not in df.columns or target_col not in df.columns:
        return {"ok": False, "reason": f"缺少列 {segment_col} / {target_col}"}

    sub = df[[segment_col, target_col]].copy()
    sub[segment_col] = pd.to_numeric(sub[segment_col], errors="coerce")
    sub[target_col] = pd.to_numeric(sub[target_col], errors="coerce")
    sub = sub.dropna()
    if sub.empty or sub[segment_col].nunique() < n_bins:
        return {"ok": False, "reason": f"{segment_col} 唯一值不足以做 {n_bins} 箱分层"}

    try:
        sub["_bin"] = pd.qcut(sub[segment_col], q=n_bins, labels=False, duplicates="drop") + 1
    except Exception:
        return {"ok": False, "reason": "分箱失败"}

    g = sub.groupby("_bin")
    bin_stats = pd.DataFrame({
        "n": g.size(),
        "min": g[segment_col].min(),
        "max": g[segment_col].max(),
        "mean": g[segment_col].mean(),
        "risk_rate": g[target_col].mean(),
    })
    overall_rate = float(sub[target_col].mean())
    bin_stats["lift"] = bin_stats["risk_rate"] / max(overall_rate, 1e-9)

    findings_text: List[str] = []
    table: List[Dict[str, Any]] = []
    for b, row in bin_stats.iterrows():
        findings_text.append(
            f"第{int(b)}箱（{segment_col}∈[{row['min']:.2f}, {row['max']:.2f}], n={int(row['n'])}）："
            f"风险率 {row['risk_rate']*100:.2f}%，Lift={row['lift']:.2f}×。"
        )
        table.append({
            "bin": int(b),
            "range": f"[{row['min']:.2f}, {row['max']:.2f}]",
            "n": int(row["n"]),
            "risk_rate": float(row["risk_rate"]),
            "lift": float(row["lift"]),
        })

    if len(bin_stats) >= 2:
        top_lift = float(bin_stats["lift"].max())
        bot_lift = float(bin_stats["lift"].min())
        spread = top_lift / max(bot_lift, 1e-9)
        findings_text.append(
            f"风险分层有效性：最高箱 Lift={top_lift:.2f}×，最低箱 Lift={bot_lift:.2f}×，"
            f"区分度 {spread:.1f} 倍（>{2.0:.1f}× 视为有效区分）。"
        )

    return {
        "ok": True,
        "metric": target_col,
        "stats": {
            "overall_rate": overall_rate,
            "max_lift": float(bin_stats["lift"].max()),
            "min_lift": float(bin_stats["lift"].min()),
        },
        "findings_text": findings_text,
        "table": table,
        "chart_hint": {"chart_type": "bar", "x": "_bin", "y": "risk_rate"},
    }


# ────────────── 算子 4: 归因分解（Rate vs Volume）──────────────

def attribution_analysis(
    df: pd.DataFrame,
    time_col: str,
    target_col: str,
    entity_col: Optional[str] = None,
    *,
    n_periods: int = 2,
) -> Dict[str, Any]:
    """把目标变化拆为 Rate（单位风险变化）+ Volume（规模变化）+ Mix（结构变化）。

    简化版 Brinson 分解：当前期 vs 上一期。
    """
    if time_col not in df.columns or target_col not in df.columns:
        return {"ok": False, "reason": f"缺少列 {time_col} / {target_col}"}

    sub = df[[c for c in [time_col, target_col, entity_col] if c]].copy()
    sub[target_col] = pd.to_numeric(sub[target_col], errors="coerce")
    sub = sub.dropna(subset=[time_col, target_col])
    if sub.empty:
        return {"ok": False, "reason": "数据为空"}

    buckets, gran = _to_time_buckets(sub[time_col])
    sub["_bk"] = buckets
    bk_sorted = sorted(sub["_bk"].dropna().unique().tolist())
    if len(bk_sorted) < 2:
        return {"ok": False, "reason": "时间桶不足"}

    cur_bk, prev_bk = bk_sorted[-1], bk_sorted[-2]
    cur = sub[sub["_bk"] == cur_bk]
    prev = sub[sub["_bk"] == prev_bk]

    cur_rate = float(cur[target_col].mean())
    prev_rate = float(prev[target_col].mean())
    cur_vol = int(len(cur))
    prev_vol = int(len(prev))
    delta_rate = cur_rate - prev_rate
    delta_vol = (cur_vol - prev_vol) / max(prev_vol, 1) * 100

    items: List[Dict[str, Any]] = [
        {"label": "上期基线", "value": prev_rate},
        {"label": "Rate效应", "value": delta_rate},
    ]

    findings_text: List[str] = [
        f"当期（{cur_bk}）目标率 {cur_rate*100:.3f}%，上期（{prev_bk}）{prev_rate*100:.3f}%，"
        f"Rate 变化 {delta_rate*100:+.3f}pp。",
        f"样本量当期 {cur_vol:,} 行，上期 {prev_vol:,} 行，规模变化 {delta_vol:+.1f}%。",
    ]

    table: List[Dict[str, Any]] = [
        {"period": prev_bk, "rate": prev_rate, "volume": prev_vol},
        {"period": cur_bk, "rate": cur_rate, "volume": cur_vol},
    ]

    # 实体级归因
    if entity_col and entity_col in sub.columns:
        ents = sorted(sub[entity_col].dropna().unique().tolist())
        per_entity_delta: List[Tuple[str, float]] = []
        for ent in ents[:10]:
            r_cur = cur.loc[cur[entity_col] == ent, target_col].mean()
            r_prev = prev.loc[prev[entity_col] == ent, target_col].mean()
            if pd.isna(r_cur) or pd.isna(r_prev):
                continue
            per_entity_delta.append((str(ent), float(r_cur - r_prev)))
        if per_entity_delta:
            per_entity_delta.sort(key=lambda x: abs(x[1]), reverse=True)
            top_ent, top_d = per_entity_delta[0]
            findings_text.append(
                f"主体贡献最大：「{top_ent}」当期较上期 {top_d*100:+.3f}pp，"
                f"约占整体 Rate 变化的 {abs(top_d / max(abs(delta_rate), 1e-9) * 100):.0f}%。"
            )
            for ent, d in per_entity_delta[:5]:
                items.append({"label": ent, "value": d})

    return {
        "ok": True,
        "metric": target_col,
        "stats": {
            "cur_rate": cur_rate,
            "prev_rate": prev_rate,
            "delta_rate": delta_rate,
            "delta_volume_pct": delta_vol,
            "cur_period": cur_bk,
            "prev_period": prev_bk,
        },
        "findings_text": findings_text,
        "table": table,
        "chart_hint": {"chart_type": "waterfall", "items": items},
    }


# ────────────── 算子 5: 频次分析 ──────────────

def frequency_analysis(
    df: pd.DataFrame,
    freq_col: str,
    target_col: str,
    *,
    n_top: int = 10,
) -> Dict[str, Any]:
    """频次档位 vs 风险率。

    特别适合：申请次数、查询机构数 vs 逾期标签。
    """
    if freq_col not in df.columns or target_col not in df.columns:
        return {"ok": False, "reason": f"缺少列 {freq_col} / {target_col}"}

    sub = df[[freq_col, target_col]].copy()
    sub[freq_col] = pd.to_numeric(sub[freq_col], errors="coerce")
    sub[target_col] = pd.to_numeric(sub[target_col], errors="coerce")
    sub = sub.dropna()
    if sub.empty:
        return {"ok": False, "reason": "数据为空"}

    # 取 Top-N 出现频率最高的档位
    top_freqs = sub[freq_col].value_counts().head(n_top).index.sort_values()
    rows: List[Dict[str, Any]] = []
    findings_text: List[str] = []
    overall_rate = float(sub[target_col].mean())
    for f in top_freqs:
        m = sub[sub[freq_col] == f][target_col].mean()
        n = int((sub[freq_col] == f).sum())
        if pd.isna(m):
            continue
        lift = float(m) / max(overall_rate, 1e-9)
        rows.append({"freq": float(f), "n": n, "risk_rate": float(m), "lift": lift})
        findings_text.append(
            f"{freq_col}={f}（n={n:,}）：风险率 {m*100:.2f}%，Lift={lift:.2f}×。"
        )

    if rows:
        rows.sort(key=lambda r: r["freq"])
        # 单调性
        rates = [r["risk_rate"] for r in rows]
        is_monotonic = all(rates[i] <= rates[i + 1] for i in range(len(rates) - 1)) or \
                       all(rates[i] >= rates[i + 1] for i in range(len(rates) - 1))
        if is_monotonic and len(rates) >= 3:
            direction = "随频次升高而上升" if rates[0] < rates[-1] else "随频次升高而下降"
            findings_text.append(f"风险率{direction}（单调），可作为有效风险因子。")

    return {
        "ok": True,
        "metric": target_col,
        "stats": {"overall_rate": overall_rate, "n_buckets": len(rows)},
        "findings_text": findings_text,
        "table": rows,
        "chart_hint": {"chart_type": "combo_bar_line", "x": freq_col, "bar_y": "n", "line_y": target_col},
    }


# ────────────── 算子 6: 相关性分析 ──────────────

def correlation_analysis(
    df: pd.DataFrame,
    cols: Optional[List[str]] = None,
    *,
    method: str = "spearman",
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """数值列间相关系数矩阵 + 强相关对列表。"""
    if cols is None:
        cols = df.select_dtypes(include=["number"]).columns.tolist()[:15]
    cols = [c for c in cols if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    if len(cols) < 2:
        return {"ok": False, "reason": "数值列不足以做相关性分析"}

    corr = df[cols].corr(method=method)
    pairs: List[Dict[str, Any]] = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = float(corr.iloc[i, j])
            if abs(r) >= threshold:
                pairs.append({"a": cols[i], "b": cols[j], "r": r})
    pairs.sort(key=lambda p: abs(p["r"]), reverse=True)

    findings_text: List[str] = []
    for p in pairs[:8]:
        sign = "正相关" if p["r"] > 0 else "负相关"
        strength = "强" if abs(p["r"]) >= 0.7 else "中等"
        findings_text.append(
            f"「{p['a']}」与「{p['b']}」呈{strength}{sign}（r={p['r']:.2f}）。"
        )
    if not pairs:
        findings_text.append(f"未发现 |r|≥{threshold} 的强相关对。")

    return {
        "ok": True,
        "metric": "correlation",
        "stats": {"n_cols": len(cols), "n_strong_pairs": len(pairs)},
        "findings_text": findings_text,
        "table": pairs[:20],
        "chart_hint": {"chart_type": "heatmap", "matrix": corr.round(3).to_dict()},
    }


# ────────────── 统一入口 ──────────────

def run(strategy: str, df: pd.DataFrame, **kwargs) -> Dict[str, Any]:
    """根据策略名分发到对应算子。

    支持：time_series / cross_section / segment_risk / attribution /
         frequency / correlation
    """
    fn = {
        "time_series": time_series_analysis,
        "cross_section": cross_section_analysis,
        "segment_risk": segment_risk_analysis,
        "attribution": attribution_analysis,
        "frequency": frequency_analysis,
        "frequency_analysis": frequency_analysis,
        "correlation": correlation_analysis,
    }.get(strategy)
    if fn is None:
        return {"ok": False, "reason": f"未知策略 {strategy}"}
    try:
        return fn(df, **kwargs)
    except Exception as e:
        return {"ok": False, "reason": f"{strategy} 失败: {e}"}


def auto_run(df: pd.DataFrame, field_roles: Dict[str, List[str]],
             max_results: int = 6) -> List[Dict[str, Any]]:
    """根据字段角色自动决定哪些算子可跑，返回所有成功的结果。

    field_roles: 来自 DataAgent._infer_field_roles 的输出。
    """
    results: List[Dict[str, Any]] = []
    target = (field_roles.get("target_flag") or field_roles.get("target_rate") or [None])[0]
    entity = (field_roles.get("entity") or [None])[0]
    time_c = (field_roles.get("time") or [None])[0]
    segments = field_roles.get("segment", [])
    freqs = field_roles.get("frequency", [])
    amounts = field_roles.get("amount", [])

    # 1) 时序（含主体维度）
    if target and time_c:
        r = time_series_analysis(df, time_c, target, entity_col=entity)
        if r.get("ok"):
            r["strategy"] = "time_series"
            results.append(r)

    # 2) 横截面：实体 vs target
    if target and entity:
        r = cross_section_analysis(df, entity, target)
        if r.get("ok"):
            r["strategy"] = "cross_section"
            results.append(r)

    # 3) 客群分层：每个 segment 跟 target
    for seg in segments[:2]:
        if seg == target:
            continue
        r = segment_risk_analysis(df, seg, target) if target else {"ok": False}
        if r.get("ok"):
            r["strategy"] = "segment_risk"
            r["segment_col"] = seg
            results.append(r)

    # 4) 归因
    if target and time_c:
        r = attribution_analysis(df, time_c, target, entity_col=entity)
        if r.get("ok"):
            r["strategy"] = "attribution"
            results.append(r)

    # 5) 频次
    for fc in freqs[:2]:
        if fc == target:
            continue
        r = frequency_analysis(df, fc, target) if target else {"ok": False}
        if r.get("ok"):
            r["strategy"] = "frequency"
            r["freq_col"] = fc
            results.append(r)

    # 6) 相关性（去重 + 排除目标列自身）
    seen_num: List[str] = []
    for c in segments + freqs + amounts:
        if c and c not in seen_num and c != target:
            seen_num.append(c)
    num_cols = seen_num[:10]
    if len(num_cols) >= 2:
        r = correlation_analysis(df, cols=num_cols)
        if r.get("ok"):
            r["strategy"] = "correlation"
            results.append(r)

    return results[:max_results]
