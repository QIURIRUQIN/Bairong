"""图表绘制工具：统一中文字体、专业金融配色与版式。

借鉴 credit_workflow_ljx 的金融可视化样式系统（chart_style.py）：
- 6 套调色盘：blue / green / orange / risk / categorical / sequential
- 字体规范（Typography）+ 尺寸规范（Layout）
- 风险红绿黄专用：safe / caution / danger 三档语义色

向后兼容：原有 _BRAND / _PALETTE / RENDERERS 接口保持不变。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager


# ───────────── 专业金融配色系统（借鉴自 ljx/chart_style.py） ─────────────


class ColorPalette:
    """6 套调色盘 + 多个语义色取色器。

    通过 `palette` 参数选择：
      - 'blue'        蓝色系：通用、专业、信任感（默认时序、整体趋势）
      - 'green'       绿色系：正向指标、增长、改善
      - 'orange'      橙色系：警示、关注、温水区
      - 'risk'        风险红绿黄：safe(绿) / caution(橙) / danger(红)
      - 'categorical' 多色序列：分类对比（默认柱状/分组/堆叠）
      - 'sequential'  顺序渐变：热力图、热力条
      - 'diverging'   发散色：对比图（涨跌、好坏）
    """

    ALL: Dict[str, Dict[Any, str]] = {
        "blue": {
            "primary": "#1A4E8A", "secondary": "#2E75B6", "tertiary": "#5B9BD5",
            "light": "#9DC3E6", "bg": "#DEEBF7", "text": "#1F2D3D", "grid": "#CBD5E1",
        },
        "green": {
            "primary": "#0B6E4F", "secondary": "#27AE60", "tertiary": "#52C41A",
            "light": "#95DE64", "bg": "#D9F7BE", "text": "#1A3A2A", "grid": "#C8E6C9",
        },
        "orange": {
            "primary": "#D4380D", "secondary": "#FA8C16", "tertiary": "#FFC53D",
            "light": "#FFE7B3", "bg": "#FFF7E6", "text": "#4A1C0A", "grid": "#FFD591",
        },
        "risk": {
            "safe": "#0B6E4F", "caution": "#FA8C16", "danger": "#D4380D",
            "neutral": "#5B9BD5", "bg_safe": "#D9F7BE", "bg_danger": "#FFF1F0",
            "text": "#1F2D3D", "grid": "#E8E8E8",
        },
        "categorical": {
            0: "#1A4E8A", 1: "#2E75B6", 2: "#0B6E4F", 3: "#FA8C16",
            4: "#D4380D", 5: "#722ED1", 6: "#13C2C2", 7: "#EB2F96",
            8: "#52C41A", 9: "#9B51E0", 10: "#6FB1FC", 11: "#E07171",
        },
        "sequential": {"low": "#DEEBF7", "mid": "#2E75B6", "high": "#1A4E8A"},
        "diverging": {"neg": "#D4380D", "neutral": "#E8E8E8", "pos": "#0B6E4F"},
    }

    @classmethod
    def get(cls, palette: str) -> Dict[Any, str]:
        return cls.ALL.get(palette, cls.ALL["blue"])

    @classmethod
    def colors(cls, n: int, palette: str = "categorical") -> List[str]:
        """取 n 个颜色（多类别用）。"""
        if palette == "categorical":
            p = cls.ALL["categorical"]
            return [p[i % len(p)] for i in range(n)]
        if palette == "risk":
            seq = ["#0B6E4F", "#52C41A", "#FA8C16", "#D4380D"]
            return [seq[i % len(seq)] for i in range(n)]
        p = cls.ALL.get(palette, cls.ALL["blue"])
        seq = [p.get("primary"), p.get("secondary"), p.get("tertiary"), p.get("light")]
        seq = [c for c in seq if c]
        return [seq[i % len(seq)] for i in range(n)]

    @classmethod
    def line_colors(cls, n: int) -> List[str]:
        seq = ["#1A4E8A", "#0B6E4F", "#D4380D", "#FA8C16", "#722ED1",
               "#13C2C2", "#EB2F96", "#52C41A"]
        return [seq[i % len(seq)] for i in range(n)]

    @classmethod
    def risk_color(cls, value: float, thresholds: Tuple[float, float, float] = (0.05, 0.10, 0.20)) -> str:
        """根据数值与阈值返回风险语义色（绿/黄/橙/红）。"""
        safe, caution, danger = thresholds
        if value < safe:
            return cls.ALL["risk"]["safe"]
        if value < caution:
            return "#52C41A"
        if value < danger:
            return cls.ALL["risk"]["caution"]
        return cls.ALL["risk"]["danger"]


# 向后兼容的别名（旧代码仍可使用 _BRAND / _BRAND_LIGHT / _PALETTE）
_BRAND = ColorPalette.ALL["blue"]["primary"]            # #1A4E8A
_BRAND_LIGHT = ColorPalette.ALL["blue"]["secondary"]    # #2E75B6
_PALETTE = ColorPalette.colors(12, "categorical")


class Layout:
    """图表尺寸规范——避免每次写死 figsize。"""
    SINGLE_WIDE = (9, 4.6)      # 单图横向（时序、折线）
    SINGLE_MED = (8, 4.4)       # 标准方图（柱、堆叠）
    SQUARE = (6.2, 5.4)         # 正方（饼、雷达）
    DONUT = (6.2, 5)            # 环形
    DOUBLE_H = (12, 5)          # 双图水平（组合图）
    QUAD = (12, 6)              # 四宫格


def _setup_chinese_font() -> None:
    """选择系统中可用的中文字体；macOS 优先 PingFang/Heiti。"""
    candidates = [
        "PingFang SC",
        "Heiti SC",
        "STHeiti",
        "Hiragino Sans GB",
        "Songti SC",
        "Arial Unicode MS",
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "WenQuanYi Zen Hei",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((c for c in candidates if c in available), None)
    if chosen:
        plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def _setup_style() -> None:
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"
    plt.rcParams["axes.edgecolor"] = "#D8DEE7"
    plt.rcParams["axes.labelcolor"] = "#37474F"
    plt.rcParams["axes.titlesize"] = 13
    plt.rcParams["axes.titleweight"] = "bold"
    plt.rcParams["axes.titlecolor"] = "#1F2D3D"
    plt.rcParams["xtick.color"] = "#566573"
    plt.rcParams["ytick.color"] = "#566573"
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["grid.color"] = "#EEF2F7"
    plt.rcParams["grid.linestyle"] = "--"
    plt.rcParams["grid.linewidth"] = 0.7


_setup_chinese_font()
_setup_style()


def _save(fig: plt.Figure, out_dir: Path, name: str) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path.name


def _apply_subtitle(ax, title: str, subtitle: Optional[str]) -> None:
    """统一处理 title + subtitle：把口径副标题画在大标题下方一行小字。"""
    if subtitle:
        ax.set_title(f"{title}\n{subtitle}", fontsize=11)
        # 让 title 文本的 subtitle 部分小一点
        try:
            ax.title.set_fontsize(11)
        except Exception:
            pass
    else:
        ax.set_title(title)


def line_chart(df: pd.DataFrame, x: str, y: str, *, title: str, out_dir: Path, name: str,
               group: Optional[str] = None, max_series: int = 8,
               ylabel: Optional[str] = None, xlabel: Optional[str] = None,
               subtitle: Optional[str] = None) -> str:
    """折线图。

    - 不传 group：单条主品牌色折线 + 浅色填充区
    - 传 group 且数据是 long format：自动按 group 拆分为多条折线（多系列对比）
      - 自动按"末值/总量"排序选择 Top-N（max_series），其余合并为「其他」
      - 给每条线分配 _PALETTE 颜色，并把每条线"末值"标在右端
    """
    fig, ax = plt.subplots(figsize=(9, 4.6))

    if group and group in df.columns:
        # —— 多系列模式 ——
        sub = df[[x, y, group]].dropna(subset=[group]).copy()
        # 按 group 总量排序，限制系列数
        ranking = sub.groupby(group)[y].sum().sort_values(ascending=False)
        keep = list(ranking.head(max_series).index)
        if len(ranking) > max_series:
            others_mask = ~sub[group].isin(keep)
            others = sub.loc[others_mask].groupby(x)[y].sum().reset_index()
            others[group] = "其他"
            sub = pd.concat([sub.loc[~others_mask], others], ignore_index=True)
            keep = keep + ["其他"]

        for i, k in enumerate(keep):
            sg = sub[sub[group] == k].sort_values(x)
            if sg.empty:
                continue
            color = _PALETTE[i % len(_PALETTE)]
            ax.plot(sg[x], sg[y], marker="o", markersize=4, linewidth=2.0,
                    color=color, label=str(k))
            # 末值标签（右端）
            try:
                last_x = sg[x].iloc[-1]
                last_y = float(sg[y].iloc[-1])
                ax.annotate(
                    f"{last_y:,.1f}", xy=(last_x, last_y),
                    xytext=(4, 0), textcoords="offset points",
                    fontsize=8, color=color, va="center",
                )
            except Exception:
                pass

        # 系列多时图例放图外侧
        if len(keep) > 5:
            ax.legend(frameon=False, fontsize=8, loc="center left",
                      bbox_to_anchor=(1.01, 0.5), ncol=1)
        else:
            ax.legend(frameon=False, loc="best", fontsize=9)
    else:
        # —— 单系列模式 ——
        ax.plot(df[x], df[y], marker="o", linewidth=2.4, color=_BRAND)
        ax.fill_between(df[x], df[y], color=_BRAND_LIGHT, alpha=0.12)

    _apply_subtitle(ax, title, subtitle)
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    ax.grid(True, axis="y")
    plt.xticks(rotation=20)
    return _save(fig, out_dir, name)


def multi_line(df: pd.DataFrame, x: str, y: str, group: str, *,
               title: str, out_dir: Path, name: str, max_series: int = 8) -> str:
    """多系列折线图的别名 —— 强制要求 group。

    适用于「同一指标、按客群/产品/渠道分组随时间演变」这种信贷核心对比场景。
    """
    if not group or group not in df.columns:
        raise ValueError("multi_line 必须提供有效的 group 列")
    return line_chart(df, x, y, title=title, out_dir=out_dir, name=name,
                      group=group, max_series=max_series)


def bar_chart(df: pd.DataFrame, cat: str, value: str, *, title: str, out_dir: Path, name: str,
              top_n: int = 10, horizontal: bool = False,
              ylabel: Optional[str] = None, xlabel: Optional[str] = None,
              subtitle: Optional[str] = None) -> str:
    s = df.groupby(cat)[value].sum().sort_values(ascending=False).head(top_n)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    colors = [_BRAND if i == 0 else _BRAND_LIGHT for i in range(len(s))]
    if horizontal:
        ax.barh(s.index.astype(str)[::-1], s.values[::-1], color=colors[::-1])
        for i, v in enumerate(s.values[::-1]):
            ax.text(v, i, f" {v:,.0f}", va="center", fontsize=9, color="#37474F")
        ax.set_xlabel(xlabel or value)
        if ylabel:
            ax.set_ylabel(ylabel)
    else:
        ax.bar(s.index.astype(str), s.values, color=colors)
        for i, v in enumerate(s.values):
            ax.text(i, v, f"{v:,.0f}", ha="center", va="bottom", fontsize=9, color="#37474F")
        ax.set_ylabel(ylabel or value)
        if xlabel:
            ax.set_xlabel(xlabel)
        plt.xticks(rotation=20)
    _apply_subtitle(ax, title, subtitle)
    ax.grid(True, axis="x" if horizontal else "y")
    return _save(fig, out_dir, name)


def grouped_bar(df: pd.DataFrame, cat: str, group: str, value: str, *, title: str, out_dir: Path, name: str,
                top_n: int = 6,
                ylabel: Optional[str] = None, xlabel: Optional[str] = None,
                subtitle: Optional[str] = None) -> str:
    pivot = df.groupby([cat, group])[value].sum().unstack(fill_value=0)
    top_cats = pivot.sum(axis=1).sort_values(ascending=False).head(top_n).index
    pivot = pivot.loc[top_cats]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = np.arange(len(pivot.index))
    width = max(0.7 / max(1, pivot.shape[1]), 0.12)
    for i, col in enumerate(pivot.columns):
        ax.bar(x + i * width, pivot[col].values, width=width, color=_PALETTE[i % len(_PALETTE)], label=str(col))
    ax.set_xticks(x + width * (pivot.shape[1] - 1) / 2)
    ax.set_xticklabels([str(v) for v in pivot.index], rotation=20)
    ax.set_ylabel(ylabel or value)
    if xlabel:
        ax.set_xlabel(xlabel)
    _apply_subtitle(ax, title, subtitle)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(True, axis="y")
    return _save(fig, out_dir, name)


def pie_chart(df: pd.DataFrame, cat: str, value: str, *, title: str, out_dir: Path, name: str, top_n: int = 6) -> str:
    s = df.groupby(cat)[value].sum().sort_values(ascending=False)
    if len(s) > top_n:
        head = s.head(top_n - 1)
        rest = pd.Series({"其他": s.iloc[top_n - 1 :].sum()})
        s = pd.concat([head, rest])
    fig, ax = plt.subplots(figsize=(6.2, 5))
    colors = [_PALETTE[i % len(_PALETTE)] for i in range(len(s))]
    wedges, texts, autotexts = ax.pie(
        s.values, labels=[str(x) for x in s.index], colors=colors,
        autopct="%.1f%%", pctdistance=0.78, startangle=90,
        wedgeprops=dict(width=0.42, edgecolor="white"),
    )
    for t in autotexts:
        t.set_color("white")
        t.set_fontsize(9)
    ax.set_title(title)
    return _save(fig, out_dir, name)


def donut_chart(df: pd.DataFrame, cat: str, value: str, *, title: str, out_dir: Path, name: str, top_n: int = 6) -> str:
    """与 pie 类似，但中间镂空更大并显示总计。"""
    s = df.groupby(cat)[value].sum().sort_values(ascending=False)
    if len(s) > top_n:
        head = s.head(top_n - 1)
        rest = pd.Series({"其他": s.iloc[top_n - 1:].sum()})
        s = pd.concat([head, rest])
    total = float(s.sum())
    fig, ax = plt.subplots(figsize=(6.2, 5))
    colors = [_PALETTE[i % len(_PALETTE)] for i in range(len(s))]
    ax.pie(s.values, labels=[str(x) for x in s.index], colors=colors,
           autopct="%.1f%%", pctdistance=0.82, startangle=90,
           wedgeprops=dict(width=0.32, edgecolor="white"))
    ax.text(0, 0, f"合计\n{total:,.0f}", ha="center", va="center",
            fontsize=12, color="#1F2D3D", fontweight="bold")
    ax.set_title(title)
    return _save(fig, out_dir, name)


def hbar_chart(df: pd.DataFrame, cat: str, value: str, *, title: str, out_dir: Path, name: str, top_n: int = 12,
               ylabel: Optional[str] = None, xlabel: Optional[str] = None,
               subtitle: Optional[str] = None) -> str:
    """横向柱状图——适合长名称的维度。"""
    return bar_chart(df, cat, value, title=title, out_dir=out_dir, name=name, top_n=top_n, horizontal=True,
                     ylabel=ylabel, xlabel=xlabel, subtitle=subtitle)


def area_chart(df: pd.DataFrame, x: str, y: str, *, title: str, out_dir: Path, name: str,
               group: Optional[str] = None, stacked: bool = True, max_series: int = 6,
               ylabel: Optional[str] = None, xlabel: Optional[str] = None,
               subtitle: Optional[str] = None) -> str:
    """面积图。

    - 不传 group：单条主品牌色面积图
    - 传 group：自动堆叠面积图（stacked area），可一眼看出"总量趋势 + 各类目占比演变"
    """
    fig, ax = plt.subplots(figsize=(9, 4.6))

    if group and group in df.columns:
        sub = df[[x, y, group]].dropna(subset=[group]).copy()
        ranking = sub.groupby(group)[y].sum().sort_values(ascending=False)
        keep = list(ranking.head(max_series).index)
        if len(ranking) > max_series:
            others_mask = ~sub[group].isin(keep)
            others = sub.loc[others_mask].groupby(x)[y].sum().reset_index()
            others[group] = "其他"
            sub = pd.concat([sub.loc[~others_mask], others], ignore_index=True)
            keep = keep + ["其他"]

        pivot = sub.pivot_table(index=x, columns=group, values=y,
                                aggfunc="sum", fill_value=0).sort_index()
        pivot = pivot[[c for c in keep if c in pivot.columns]]

        colors = [_PALETTE[i % len(_PALETTE)] for i in range(pivot.shape[1])]
        if stacked:
            ax.stackplot(pivot.index, pivot.values.T, labels=[str(c) for c in pivot.columns],
                         colors=colors, alpha=0.85, edgecolor="white", linewidth=0.6)
        else:
            for i, col in enumerate(pivot.columns):
                ax.fill_between(pivot.index, pivot[col].values,
                                color=colors[i], alpha=0.4, label=str(col))
                ax.plot(pivot.index, pivot[col].values, color=colors[i], linewidth=1.6)
        if pivot.shape[1] > 5:
            ax.legend(frameon=False, fontsize=8, loc="center left",
                      bbox_to_anchor=(1.01, 0.5), ncol=1)
        else:
            ax.legend(frameon=False, fontsize=9, loc="best")
    else:
        ax.fill_between(df[x], df[y], color=_BRAND_LIGHT, alpha=0.35)
        ax.plot(df[x], df[y], marker="o", linewidth=2.2, color=_BRAND)

    _apply_subtitle(ax, title, subtitle)
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    ax.grid(True, axis="y")
    plt.xticks(rotation=20)
    return _save(fig, out_dir, name)


def stacked_area(df: pd.DataFrame, x: str, y: str, group: str, *,
                 title: str, out_dir: Path, name: str, max_series: int = 6,
                 ylabel: Optional[str] = None, xlabel: Optional[str] = None,
                 subtitle: Optional[str] = None) -> str:
    """堆叠面积图的别名（强制 group）。"""
    if not group or group not in df.columns:
        raise ValueError("stacked_area 必须提供有效的 group 列")
    return area_chart(df, x, y, title=title, out_dir=out_dir, name=name,
                      group=group, stacked=True, max_series=max_series,
                      ylabel=ylabel, xlabel=xlabel, subtitle=subtitle)


def stacked_bar(df: pd.DataFrame, cat: str, group: str, value: str, *, title: str, out_dir: Path, name: str, top_n: int = 8,
                ylabel: Optional[str] = None, xlabel: Optional[str] = None,
                subtitle: Optional[str] = None) -> str:
    """堆叠柱状图：观察各维度内部的次维结构。"""
    pivot = df.groupby([cat, group])[value].sum().unstack(fill_value=0)
    top = pivot.sum(axis=1).sort_values(ascending=False).head(top_n).index
    pivot = pivot.loc[top]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    bottom = np.zeros(len(pivot))
    x = [str(v) for v in pivot.index]
    for i, col in enumerate(pivot.columns):
        ax.bar(x, pivot[col].values, bottom=bottom, color=_PALETTE[i % len(_PALETTE)], label=str(col))
        bottom += pivot[col].values
    _apply_subtitle(ax, title, subtitle)
    ax.set_xlabel(xlabel or cat)
    ax.set_ylabel(ylabel or value)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(True, axis="y")
    plt.xticks(rotation=20)
    return _save(fig, out_dir, name)


def scatter_chart(df: pd.DataFrame, x: str, y: str, *, title: str, out_dir: Path, name: str,
                  group: Optional[str] = None, size: Optional[str] = None) -> str:
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    sub = df[[c for c in [x, y, group, size] if c]].dropna().copy()
    if sub.empty:
        sub = df[[x, y]].dropna().copy()
    if size and size in sub.columns:
        s_col = pd.to_numeric(sub[size], errors="coerce").fillna(0)
        if s_col.max() > 0:
            s = 30 + (s_col - s_col.min()) / max(1e-9, (s_col.max() - s_col.min())) * 250
        else:
            s = 60
    else:
        s = 60
    if group and group in sub.columns:
        for i, (k, sg) in enumerate(sub.groupby(group)):
            ax.scatter(sg[x], sg[y], s=s if isinstance(s, (int, float)) else s.loc[sg.index],
                       color=_PALETTE[i % len(_PALETTE)], alpha=0.7, edgecolors="white", linewidths=0.6, label=str(k))
        ax.legend(frameon=False, fontsize=9)
    else:
        ax.scatter(sub[x], sub[y], s=s, color=_BRAND_LIGHT, alpha=0.7, edgecolors=_BRAND, linewidths=0.6)
    ax.set_title(title)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.grid(True, axis="both")
    return _save(fig, out_dir, name)


def box_chart(df: pd.DataFrame, cat: str, value: str, *, title: str, out_dir: Path, name: str, top_n: int = 8) -> str:
    """箱线图：看各维度的分布与离群。"""
    sub = df[[cat, value]].dropna().copy()
    sub[value] = pd.to_numeric(sub[value], errors="coerce")
    sub = sub.dropna()
    if sub.empty:
        raise ValueError("box_chart: 无可用数值数据")
    order = sub.groupby(cat)[value].median().sort_values(ascending=False).head(top_n).index.tolist()
    data = [sub.loc[sub[cat] == k, value].values for k in order]
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    bp = ax.boxplot(data, patch_artist=True, labels=[str(x) for x in order], widths=0.55)
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(_PALETTE[i % len(_PALETTE)])
        patch.set_alpha(0.65)
        patch.set_edgecolor("#37474F")
    for med in bp["medians"]:
        med.set_color("#1F2D3D")
        med.set_linewidth(1.2)
    ax.set_title(title)
    ax.set_xlabel(cat)
    ax.set_ylabel(value)
    ax.grid(True, axis="y")
    plt.xticks(rotation=20)
    return _save(fig, out_dir, name)


def heatmap_chart(df: pd.DataFrame, cat: str, group: str, value: str, *, title: str, out_dir: Path, name: str,
                  top_n_row: int = 10, top_n_col: int = 10,
                  ylabel: Optional[str] = None, xlabel: Optional[str] = None,
                  subtitle: Optional[str] = None) -> str:
    """热力图：用于两个维度的强度交叉。

    防御性处理：
    - 强转 value 为数值（object 列里若混入字符串会被 NaN 化）；
    - 透视后再 fillna(0) 并强转 float，避免 imshow 拿到 object 类型；
    - 数据为空时显式 raise，让上层跳过。
    """
    if cat not in df.columns or group not in df.columns or value not in df.columns:
        raise ValueError(f"heatmap: 缺列 {cat}/{group}/{value}")
    tmp = df[[cat, group, value]].copy()
    tmp[value] = pd.to_numeric(tmp[value], errors="coerce")
    tmp = tmp.dropna(subset=[value])
    if tmp.empty:
        raise ValueError("heatmap: value 列无可用数值")
    pivot = tmp.groupby([cat, group])[value].sum().unstack(fill_value=0)
    if pivot.empty:
        raise ValueError("heatmap: 透视为空")
    rows = pivot.sum(axis=1).sort_values(ascending=False).head(top_n_row).index
    cols = pivot.sum(axis=0).sort_values(ascending=False).head(top_n_col).index
    pivot = pivot.loc[rows, cols].astype(float).fillna(0.0)
    arr = pivot.values
    fig, ax = plt.subplots(figsize=(max(6, 0.6 * len(cols) + 3), max(4, 0.45 * len(rows) + 1.5)))
    im = ax.imshow(arr, aspect="auto", cmap="Blues")
    ax.set_xticks(np.arange(len(cols)))
    ax.set_yticks(np.arange(len(rows)))
    ax.set_xticklabels([str(c) for c in cols], rotation=30, ha="right")
    ax.set_yticklabels([str(r) for r in rows])
    vmax = float(np.nanmax(arr)) if arr.size else 0.0
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = 1.0
    for i in range(len(rows)):
        for j in range(len(cols)):
            v = arr[i, j]
            if not np.isfinite(v) or v == 0:
                continue
            color = "white" if v > vmax * 0.55 else "#1F2D3D"
            ax.text(j, i, f"{v:,.0f}", ha="center", va="center", color=color, fontsize=8)
    _apply_subtitle(ax, title, subtitle)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    return _save(fig, out_dir, name)


def radar_chart(metrics: Dict[str, float], *, title: str, out_dir: Path, name: str) -> str:
    """雷达图：常用于多指标对比（如风险维度）。
    metrics: {label: value}，会归一化到 [0, 1] 显示。
    """
    if not metrics:
        raise ValueError("radar: metrics 为空")
    labels = list(metrics.keys())
    raw = np.array([float(metrics[k]) for k in labels])
    norm = (raw - raw.min()) / max(1e-9, raw.max() - raw.min())
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    values = norm.tolist()
    angles += angles[:1]
    values += values[:1]
    fig, ax = plt.subplots(figsize=(6, 5.4), subplot_kw=dict(polar=True))
    ax.plot(angles, values, color=_BRAND, linewidth=2)
    ax.fill(angles, values, color=_BRAND_LIGHT, alpha=0.35)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels([])
    ax.set_title(title, y=1.08)
    return _save(fig, out_dir, name)


# ───────────────────────────────────────────────────────────────
# 信贷专用图表（借鉴 credit_workflow_ljx 的 chart_style 体系）
# - waterfall_chart：归因/变化分解可视化
# - combo_bar_line：申请量(柱) + 风险率(线) 双轴
# - ranking_chart：Top-N 排名 + 排名数字 + 风险色阶
# - risk_gauge_chart：风险仪表盘（半圆量表）
# ───────────────────────────────────────────────────────────────


def waterfall_chart(items: List[Dict[str, Any]] | pd.DataFrame, *, title: str,
                    out_dir: Path, name: str,
                    label_col: str = "label", value_col: str = "value",
                    show_total: bool = True) -> str:
    """瀑布图：展示从基线到结果的逐级分解。

    参数
    ----
    items: 列表或 DataFrame，每条 {label, value}
        - 正值=贡献增加（红色），负值=贡献减少（绿色）
        - 第一条若 label 含「基线/起始/start」，作为起始柱（不参与累加）
    show_total: 是否在末尾追加汇总柱

    适用：归因分解（Rate vs Volume）、风险率从基线变化的拆解
    """
    if isinstance(items, list):
        df = pd.DataFrame(items)
    else:
        df = items.copy()
    if df.empty or label_col not in df.columns or value_col not in df.columns:
        raise ValueError("waterfall: items 至少包含 label / value 两列")

    labels: List[str] = [str(x) for x in df[label_col].tolist()]
    values: List[float] = [float(v) for v in df[value_col].tolist()]

    is_base_first = any(k in labels[0] for k in ("基线", "起始", "start", "Base", "base"))
    cum: List[float] = []
    bottoms: List[float] = []
    bar_vals: List[float] = []
    colors: List[str] = []
    risk = ColorPalette.ALL["risk"]
    inc_color = risk["danger"]   # 红：增加（恶化）
    dec_color = risk["safe"]     # 绿：减少（改善）
    base_color = ColorPalette.ALL["blue"]["secondary"]
    total_color = ColorPalette.ALL["blue"]["primary"]

    running = 0.0
    for i, (lbl, v) in enumerate(zip(labels, values)):
        if i == 0 and is_base_first:
            bottoms.append(0.0)
            bar_vals.append(v)
            colors.append(base_color)
            running = v
        else:
            if v >= 0:
                bottoms.append(running)
                bar_vals.append(v)
                colors.append(inc_color)
            else:
                bottoms.append(running + v)
                bar_vals.append(-v)
                colors.append(dec_color)
            running += v
        cum.append(running)

    if show_total:
        labels.append("汇总")
        bottoms.append(0.0)
        bar_vals.append(running)
        colors.append(total_color)

    fig, ax = plt.subplots(figsize=Layout.SINGLE_WIDE)
    x = np.arange(len(labels))
    ax.bar(x, bar_vals, bottom=bottoms, color=colors, edgecolor="white", linewidth=0.8)

    # 数值标签
    for i, (b, v) in enumerate(zip(bottoms, bar_vals)):
        top = b + v
        sign = "+" if (i > 0 and (i < len(values) and values[i] > 0)) else ""
        if i < len(values):
            txt = f"{sign}{values[i]:,.2f}"
        else:
            txt = f"{running:,.2f}"
        ax.text(i, top, txt, ha="center", va="bottom",
                fontsize=9, color="#1F2D3D", fontweight="bold")

    # 连接线（虚线）：每根柱顶端 → 下一根柱起点的水平连线
    for i in range(len(labels) - 1):
        y_level = cum[i] if i < len(cum) else running
        if not np.isfinite(y_level):
            continue
        ax.plot([i + 0.4, i + 1 - 0.4], [y_level, y_level],
                linestyle="--", color="#A0AEC0", linewidth=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20)
    ax.set_title(title)
    ax.set_ylabel(value_col)
    ax.grid(True, axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _save(fig, out_dir, name)


def combo_bar_line(df: pd.DataFrame, x: str, bar_y: str, line_y: str, *,
                   title: str, out_dir: Path, name: str,
                   bar_label: Optional[str] = None,
                   line_label: Optional[str] = None,
                   line_is_rate: bool = True,
                   top_n: int = 14) -> str:
    """柱+线组合图（双轴）。

    信贷场景：左轴=申请量/笔数（柱），右轴=风险率/通过率（线）
    若 x 是时间列，会按时间排序；否则按 bar_y 排序取 Top-N。
    """
    for c in (x, bar_y, line_y):
        if c not in df.columns:
            raise ValueError(f"combo_bar_line: 缺列 {c}")
    sub = df[[x, bar_y, line_y]].copy()
    # 数值列强转，避免 object 列 .sum() / .mean() 产生 NaN/字符串
    sub[bar_y] = pd.to_numeric(sub[bar_y], errors="coerce")
    sub[line_y] = pd.to_numeric(sub[line_y], errors="coerce")
    sub = sub.dropna(subset=[bar_y, line_y], how="all")
    if sub.empty:
        raise ValueError("combo_bar_line: bar_y/line_y 都无可用数值")
    # 时间列识别
    is_time = False
    try:
        parsed = pd.to_datetime(sub[x], errors="coerce")
        if parsed.notna().sum() >= max(3, int(0.5 * len(sub))):
            sub[x] = parsed
            is_time = True
    except (TypeError, ValueError):
        is_time = False

    if is_time:
        sub = sub.dropna(subset=[x]).sort_values(x)
        # 智能时间桶
        span = (sub[x].max() - sub[x].min()).days if len(sub) else 0
        bucket = "Q" if span >= 730 else ("M" if span >= 90 else ("W" if span >= 14 else "D"))
        sub["_bk"] = sub[x].dt.to_period(bucket).astype(str) if bucket != "D" else sub[x].dt.strftime("%Y-%m-%d")
        agg_bar = sub.groupby("_bk")[bar_y].sum()
        agg_line = sub.groupby("_bk")[line_y].mean() if line_is_rate else sub.groupby("_bk")[line_y].sum()
        cats = agg_bar.index.astype(str).tolist()
        bar_vals = agg_bar.values
        line_vals = agg_line.reindex(agg_bar.index).values
    else:
        agg_bar = sub.groupby(x)[bar_y].sum().sort_values(ascending=False).head(top_n)
        agg_line = (sub.groupby(x)[line_y].mean() if line_is_rate
                    else sub.groupby(x)[line_y].sum()).reindex(agg_bar.index)
        cats = [str(c) for c in agg_bar.index]
        bar_vals = agg_bar.values
        line_vals = agg_line.values

    fig, ax1 = plt.subplots(figsize=Layout.SINGLE_WIDE)
    ax2 = ax1.twinx()

    # 柱：分类色
    bar_color = ColorPalette.ALL["blue"]["secondary"]
    ax1.bar(cats, bar_vals, color=bar_color, alpha=0.78,
            label=bar_label or bar_y, edgecolor="white", linewidth=0.5)
    ax1.set_ylabel(bar_label or bar_y, color=bar_color)
    ax1.tick_params(axis="y", labelcolor=bar_color)
    plt.setp(ax1.get_xticklabels(), rotation=20)

    # 线：风险色（红，强调）
    line_color = ColorPalette.ALL["risk"]["danger"]
    ax2.plot(cats, line_vals, marker="o", linewidth=2.4, color=line_color,
             label=line_label or line_y)
    if line_is_rate:
        ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v*100:.1f}%" if v <= 1 else f"{v:.1f}%"))
    ax2.set_ylabel(line_label or line_y, color=line_color)
    ax2.tick_params(axis="y", labelcolor=line_color)

    # 末值标注（必须 finite，否则 matplotlib 抛 "posx and posy should be finite values"）
    if len(line_vals):
        last_v = line_vals[-1]
        try:
            last_v = float(last_v)
        except (TypeError, ValueError):
            last_v = float("nan")
        if np.isfinite(last_v):
            txt = f"{last_v*100:.2f}%" if line_is_rate and last_v <= 1 else f"{last_v:,.2f}"
            ax2.annotate(txt, xy=(cats[-1], last_v),
                         xytext=(6, 0), textcoords="offset points",
                         fontsize=9, color=line_color, va="center", fontweight="bold")

    ax1.set_title(title)
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    # 合并图例
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, frameon=False, fontsize=9, loc="upper left")
    return _save(fig, out_dir, name)


def ranking_chart(df: pd.DataFrame, cat: str, value: str, *,
                  title: str, out_dir: Path, name: str,
                  top_n: int = 10, ascending: bool = False,
                  is_rate: bool = False, color_by_value: bool = True) -> str:
    """Top-N 排名图（横向柱 + 排名数字 + 风险色阶）。

    - color_by_value=True 时按数值高低染色（高=红，低=绿，强调风险维度）
    - is_rate=True 时数值显示为百分比
    """
    if cat not in df.columns or value not in df.columns:
        raise ValueError(f"ranking_chart: 缺列 {cat}/{value}")
    sub = df[[cat, value]].copy()
    sub[value] = pd.to_numeric(sub[value], errors="coerce")
    sub = sub.dropna(subset=[value])
    if sub.empty:
        raise ValueError("ranking_chart: value 列无可用数值")
    s = sub.groupby(cat)[value].mean() if is_rate else sub.groupby(cat)[value].sum()
    s = s.replace([np.inf, -np.inf], np.nan).dropna()
    s = s.sort_values(ascending=ascending).head(top_n)
    if s.empty:
        raise ValueError("ranking_chart: 数据为空")

    # 色阶
    if color_by_value and len(s) >= 2:
        vmax = float(s.max()) or 1.0
        if is_rate:
            colors = [ColorPalette.risk_color(float(v / max(vmax, 1e-9)) * 0.25,
                                              thresholds=(0.05, 0.10, 0.20)) for v in s.values]
        else:
            ranks = s.rank(ascending=False, method="min").values
            n = len(s)
            colors = []
            for r in ranks:
                pct = (n - r + 1) / n
                if pct >= 0.75: colors.append(ColorPalette.ALL["risk"]["danger"])
                elif pct >= 0.5: colors.append(ColorPalette.ALL["risk"]["caution"])
                elif pct >= 0.25: colors.append("#52C41A")
                else: colors.append(ColorPalette.ALL["risk"]["safe"])
    else:
        colors = ColorPalette.colors(len(s), "blue")

    fig, ax = plt.subplots(figsize=(9, max(4.0, 0.45 * len(s) + 1.4)))
    y_positions = np.arange(len(s))[::-1]
    ax.barh(y_positions, s.values, color=colors, edgecolor="white", linewidth=0.6)

    smax = float(np.nanmax(s.values)) if len(s.values) else 0.0
    if not np.isfinite(smax) or smax <= 0:
        smax = 1.0
    # 排名数字（左侧）
    for i, (label, v) in enumerate(zip(s.index, s.values)):
        if not np.isfinite(v):
            continue
        rank = i + 1
        ax.text(-smax * 0.02, y_positions[i], f"#{rank}",
                ha="right", va="center", fontsize=9, color="#5A6A7A", fontweight="bold")
        # 数值（右侧）
        if is_rate and v <= 1:
            disp = f"{v*100:.2f}%"
        else:
            disp = f"{v:,.1f}" if isinstance(v, float) else f"{v:,}"
        ax.text(v + smax * 0.012, y_positions[i], disp,
                ha="left", va="center", fontsize=9, color="#1F2D3D", fontweight="bold")

    ax.set_yticks(y_positions)
    ax.set_yticklabels([str(x) for x in s.index])
    ax.set_xlabel(value)
    ax.set_title(title)
    ax.set_xlim(left=-smax * 0.05, right=smax * 1.16)
    ax.grid(True, axis="x", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _save(fig, out_dir, name)


def risk_gauge_chart(value: float, *, title: str, out_dir: Path, name: str,
                     thresholds: Tuple[float, float, float] = (0.05, 0.10, 0.20),
                     value_max: float = 0.30,
                     subtitle: Optional[str] = None) -> str:
    """风险仪表盘（半圆量表）。

    - value: 当前指标值（如风险率 0.12 = 12%）
    - thresholds: (safe, caution, danger) 三档阈值
    - value_max: 量表最大值（用于刻度）
    """
    # 防御：value/thresholds/value_max 必须 finite，且 value_max > 0
    try:
        value = float(value)
    except Exception:
        raise ValueError("risk_gauge: value 无法转 float")
    if not np.isfinite(value):
        raise ValueError("risk_gauge: value 为 NaN/inf")
    safe_t, caution_t, danger_t = thresholds
    if not all(np.isfinite(t) for t in (safe_t, caution_t, danger_t)):
        raise ValueError("risk_gauge: thresholds 含非有限值")
    # 当 value 远超默认 value_max（如比率 > 30% 或非比率指标），自适应放大量表
    if not np.isfinite(value_max) or value_max <= 0:
        value_max = max(0.3, abs(value) * 1.4)
    elif value > value_max:
        value_max = value * 1.3
        # 同步放大 thresholds 以保持视觉比例
        safe_t = min(safe_t, value_max * 0.2)
        caution_t = min(caution_t, value_max * 0.4)
        danger_t = min(danger_t, value_max * 0.7)
    fig, ax = plt.subplots(figsize=(7.5, 4.4), subplot_kw=dict(polar=True))

    # 半圆区间：θ 从 π → 0
    theta_min, theta_max = np.pi, 0.0
    n_seg = 200
    theta = np.linspace(theta_min, theta_max, n_seg)

    # 把 value/thresholds 映射到 [0, 1]
    seg_safe_end = min(safe_t / value_max, 1.0)
    seg_caut_end = min(caution_t / value_max, 1.0)
    seg_dang_end = min(danger_t / value_max, 1.0)

    risk = ColorPalette.ALL["risk"]
    color_safe, color_caut, color_dang, color_red = risk["safe"], "#52C41A", risk["caution"], risk["danger"]

    def _theta_at(p: float) -> float:
        return theta_min - (theta_min - theta_max) * p

    width = 0.18
    radius = 1.0
    # 4 段背景色
    segments = [
        (0.0, seg_safe_end, color_safe),
        (seg_safe_end, seg_caut_end, color_caut),
        (seg_caut_end, seg_dang_end, color_dang),
        (seg_dang_end, 1.0, color_red),
    ]
    for p0, p1, color in segments:
        if p1 <= p0:
            continue
        t0, t1 = _theta_at(p0), _theta_at(p1)
        ts = np.linspace(t0, t1, max(int((p1 - p0) * n_seg), 2))
        ax.bar(x=(t0 + t1) / 2, height=width, width=abs(t1 - t0),
               bottom=radius - width, color=color, alpha=0.85, edgecolor="white", linewidth=0.5)

    # 当前值指针
    p_cur = max(0.0, min(1.0, value / value_max))
    t_cur = _theta_at(p_cur)
    ax.plot([t_cur, t_cur], [0, radius - width / 2 - 0.02],
            color="#1F2D3D", linewidth=2.4)
    ax.scatter([t_cur], [0], color="#1F2D3D", s=70, zorder=10)

    # 文字
    label = "安全" if value < safe_t else ("关注" if value < caution_t else ("警示" if value < danger_t else "危险"))
    label_color = color_safe if value < safe_t else (color_caut if value < caution_t else (color_dang if value < danger_t else color_red))
    val_disp = f"{value*100:.2f}%" if value <= 1 else f"{value:,.2f}"
    ax.text(np.pi / 2, 0.45, val_disp, ha="center", va="center",
            fontsize=22, fontweight="bold", color=label_color)
    ax.text(np.pi / 2, 0.18, label, ha="center", va="center",
            fontsize=12, color=label_color)
    if subtitle:
        ax.text(np.pi / 2, -0.08, subtitle, ha="center", va="center",
                fontsize=9, color="#5A6A7A")

    # 刻度文字
    for p, lbl_v in [(0, 0), (seg_safe_end, safe_t), (seg_caut_end, caution_t),
                     (seg_dang_end, danger_t), (1.0, value_max)]:
        if p > 1.0:
            continue
        t = _theta_at(p)
        disp = f"{lbl_v*100:.0f}%" if lbl_v <= 1 else f"{lbl_v:,.0f}"
        ax.text(t, radius + 0.04, disp, ha="center", va="center",
                fontsize=8, color="#5A6A7A")

    ax.set_xlim(0, np.pi)
    ax.set_ylim(0, radius + 0.18)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines["polar"].set_visible(False)
    ax.set_title(title, pad=14)
    return _save(fig, out_dir, name)


# 注册表：方便 ChartAgent 通过 chart_type 字符串动态分发
RENDERERS = {
    "line": line_chart,
    "multi_line": multi_line,         # 多类别时序对比（强制 group）
    "area": area_chart,
    "stacked_area": stacked_area,     # 多类别堆叠面积（强制 group）
    "bar": bar_chart,
    "hbar": hbar_chart,
    "grouped_bar": grouped_bar,
    "stacked_bar": stacked_bar,
    "pie": pie_chart,
    "donut": donut_chart,
    "scatter": scatter_chart,
    "box": box_chart,
    "heatmap": heatmap_chart,
    "radar": radar_chart,
    # ── 信贷专用图（借鉴 ljx）───────────────────────────────
    "waterfall": waterfall_chart,         # 归因/变化分解
    "combo_bar_line": combo_bar_line,     # 申请量+风险率双轴
    "ranking": ranking_chart,             # Top-N 排名 + 风险色阶
    "risk_gauge": risk_gauge_chart,       # 风险仪表盘
}
