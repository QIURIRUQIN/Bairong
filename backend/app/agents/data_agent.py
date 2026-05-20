from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from ..core.config import settings
from ..core.schemas import AnalysisContext
from .base import BaseAgent
from .data_utils import smart_read


class DataAgent(BaseAgent):
    name = "data"
    description = "读取业务数据（CSV/Excel），完成字段标准化与基础概览。"

    async def run(self, ctx: AnalysisContext) -> AnalysisContext:
        if not ctx.data_path:
            ctx.data_summary = {
                "available": False,
                "note": "未提供数据文件，仅基于主题与RAG/监管信息进行定性分析。",
            }
            return ctx

        full = Path(settings.UPLOAD_DIR) / ctx.data_path
        if not full.exists():
            ctx.data_summary = {"available": False, "note": f"文件不存在：{full}"}
            return ctx

        df = self._read(full)
        if df is None or df.empty:
            ctx.data_summary = {"available": False, "note": "数据读取失败或为空。"}
            return ctx

        ctx.data_summary = self._summarize(df)
        return ctx

    def _read(self, path: Path):
        return smart_read(path)

    def _summarize(self, df: pd.DataFrame) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            "available": True,
            "rows": int(df.shape[0]),
            "cols": int(df.shape[1]),
            "columns": list(df.columns)[:60],
            "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        }

        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        info["numeric_columns"] = numeric_cols[:20]
        if numeric_cols:
            desc = df[numeric_cols].describe().T[["mean", "std", "min", "max"]].round(4)
            info["numeric_stats"] = desc.to_dict(orient="index")

        cat_cols = [c for c in df.columns if df[c].dtype == "object"]
        info["categorical_columns"] = cat_cols[:20]
        info["categorical_top_values"] = {
            c: df[c].astype(str).value_counts().head(5).to_dict() for c in cat_cols[:8]
        }
        # 类别列基数（cardinality），用于 LLM 判断哪些列适合做"分组对比"
        # 适合 group 的：基数 2~30 的类别列
        info["categorical_cardinality"] = {
            c: int(df[c].astype(str).nunique(dropna=True)) for c in cat_cols[:20]
        }
        suitable_groups = [
            c for c in cat_cols[:20]
            if 2 <= int(df[c].astype(str).nunique(dropna=True)) <= 30
        ]
        info["suitable_group_columns"] = suitable_groups[:8]

        date_cols = self._detect_time_columns(df)
        info["candidate_time_columns"] = date_cols[:5]
        info["has_time_axis"] = bool(date_cols)
        info["time_span_buckets"] = self._infer_time_buckets(df, date_cols[0]) if date_cols else None

        # 关键提示：是否具备「多类别 × 时序」的对比能力
        info["supports_multi_series_trend"] = bool(date_cols) and bool(suitable_groups)
        if info["supports_multi_series_trend"]:
            info["multi_series_hint"] = (
                f"具备多类别时序对比条件：时间列={date_cols[:2]}，可分组列={suitable_groups[:5]}。"
                f"建议出 multi_line / stacked_area 比较各类别随时间的演变。"
            )

        # ── 字段角色推断（借鉴 credit_workflow_ljx）──────────────
        # 让下游 LLM 直接知道：哪个是 target_flag、哪个是 entity、哪个是 time
        info["field_roles"] = self._infer_field_roles(df, date_cols, suitable_groups, numeric_cols)

        info["sample_rows"] = df.head(5).astype(str).to_dict(orient="records")
        return info

    @staticmethod
    def _infer_field_roles(df: pd.DataFrame, date_cols: List[str],
                           group_cols: List[str], numeric_cols: List[str]) -> Dict[str, List[str]]:
        """字段角色自动推断（返回 role -> [columns] 映射）。

        信贷场景核心角色：
          - target_flag: 目标变量（逾期/违约/风险标签，0/1 binary 或包含 risk/flag/overdue 关键词）
          - target_rate: 目标率（[0,1] 区间或含 'rate/率/占比' 关键词的数值列）
          - entity:      主体维度（机构/客户/产品/渠道，基数 2-50 的类别列）
          - time:        时间维度
          - segment:     分箱字段（age/score/level 等可分群的数值列）
          - frequency:   频次字段（次数/查询/申请，含 num/count/cnt 关键词）
          - amount:      金额字段（含 amt/amount/金额/余额/balance 关键词）
          - score:       评分字段（含 score/rating/评分/评级 关键词）
          - id:          唯一键（cus_num/user_id/客户号 等）
        """
        roles: Dict[str, List[str]] = {
            "target_flag": [], "target_rate": [], "entity": [], "time": list(date_cols),
            "segment": [], "frequency": [], "amount": [], "score": [], "id": [],
        }

        risk_kw = ("usury", "fraud", "overdue", "default", "risk", "逾期", "违约", "风险", "不良", "欺诈", "黑")
        risk_prefix = ("flag_", "is_", "hit_", "fl_")
        amt_kw = ("amt", "amount", "balance", "金额", "余额", "贷款额", "本金", "利息")
        freq_kw = ("num", "count", "cnt", "freq", "次数", "笔数", "户数", "件数", "查询", "申请")
        score_kw = ("score", "rating", "评分", "评级", "得分", "等级")
        id_kw = ("_id", "id_", "uuid", "uid", "客户号", "客户编号", "证件号", "手机号", "cus_num")

        n_rows = len(df)
        for col in df.columns:
            cl = str(col).lower()
            cn = str(col)

            if any(k in cl for k in id_kw) or (df[col].nunique(dropna=True) > 0.95 * n_rows and n_rows > 50):
                roles["id"].append(col)
                continue

            is_numeric = pd.api.types.is_numeric_dtype(df[col])

            if is_numeric:
                s = pd.to_numeric(df[col], errors="coerce").dropna()
                if s.empty:
                    continue
                uniques = set(s.unique().tolist())
                is_binary = uniques.issubset({0, 1, 0.0, 1.0, True, False})
                # target_flag: binary + 有风险关键词
                if is_binary and (any(k in cl for k in risk_kw) or any(cl.startswith(p) for p in risk_prefix)):
                    roles["target_flag"].append(col)
                    continue
                if is_binary:
                    # 普通 binary 也归入 segment 备选
                    roles["segment"].append(col)
                # target_rate: [0,1] 或含 rate 关键词
                vmax = float(s.max())
                if not is_binary and (vmax <= 1.0 and s.nunique() >= 5) and any(k in cl for k in ("rate", "ratio", "pct", "率", "占比")):
                    roles["target_rate"].append(col)
                # amount
                if any(k in cl for k in amt_kw):
                    roles["amount"].append(col)
                # frequency
                if any(k in cl for k in freq_kw):
                    roles["frequency"].append(col)
                # score
                if any(k in cl for k in score_kw):
                    roles["score"].append(col)
                # segment 候选：低基数数值列（<=20 个唯一值）
                if 2 <= s.nunique() <= 20 and not is_binary:
                    roles["segment"].append(col)
            else:
                # 类别列
                if col in group_cols:
                    roles["entity"].append(col)
                # binary 字符串（如 "Y/N", "是/否"）
                u = df[col].astype(str).str.strip().str.lower().dropna().unique().tolist()
                if set(u).issubset({"y", "n", "yes", "no", "true", "false", "0", "1", "是", "否", "有", "无"}):
                    if any(k in cl for k in risk_kw) or any(cl.startswith(p) for p in risk_prefix):
                        roles["target_flag"].append(col)

        # 去重 + 截断
        for k in list(roles.keys()):
            seen = []
            for c in roles[k]:
                if c not in seen:
                    seen.append(c)
            roles[k] = seen[:6]

        return roles

    @staticmethod
    def _infer_time_buckets(df: pd.DataFrame, time_col: str) -> Dict[str, Any]:
        """估算时间跨度，便于 LLM 选择粒度（quarterly/monthly/weekly）。"""
        try:
            s = pd.to_datetime(df[time_col], errors="coerce").dropna()
            if s.empty:
                return {"available": False}
            span_days = int((s.max() - s.min()).days)
            if span_days >= 730:
                bucket = "Q"
            elif span_days >= 90:
                bucket = "M"
            elif span_days >= 14:
                bucket = "W"
            else:
                bucket = "D"
            return {
                "available": True,
                "min": str(s.min().date()),
                "max": str(s.max().date()),
                "span_days": span_days,
                "suggested_bucket": bucket,
                "n_periods_estimate": int(s.dt.to_period(bucket).nunique()),
            }
        except Exception:
            return {"available": False}

    @staticmethod
    def _detect_time_columns(df: pd.DataFrame) -> List[str]:
        kw = ("date", "time", "日期", "时间", "月份", "年月", "月", "ym", "dt")
        candidates: List[str] = []
        for c in df.columns:
            cl = str(c).lower()
            if any(k in cl for k in kw):
                candidates.append(c)
                continue
            if pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
                continue
            sample = df[c].dropna().astype(str).head(50)
            if sample.empty:
                continue
            try:
                parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
                if parsed.notna().sum() >= max(5, int(0.6 * len(sample))):
                    candidates.append(c)
            except (ValueError, TypeError):
                pass
        return candidates

    def _artifact(self, ctx: AnalysisContext) -> Dict[str, Any]:
        if not ctx.data_summary:
            return {}
        return {"rows": ctx.data_summary.get("rows"), "cols": ctx.data_summary.get("cols")}
