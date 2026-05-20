"""数据预处理共享工具：读文件、识别并丢弃中文翻译表头行、列类型修复。"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd


logger = logging.getLogger(__name__)


def read_table(path: Path) -> Optional[pd.DataFrame]:
    """读取 CSV/Excel，自动尝试 GBK 兜底。"""
    try:
        if path.suffix.lower() in {".xlsx", ".xls"}:
            return pd.read_excel(path)
        return pd.read_csv(path, low_memory=False)
    except Exception:
        try:
            return pd.read_csv(path, encoding="gbk", low_memory=False)
        except Exception:
            return None


def _coercible(val) -> bool:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return False
    s = pd.Series([val])
    if pd.to_numeric(s, errors="coerce").notna().all():
        return True
    try:
        if pd.to_datetime(s, errors="coerce").notna().all():
            return True
    except Exception:
        pass
    return False


def strip_translation_row(df: pd.DataFrame) -> pd.DataFrame:
    """国内导出 CSV 常把第二行作为列名的中文翻译，例如：
       cus_num | user_date | scorewis
       客户数据编号 | 申请日期 | 融智分     <-- 这一行
    会让全列变成 object，导致数值/时间识别失败。
    判断规则：第一行没有任何列可被转成数值或日期，且第二行起至少有一列可转 → 丢弃第一行。
    丢弃后再把"几乎全为数字"的列回填为数值类型。
    """
    if df is None or len(df) < 5:
        return df

    first = df.iloc[0]
    first_hits = sum(_coercible(v) for v in first)
    if first_hits > 0:
        return df

    body = df.iloc[1:].reset_index(drop=True)
    body_hits = 0
    for c in body.columns:
        sample = body[c].dropna().astype(str).head(50)
        if sample.empty:
            continue
        num = pd.to_numeric(sample, errors="coerce")
        try:
            dt = pd.to_datetime(sample, errors="coerce", format="mixed")
        except Exception:
            dt = pd.Series([pd.NaT] * len(sample))
        if num.notna().mean() >= 0.7 or dt.notna().mean() >= 0.7:
            body_hits += 1
            if body_hits >= 1:
                break
    if body_hits == 0:
        return df

    for c in body.columns:
        s = body[c]
        non_null = s[s.notna() & (s.astype(str).str.strip() != "")]
        if len(non_null) == 0:
            continue
        num_non_null = pd.to_numeric(non_null, errors="coerce")
        if num_non_null.notna().mean() >= 0.9:
            body[c] = pd.to_numeric(s, errors="coerce")
    logger.info("data_utils: dropped translation header row")
    return body


def smart_read(path: Path) -> Optional[pd.DataFrame]:
    df = read_table(path)
    if df is None or df.empty:
        return df
    return strip_translation_row(df)
