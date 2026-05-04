"""基于 Choice 日线数据与基本面打分的主升浪初段股票筛选器。

用法示例：
    python stock_selector.py \
        --kline ./data/kline.csv \
        --factors ./data/factors.csv \
        --asof 2026-05-04

输入说明：
1) kline.csv 必须至少包含: symbol,date,close
2) factors.csv 必须至少包含:
   symbol,quarterly_accel,annual_growth,new_product_cycle,
   chip_supply_demand,industry_leadership,institution_attention,market_regime

说明：
- 先按“有效突破历史高点且突破幅度 <=20%”做硬筛选：3年优先，其次2年，最后1年。
- 再叠加多维成长因子做加权总分，输出最多5只。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd


LOOKBACK_PRIORITY = [756, 504, 252]  # 约三年、两年、一年交易日
LOOKBACK_NAME = {756: "3Y", 504: "2Y", 252: "1Y"}


@dataclass
class BreakoutResult:
    symbol: str
    close: float
    prev_high: float
    breakout_pct: float
    breakout_window: str


def _parse_date_column(df: pd.DataFrame, col: str = "date") -> pd.DataFrame:
    out = df.copy()
    out[col] = pd.to_datetime(out[col])
    return out


def _calc_best_breakout(group: pd.DataFrame, asof: pd.Timestamp) -> Optional[BreakoutResult]:
    g = group.sort_values("date")
    today_rows = g[g["date"] == asof]
    if today_rows.empty:
        return None

    today_close = float(today_rows.iloc[-1]["close"])
    hist = g[g["date"] < asof]
    if hist.empty:
        return None

    for lb in LOOKBACK_PRIORITY:
        window_hist = hist.tail(lb)
        if window_hist.empty:
            continue

        prev_high = float(window_hist["close"].max())
        if prev_high <= 0:
            continue

        breakout_pct = (today_close / prev_high) - 1.0
        # 有效突破：当日收盘价创新高且突破幅度不超过20%
        if today_close > prev_high and breakout_pct <= 0.20:
            return BreakoutResult(
                symbol=str(today_rows.iloc[-1]["symbol"]),
                close=today_close,
                prev_high=prev_high,
                breakout_pct=breakout_pct,
                breakout_window=LOOKBACK_NAME[lb],
            )

    return None


def select_breakouts(kline_df: pd.DataFrame, asof: str) -> pd.DataFrame:
    df = _parse_date_column(kline_df, "date")
    asof_ts = pd.Timestamp(asof)

    rows = []
    for symbol, grp in df.groupby("symbol", sort=False):
        result = _calc_best_breakout(grp, asof_ts)
        if result is not None:
            rows.append(result.__dict__)

    if not rows:
        return pd.DataFrame(
            columns=["symbol", "close", "prev_high", "breakout_pct", "breakout_window"]
        )

    out = pd.DataFrame(rows)
    out["breakout_rank"] = out["breakout_window"].map({"3Y": 0, "2Y": 1, "1Y": 2})
    return out.sort_values(["breakout_rank", "breakout_pct"], ascending=[True, True])


def score_candidates(
    breakout_df: pd.DataFrame,
    factor_df: pd.DataFrame,
    top_n: int = 5,
    weights: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    if weights is None:
        weights = {
            "quarterly_accel": 0.20,
            "annual_growth": 0.20,
            "new_product_cycle": 0.15,
            "chip_supply_demand": 0.15,
            "industry_leadership": 0.10,
            "institution_attention": 0.10,
            "market_regime": 0.10,
        }

    required_cols = {"symbol", *weights.keys()}
    miss = required_cols - set(factor_df.columns)
    if miss:
        raise ValueError(f"factors 缺少字段: {sorted(miss)}")

    merged = breakout_df.merge(factor_df, on="symbol", how="inner")
    if merged.empty:
        return merged

    for c in weights:
        merged[c] = pd.to_numeric(merged[c], errors="coerce")

    merged = merged.dropna(subset=list(weights.keys())).copy()
    if merged.empty:
        return merged

    weight_sum = float(np.sum(list(weights.values())))
    merged["factor_score"] = 0.0
    for c, w in weights.items():
        merged["factor_score"] += merged[c] * w
    merged["factor_score"] /= weight_sum

    # 综合排序：突破优先级 > 因子分 > 突破幅度（越小越好，避免过热）
    merged["breakout_rank"] = merged["breakout_window"].map({"3Y": 0, "2Y": 1, "1Y": 2})
    out = merged.sort_values(
        ["breakout_rank", "factor_score", "breakout_pct"],
        ascending=[True, False, True],
    ).head(top_n)

    return out[
        [
            "symbol",
            "breakout_window",
            "close",
            "prev_high",
            "breakout_pct",
            "factor_score",
            "quarterly_accel",
            "annual_growth",
            "new_product_cycle",
            "chip_supply_demand",
            "industry_leadership",
            "institution_attention",
            "market_regime",
        ]
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="主升浪初段成长股筛选")
    parser.add_argument("--kline", required=True, help="Choice逐日K线CSV路径")
    parser.add_argument("--factors", required=True, help="因子评分CSV路径")
    parser.add_argument("--asof", required=True, help="筛选日期 YYYY-MM-DD")
    parser.add_argument("--top", type=int, default=5, help="最多输出数量")
    parser.add_argument("--output", default="selection_result.csv", help="结果输出文件")
    args = parser.parse_args()

    kline_df = pd.read_csv(args.kline)
    factor_df = pd.read_csv(args.factors)

    breakout_df = select_breakouts(kline_df, args.asof)
    result_df = score_candidates(breakout_df, factor_df, top_n=args.top)

    result_df.to_csv(args.output, index=False)
    print(f"筛选完成，输出 {len(result_df)} 只股票 -> {args.output}")


if __name__ == "__main__":
    main()
