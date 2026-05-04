#!/usr/bin/env python3
"""A-share stock screener.

筛选条件：
1) 连续 3 个交易日成交量相对前一日放大 >= 20%
2) MACD 指标在最近一个交易日出现金叉（DIF 上穿 DEA）

依赖：akshare, pandas
安装：pip install akshare pandas
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import List

import akshare as ak
import pandas as pd


@dataclass
class PickResult:
    code: str
    name: str
    close: float
    volume: float


def calc_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """计算 MACD（DIF/DEA/HIST）。"""
    close = df["close"].astype(float)
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    dif = ema_fast - ema_slow
    dea = dif.ewm(span=signal, adjust=False).mean()
    hist = (dif - dea) * 2
    out = df.copy()
    out["DIF"] = dif
    out["DEA"] = dea
    out["HIST"] = hist
    return out


def has_volume_expand_3days(df: pd.DataFrame, ratio: float = 1.2) -> bool:
    """是否满足连续3日成交量放大20%。"""
    vol = df["volume"].astype(float)
    if len(vol) < 4:
        return False
    v0, v1, v2, v3 = vol.iloc[-4], vol.iloc[-3], vol.iloc[-2], vol.iloc[-1]
    return (v1 >= v0 * ratio) and (v2 >= v1 * ratio) and (v3 >= v2 * ratio)


def has_macd_golden_cross(df: pd.DataFrame) -> bool:
    """最近一日是否 MACD 金叉（DIF 从下向上穿越 DEA）。"""
    if len(df) < 2:
        return False
    prev_dif, prev_dea = df["DIF"].iloc[-2], df["DEA"].iloc[-2]
    curr_dif, curr_dea = df["DIF"].iloc[-1], df["DEA"].iloc[-1]
    return (prev_dif <= prev_dea) and (curr_dif > curr_dea)


def get_a_share_list() -> pd.DataFrame:
    """获取A股股票列表（代码+名称）。"""
    spot = ak.stock_zh_a_spot_em()
    spot = spot.rename(columns={"代码": "code", "名称": "name"})
    return spot[["code", "name"]].drop_duplicates().reset_index(drop=True)


def get_daily_history(code: str, lookback: int = 120) -> pd.DataFrame:
    """获取个股日线数据，并标准化字段。"""
    hist = ak.stock_zh_a_hist(symbol=code, period="daily", adjust="qfq")
    hist = hist.rename(columns={"日期": "date", "收盘": "close", "成交量": "volume"})
    hist = hist[["date", "close", "volume"]].copy()
    hist["date"] = pd.to_datetime(hist["date"])
    hist = hist.sort_values("date").tail(lookback).reset_index(drop=True)
    return hist


def screen(limit: int | None = None) -> List[PickResult]:
    stocks = get_a_share_list()
    if limit:
        stocks = stocks.head(limit)

    picks: List[PickResult] = []
    total = len(stocks)

    for idx, row in stocks.iterrows():
        code = row["code"]
        name = row["name"]
        try:
            hist = get_daily_history(code)
            if len(hist) < 35:
                continue
            if not has_volume_expand_3days(hist):
                continue
            macd_df = calc_macd(hist)
            if not has_macd_golden_cross(macd_df):
                continue

            latest = hist.iloc[-1]
            picks.append(PickResult(code=code, name=name, close=float(latest["close"]), volume=float(latest["volume"])))
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] {code} {name} 处理失败: {exc}")

        if (idx + 1) % 200 == 0 or (idx + 1) == total:
            print(f"进度: {idx + 1}/{total}")

    return picks


def main() -> None:
    parser = argparse.ArgumentParser(description="A股选股器：连续3日放量20% + MACD金叉")
    parser.add_argument("--limit", type=int, default=None, help="仅扫描前N只股票，调试用")
    args = parser.parse_args()

    results = screen(limit=args.limit)
    if not results:
        print("未筛选出满足条件的股票。")
        return

    out = pd.DataFrame([r.__dict__ for r in results]).sort_values("code")
    print("\n筛选结果:")
    print(out.to_string(index=False))
    out.to_csv("picks.csv", index=False, encoding="utf-8-sig")
    print("\n已保存到 picks.csv")


if __name__ == "__main__":
    main()
