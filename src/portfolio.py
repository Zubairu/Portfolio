"""Portfolio / benchmark return construction."""

from __future__ import annotations

import numpy as np
import pandas as pd


def normalize_weights(weights: dict[str, float]) -> dict[str, float]:
    cleaned = {k: float(v) for k, v in weights.items() if v and float(v) != 0.0}
    total = sum(cleaned.values())
    if total <= 0:
        return {}
    return {k: v / total for k, v in cleaned.items()}


def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().replace([np.inf, -np.inf], np.nan)


def weighted_portfolio_returns(
    prices: pd.DataFrame,
    weights: dict[str, float],
    rebalance: str = "none",
) -> pd.Series:
    """
    Build portfolio daily returns from price panel.

    rebalance:
      - "none": buy-and-hold (weights drift with prices)
      - "M": calendar-month end rebalance to target weights
      - "Y": year-end rebalance
      - "D": daily rebalance (constant weights)
    """
    w = normalize_weights(weights)
    if not w:
        return pd.Series(dtype=float)

    cols = [c for c in w if c in prices.columns]
    if not cols:
        return pd.Series(dtype=float)

    px = prices[cols].dropna(how="any")
    if px.empty or len(px) < 2:
        return pd.Series(dtype=float)

    rets = daily_returns(px).dropna(how="all")
    target = np.array([w[c] for c in cols], dtype=float)

    if rebalance == "D":
        port = (rets * target).sum(axis=1)
        port.name = "portfolio"
        return port.dropna()

    if rebalance in {"M", "Y", "none"}:
        # 路径模拟：期初按目标权重买入，期间漂移，按需再平衡
        values = px / px.iloc[0]
        shares = target  # 相对份额
        equity_paths: list[float] = []
        dates = values.index
        last_rebalance_key: str | None = None

        for i, dt in enumerate(dates):
            if rebalance == "M":
                key = f"{dt.year}-{dt.month}"
            elif rebalance == "Y":
                key = f"{dt.year}"
            else:
                key = "hold"

            if i == 0:
                last_rebalance_key = key
            elif rebalance != "none" and key != last_rebalance_key:
                # 再平衡：按当前组合价值重新分配到目标权重
                current_values = shares * values.iloc[i].to_numpy()
                total = current_values.sum()
                if total > 0:
                    shares = target * total / values.iloc[i].to_numpy()
                last_rebalance_key = key

            total_val = float((shares * values.iloc[i].to_numpy()).sum())
            equity_paths.append(total_val)

        equity = pd.Series(equity_paths, index=dates, name="equity")
        port = equity.pct_change().dropna()
        port.name = "portfolio"
        return port

    # fallback daily
    port = (rets * target).sum(axis=1)
    port.name = "portfolio"
    return port.dropna()


def align_series(*series: pd.Series) -> list[pd.Series]:
    """Inner-join multiple return series on common dates."""
    valid = [s.dropna() for s in series if s is not None and not s.empty]
    if not valid:
        return []
    frame = pd.concat(valid, axis=1, join="inner").dropna(how="any")
    return [frame.iloc[:, i] for i in range(frame.shape[1])]


def cumulative_wealth(returns: pd.Series, start_value: float = 1.0) -> pd.Series:
    wealth = (1.0 + returns.fillna(0.0)).cumprod() * start_value
    wealth.name = returns.name
    return wealth


def holding_contributions(
    prices: pd.DataFrame,
    weights: dict[str, float],
) -> pd.DataFrame:
    """
    Approximate buy-and-hold contribution of each asset to total portfolio return
    over the full sample: w_i * R_i / sum(w_j * R_j) * total, plus raw weighted return.
    """
    w = normalize_weights(weights)
    cols = [c for c in w if c in prices.columns]
    px = prices[cols].dropna(how="any")
    if px.empty or len(px) < 2:
        return pd.DataFrame()

    total_rets = px.iloc[-1] / px.iloc[0] - 1.0
    weighted = pd.Series({c: w[c] * float(total_rets[c]) for c in cols})
    port_ret = float(weighted.sum())
    out = pd.DataFrame(
        {
            "权重": [w[c] for c in cols],
            "期间总收益": [float(total_rets[c]) for c in cols],
            "加权收益贡献": weighted.values,
            "贡献占比": (weighted / port_ret).values if port_ret != 0 else np.nan,
        },
        index=cols,
    )
    return out
