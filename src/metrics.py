"""Performance statistics for return series."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import annualize_factor


def cagr(returns: pd.Series, periods_per_year: float = 252.0) -> float:
    if returns.empty:
        return float("nan")
    wealth = (1.0 + returns).prod()
    n = len(returns)
    if n == 0 or wealth <= 0:
        return float("nan")
    years = n / periods_per_year
    if years <= 0:
        return float("nan")
    return float(wealth ** (1.0 / years) - 1.0)


def volatility(returns: pd.Series, periods_per_year: float = 252.0) -> float:
    if returns.empty:
        return float("nan")
    return float(returns.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe(returns: pd.Series, rf_daily: float = 0.0, periods_per_year: float = 252.0) -> float:
    excess = returns - rf_daily
    vol = excess.std(ddof=1)
    if vol == 0 or np.isnan(vol):
        return float("nan")
    return float(excess.mean() / vol * np.sqrt(periods_per_year))


def sortino(returns: pd.Series, rf_daily: float = 0.0, periods_per_year: float = 252.0) -> float:
    excess = returns - rf_daily
    downside = excess[excess < 0]
    dd = downside.std(ddof=1)
    if dd == 0 or np.isnan(dd) or len(downside) < 2:
        return float("nan")
    return float(excess.mean() / dd * np.sqrt(periods_per_year))


def max_drawdown(returns: pd.Series) -> float:
    if returns.empty:
        return float("nan")
    wealth = (1.0 + returns).cumprod()
    peak = wealth.cummax()
    dd = wealth / peak - 1.0
    return float(dd.min())


def calmar(returns: pd.Series, periods_per_year: float = 252.0) -> float:
    mdd = abs(max_drawdown(returns))
    if mdd == 0 or np.isnan(mdd):
        return float("nan")
    return float(cagr(returns, periods_per_year) / mdd)


def total_return(returns: pd.Series) -> float:
    if returns.empty:
        return float("nan")
    return float((1.0 + returns).prod() - 1.0)


def best_worst_year(returns: pd.Series) -> tuple[float, float]:
    if returns.empty:
        return float("nan"), float("nan")
    annual = (1.0 + returns).groupby(returns.index.year).prod() - 1.0
    if annual.empty:
        return float("nan"), float("nan")
    return float(annual.max()), float(annual.min())


def summary_table(
    series_map: dict[str, pd.Series],
    periods_per_year: float = 252.0,
) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    for name, rets in series_map.items():
        rets = rets.dropna()
        best_y, worst_y = best_worst_year(rets)
        rows.append(
            {
                "名称": name,
                "区间总收益": total_return(rets),
                "年化收益 CAGR": cagr(rets, periods_per_year),
                "年化波动": volatility(rets, periods_per_year),
                "Sharpe": sharpe(rets, periods_per_year=periods_per_year),
                "Sortino": sortino(rets, periods_per_year=periods_per_year),
                "最大回撤": max_drawdown(rets),
                "Calmar": calmar(rets, periods_per_year),
                "最佳年": best_y,
                "最差年": worst_y,
                "交易日数": float(len(rets)),
            }
        )
    return pd.DataFrame(rows).set_index("名称")


def rolling_cagr(returns: pd.Series, window_years: float = 3.0, periods_per_year: float = 252.0) -> pd.Series:
    window = int(window_years * periods_per_year)
    if len(returns) < window:
        return pd.Series(dtype=float)

    def _cagr_window(x: np.ndarray) -> float:
        wealth = np.prod(1.0 + x)
        if wealth <= 0:
            return np.nan
        return float(wealth ** (periods_per_year / len(x)) - 1.0)

    return returns.rolling(window).apply(_cagr_window, raw=True)


def period_returns(returns: pd.Series, periods_per_year: float = 252.0) -> pd.DataFrame:
    """Trailing window returns for common horizons."""
    horizons = {
        "1年": 1,
        "3年": 3,
        "5年": 5,
        "10年": 10,
        "15年": 15,
        "20年": 20,
        "全区间": None,
    }
    rows = []
    for label, years in horizons.items():
        if years is None:
            r = returns
        else:
            n = int(years * periods_per_year)
            if len(returns) < n:
                rows.append({"区间": label, "总收益": np.nan, "年化": np.nan, "样本是否充足": False})
                continue
            r = returns.iloc[-n:]
        rows.append(
            {
                "区间": label,
                "总收益": total_return(r),
                "年化": cagr(r, periods_per_year) if years else cagr(r, periods_per_year),
                "样本是否充足": True,
            }
        )
    return pd.DataFrame(rows)


def drawdown_series(returns: pd.Series) -> pd.Series:
    wealth = (1.0 + returns).cumprod()
    peak = wealth.cummax()
    return wealth / peak - 1.0


def yearly_returns(returns: pd.Series) -> pd.Series:
    if returns.empty:
        return pd.Series(dtype=float)
    return (1.0 + returns).groupby(returns.index.year).prod() - 1.0


def default_periods_per_year(index: pd.DatetimeIndex) -> float:
    if len(index) < 3:
        return 252.0
    # 粗略从中位日期间隔判断
    deltas = pd.Series(index).diff().dt.days.dropna()
    med = float(deltas.median()) if not deltas.empty else 1.0
    if med >= 20:
        return 12.0
    if med >= 5:
        return 52.0
    return annualize_factor("D")
