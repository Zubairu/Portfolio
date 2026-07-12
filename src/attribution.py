"""Return attribution: market-driven vs selection excess."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.metrics import cagr, total_return, volatility
from src.portfolio import align_series, cumulative_wealth


def excess_return_series(portfolio: pd.Series, benchmark: pd.Series) -> pd.Series:
    aligned = align_series(portfolio, benchmark)
    if len(aligned) < 2 or len(aligned[0]) < 2:
        return pd.Series(dtype=float)
    p, b = aligned
    excess = p - b
    excess.name = "excess"
    return excess


def geometric_excess(portfolio: pd.Series, benchmark: pd.Series) -> float:
    """(1+Rp)/(1+Rb) - 1 over full sample."""
    aligned = align_series(portfolio, benchmark)
    if len(aligned) < 2 or len(aligned[0]) < 2:
        return float("nan")
    p, b = aligned
    wp = float((1.0 + p).prod())
    wb = float((1.0 + b).prod())
    if wb == 0:
        return float("nan")
    return wp / wb - 1.0


def capm_regression(
    portfolio: pd.Series,
    benchmark: pd.Series,
    rf: pd.Series | None = None,
) -> dict[str, float | int | str]:
    """
    CAPM: (Rp - Rf) = alpha + beta * (Rb - Rf) + eps

    alpha is daily; we also report annualized alpha.
    Interpretation:
      - beta * market excess ≈ 市场趋势贡献
      - alpha ≈ 组合选择带来的超额（在 CAPM 意义下）
    """
    aligned = align_series(portfolio, benchmark)
    if len(aligned) < 2 or len(aligned[0]) < 30:
        n = len(aligned[0]) if aligned else 0
        return {"error": "样本不足，至少需要约 30 个交易日", "n": n}

    p, b = aligned
    if rf is not None and not rf.empty:
        frame = pd.concat([p, b, rf], axis=1, join="inner").dropna()
        if frame.shape[1] < 3 or len(frame) < 30:
            rp = p
            rb = b
            rf_used = 0.0
        else:
            rp = frame.iloc[:, 0] - frame.iloc[:, 2]
            rb = frame.iloc[:, 1] - frame.iloc[:, 2]
            rf_used = float(frame.iloc[:, 2].mean())
    else:
        rp, rb = p, b
        rf_used = 0.0

    x = sm.add_constant(rb.to_numpy())
    model = sm.OLS(rp.to_numpy(), x).fit()
    alpha_d = float(model.params[0])
    beta = float(model.params[1])
    alpha_ann = (1.0 + alpha_d) ** 252 - 1.0
    resid = model.resid
    tracking_error = float(np.std(resid, ddof=1) * np.sqrt(252))
    info_ratio = float(alpha_ann / tracking_error) if tracking_error > 0 else float("nan")

    # 期间收益拆分（算术近似 + 几何财富路径）
    mean_rb = float(rb.mean())
    mean_rp = float(rp.mean())
    market_component_daily = beta * mean_rb
    residual_daily = mean_rp - market_component_daily  # ≈ alpha + 非系统性

    p_full, b_full = p, b
    port_total = total_return(p_full)
    bench_total = total_return(b_full)
    years = len(p_full) / 252.0

    # 用 beta 缩放基准财富近似「市场驱动」路径
    # R_mkt_driven ≈ rf + beta*(Rb-rf)；此处 rf=0 时为 beta*Rb（逐日）
    mkt_driven_rets = beta * b_full
    mkt_total = total_return(mkt_driven_rets)
    selection_total = port_total - mkt_total  # 粗分：总收益 - 市场驱动

    return {
        "alpha_daily": alpha_d,
        "alpha_annualized": alpha_ann,
        "beta": beta,
        "r_squared": float(model.rsquared),
        "tracking_error_ann": tracking_error,
        "information_ratio": info_ratio,
        "n_obs": int(model.nobs),
        "t_alpha": float(model.tvalues[0]),
        "t_beta": float(model.tvalues[1]),
        "p_alpha": float(model.pvalues[0]),
        "p_beta": float(model.pvalues[1]),
        "portfolio_total_return": port_total,
        "benchmark_total_return": bench_total,
        "geometric_excess": geometric_excess(p_full, b_full),
        "market_driven_total_return": mkt_total,
        "selection_total_return": selection_total,
        "mean_daily_market_component": market_component_daily,
        "mean_daily_residual": residual_daily,
        "years": years,
        "rf_daily_mean": rf_used,
        "cagr_portfolio": cagr(p_full),
        "cagr_benchmark": cagr(b_full),
        "vol_portfolio": volatility(p_full),
        "vol_benchmark": volatility(b_full),
    }


def rolling_capm(
    portfolio: pd.Series,
    benchmark: pd.Series,
    window_years: float = 3.0,
    periods_per_year: float = 252.0,
    step: int = 5,
) -> pd.DataFrame:
    """
    Rolling CAPM with pure numpy (avoid thousands of statsmodels fits).
    `step`>1 降采样计算点，显著降低内存/CPU，曲线形态足够用于稳定性判断。
    """
    aligned = align_series(portfolio, benchmark)
    if len(aligned) < 2 or len(aligned[0]) < 2:
        return pd.DataFrame()
    p, b = aligned
    window = int(window_years * periods_per_year)
    if len(p) < window:
        return pd.DataFrame()

    y = np.asarray(p.to_numpy(), dtype=float)
    x = np.asarray(b.to_numpy(), dtype=float)
    n = len(y)
    step = max(int(step), 1)

    alphas: list[float] = []
    betas: list[float] = []
    r2s: list[float] = []
    idx: list[pd.Timestamp] = []

    for i in range(window - 1, n, step):
        yy = y[i - window + 1 : i + 1]
        xx = x[i - window + 1 : i + 1]
        # OLS: y = a + b x
        x_mean = xx.mean()
        y_mean = yy.mean()
        var_x = np.dot(xx - x_mean, xx - x_mean)
        if var_x <= 1e-18:
            continue
        cov_xy = np.dot(xx - x_mean, yy - y_mean)
        beta = cov_xy / var_x
        alpha_d = y_mean - beta * x_mean
        resid = yy - (alpha_d + beta * xx)
        ss_res = np.dot(resid, resid)
        ss_tot = np.dot(yy - y_mean, yy - y_mean)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-18 else 0.0
        alphas.append(float((1.0 + alpha_d) ** periods_per_year - 1.0))
        betas.append(float(beta))
        r2s.append(float(r2))
        idx.append(p.index[i])

    return pd.DataFrame({"alpha_ann": alphas, "beta": betas, "r2": r2s}, index=idx)


def wealth_decomposition(
    portfolio: pd.Series,
    benchmark: pd.Series,
    beta: float,
) -> pd.DataFrame:
    """
    Build wealth paths:
      - portfolio
      - benchmark
      - market-driven ≈ cumprod(1 + beta * Rb)
      - residual growth = portfolio / market-driven
    """
    aligned = align_series(portfolio, benchmark)
    if len(aligned) < 2 or len(aligned[0]) < 2:
        return pd.DataFrame()
    p, b = aligned
    mkt = beta * b
    mkt.name = "market_driven"
    df = pd.DataFrame(
        {
            "组合": cumulative_wealth(p),
            "基准": cumulative_wealth(b),
            "市场驱动(β×基准)": cumulative_wealth(mkt),
        }
    )
    df["选择/残差相对财富"] = df["组合"] / df["市场驱动(β×基准)"]
    return df


def narrative_from_capm(result: dict[str, float | int | str]) -> str:
    if "error" in result:
        return str(result["error"])

    beta = float(result["beta"])
    alpha = float(result["alpha_annualized"])
    r2 = float(result["r_squared"])
    geo_x = float(result["geometric_excess"])
    mkt = float(result["market_driven_total_return"])
    sel = float(result["selection_total_return"])
    years = float(result["years"])

    risk_vs_mkt = "高于" if beta > 1.05 else ("低于" if beta < 0.95 else "接近")
    alpha_sign = "正" if alpha > 0 else "负"
    alpha_sig = "（统计上较显著）" if float(result["p_alpha"]) < 0.05 else "（统计上不显著，需谨慎解读）"

    lines = [
        f"样本约 {years:.1f} 年。组合相对基准的几何超额收益为 {geo_x:.2%}。",
        f"CAPM β = {beta:.2f}，系统风险{risk_vs_mkt}基准；R² = {r2:.1%}，"
        f"说明收益波动中约有 {r2:.0%} 可由基准（市场趋势）解释。",
        f"年化 α = {alpha:.2%}，为{alpha_sign}{alpha_sig}。"
        f"在「总收益 ≈ 市场驱动 + 选择残差」的粗分下："
        f"市场驱动部分约 {mkt:.2%}，选择/残差部分约 {sel:.2%}。",
    ]
    if r2 >= 0.85 and abs(alpha) < 0.01:
        lines.append("结论倾向：收益主要来自市场总体趋势，组合选择未带来稳定超额。")
    elif r2 >= 0.5 and alpha > 0.02 and float(result["p_alpha"]) < 0.1:
        lines.append("结论倾向：在跟随市场的同时，组合选择可能贡献了可观超额（仍需考虑费用、换手与数据挖掘）。")
    elif r2 < 0.4:
        lines.append("结论倾向：组合与所选基准相关性偏低，超额/归因结果对基准选择敏感，建议更换更匹配的基准。")
    else:
        lines.append("结论倾向：市场趋势与组合结构均有影响，请结合滚动 α/β 与分阶段区间进一步确认稳定性。")
    return "\n".join(lines)
