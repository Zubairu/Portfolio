"""资产收益率对比分析工具 — Streamlit 入口。"""

from __future__ import annotations

import faulthandler
import logging
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

faulthandler.enable()
logging.basicConfig(level=logging.INFO)

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.attribution import (
    capm_regression,
    excess_return_series,
    narrative_from_capm,
    rolling_capm,
    wealth_decomposition,
)
from src.catalog import (
    ASSETS,
    ASSET_CLASSES,
    BENCHMARK_PRESETS,
    PORTFOLIO_PRESETS,
    assets_by_class,
)
from src.data import fetch_price_history, overlapping_start
from src.metrics import (
    drawdown_series,
    period_returns,
    rolling_cagr,
    summary_table,
    yearly_returns,
)
from src.portfolio import (
    align_series,
    holding_contributions,
    normalize_weights,
    weighted_portfolio_returns,
)

st.set_page_config(
    page_title="资产收益归因分析",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

PLOT_CFG = {"displayModeBar": False, "responsive": True}
MAX_PLOT_POINTS = 600


def PCT(x: object) -> str:
    try:
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return "—"
        return f"{float(x):.2%}"
    except (TypeError, ValueError):
        return "—"


def _init_state() -> None:
    if "portfolio_weights" not in st.session_state:
        st.session_state.portfolio_weights = dict(PORTFOLIO_PRESETS["全天候简化版"])
    if "bench_weights" not in st.session_state:
        st.session_state.bench_weights = dict(BENCHMARK_PRESETS["标普500 (SPY)"])
    if "custom_tickers" not in st.session_state:
        st.session_state.custom_tickers = ""


def _downsample_df(df: pd.DataFrame, max_points: int = MAX_PLOT_POINTS) -> pd.DataFrame:
    if df is None or df.empty or len(df) <= max_points:
        return df
    step = max(len(df) // max_points, 1)
    out = df.iloc[::step].copy()
    if out.index[-1] != df.index[-1]:
        out = pd.concat([out, df.iloc[[-1]]])
    return out


def _downsample_series(s: pd.Series, max_points: int = MAX_PLOT_POINTS) -> pd.Series:
    if s is None or s.empty or len(s) <= max_points:
        return s
    step = max(len(s) // max_points, 1)
    out = s.iloc[::step]
    if out.index[-1] != s.index[-1]:
        out = pd.concat([out, s.iloc[[-1]]])
    return out


def _x_dates(index: pd.Index) -> list[str]:
    return [pd.Timestamp(t).strftime("%Y-%m-%d") for t in index]


def _show_df(df: pd.DataFrame) -> None:
    """Plain dataframe only — avoid pandas Styler (已知可触发原生层崩溃)."""
    st.dataframe(df, width="stretch", hide_index=False)


def sidebar_controls() -> dict:
    st.sidebar.title("分析设置")
    st.sidebar.caption("长周期对照：基准 vs 自定义组合，拆分市场趋势与选择超额。")

    st.sidebar.subheader("1. 收益基准")
    bench_name = st.sidebar.selectbox("基准模板", list(BENCHMARK_PRESETS.keys()))
    if st.sidebar.button("载入基准模板", width="stretch"):
        st.session_state.bench_weights = dict(BENCHMARK_PRESETS[bench_name])

    st.sidebar.markdown("**基准权重**（自动归一化）")
    bench_edit = _weight_editor("bench", st.session_state.bench_weights)
    st.session_state.bench_weights = bench_edit

    st.sidebar.subheader("2. 资产组合")
    port_name = st.sidebar.selectbox("组合预设", list(PORTFOLIO_PRESETS.keys()))
    if st.sidebar.button("载入组合预设", width="stretch"):
        st.session_state.portfolio_weights = dict(PORTFOLIO_PRESETS[port_name])

    st.sidebar.markdown("**从资产库添加**")
    by_class = assets_by_class()
    cls = st.sidebar.selectbox("资产类别", ASSET_CLASSES)
    options = by_class.get(cls, [])
    labels = [f"{a.ticker} — {a.name}" for a in options]
    pick = st.sidebar.selectbox("资产", labels) if labels else None
    w_add = st.sidebar.number_input("添加权重（%）", min_value=0.0, max_value=100.0, value=10.0, step=1.0)
    if st.sidebar.button("加入组合", width="stretch") and pick:
        ticker = pick.split(" — ")[0]
        st.session_state.portfolio_weights[ticker] = (
            st.session_state.portfolio_weights.get(ticker, 0.0) + w_add / 100.0
        )

    custom = st.sidebar.text_input(
        "自定义 Ticker（逗号分隔）",
        value=st.session_state.custom_tickers,
        help="任意 Yahoo Finance 代码，如 AAPL, BTC-USD, EEM",
    )
    st.session_state.custom_tickers = custom
    if st.sidebar.button("添加自定义 Ticker", width="stretch") and custom.strip():
        for t in [x.strip().upper() for x in custom.split(",") if x.strip()]:
            st.session_state.portfolio_weights.setdefault(t, 0.05)

    st.sidebar.markdown("**组合权重**（自动归一化）")
    port_edit = _weight_editor("port", st.session_state.portfolio_weights)
    st.session_state.portfolio_weights = port_edit

    if st.sidebar.button("清空组合", width="stretch"):
        st.session_state.portfolio_weights = {}

    st.sidebar.subheader("3. 回测参数")
    rebalance = st.sidebar.selectbox(
        "再平衡",
        options=["none", "Y", "M", "D"],
        format_func=lambda x: {
            "none": "买入持有（权重漂移）",
            "Y": "每年再平衡",
            "M": "每月再平衡",
            "D": "每日再平衡（理论）",
        }[x],
        index=1,
    )
    use_max = st.sidebar.checkbox("使用最大重叠历史（推荐长周期）", value=True)
    col_a, col_b = st.sidebar.columns(2)
    start = col_a.date_input("开始", value=pd.Timestamp("2005-01-01").date(), disabled=use_max)
    end = col_b.date_input("结束", value=pd.Timestamp.today().date(), disabled=use_max)
    rolling_years = st.sidebar.slider("滚动窗口（年）", 1.0, 10.0, 3.0, 0.5)
    use_cache = st.sidebar.checkbox("使用本地缓存", value=True)

    run = st.sidebar.button("运行分析", type="primary", width="stretch")

    return {
        "bench_weights": normalize_weights(st.session_state.bench_weights),
        "port_weights": normalize_weights(st.session_state.portfolio_weights),
        "rebalance": rebalance,
        "use_max": use_max,
        "start": None if use_max else str(start),
        "end": str(end),
        "rolling_years": rolling_years,
        "use_cache": use_cache,
        "run": run,
    }


def _weight_editor(prefix: str, weights: dict[str, float]) -> dict[str, float]:
    if not weights:
        st.sidebar.caption("（空）")
        return {}
    updated: dict[str, float] = {}
    total = sum(max(float(v), 0.0) for v in weights.values()) or 1.0
    for ticker, w in list(weights.items()):
        c1, c2 = st.sidebar.columns([3, 2])
        label = ASSETS[ticker].name if ticker in ASSETS else ticker
        c1.markdown(f"`{ticker}`  \n{label}")
        pct = c2.number_input(
            f"{prefix}_{ticker}",
            min_value=0.0,
            max_value=100.0,
            value=float(round(100.0 * float(w) / total, 2)),
            step=1.0,
            label_visibility="collapsed",
        )
        if pct > 0:
            updated[ticker] = pct / 100.0
    if updated:
        norm = normalize_weights(updated)
        st.sidebar.caption("归一化后：" + " · ".join(f"{k} {v:.1%}" for k, v in norm.items()))
    return updated


def _weights_table(weights: dict[str, float], title: str) -> None:
    if not weights:
        st.warning(f"{title} 为空")
        return
    rows = []
    for t, w in weights.items():
        meta = ASSETS.get(t)
        rows.append(
            {
                "Ticker": t,
                "名称": meta.name if meta else t,
                "类别": meta.asset_class if meta else "自定义",
                "权重": f"{w:.1%}",
                "说明": meta.note if meta else "",
            }
        )
    st.markdown(f"**{title}**")
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def plot_wealth(wealth_df: pd.DataFrame, title: str) -> go.Figure:
    df = _downsample_df(wealth_df)
    fig = go.Figure()
    x = _x_dates(df.index)
    for col in df.columns:
        y = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        fig.add_trace(go.Scatter(x=x, y=y, name=str(col), mode="lines"))
    fig.update_layout(
        title=title,
        yaxis_title="相对财富（起点=1）",
        yaxis_type="log",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        margin=dict(l=40, r=20, t=60, b=40),
        height=420,
    )
    return fig


def plot_drawdown(port: pd.Series, bench: pd.Series) -> go.Figure:
    dp = _downsample_series(drawdown_series(port))
    db = _downsample_series(drawdown_series(bench))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=_x_dates(dp.index), y=dp, name="组合回撤", fill="tozeroy"))
    fig.add_trace(go.Scatter(x=_x_dates(db.index), y=db, name="基准回撤"))
    fig.update_layout(
        title="回撤对比",
        yaxis_tickformat=".0%",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        height=360,
        margin=dict(l=40, r=20, t=60, b=40),
    )
    return fig


def plot_yearly(port: pd.Series, bench: pd.Series) -> go.Figure:
    yp = yearly_returns(port)
    yb = yearly_returns(bench)
    years = sorted(set(yp.index) | set(yb.index))
    fig = go.Figure()
    fig.add_trace(go.Bar(x=years, y=[float(yp.get(y, np.nan)) for y in years], name="组合"))
    fig.add_trace(go.Bar(x=years, y=[float(yb.get(y, np.nan)) for y in years], name="基准"))
    fig.update_layout(
        title="年度收益对比",
        barmode="group",
        yaxis_tickformat=".0%",
        height=380,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        margin=dict(l=40, r=20, t=60, b=40),
    )
    return fig


def plot_rolling_cagr(port: pd.Series, bench: pd.Series, years: float) -> go.Figure:
    rp = _downsample_series(rolling_cagr(port, window_years=years).dropna())
    rb = _downsample_series(rolling_cagr(bench, window_years=years).dropna())
    fig = go.Figure()
    if not rp.empty:
        fig.add_trace(go.Scatter(x=_x_dates(rp.index), y=rp, name="组合滚动年化", mode="lines"))
    if not rb.empty:
        fig.add_trace(go.Scatter(x=_x_dates(rb.index), y=rb, name="基准滚动年化", mode="lines"))
    fig.update_layout(
        title=f"滚动 {years:.1f} 年年化收益",
        yaxis_tickformat=".1%",
        height=360,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        margin=dict(l=40, r=20, t=60, b=40),
    )
    return fig


def plot_rolling_capm(roll: pd.DataFrame, years: float) -> go.Figure:
    r = _downsample_df(roll)
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        subplot_titles=("滚动 α（年化）", "滚动 β"),
        vertical_spacing=0.12,
    )
    x = _x_dates(r.index)
    fig.add_trace(go.Scatter(x=x, y=r["alpha_ann"], name="α", mode="lines"), row=1, col=1)
    fig.add_hline(y=0, line_dash="dot", row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=r["beta"], name="β", mode="lines"), row=2, col=1)
    fig.add_hline(y=1, line_dash="dot", row=2, col=1)
    fig.update_yaxes(tickformat=".1%", row=1, col=1)
    fig.update_layout(
        title=f"滚动 CAPM（窗口 {years:.1f} 年）— 超额是否稳定？",
        height=520,
        showlegend=False,
        margin=dict(l=40, r=20, t=60, b=40),
    )
    return fig


def plot_attribution_bars(result: dict) -> go.Figure:
    labels = ["组合总收益", "基准总收益", "市场驱动(β×基准)", "选择/残差"]
    values = [
        float(result["portfolio_total_return"]),
        float(result["benchmark_total_return"]),
        float(result["market_driven_total_return"]),
        float(result["selection_total_return"]),
    ]
    colors = ["#2563eb", "#64748b", "#0d9488", "#c026d3"]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker_color=colors,
            text=[PCT(v) for v in values],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="收益来源拆分（全样本）",
        yaxis_tickformat=".0%",
        height=380,
        margin=dict(l=40, r=20, t=60, b=40),
    )
    return fig


def _format_summary(summ: pd.DataFrame) -> pd.DataFrame:
    out = summ.copy()
    pct_cols = ["区间总收益", "年化收益 CAGR", "年化波动", "最大回撤", "最佳年", "最差年"]
    num_cols = ["Sharpe", "Sortino", "Calmar"]
    for c in pct_cols:
        if c in out.columns:
            out[c] = out[c].map(PCT)
    for c in num_cols:
        if c in out.columns:
            out[c] = out[c].map(lambda v: f"{v:.2f}" if pd.notna(v) else "—")
    if "交易日数" in out.columns:
        out["交易日数"] = out["交易日数"].map(lambda v: f"{v:.0f}" if pd.notna(v) else "—")
    return out


@st.cache_data(show_spinner=False, ttl=3600)
def _compute_bundle(
    port_items: tuple[tuple[str, float], ...],
    bench_items: tuple[tuple[str, float], ...],
    rebalance: str,
    use_max: bool,
    start: str | None,
    end: str | None,
    rolling_years: float,
    use_cache: bool,
) -> dict:
    """Heavy compute isolated & cached — reduces rerun crash surface."""
    port_w = dict(port_items)
    bench_w = dict(bench_items)
    tickers = sorted(set(port_w) | set(bench_w))
    prices = fetch_price_history(tickers, start=start, end=end, use_cache=use_cache)

    missing = [t for t in tickers if t not in prices.columns or prices[t].dropna().empty]
    if missing:
        return {"error": f"以下标的无数据：{', '.join(missing)}"}

    ov_start = overlapping_start(prices, tickers)
    if ov_start is None:
        return {"error": "无法找到所有资产的重叠历史区间。"}

    if use_max:
        prices = prices.loc[prices.index >= ov_start]
    prices = prices.dropna(how="any")
    if len(prices) < 60:
        return {"error": f"重叠样本过短（{len(prices)} 日），请减少资产或放宽区间。"}

    port_rets = weighted_portfolio_returns(prices, port_w, rebalance=rebalance)
    bench_rets = weighted_portfolio_returns(prices, bench_w, rebalance=rebalance)
    aligned = align_series(port_rets, bench_rets)
    if len(aligned) < 2 or len(aligned[0]) < 2:
        return {"error": "组合与基准收益无法对齐。"}
    port_rets, bench_rets = aligned
    port_rets = port_rets.astype(float)
    bench_rets = bench_rets.astype(float)
    port_rets.name = "组合"
    bench_rets.name = "基准"

    capm = capm_regression(port_rets, bench_rets)
    if "error" in capm:
        return {"error": str(capm["error"])}

    decomp = wealth_decomposition(port_rets, bench_rets, float(capm["beta"]))
    excess = excess_return_series(port_rets, bench_rets)
    wealth_x = (1.0 + excess).cumprod()
    summ = summary_table({"组合": port_rets, "基准": bench_rets})
    roll = rolling_capm(port_rets, bench_rets, window_years=rolling_years, step=5)
    contrib = holding_contributions(prices, port_w)
    pr = period_returns(port_rets)
    br = period_returns(bench_rets)
    merge = pr.merge(br, on="区间", suffixes=("_组合", "_基准"))
    merge["超额年化"] = merge["年化_组合"] - merge["年化_基准"]

    return {
        "port_rets": port_rets,
        "bench_rets": bench_rets,
        "capm": capm,
        "decomp": decomp,
        "wealth_x": wealth_x,
        "summ": summ,
        "roll": roll,
        "contrib": contrib,
        "period_merge": merge,
        "port_w": port_w,
        "bench_w": bench_w,
    }


def run_analysis(cfg: dict) -> None:
    port_w = cfg["port_weights"]
    bench_w = cfg["bench_weights"]
    if not port_w:
        st.error("请先配置资产组合权重。")
        return
    if not bench_w:
        st.error("请先配置基准权重。")
        return

    try:
        with st.spinner("计算中（拉取/读取行情 + 归因）…"):
            bundle = _compute_bundle(
                tuple(sorted(port_w.items())),
                tuple(sorted(bench_w.items())),
                cfg["rebalance"],
                cfg["use_max"],
                cfg["start"],
                cfg["end"],
                float(cfg["rolling_years"]),
                cfg["use_cache"],
            )
    except Exception as exc:  # noqa: BLE001
        st.error(f"计算失败：{exc}")
        st.code(traceback.format_exc())
        return

    if "error" in bundle:
        st.error(bundle["error"])
        return

    port_rets = bundle["port_rets"]
    bench_rets = bundle["bench_rets"]
    capm = bundle["capm"]

    st.success(
        f"分析区间：**{port_rets.index.min().date()} → {port_rets.index.max().date()}**"
        f"（{len(port_rets)} 个交易日，约 {len(port_rets)/252:.1f} 年）"
    )

    c1, c2 = st.columns(2)
    with c1:
        _weights_table(bundle["port_w"], "资产组合")
    with c2:
        _weights_table(bundle["bench_w"], "收益基准")

    st.subheader("收益来源识别")
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("组合 CAGR", PCT(capm["cagr_portfolio"]))
    k2.metric("基准 CAGR", PCT(capm["cagr_benchmark"]))
    k3.metric("几何超额", PCT(capm["geometric_excess"]))
    k4.metric("年化 α", PCT(capm["alpha_annualized"]))
    k5.metric("β", f"{float(capm['beta']):.2f}")
    k6.metric("R²", f"{float(capm['r_squared']):.1%}")

    st.info(narrative_from_capm(capm))

    left, right = st.columns(2)
    with left:
        st.plotly_chart(plot_attribution_bars(capm), width="stretch", config=PLOT_CFG)
    with right:
        attr_df = pd.DataFrame(
            {
                "指标": [
                    "α 年化",
                    "β",
                    "R²",
                    "跟踪误差（年化）",
                    "信息比率 IR",
                    "α t 统计量",
                    "α p 值",
                    "市场驱动总收益",
                    "选择/残差总收益",
                    "组合波动",
                    "基准波动",
                ],
                "数值": [
                    PCT(capm["alpha_annualized"]),
                    f"{float(capm['beta']):.3f}",
                    f"{float(capm['r_squared']):.1%}",
                    PCT(capm["tracking_error_ann"]),
                    f"{float(capm['information_ratio']):.2f}"
                    if pd.notna(capm["information_ratio"])
                    else "—",
                    f"{float(capm['t_alpha']):.2f}",
                    f"{float(capm['p_alpha']):.3f}",
                    PCT(capm["market_driven_total_return"]),
                    PCT(capm["selection_total_return"]),
                    PCT(capm["vol_portfolio"]),
                    PCT(capm["vol_benchmark"]),
                ],
            }
        )
        st.dataframe(attr_df, width="stretch", hide_index=True)

    st.subheader("长期财富路径")
    decomp = bundle["decomp"]
    st.plotly_chart(
        plot_wealth(decomp[["组合", "基准", "市场驱动(β×基准)"]], "组合 vs 基准 vs 市场驱动成分（对数坐标）"),
        width="stretch",
        config=PLOT_CFG,
    )
    st.caption(
        "「市场驱动」= 逐日 β×基准收益再复利；组合相对其的偏离可视作选择/残差贡献（非完美因果分解）。"
    )

    wealth_x = _downsample_series(bundle["wealth_x"])
    fig_x = go.Figure()
    fig_x.add_trace(
        go.Scatter(
            x=_x_dates(wealth_x.index),
            y=wealth_x,
            name="累计相对强度",
            mode="lines",
            line=dict(color="#c026d3"),
        )
    )
    fig_x.add_hline(y=1.0, line_dash="dot")
    fig_x.update_layout(
        title="累计相对强度（逐日超额复利，>1 表示累计跑赢基准）",
        height=360,
        margin=dict(l=40, r=20, t=60, b=40),
    )
    st.plotly_chart(fig_x, width="stretch", config=PLOT_CFG)

    st.subheader("风险与分阶段表现")
    _show_df(_format_summary(bundle["summ"]))

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(plot_drawdown(port_rets, bench_rets), width="stretch", config=PLOT_CFG)
    with c4:
        st.plotly_chart(plot_yearly(port_rets, bench_rets), width="stretch", config=PLOT_CFG)

    st.plotly_chart(
        plot_rolling_cagr(port_rets, bench_rets, cfg["rolling_years"]),
        width="stretch",
        config=PLOT_CFG,
    )

    st.subheader("超额收益稳定性（滚动 CAPM）")
    roll = bundle["roll"]
    if roll is None or roll.empty:
        st.warning("样本不足以计算滚动 CAPM，请缩短滚动窗口或拉长历史。")
    else:
        st.plotly_chart(plot_rolling_capm(roll, cfg["rolling_years"]), width="stretch", config=PLOT_CFG)
        st.caption("若滚动 α 围绕 0 大幅摆动，所谓「超额」更可能是阶段性运气而非稳定选资产能力。")

    st.subheader("组合内收益贡献（买入持有近似）")
    contrib = bundle["contrib"]
    if contrib is not None and not contrib.empty:
        show = contrib.copy()
        for col, fmt in [
            ("权重", "{:.1%}"),
            ("期间总收益", "{:.2%}"),
            ("加权收益贡献", "{:.2%}"),
            ("贡献占比", "{:.1%}"),
        ]:
            if col in show.columns:
                show[col] = show[col].map(lambda v, f=fmt: f.format(v) if pd.notna(v) else "—")
        st.dataframe(show, width="stretch")

    st.subheader("分期限收益（滚动至样本末端）")
    merge = bundle["period_merge"].copy()
    for col in ["总收益_组合", "年化_组合", "总收益_基准", "年化_基准", "超额年化"]:
        if col in merge.columns:
            merge[col] = merge[col].map(PCT)
    st.dataframe(merge, width="stretch", hide_index=True)

    with st.expander("数据与方法说明"):
        st.markdown(
            """
**数据**
- 来源：Yahoo Finance（`yfinance`），收盘价 `auto_adjust=True`（ETF 近似含分红再投资）。
- 指数（`^GSPC` / `^IXIC` 等）多为价格收益，与 ETF 总回报不完全同口径。
- 实际可用历史取决于**组合与基准所有成分的重叠区间**。

**归因框架（CAPM）**
- \\(R_p = \\alpha + \\beta R_b + \\varepsilon\\)
- **β×基准**：与所选基准共变 → 市场/基准趋势
- **α**：回归截距（年化）→ 选择超额
- **R²**：收益波动中可由基准解释的比例

**局限**
- 单因子模型；无交易成本/税/管理费；历史 α 不代表未来。
            """
        )


def main() -> None:
    _init_state()
    st.title("资产收益率对比分析")
    st.markdown(
        "以标普 / 纳指 / 混合指数为基准，构建自定义组合（美股·债券·贵金属等），"
        "在最长可达数十年的样本上，识别收益来自**市场总体趋势**还是**组合选择超额**。"
    )

    cfg = sidebar_controls()

    if not cfg["run"] and "last_cfg" not in st.session_state:
        st.markdown("### 使用步骤")
        st.markdown(
            """
1. 左侧选择**基准模板**（如标普500、纳指、60/40、股债金）
2. 载入或编辑**资产组合**权重，可从资产库添加或输入自定义 Ticker
3. 选择再平衡方式；长周期建议勾选「最大重叠历史」
4. 点击 **运行分析**
            """
        )
        st.markdown("### 预设一览")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**基准**")
            for name, w in BENCHMARK_PRESETS.items():
                st.caption(f"{name}: " + ", ".join(f"{k} {v:.0%}" for k, v in w.items()))
        with c2:
            st.markdown("**示例组合**")
            for name, w in PORTFOLIO_PRESETS.items():
                if not w:
                    continue
                st.caption(f"{name}: " + ", ".join(f"{k} {v:.0%}" for k, v in w.items()))
        return

    if cfg["run"]:
        st.session_state["last_cfg"] = cfg
    cfg_use = st.session_state.get("last_cfg", cfg)
    try:
        run_analysis(cfg_use)
    except Exception as exc:  # noqa: BLE001
        st.error(f"界面渲染失败：{exc}")
        st.code(traceback.format_exc())


if __name__ == "__main__":
    main()
