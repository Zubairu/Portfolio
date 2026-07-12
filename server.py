"""Flask server — avoids Streamlit SIGSEGV on Python 3.14."""

from __future__ import annotations

import faulthandler
import logging
import sys
import traceback
from pathlib import Path

from flask import Flask, jsonify, render_template, request

faulthandler.enable()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.attribution import (  # noqa: E402
    capm_regression,
    excess_return_series,
    narrative_from_capm,
    rolling_capm,
    wealth_decomposition,
)
from src.catalog import (  # noqa: E402
    ASSETS,
    ASSET_CLASSES,
    BENCHMARK_PRESETS,
    PORTFOLIO_PRESETS,
    assets_by_class,
)
from src.data import fetch_price_history, overlapping_start  # noqa: E402
from src.metrics import (  # noqa: E402
    drawdown_series,
    period_returns,
    rolling_cagr,
    summary_table,
    yearly_returns,
)
from src.portfolio import (  # noqa: E402
    align_series,
    holding_contributions,
    normalize_weights,
    weighted_portfolio_returns,
)

app = Flask(__name__)


def _series_payload(s, max_points: int = 800) -> dict:
    import pandas as pd

    if s is None or len(s) == 0:
        return {"dates": [], "values": []}
    step = max(len(s) // max_points, 1)
    ss = s.iloc[::step]
    if len(ss) == 0 or ss.index[-1] != s.index[-1]:
        ss = pd.concat([ss, s.iloc[[-1]]])
        ss = ss[~ss.index.duplicated(keep="last")]
    return {
        "dates": [str(i.date()) if hasattr(i, "date") else str(i) for i in ss.index],
        "values": [None if (v != v) else float(v) for v in ss.to_numpy()],
    }


def _df_records(df) -> list[dict]:
    if df is None or df.empty:
        return []
    out = df.reset_index()
    # stringify index name if present
    records = []
    for _, row in out.iterrows():
        rec = {}
        for k, v in row.items():
            if hasattr(v, "item"):
                try:
                    v = v.item()
                except Exception:
                    pass
            if isinstance(v, float):
                rec[str(k)] = None if v != v else v
            else:
                rec[str(k)] = v
        records.append(rec)
    return records


@app.get("/")
def index():
    assets = [
        {
            "ticker": a.ticker,
            "name": a.name,
            "asset_class": a.asset_class,
            "note": a.note,
        }
        for a in ASSETS.values()
    ]
    return render_template(
        "index.html",
        assets=assets,
        asset_classes=ASSET_CLASSES,
        assets_by_class={k: [{"ticker": a.ticker, "name": a.name} for a in v] for k, v in assets_by_class().items()},
        benchmark_presets=BENCHMARK_PRESETS,
        portfolio_presets={k: v for k, v in PORTFOLIO_PRESETS.items() if v},
    )


@app.get("/api/health")
def health():
    return jsonify({"ok": True})


@app.post("/api/analyze")
def analyze():
    try:
        body = request.get_json(force=True, silent=False) or {}
        port_w = normalize_weights({k: float(v) for k, v in (body.get("portfolio") or {}).items()})
        bench_w = normalize_weights({k: float(v) for k, v in (body.get("benchmark") or {}).items()})
        rebalance = body.get("rebalance") or "Y"
        use_max = bool(body.get("use_max", True))
        start = body.get("start")
        end = body.get("end")
        rolling_years = float(body.get("rolling_years") or 3.0)
        use_cache = bool(body.get("use_cache", True))

        if not port_w:
            return jsonify({"error": "请配置资产组合权重"}), 400
        if not bench_w:
            return jsonify({"error": "请配置基准权重"}), 400

        tickers = sorted(set(port_w) | set(bench_w))
        prices = fetch_price_history(
            tickers,
            start=None if use_max else start,
            end=end,
            use_cache=use_cache,
        )
        missing = [t for t in tickers if t not in prices.columns or prices[t].dropna().empty]
        if missing:
            return jsonify({"error": f"以下标的无数据：{', '.join(missing)}"}), 400

        ov_start = overlapping_start(prices, tickers)
        if ov_start is None:
            return jsonify({"error": "无法找到所有资产的重叠历史区间"}), 400

        if use_max:
            prices = prices.loc[prices.index >= ov_start]
        prices = prices.dropna(how="any")
        if len(prices) < 60:
            return jsonify({"error": f"重叠样本过短（{len(prices)} 日）"}), 400

        port_rets = weighted_portfolio_returns(prices, port_w, rebalance=rebalance)
        bench_rets = weighted_portfolio_returns(prices, bench_w, rebalance=rebalance)
        aligned = align_series(port_rets, bench_rets)
        if len(aligned) < 2 or len(aligned[0]) < 2:
            return jsonify({"error": "组合与基准收益无法对齐"}), 400
        port_rets, bench_rets = aligned
        port_rets.name = "组合"
        bench_rets.name = "基准"

        capm = capm_regression(port_rets, bench_rets)
        if "error" in capm:
            return jsonify({"error": str(capm["error"])}), 400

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

        yearly_p = yearly_returns(port_rets)
        yearly_b = yearly_returns(bench_rets)
        years = sorted(set(yearly_p.index) | set(yearly_b.index))

        # convert numpy types in capm for JSON
        capm_json = {}
        for k, v in capm.items():
            if hasattr(v, "item"):
                try:
                    v = v.item()
                except Exception:
                    pass
            if isinstance(v, float) and v != v:
                v = None
            capm_json[k] = v

        return jsonify(
            {
                "meta": {
                    "start": str(port_rets.index.min().date()),
                    "end": str(port_rets.index.max().date()),
                    "n_days": int(len(port_rets)),
                    "years": round(len(port_rets) / 252.0, 2),
                    "portfolio": port_w,
                    "benchmark": bench_w,
                },
                "capm": capm_json,
                "narrative": narrative_from_capm(capm),
                "series": {
                    "wealth_port": _series_payload(decomp["组合"]),
                    "wealth_bench": _series_payload(decomp["基准"]),
                    "wealth_mkt": _series_payload(decomp["市场驱动(β×基准)"]),
                    "relative": _series_payload(wealth_x),
                    "dd_port": _series_payload(drawdown_series(port_rets)),
                    "dd_bench": _series_payload(drawdown_series(bench_rets)),
                    "roll_cagr_port": _series_payload(rolling_cagr(port_rets, window_years=rolling_years).dropna()),
                    "roll_cagr_bench": _series_payload(rolling_cagr(bench_rets, window_years=rolling_years).dropna()),
                    "roll_alpha": _series_payload(roll["alpha_ann"]) if not roll.empty else {"dates": [], "values": []},
                    "roll_beta": _series_payload(roll["beta"]) if not roll.empty else {"dates": [], "values": []},
                },
                "yearly": {
                    "years": years,
                    "port": [float(yearly_p.get(y, float("nan"))) if y in yearly_p.index else None for y in years],
                    "bench": [float(yearly_b.get(y, float("nan"))) if y in yearly_b.index else None for y in years],
                },
                "summary": _df_records(summ),
                "contrib": _df_records(contrib),
                "periods": _df_records(merge),
                "attribution_bars": {
                    "labels": ["组合总收益", "基准总收益", "市场驱动(β×基准)", "选择/残差"],
                    "values": [
                        capm_json["portfolio_total_return"],
                        capm_json["benchmark_total_return"],
                        capm_json["market_driven_total_return"],
                        capm_json["selection_total_return"],
                    ],
                },
            }
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("analyze failed")
        return jsonify({"error": str(exc), "trace": traceback.format_exc()}), 500


def main() -> None:
    # 启动时补齐内置标的缓存（已有有效缓存则跳过）
    try:
        from src.data import catalog_tickers, preload_tickers

        logger.info("checking built-in market data cache…")
        results = preload_tickers(catalog_tickers(), force=False)
        missing = [k for k, v in results.items() if not (v.startswith("ok") or v.startswith("cached"))]
        if missing:
            logger.warning("preload incomplete: %s", ", ".join(missing))
        else:
            logger.info("all %d built-in tickers ready", len(results))
    except Exception:
        logger.exception("preload on startup failed (server still starts)")

    # threaded=False 更稳，避免部分原生库在多线程下 SIGSEGV
    app.run(host="127.0.0.1", port=8501, debug=False, threaded=False, use_reloader=False)


if __name__ == "__main__":
    main()
