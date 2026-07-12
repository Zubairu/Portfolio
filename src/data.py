"""Historical price download and caching via yfinance."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# 预下载数据默认保留 30 天，避免分析时反复打 Yahoo
DEFAULT_CACHE_AGE_HOURS = 24.0 * 30


def _cache_path(ticker: str) -> Path:
    safe = ticker.replace("^", "_").replace("=", "_").replace("/", "_")
    return CACHE_DIR / f"{safe}.csv"


def catalog_tickers() -> list[str]:
    """All built-in asset + preset tickers."""
    from src.catalog import ASSETS, BENCHMARK_PRESETS, PORTFOLIO_PRESETS

    tickers: set[str] = set(ASSETS.keys())
    for weights in BENCHMARK_PRESETS.values():
        tickers.update(weights.keys())
    for weights in PORTFOLIO_PRESETS.values():
        tickers.update(weights.keys())
    return sorted(tickers)


def preload_tickers(
    tickers: list[str] | None = None,
    force: bool = False,
    max_cache_age_hours: float = DEFAULT_CACHE_AGE_HOURS,
) -> dict[str, str]:
    """
    Pre-download and cache tickers. Returns {ticker: status}.
    status: ok / empty / error:...
    """
    targets = tickers if tickers is not None else catalog_tickers()
    results: dict[str, str] = {}
    for i, ticker in enumerate(targets, 1):
        try:
            if not force:
                path = _cache_path(ticker)
                if path.exists():
                    age_h = _file_age_hours(path)
                    if age_h <= max_cache_age_hours:
                        # 快速校验非空
                        s = _read_cache(path)
                        if not s.empty:
                            results[ticker] = f"cached({len(s)})"
                            logger.info("[%d/%d] %s skip (cache)", i, len(targets), ticker)
                            continue
            series = _download_ticker(ticker, retries=3)
            if series.empty:
                results[ticker] = "empty"
                logger.warning("[%d/%d] %s empty", i, len(targets), ticker)
            else:
                series.to_frame(name=ticker).to_csv(_cache_path(ticker))
                results[ticker] = f"ok({len(series)})"
                logger.info("[%d/%d] %s ok n=%d", i, len(targets), ticker, len(series))
            # 轻微限速，降低 Yahoo 限流
            time.sleep(0.35)
        except Exception as exc:  # noqa: BLE001
            results[ticker] = f"error:{exc}"
            logger.exception("[%d/%d] %s failed", i, len(targets), ticker)
    return results


def fetch_price_history(
    tickers: list[str],
    start: str | None = None,
    end: str | None = None,
    use_cache: bool = True,
    max_cache_age_hours: float = DEFAULT_CACHE_AGE_HOURS,
) -> pd.DataFrame:
    """Download adjusted close prices. Columns are tickers, index is date (tz-naive)."""
    if not tickers:
        return pd.DataFrame()

    unique = list(dict.fromkeys(tickers))
    frames: list[pd.Series] = []

    for ticker in unique:
        try:
            series = _load_ticker(
                ticker,
                use_cache=use_cache,
                max_cache_age_hours=max_cache_age_hours,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("failed to load %s: %s", ticker, exc)
            continue
        if series.empty:
            logger.warning("empty series for %s", ticker)
            continue
        frames.append(series.rename(ticker))

    if not frames:
        return pd.DataFrame()

    prices = pd.concat(frames, axis=1).sort_index()
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    if start:
        prices = prices.loc[prices.index >= pd.Timestamp(start)]
    if end:
        prices = prices.loc[prices.index <= pd.Timestamp(end)]

    prices = prices.dropna(how="all")
    return prices.astype(float)


def _file_age_hours(path: Path) -> float:
    return (pd.Timestamp.now() - pd.Timestamp(path.stat().st_mtime, unit="s")).total_seconds() / 3600


def _read_cache(path: Path) -> pd.Series:
    cached = pd.read_csv(path, index_col=0, parse_dates=True)
    if cached.empty:
        return pd.Series(dtype=float)
    col = cached.columns[0]
    s = cached[col].astype(float).dropna()
    s.index = pd.to_datetime(s.index).tz_localize(None)
    return s


def _load_ticker(
    ticker: str,
    use_cache: bool = True,
    max_cache_age_hours: float = DEFAULT_CACHE_AGE_HOURS,
) -> pd.Series:
    path = _cache_path(ticker)
    legacy = path.with_suffix(".parquet")

    if use_cache and path.exists():
        age_h = _file_age_hours(path)
        if age_h <= max_cache_age_hours:
            try:
                s = _read_cache(path)
                if not s.empty:
                    return s
            except Exception as exc:  # noqa: BLE001
                logger.warning("cache read failed %s: %s", path, exc)

    # 兼容旧 parquet
    if use_cache and legacy.exists():
        try:
            cached = pd.read_parquet(legacy)
            if isinstance(cached, pd.DataFrame):
                col = cached.columns[0]
                s = cached[col].dropna()
            else:
                s = cached.dropna()
            s = s.astype(float)
            s.index = pd.to_datetime(s.index).tz_localize(None)
            if not s.empty:
                s.to_frame(name=ticker).to_csv(path)
                return s
        except Exception as exc:  # noqa: BLE001
            logger.warning("legacy parquet read failed for %s: %s", ticker, exc)

    series = _download_ticker(ticker, retries=3)
    if not series.empty:
        series.to_frame(name=ticker).to_csv(path)
    return series


def _normalize_download_frame(data: pd.DataFrame) -> pd.DataFrame:
    if data is None or data.empty:
        return pd.DataFrame()
    if isinstance(data.columns, pd.MultiIndex):
        # yfinance 新版常返回 (Price, Ticker) 双层列
        level0 = data.columns.get_level_values(0)
        if "Close" in set(level0):
            data = data.copy()
            data.columns = level0
        else:
            data = data.copy()
            data.columns = data.columns.get_level_values(-1)
    return data


def _download_ticker(ticker: str, retries: int = 3) -> pd.Series:
    """
    Fetch full available history.
    使用 start= 而非 period=max：部分指数 period=max 会被 yfinance 误判 delisted。
    """
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            data = yf.download(
                ticker,
                start="1950-01-01",
                auto_adjust=True,
                progress=False,
                threads=False,
            )
            data = _normalize_download_frame(data)
            if data is None or data.empty:
                # 回退 period=max
                data = yf.download(
                    ticker,
                    period="max",
                    auto_adjust=True,
                    progress=False,
                    threads=False,
                )
                data = _normalize_download_frame(data)

            if data is None or data.empty:
                last_err = RuntimeError("empty download")
                time.sleep(0.8 * attempt)
                continue

            col = "Close" if "Close" in data.columns else data.columns[0]
            series = data[col].astype(float).dropna()
            # 若仍是 DataFrame（极端 MultiIndex 残留）
            if isinstance(series, pd.DataFrame):
                series = series.iloc[:, 0].astype(float).dropna()
            series.index = pd.to_datetime(series.index).tz_localize(None)
            series.name = ticker
            if series.empty:
                last_err = RuntimeError("empty close series")
                time.sleep(0.8 * attempt)
                continue
            return series
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            logger.warning("download %s attempt %d failed: %s", ticker, attempt, exc)
            time.sleep(0.8 * attempt)

    logger.warning("yfinance download failed for %s: %s", ticker, last_err)
    return pd.Series(dtype=float)


def overlapping_start(prices: pd.DataFrame, required: list[str]) -> pd.Timestamp | None:
    """Earliest date where all required tickers have non-null prices."""
    cols = [c for c in required if c in prices.columns]
    if not cols:
        return None
    sub = prices[cols].dropna(how="any")
    if sub.empty:
        return None
    return sub.index.min()


def annualize_factor(freq: str = "D") -> float:
    if freq.upper().startswith("M"):
        return 12.0
    if freq.upper().startswith("W"):
        return 52.0
    return 252.0
