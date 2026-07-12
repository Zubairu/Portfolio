#!/usr/bin/env python3
"""预下载内置资产库与基准/组合预设中的全部标的。"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import catalog_tickers, preload_tickers  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def main() -> int:
    force = "--force" in sys.argv
    tickers = catalog_tickers()
    print(f"预下载 {len(tickers)} 个标的（force={force}）…")
    results = preload_tickers(tickers, force=force)
    ok = sum(1 for v in results.values() if v.startswith("ok") or v.startswith("cached"))
    empty = [k for k, v in results.items() if v == "empty"]
    err = [k for k, v in results.items() if v.startswith("error")]
    print("\n=== 结果 ===")
    for k, v in sorted(results.items()):
        print(f"  {k:8s}  {v}")
    print(f"\n成功/缓存: {ok}/{len(results)}")
    if empty:
        print("空数据:", ", ".join(empty))
    if err:
        print("失败:", ", ".join(err))
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
