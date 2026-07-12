"""Predefined assets, asset classes, and benchmark templates."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AssetDef:
    ticker: str
    name: str
    asset_class: str
    note: str = ""


# 资产库：优先用有分红再投资调整的 ETF；指数用于更长历史对照
ASSETS: dict[str, AssetDef] = {
    # 美股宽基 / 成长
    "SPY": AssetDef("SPY", "标普500 ETF", "美股", "1993+，含分红再投资近似"),
    "VOO": AssetDef("VOO", "标普500 ETF (Vanguard)", "美股", "2010+"),
    "QQQ": AssetDef("QQQ", "纳斯达克100 ETF", "美股", "1999+"),
    "VTI": AssetDef("VTI", "全美股市 ETF", "美股", "2001+"),
    "IWM": AssetDef("IWM", "罗素2000 小盘", "美股", "2000+"),
    "DIA": AssetDef("DIA", "道琼斯 ETF", "美股", "1998+"),
    # 指数（更长价格序列，不含完整分红再投资）
    "^GSPC": AssetDef("^GSPC", "标普500 指数", "美股指数", "1950+，价格收益为主"),
    "^IXIC": AssetDef("^IXIC", "纳斯达克综指", "美股指数", "1971+，价格收益为主"),
    "^DJI": AssetDef("^DJI", "道琼斯工业指数", "美股指数", "约1985+"),
    # 国际
    "EFA": AssetDef("EFA", "发达市场 ex-US", "国际股票", "2001+"),
    "VWO": AssetDef("VWO", "新兴市场", "国际股票", "2005+"),
    "VXUS": AssetDef("VXUS", "全球 ex-US", "国际股票", "2011+"),
    # 债券
    "BND": AssetDef("BND", "美国综合债券", "债券", "2007+"),
    "AGG": AssetDef("AGG", "美国综合债券 (iShares)", "债券", "2003+"),
    "TLT": AssetDef("TLT", "20年+ 美债", "债券", "2002+，利率敏感"),
    "IEF": AssetDef("IEF", "7-10年 美债", "债券", "2002+"),
    "SHY": AssetDef("SHY", "1-3年 短债", "债券", "2002+"),
    "TIP": AssetDef("TIP", "TIPS 抗通胀债", "债券", "2003+"),
    "LQD": AssetDef("LQD", "投资级公司债", "债券", "2002+"),
    "HYG": AssetDef("HYG", "高收益债", "债券", "2007+"),
    # 贵金属 / 商品
    "GLD": AssetDef("GLD", "黄金 ETF", "贵金属", "2004+"),
    "IAU": AssetDef("IAU", "黄金 ETF (低费率)", "贵金属", "2005+"),
    "SLV": AssetDef("SLV", "白银 ETF", "贵金属", "2006+"),
    "GC=F": AssetDef("GC=F", "黄金期货连续", "贵金属", "更长历史，非现货持有收益"),
    "SI=F": AssetDef("SI=F", "白银期货连续", "贵金属", "更长历史，非现货持有收益"),
    "DBC": AssetDef("DBC", "大宗商品综合", "商品", "2006+"),
    # 另类 / 现金近似
    "VNQ": AssetDef("VNQ", "美国 REIT", "房地产", "2004+"),
    "BIL": AssetDef("BIL", "1-3月 T-Bill", "现金", "2007+，近似无风险"),
    "^IRX": AssetDef("^IRX", "13周国债收益率", "现金", "年化收益率序列，非价格"),
}

ASSET_CLASSES: list[str] = sorted({a.asset_class for a in ASSETS.values()})

# 基准模板：权重之和应为 1.0
BENCHMARK_PRESETS: dict[str, dict[str, float]] = {
    "标普500 (SPY)": {"SPY": 1.0},
    "纳指100 (QQQ)": {"QQQ": 1.0},
    "标普500 指数 (^GSPC)": {"^GSPC": 1.0},
    "纳斯达克综指 (^IXIC)": {"^IXIC": 1.0},
    "60/40 股债 (SPY/BND)": {"SPY": 0.60, "BND": 0.40},
    "经典 60/40 (SPY/AGG)": {"SPY": 0.60, "AGG": 0.40},
    "股债金 50/30/20": {"SPY": 0.50, "BND": 0.30, "GLD": 0.20},
    "全能均衡 40/30/20/10": {"SPY": 0.40, "QQQ": 0.10, "BND": 0.30, "GLD": 0.20},
    "长期指数混合 (价差对照)": {"^GSPC": 0.60, "^IXIC": 0.40},
}

# 示例组合
PORTFOLIO_PRESETS: dict[str, dict[str, float]] = {
    "全天候简化版": {"SPY": 0.30, "TLT": 0.40, "IEF": 0.15, "GLD": 0.15},
    "成长偏股": {"QQQ": 0.50, "SPY": 0.30, "GLD": 0.10, "BND": 0.10},
    "防守股债金": {"SPY": 0.35, "AGG": 0.40, "GLD": 0.25},
    "美股+黄金": {"VTI": 0.70, "GLD": 0.30},
    "空组合（自定义）": {},
}


def assets_by_class() -> dict[str, list[AssetDef]]:
    grouped: dict[str, list[AssetDef]] = {}
    for asset in ASSETS.values():
        grouped.setdefault(asset.asset_class, []).append(asset)
    for items in grouped.values():
        items.sort(key=lambda a: a.ticker)
    return grouped
