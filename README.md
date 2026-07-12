# 资产收益率对比分析工具

长周期（十年～数十年）视角下，对比**自定义资产组合**与**市场基准**（标普 / 纳指 / 股债混合等），并用 CAPM 框架拆分：

- **市场趋势贡献**（β × 基准）
- **组合选择超额**（α / 残差）

## 功能

- 基准模板：标普500、纳指100、指数长历史、60/40、股债金等
- 组合构建：美股 / 债券 / 贵金属 / 商品 / REIT / 自定义 Yahoo Ticker
- 再平衡：买入持有、年/月/日再平衡
- 指标：CAGR、波动、Sharpe/Sortino、最大回撤、分年收益、滚动年化
- 归因：α、β、R²、信息比率、市场驱动 vs 选择残差、滚动 CAPM
- 持仓贡献与分期限（1Y–20Y）对照

## 快速开始

```bash
cd /Users/fan/workspace/Portfolio
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python server.py
```

浏览器打开：**http://127.0.0.1:8501**

> 说明：早期 Streamlit 版在 Python 3.14 上会 SIGSEGV，已改为 Flask + Chart.js。

### 预下载内置行情（推荐）

内置 29 个基准/资产库标的会在 `python server.py` 启动时自动补齐缓存；也可手动：

```bash
python scripts/preload_catalog.py        # 跳过仍有效的缓存
python scripts/preload_catalog.py --force  # 强制全部重下
```

缓存目录：`data/cache/*.csv`（默认 30 天有效）。

## 项目结构

```
server.py           # Flask 入口（推荐）
templates/          # 前端页面
app.py              # 旧 Streamlit UI（Python 3.14 上不稳定）
src/catalog.py      # 资产库与预设
src/data.py         # yfinance 拉取与本地缓存
src/portfolio.py    # 组合收益构造
src/metrics.py      # 绩效指标
src/attribution.py  # CAPM 归因与叙事解读
data/cache/         # 行情缓存（自动生成）
```

## 方法简述

\[
R_p = \alpha + \beta R_b + \varepsilon
\]

| 分量 | 含义 |
|------|------|
| β × 基准 | 与所选基准共变 → 市场/基准趋势 |
| α | 回归截距（可年化）→ 选择超额 |
| R² | 波动中可由基准解释的比例 |

## 数据注意

- 数据源为 Yahoo Finance，免费且无需 API Key；偶发限流时重试或依赖本地缓存。
- ETF（如 SPY、BND、GLD）使用复权价，近似总回报；指数（`^GSPC` 等）多为价格序列。
- **有效样本长度 = 组合与基准全部成分的重叠历史**。要做 30–50 年分析，请用 `^GSPC` / `^IXIC` / `GC=F` 等长序列，并控制成分数量。

## 局限

- 单因子模型，未覆盖行业、久期、信用、汇率等风险因子。
- 不含交易摩擦、税费与管理费。
- 历史 α 不构成未来收益承诺。
