<div align="right">

[English](README.md) | **中文**

</div>

<div align="center">

<img src="assets/icon.png" width="128" alt="ai-dataset-radar icon">
<br/>

<h1>AI Dataset Radar</h1>

<h3>面向 AI 训练数据生态的多源竞争情报引擎</h3>

<p><strong>多源异步竞争情报引擎 — 增量水位线扫描 · 异常检测告警 · 三维交叉分析 · Agent 原生</strong></p>

[![PyPI](https://img.shields.io/pypi/v/ai-dataset-radar?color=blue)](https://pypi.org/project/ai-dataset-radar/)
[![Downloads](https://img.shields.io/pypi/dm/ai-dataset-radar)](https://pypi.org/project/ai-dataset-radar/)
[![CI](https://github.com/liuxiaotong/ai-dataset-radar/actions/workflows/check.yml/badge.svg)](https://github.com/liuxiaotong/ai-dataset-radar/actions/workflows/check.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
<br/>
[![Tests](https://img.shields.io/badge/tests-999_passed-brightgreen.svg)](#开发)
[![MCP Tools](https://img.shields.io/badge/MCP_Tools-19-purple.svg)](#mcp-服务器)
[![Data Sources](https://img.shields.io/badge/Data_Sources-6-orange.svg)](#数据源)
[![Skills](https://img.shields.io/badge/Skills-7-red.svg)](#claude-code-技能)
[![REST Endpoints](https://img.shields.io/badge/REST_Endpoints-19-blue.svg)](#rest-api-与仪表盘)
[![Monitored Targets](https://img.shields.io/badge/Monitored_Targets-319+-teal.svg)](#1-多源异步采集引擎)

[摘要](#摘要) · [问题陈述](#问题陈述) · [形式化框架](#形式化框架) · [系统架构](#系统架构) · [核心创新](#核心创新) · [快速开始](#快速开始) · [CLI 参考](#cli-参考) · [REST API 与仪表盘](#rest-api-与仪表盘) · [MCP 服务器](#mcp-服务器) · [Claude Code 技能](#claude-code-技能) · [数据源](#数据源) · [生态系统](#生态系统) · [参考文献](#参考文献)

</div>

---

## 摘要

AI 训练数据的竞争情报长期面临**信息不对称**、**源碎片化**和**被动式监控**三重瓶颈。AI Dataset Radar 提出一种多源异步竞争情报引擎：通过 **aiohttp 全链路并发采集**覆盖 6 大活跃数据源共 319+ 监控目标（95 个 HF 组织 / 51 个 GitHub 组织 / 71 个博客 / 7 大公开评测源：76 条基准曲线 + 5 个前沿静态源 / 20 家公开招聘板与海外专家平台 / 论文 arXiv + HF Papers），通过**组织级水位线增量扫描**将 API 调用量从 $O(N)$ 降至 $O(\Delta N)$，通过 **7 条基于规则的异常检测**跨 4 类别实现从被动查看到主动告警的闭环。

系统构建「**采集 -> 分析 -> 交叉关联 -> 异常检测 -> 告警分发**」的自动化情报管线，提供竞品矩阵、数据集谱系、组织关系图谱三维交叉分析能力，并以 Agent 原生方式暴露 MCP 19 工具 + REST 19 端点 + Skills 7 命令的完整接口层。

> **AI Dataset Radar** 实现了一个多源异步竞争情报引擎，覆盖 95 个 HuggingFace 组织、51 个 GitHub 组织、71 个博客、7 大公开评测源（76 条基准曲线 + 5 个前沿静态源）、20 家公开招聘板与海外专家平台，以及 arXiv + HF Papers 论文源。系统特色包括组织级水位线增量扫描（将 API 调用量从 $O(N)$ 降至 $O(\Delta N)$）、4 类别 7 条规则的异常检测告警，以及三维交叉分析（竞品矩阵、数据集谱系、组织关系图谱）。对外暴露 19 个 MCP 工具、19 个 REST 端点和 7 个 Claude Code Skills，实现 Agent 原生集成。

---

## 问题陈述

竞争情报（Competitive Intelligence, CI）在 AI 训练数据领域面临独特的工程挑战——数据发布高度分散、更新频率不可预测、跨源关联关系隐含在元数据中。传统方法以人工浏览 + 关键词订阅为主，无法应对指数增长的监控规模：

| 根本性问题 | 形式化定义 | 传统方法的局限 | Radar 的方法 |
|:---|:---|:---|:---|
| **信息不对称** | 竞争对手的数据发布分散于 HF / GitHub / 博客 / 论文 / 评测曲线 / 公开招聘板，无单一视图 | RSS 订阅覆盖率 < 30%，手动浏览效率 $O(n)$ | 6 大活跃源 319+ 目标统一采集，aiohttp 全链路并发 |
| **源碎片化** | 同一组织在不同平台发布不同粒度的信息，缺乏交叉关联 | 各平台独立监控，组织-数据集-论文关系断裂 | 竞品矩阵 + 数据集谱系 + 组织关系图谱三维交叉分析 |
| **被动式监控** | 依赖人工定期检查，异常变化（数据源零产出、数量骤降、组织静默、爆发增长与新增/移除变化）无法及时感知 | 日报/周报模式，延迟 1-7 天 | 7 条基于规则的异常检测 × 4 类别，Email + Webhook 自动推送 |
| **增量效率** | 全量扫描 API 配额消耗与总数据量成正比，无法提升至小时级频率 | 每次全量拉取，调用量 $\propto N$ | 组织级水位线增量扫描，调用量 $\propto \Delta N$ |

> Radar 不是又一个 RSS 聚合器。它是面向 AI 训练数据生态的**主动式竞争情报系统**——多源采集、增量追踪、异常告警、Agent 原生集成，将「信息搜集」变为「情报输出」。

---

## 形式化框架

### 多源情报融合

情报采集形式化为多源融合模型。设 $S$ 为数据源集合，每个源 $s \in S$ 在时间窗口 $[t - \Delta t, t]$ 内产出数据集合 $D_s$，全局情报视图为：

$$I(t) = \bigcup_{s \in S} f_s(t, \Delta t)$$

其中 $f_s: \mathbb{T} \times \mathbb{T} \to 2^{\mathcal{D}}$ 为源特定的采集函数，$\mathcal{D}$ 为结构化数据集元数据的全集。当前 $|S| = 6$，覆盖 $\sum_{s} |targets_s| = 319+$ 个活跃监控目标。

### 水位线驱动增量扫描

每个源 $s$ 的每个组织 $o$ 维护独立水位线 $W_{s,o}(t)$，表示该组织在该源上已知的最新时间戳：

$$W_{s,o}(t) = \max\left\{W_{s,o}(t-1),\ \max_{d \in D_{s,o}} \text{timestamp}(d)\right\}$$

增量扫描仅拉取水位线之后的数据：$D_{s,o}^{\Delta}(t) = \{d \in D_{s,o} \mid \text{timestamp}(d) > W_{s,o}(t-1)\}$。首次执行时 $W_{s,o}(0) = -\infty$，自动触发全量采集建立基线。API 调用量从 $O(|D|)$（全量）降至 $O(|D^{\Delta}|)$（增量），每个组织独立窗口避免慢源拖累快源。

### 基于规则的异常检测

`AlertManager`（`src/alerting.py`）针对每次扫描报告（并与上一期报告对比）执行 4 个类别、共 7 条可配置规则的异常检测：

| 类别 | 规则 | 级别 | 检测目标 |
|:---|:---|:---|:---|
| **零数据检测** | `zero_data` | `critical` | 任一数据源（datasets / GitHub / papers / blogs / Reddit）返回 0 条结果 |
| **阈值波动** | `threshold_dataset_drop` | `warning` | 数据集总数较上期下降达到或超过配置比例（默认 30%） |
| **阈值波动** | `threshold_org_silent` | `warning` | 上期活跃的组织在本期扫描中完全静默 |
| **趋势信号** | `trend_breakthrough` | `info` | 数据集下载量跨过突破阈值 |
| **趋势信号** | `trend_rapid_growth` | `info` | 数据集 7 天下载增幅达到或超过阈值（默认 200%） |
| **结构变更** | `change_new_org` | `info` | 较上期首次出现新活跃组织 |
| **结构变更** | `change_dataset_removed` | `warning` | 上期存在的数据集在本期扫描中缺失 |

指纹去重函数 `sha256(f"{rule}:{title}")[:16]` 在 `dedup_hours`（默认 24 小时）窗口内抑制重复告警。

---

## 系统架构

```mermaid
flowchart TD
    subgraph S[" 6 大活跃数据源 · 319+ 监控目标"]
        direction LR
        S1["HuggingFace<br/>95 orgs"] ~~~ S2["GitHub<br/>51 orgs"] ~~~ S3["博客<br/>71 sources"]
        S4["论文<br/>arXiv + HF"] ~~~ S5["评测基准曲线<br/>7 大公开源"] ~~~ S6["公开需求侧<br/>20 招聘板+专家平台"]
    end

    S --> T["采集器<br/>aiohttp 异步 · 组织级水位线"]
    T --> A["分析器<br/>分类 · 趋势 · 矩阵 · 谱系 · 组织图谱"]
    A --> D["异常检测<br/>7 规则 × 4 类别 · 指纹去重"]

    subgraph O[" 输出层"]
        direction LR
        O1["JSON 结构化数据"] ~~~ O2["Markdown 报告"] ~~~ O3["AI 洞察分析"]
    end

    D --> O

    subgraph I[" Agent 接口层"]
        direction LR
        I1["REST API<br/>19 端点"] ~~~ I2["MCP Server<br/>19 工具"] ~~~ I3["Skills<br/>7 命令"] ~~~ I4["仪表盘<br/>12 面板"]
    end

    O --> I

    style S fill:#1a1a2e,color:#e0e0e0,stroke:#444
    style T fill:#0969da,color:#fff,stroke:#0969da
    style A fill:#8b5cf6,color:#fff,stroke:#8b5cf6
    style D fill:#e5534b,color:#fff,stroke:#e5534b
    style O fill:#1a1a2e,color:#e0e0e0,stroke:#444
    style I fill:#2da44e,color:#fff,stroke:#2da44e
```

### 分层架构

| 层 | 模块 | 职责 |
|:---|:---|:---|
| **采集层** | Trackers · Watermark Manager | 6 大核心源异步采集，组织级水位线增量扫描，Playwright 动态渲染 |
| **分析层** | Classifiers · Trend Engine · Matrix Builder | 数据集分类、时序趋势计算、竞品矩阵构建 |
| **交叉分析层** | Lineage · Org Graph · Competitive Matrix | 数据集谱系追踪、组织关系图谱、三维交叉关联 |
| **检测层** | Anomaly Rules · Alert Engine | 7 条规则 × 4 类别异常检测，指纹去重，Email/Webhook 分发 |
| **持久层** | Time-Series Store · SQLite Snapshots | 批量 upsert + 作用域趋势计算，每日快照 |
| **接口层** | REST API · MCP Server · Skills · Dashboard | 19 + 19 + 7 Agent 接口 + 12 面板 Web 仪表盘 |
| **情报层** | AI Insights · DataRecipe Integration | LLM 分析报告生成，DataRecipe 逆向分析联动 |

---

## 核心创新

### 1. 多源异步采集引擎

AI 训练数据的情报来源高度分散——实验室在 HuggingFace 发模型、在 GitHub 发代码、在博客写解读、在公开榜单推进评测曲线，并在公开招聘板与专家平台折射先行需求。Radar 通过 aiohttp 全链路并发覆盖 6 大活跃数据源 319+ 监控目标：

| 来源 | 数量 | 覆盖范围 |
|:---|---:|:---|
| **HuggingFace** | 95 orgs | 81 个实验室 + 14 个供应商（去重 95 个 HF 组织，含机器人、欧洲、亚太） |
| **博客** | 71 源 | 实验室 + 研究者 + 独立博客 + 数据供应商 |
| **GitHub** | 51 orgs | AI 实验室 + 中国开源 + 机器人 + 数据供应商 |
| **论文** | 2 源 | arXiv (cs.CL/AI/LG/CV/RO) + HF Papers |
| **评测基准曲线** | 11 大公开源 | Epoch AI (CC BY 4.0) + SWE-bench + Every Eval Ever (CC BY 4.0) + ARC Prize + LiveBench 2.0 + Sierra τ-bench / τ-Voice v2 (MIT) + LMArena Agent + Terminal-Bench (Apache 2.0) + OSWorld-V2 (Apache 2.0) + KernelBench (MIT) + CyberGym (Apache 2.0) |
| **公开需求侧** | 20+ 源 | 20 家公开招聘板 + 海外公开专家标注平台（严格脱敏聚合） |

全异步架构，单次扫描可同时执行 500+ 并发请求，采集延迟由最慢源决定而非源数之和。Playwright 用于需要动态渲染的博客源。

> 供应商分类、X 账户明细、数据集分类体系见 [数据源文档](docs/data-sources.md)。输出 JSON Schema 见 [输出规范](docs/schema.md)。

### 2. 水位线驱动增量扫描

传统全量扫描的 API 配额消耗与总数据集数成正比，难以提升至小时级频率。Radar 实现**组织级水位线增量扫描**——每源每 org 维护独立的增量窗口 $W_{s,o}(t)$：

- 首次执行自动全量采集，建立基线（$W_{s,o}(0) = -\infty$）
- 后续扫描仅拉取水位线之后的增量数据 $D^{\Delta}$
- 每个 org 独立维护水位线，避免慢源拖累快源
- API 调用量从 $O(|D|)$ 降至 $O(|D^{\Delta}|)$

```bash
python src/main_intel.py --days 7                  # 增量扫描（水位线驱动）
python src/main_intel.py --full-scan --days 7       # 强制全量扫描（重建基线）
```

### 3. 三维交叉分析

单一数据源只能提供碎片化视角。Radar 构建三维交叉分析能力，揭示隐含的竞争格局：

| 分析维度 | 说明 | 输出 |
|:---|:---|:---|
| **竞品矩阵** | 组织 × 能力维度的对比表，识别差异化定位 | 结构化 JSON + Markdown |
| **数据集谱系** | 追踪数据集的派生关系链（fork / remix / extend） | DAG 图 + 链路分析 |
| **组织关系图谱** | 基于共同数据集、引用关系的组织协作网络 | Force-directed 图 |

三个维度交叉关联：矩阵揭示「谁在做什么」，谱系揭示「从哪来到哪去」，图谱揭示「谁和谁协作」。

### 4. 基于规则的异常检测与告警

情报系统的核心闭环在于从「被动查看」转为「主动通知」。Radar 在 `src/alerting.py` 中实现 4 个类别共 7 条可配置异常检测规则：

- **零数据检测（`zero_data`）** — 任一数据源（datasets / GitHub / papers / blogs / Reddit）返回 0 条结果时触发严重告警
- **阈值波动（`threshold_dataset_drop`、`threshold_org_silent`）** — 监测数据集数量大幅下滑与上期活跃组织静默
- **趋势信号（`trend_breakthrough`、`trend_rapid_growth`）** — 识别跨过下载量突破阈值或 7 天高速增长的数据集
- **结构变更（`change_new_org`、`change_dataset_removed`）** — 追踪较上期新出现的活跃组织及缺失数据集

指纹去重（`sha256(f"{rule}:{title}")[:16]`）在 `dedup_hours` 窗口内避免重复告警，支持 Email + Webhook 双通道分发。

### 5. 时序持久化与趋势分析

批量 upsert + 作用域趋势计算，SQLite 每日快照，支持长周期趋势分析：

- 组织活跃度变化曲线
- 分类维度的数据集增长趋势
- 季度报告自动生成
- 历史快照对比（`/diff`）

时序数据持久化使情报系统从「快照」升级为「影片」——不仅知道当前状态，还能回答「变化趋势是什么」。

### 6. Agent 原生接口层

Radar 以 Agent 原生方式暴露三套完整接口，覆盖从自动化采集到交互式分析的全工作流：

| 接口 | 数量 | 说明 |
|:---|:---|:---|
| **MCP Server** | 19 工具 | scan / search / diff / trend / history / reddit / matrix / lineage / org-graph / alerts / export / subscribe 等 |
| **REST API** | 19 端点 | 数据查询 + 分析 + 操作，含 Swagger 文档 |
| **Claude Code Skills** | 7 命令 | `/scan` `/brief` `/search` `/diff` `/deep-dive` `/recipe` `/radar` |

三套接口共享同一数据层和分析引擎，Agent 可按场景选择最合适的交互协议。

### 7. AI 驱动的洞察生成

采集和分析产出结构化数据后，LLM 自动生成决策层可直读的情报报告：

- 基于采集结果生成分析提示（`_insights_prompt.md`）
- Claude Code 环境下直接由环境 LLM 分析，或通过 `--api-insights` 调用外部 API
- 多 Provider 支持：Anthropic / Kimi / DeepSeek
- 输出 Markdown 格式的 AI 分析报告（`_insights.md`），聚焦趋势判断和行动建议

### 8. 仪表盘实时可视化

12 面板 Web 仪表盘，实时呈现情报全景：

| 面板 | 内容 |
|:---|:---|
| 概览 | 全局统计、最新动态、异常告警 |
| 数据集 / GitHub / 论文 / 博客 / Reddit | 各源详情浏览与搜索 |
| 竞品矩阵 | 竞品对比矩阵 |
| 谱系 | 数据集谱系追踪 |
| 组织图谱 | 组织关系图谱 |
| 搜索 | 跨源全文搜索 |
| 趋势 | 时序趋势可视化 |

---

## 快速开始

```bash
git clone https://github.com/liuxiaotong/ai-dataset-radar.git
cd ai-dataset-radar
pip install -r requirements.txt && playwright install chromium
cp .env.example .env  # 编辑填入 Token（GITHUB_TOKEN / ANTHROPIC_API_KEY 等）

# 基础扫描（自动生成 AI 分析报告）
python src/main_intel.py --days 7

# 扫描 + DataRecipe 深度分析
python src/main_intel.py --days 7 --recipe

# Docker
docker compose run scan
```

**产出文件（按日期子目录）：**

```
data/reports/2026-02-08/
├── intel_report_*.json                # 结构化数据 (Agent)
├── intel_report_*.md                  # 原始报告 (人类)
├── intel_report_*_insights_prompt.md  # 分析提示 (LLM 输入)
├── intel_report_*_insights.md         # AI 分析报告 (决策层)
├── intel_report_*_changes.md          # 日报变化追踪
└── recipe/                            # DataRecipe 分析 (--recipe)
```

> 环境变量、RSSHub 配置、Docker 部署、调度设置详见 `.env.example` 和 [系统架构](docs/architecture.md)。

---

## CLI 参考

```bash
python src/main_intel.py --days 7                  # 增量扫描（首次全量，后续增量）
python src/main_intel.py --days 7 --recipe          # + DataRecipe 逆向分析
python src/main_intel.py --full-scan --days 7       # 强制全量扫描
python src/main_intel.py --days 7 --api-insights    # 显式调用 LLM API 生成 insights
```

<details>
<summary>命令参考</summary>

| 环境 | 行为 |
|:---|:---|
| 默认 | 保存 prompt 文件，由 Claude Code 环境 LLM 分析 |
| `--api-insights` | 调用 LLM API（Anthropic/Kimi/DeepSeek 等）生成 `_insights.md` |
| `--no-insights` | 跳过 insights |

</details>

---

## REST API 与仪表盘

```bash
python agent/api.py
# -> http://localhost:8080/dashboard（Web 仪表盘）
# -> http://localhost:8080/docs（Swagger API 文档）
```

核心端点：

| 类别 | 端点 |
|:---|:---|
| 数据查询 | `/datasets` · `/github` · `/papers` · `/blogs` · `/reddit` |
| 分析 | `/matrix` · `/lineage` · `/org-graph` · `/trends` · `/search` · `/alerts` |
| 操作 | `/scan` · `/summary` · `/config` · `/schema` · `/tools` |

> 完整端点列表、代码示例（OpenAI / Anthropic / LangChain）见 [Agent 集成文档](docs/agent-integration.md)。

---

## MCP 服务器

<details>
<summary>MCP 配置</summary>

```json
{
  "mcpServers": {
    "radar": {
      "command": "uv",
      "args": ["--directory", "/path/to/ai-dataset-radar", "run", "python", "mcp_server/server.py"]
    }
  }
}
```

</details>

> 19 个工具（scan / search / diff / trend / history / reddit / matrix / lineage / org-graph / alerts / export / subscribe 等）及配置详情见 [MCP 文档](docs/mcp.md)。

---

## Claude Code 技能

在 Claude Code 中输入 `/` 即可调用，覆盖完整的竞争情报工作流：

| 命令 | 用途 | 类型 | 是否联网 |
|:---|:---|:---|:---|
| `/scan` | 运行扫描 + 自动生成 AI 分析报告 | 采集 | 是 |
| `/brief` | 快速情报简报（5 条发现 + 行动建议） | 阅读 | 否 |
| `/search 关键词` | 跨源搜索（数据集/GitHub/论文/博客/X/Reddit） | 查询 | 否 |
| `/diff` | 对比两次报告（新增/消失/变化） | 对比 | 否 |
| `/deep-dive 目标` | 组织/数据集/分类深度分析 | 分析 | 否 |
| `/recipe 数据集ID` | DataRecipe 逆向分析（成本/Schema/难度） | 深潜 | 是 |
| `/radar` | 通用情报助手（路由到其他 Skill） | 入口 | — |

**典型工作流：**

```bash
/scan --days 7 --recipe   # 1. 每周采集
/brief                    # 2. 晨会快速浏览
/search RLHF              # 3. 按主题搜索
/deep-dive NVIDIA         # 4. 聚焦某组织
/recipe allenai/Dolci     # 5. 深入某数据集
/diff                     # 6. 周对比变化
```

**设计原则：**

- **环境 LLM 接管**：`ANTHROPIC_API_KEY` 未设置时，`/scan` 让 Claude Code 自身作为分析引擎
- **纯本地读取**：`/brief`、`/search`、`/diff`、`/deep-dive` 不触发网络请求
- **交叉引用**：每个 Skill 的输出中推荐相关的后续 Skill

---

## 数据源

| 来源 | 数量 | 覆盖范围 |
|:---|---:|:---|
| **HuggingFace** | 95 orgs | 81 个实验室 + 14 个供应商（去重 95 个 HF 组织，含机器人、欧洲、亚太） |
| **博客** | 71 源 | 实验室 + 研究者 + 独立博客 + 数据供应商 |
| **GitHub** | 51 orgs | AI 实验室 + 中国开源 + 机器人 + 数据供应商 |
| **论文** | 2 源 | arXiv (cs.CL/AI/LG/CV/RO) + HF Papers |
| **评测基准曲线** | 11 大公开源 | Epoch AI (CC BY 4.0) + SWE-bench + Every Eval Ever (CC BY 4.0) + ARC Prize + LiveBench 2.0 + Sierra τ-bench / τ-Voice v2 (MIT) + LMArena Agent + Terminal-Bench (Apache 2.0) + OSWorld-V2 (Apache 2.0) + KernelBench (MIT) + CyberGym (Apache 2.0) |
| **公开需求侧** | 20+ 源 | 20 家公开招聘板 + 海外公开专家标注平台（严格脱敏聚合） |

> 供应商分类、X 账户明细、数据集分类体系见 [数据源文档](docs/data-sources.md)。输出 JSON Schema 见 [输出规范](docs/schema.md)。

---

## 生态系统

<details>
<summary>架构图</summary>

```mermaid
graph LR
    Radar["Radar<br/>发现"] --> Recipe["Recipe<br/>分析"]
    Recipe --> Synth["Synth<br/>合成"]
    Recipe --> Label["Label<br/>标注"]
    Synth --> Check["Check<br/>质量"]
    Label --> Check
    Check --> Audit["Audit<br/>审计"]
    Ensoul["Ensoul<br/>协商引擎"]
    Agent["Agent<br/>RL 框架"]
    ID["ID<br/>身份运行时"]
    Ensoul -.->|能力定义| ID
    ID -.->|身份 + 记忆| Ensoul
    Ensoul -.->|轨迹 + 奖励| Agent
    Agent -.->|优化策略| Ensoul

    style Radar fill:#0969da,color:#fff,stroke:#0969da
    style ID fill:#2da44e,color:#fff,stroke:#2da44e
    style Agent fill:#8b5cf6,color:#fff,stroke:#8b5cf6
    style Ensoul fill:#1a1a2e,color:#e0e0e0,stroke:#444
    style Recipe fill:#1a1a2e,color:#e0e0e0,stroke:#444
    style Synth fill:#1a1a2e,color:#e0e0e0,stroke:#444
    style Label fill:#1a1a2e,color:#e0e0e0,stroke:#444
    style Check fill:#1a1a2e,color:#e0e0e0,stroke:#444
    style Audit fill:#1a1a2e,color:#e0e0e0,stroke:#444
```

</details>

| 层 | 项目 | PyPI | 描述 | 仓库 |
|:---|:---|:---|:---|:---|
| 发现 | **Radar** | ai-dataset-radar | 多源竞争情报 · 增量扫描 · 异常告警 | 当前项目 |
| 分析 | **DataRecipe** | knowlyr-datarecipe | 逆向分析、Schema 提取、成本估算 | [GitHub](https://github.com/liuxiaotong/data-recipe) |
| 生产 | **DataSynth** | knowlyr-datasynth | LLM 批量合成 | [GitHub](https://github.com/liuxiaotong/data-synth) |
| 生产 | **DataLabel** | knowlyr-datalabel | 轻量标注 | [GitHub](https://github.com/liuxiaotong/data-label) |
| 质量 | **DataCheck** | knowlyr-datacheck | 规则验证、重复检测、分布分析 | [GitHub](https://github.com/liuxiaotong/data-check) |
| 审计 | **ModelAudit** | knowlyr-modelaudit | 蒸馏检测、模型指纹 | [GitHub](https://github.com/liuxiaotong/model-audit) |
| 协商 | **Ensoul** | — | 对抗式多智能体协商 · 持久记忆进化 · MCP 原生 | [GitHub](https://github.com/liuxiaotong/ensoul) |
| 身份 | **knowlyr-id** | — | 身份系统 + AI 员工运行时 | [id.knowlyr.com](https://id.knowlyr.com) |
| Agent 训练 | **knowlyr-gym** | sandbox/recorder/reward/hub | Gymnasium 风格 RL 框架 · 过程奖励模型 · SFT/DPO/GRPO | [GitHub](https://github.com/liuxiaotong/knowlyr-gym) |

> DataRecipe 联动详情（评分公式、输出结构、MCP 双服务配置）见 [DataRecipe 文档](docs/datarecipe.md)。

---

## 开发

```bash
git clone https://github.com/liuxiaotong/ai-dataset-radar.git
cd ai-dataset-radar
pip install -r requirements.txt && playwright install chromium
cp .env.example .env

# 运行测试（999 个用例）
pytest

# 代码格式化 + lint
ruff check src/
ruff format src/
```

**测试覆盖**：36 个测试文件，999 个测试用例。

**CI**：GitHub Actions 在 PR 与推送时运行语法与入口脚本检查（`check.yml`），并通过定时工作流（`weekly-insights.yml`）执行每周情报周刊自动化生成。

### 情报周刊自动化

`.github/workflows/weekly-insights.yml` 每周六北京时间 10:00（02:00 UTC）运行一次，扫描最近 7 天数据，生成中英文周刊并向 `knowlyr-website` 创建 PR。洞察正文走 Sentinel 的 Codex 路由，模型为 `gpt-6.1-sol`（先读 `INSIGHTS_OPENAI_MODEL`，再读 `OPENAI_MODEL`，最后用 `analyze_insights.py` 里的默认值）。运行失败时用与 `.github/workflows/insights-pr-watch.yml` 相同的飞书应用密钥给 Kai 发私聊。实时运行仍扫描结束于当下的 7 天。补扫过去一周使用 `--window-start` 和 `--window-end`（左闭右开），报告写入 `data/reports/<结束日>/`。不能按历史区间查询的数据源写在 [docs/historical-window.md](docs/historical-window.md)。周刊重叠检查会拒绝与 `insights/.issues.json` 里已有期次有任何一天相交的窗口。官网仍按 review → Merge Controller → `main` → Deploy 的治理链路发布，不会由 Radar 直接绕过审核上线。

工作流需要在本仓库配置 `WEBSITE_PUBLISH_TOKEN`（可访问 `liuxiaotong/knowlyr-website` 并创建 PR）和 `SENTINEL_CODEX_API_KEY`。写稿和英文翻译只走 Sentinel Codex 一条通道，没有 Anthropic 备用通道。也可以在 Actions 页面手动运行 `Generate Weekly Insights`，按需开启较慢的 DataRecipe enrichment。

**正式发布**：`ai-dataset-radar` 属于 `indirect_publish` 项目。它自己的 tag 或包发布**不会**直接把用户看到的页面发到线上；真正的生产面只会在 Radar 产物进入 `knowlyr-website`，且下游官网部署成功之后生效。

---

## 参考文献

- **Competitive Intelligence** — Kahaner, L., 1997. *Competitive Intelligence: How to Gather, Analyze, and Use Information to Move Your Business to the Top*. Touchstone
- **OSINT Techniques** — Bazzell, M., 2023. *Open Source Intelligence Techniques*. IntelTechniques — 多源情报采集方法论的参考来源
- **HuggingFace Hub API** — HuggingFace, 2023. *Hub Python Library Documentation*. [huggingface.co/docs](https://huggingface.co/docs/huggingface_hub/) — 数据集元数据采集的核心 API
- **Anomaly Detection** — Chandola, V. et al., 2009. *Anomaly Detection: A Survey.* ACM Computing Surveys, 41(3) — 异常检测规则设计的理论基础
- **Incremental Processing** — Zaharia, M. et al., 2013. *Discretized Streams: Fault-Tolerant Streaming Computation at Scale.* SOSP '13 — 增量处理与水位线机制的工程参考
- **Information Fusion** — Hall, D.L. & Llinas, J., 1997. *An Introduction to Multisensor Data Fusion.* Proceedings of the IEEE, 85(1) — 多源信息融合的理论框架

---

## 许可证

[MIT](LICENSE)

---

<div align="center">
<sub><a href="https://github.com/liuxiaotong">knowlyr</a> — 面向 AI 训练数据的多源竞争情报引擎</sub>
</div>
