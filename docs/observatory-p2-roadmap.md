# 数据半衰期观测台 P2 新数据源接入路线图

> **定位**：本文档沉淀 P0/P1（零新源止血 + 多源 KM 升级 + 站内零成本补齐）之后的 **P2 阶段新数据源接入规划**。
> 所有候选新源均遵循三项铁律：① 优先高客观性增益 / 低维护成本的静态公开源；② 严守 D3-5=A 逐源核查并标注原许可（绝不整体套 CC BY 4.0，绝不绕过许可或反爬）；③ 严守竞品脱敏与禁商用红线。

---

## 一、P2 优先接入顺序（Wave 1 → Wave 3）

### Wave 1：高差异化核心新源（填补中文、多模态、临床医疗与非百分比时长视角）

| 序号 | 新数据源 | 目标填补缺口 | 技术接入路径 | 许可现状与待核事项 | 建议落地模块 |
|---:|---|---|---|---|---|
| **P2-1** | **OpenCompass / VLMEvalKit**（优先 HF `VLMEval/OpenVLMRecords` + `Chinese-SimpleQA` / `LawBench` / `C-Eval`） | 彻底补齐**中文原生基准（从 1 项 BrowseComp-ZH 扩充至多赛道）**与**现代视觉多模态基准**（MMMU-Pro、OCRBench、MathVision 等） | Hugging Face 静态 Datasets / GitHub 静态 JSON/CSV（零反爬、零 Playwright） | 框架代码 **Apache 2.0**；`Chinese-SimpleQA` **MIT**；`C-Eval` **MIT**；**待核**：`OpenVLMRecords` 各子集汇总分数的再分发/商用边界需逐基准核查，严禁混入含 NC 或限学术条款的子集 | 饱和分层表 + 多源 KM（新增中文/多模态子集） |
| **P2-2** | **Stanford MedHELM & MedXpertQA** | 补齐**高壁垒医疗临床基准**（当前仅 MedCode、HealthBench Hard 2 项），平衡通用基准偏短叙事 | MedHELM 公开 JSON / 页面数据（注意核心 HELM 已于 2026-06 进入维护模式，优先直连仍活跃的 MedHELM）；MedXpertQA 公开 GitHub 仓库 | MedHELM **Apache 2.0**；MedXpertQA **MIT**（已核实）；**待核**：MedHELM 子任务中若有第三方临床数据集，仅聚合公开榜单汇总分并逐源标注 | 饱和分层表 + 多源 KM（医疗垂直域） |
| **P2-3** | **METR Time Horizons 官方仓**（`METR/eval-analysis-public`） | 引入「**AI 可独立完成任务时长（50% / 80% Time Horizon，分钟/小时）**」，跳出 0–100% 静态天花板单一视角 | GitHub 公开数据与分析输出（静态拉取，无需 LLM/浏览器） | **CC BY 4.0**（已核实，需显式署名 METR） | **独立非百分比副面板**（严禁混入 0–100% 百分比饱和表或 KM） |

### Wave 2：前沿数理与下一代交互 Agent 接棒源

| 序号 | 新数据源 | 目标填补缺口 | 技术接入路径 | 许可现状与待核事项 | 建议落地模块 |
|---:|---|---|---|---|---|
| **P2-4** | **MathArena**（`matharena.ai` / HF）+ **PutnamBench** | 补齐防污染实时奥赛数学（2025–2026 新赛题）与 Lean 4 / Isabelle / Coq 形式化定理证明 | 公开静态 JSON/HF 仓库（MathArena 亦可先校验 EEE 内 `matharena%2F*` 同步情况） | PutnamBench **Apache 2.0 / MIT**；**待核**：MathArena 官网排行榜数据商用条款需先核实后再决定直连或仅作参考 | 饱和分层表 + 泳道 04 候选接棒 |
| **P2-5** | **Online-Mind2Web + ScreenSpot-Pro + MCP-Universe** | 补齐实时公开网页 Agent、高分辨率专业软件 GUI 定位、以及 MCPMark 饱和（96.1%）后的下一代 MCP 编排接棒 | 公开 GitHub / HF 项目页（需确认 2026 H2–2027 榜单 JSON 是否持续维护） | Online-Mind2Web **CC BY 4.0 / MIT**；**待核**：ScreenSpot-Pro 代码 MIT 但数据许可待核；MCP-Universe 数据与榜单许可待核 | 泳道 02 / 泳道 03 新代候选 + 饱和分层表 |
| **P2-6** | **BFCL v4**（UC Berkeley） | 补齐函数调用主流标准（此前因旧黑名单缺失） | 公开 GitHub CSV / JSON | 代码 **Apache 2.0**；**硬门禁待核**：接入前必须逐项核实 BFCL v4 数据集是否仍含 CC BY-NC 条款，**若含 NC 条款则一票否决不接入** | 饱和分层表 / 多源 KM |

### Wave 3：中长期观察与合规评估方向

- **Artificial Analysis**：官网商业条款限制批量再分发，不绕过条款抓取；短期继续经 CC BY 4.0 的 Every Eval Ever 获取其公开聚合条目，若中长期需直连官方指数 API 则走官方商用授权与署名流程。
- **PaperBench / MLE-bench / FinBen**：均具代表性（MIT / 开源），但官方榜单刷新频次偏低；持续观察 2026 H2–2027 维护活跃度后再决定是否建独立采集器。
- **亚洲 / 中文需求侧信号**：当前 20 家公开 ATS 招聘板 + 1 家专家任务市场 100% 为欧美英文视角；中长期可评估公开合规的中文 AI 研发岗位或开源生态任务趋势作为对照，但必须通过合规与匿名聚合脱敏审查（零具体公司/同业平台名）。
- **SWE-bench Pro 口径复核**：Every Eval Ever 中 `paperswithcode%2Fswe-bench-pro` 最高分记录为 93.0%，与原基准真实难度严重偏离，继续保持在 `EXCLUDED_EEE_EVALUATION_IDS` 中，不盲目启用。

---

## 二、绝对红线（永不接入 / 绝不妥协）

以下数据源或条款触及商业合规、许可限制或同业竞品脱敏红线，在 P2 及后续所有阶段均**永久排除**：

1. **禁商用聚合源与协议**：`BenchLM`（`benchlm.ai`）、`BenchGap`（`benchgap.net`）及任何标注 `CC BY-NC` / 非商用限制的数据集或榜单（`halflife_sanitizer.py` 硬阻断）。
2. **同业竞品闭源/商业榜**：`Scale AI SEAL` 闭源榜、`Mercor APEX-Agents`（`apex_agents_external.csv`）等同业数据供应商商业基准（同时保留 `ScaleAI/` HF 机构前缀定向口径，独立竞品名严格拦截）。
3. **门控 / 禁再分发 / 限学术原始媒体集**：
   - 门控测试集 `GAIA`（明确禁止再分发测试集）；
   - `Video-MME` 原始视频集及未核实商用边界的 `video_mme_external.csv` / `paperswithcode%2Fvideo-mme`（已在 Epoch 与 EEE 双端硬排除）；
   - 任何需要绕过登录墙、反爬校验或服务条款（ToS）限制的来源。
4. **口径隔离红线**：
   - 非 0–100% 量纲基准（如 Elo 人类盲测偏好、美元收益 `Vending-Bench 2`、任务时长 `METR Time Horizons`）**绝不混入** 0–100% 百分比饱和表或 70% KM 生存分析；
   - 滚动月度换题基准（如 `LiveBench 2.0`）**绝不混入**静态已饱和区间或静态 KM 生存曲线。

---

## 三、P2 接入验收门槛（每个新源必过）

1. **许可核验单**：明确记录 `source_url`、`license`、`license_zh`、`license_status`，通过 D3-5=A 逐源标注检查；
2. **全链路脱敏**：输出 JSON 与文案零模型名、零厂商名、零禁词，100% 通过 `assert_payload_external_clean` 与 Gate 1；
3. **日期与口径卫生**：所有进入 `multi_source_km` 的基准必须提供可核验的发布日期与干净模型/评测日期（拦截未来日期与 `-01-01` 占位符），且跨源去重零重复；
4. **反静默陈旧降级**：配置独立的 `*_last_ok.json` 缓存与 `last_success_date` / `is_stale_fallback` 字段，不覆盖真实抓取时间戳。
