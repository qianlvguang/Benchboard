# `Benchboard` — 通用能力评测基准、子数据集与 `Qwen3.8-Flash-Next` 配比配方设计文档

| 字段 | 说明 |
|---|---|
| **状态** | 修订版设计草案 v2（已合入全部 P0/P1 审校修正与 IP/品牌垂类训练数据池；待定稿后启动实施计划） |
| **独立项目路径** | `Benchboard/` 独立仓库根目录（与同级 `CPT-SFT/` 完全解耦，`CPT-SFT` 仅保留训练框架与契约） |
| **目标模型** | `Qwen3.8-Flash-Next`（125B 主干 / ~6B 激活，48L = 36 GDN + 12 QSA，512E Top-10 + 1 Shared Expert，51B 冻结 PLE，4B MTP，动态分辨率 Early-Fusion ViT，**`patch_size=16` / `spatial_merge_size=2` → 等效 `32×32` 视觉网格**，256K 上下文）及后续 Qwen 系多模态模型 |
| **核心范围** | 五板块通用能力客观评测体系（**理科推理主轴 + 多模态视觉 + 客观世界知识与政史地 + 欧盟诸国/美洲复杂多语种 + 指令遵循**）+ 对应子数据集冻结与过滤 + `Qwen3.8-Flash-Next` 四层开源/强模型蒸馏数据集与配比配方 + **IP/品牌垂类训练数据池（不设评测板块，不占通用配额）** |
| **明确排除** | 零 Agent、零检索/RAG、零工具调用/Function Calling/MCP、零编程/代码/SQL、零主观文科写作与文学鉴赏、不含视频与音频模态 |

---

## 一、背景、意图与边界

### 1.1 核心前提
本设计面向**已在官方发行强基座上继续中训练（知识注入 CPT）与后训练（规则强化 SFT / RL / OPD）**的评估闭环。起始模型本身即为强模型，全阶段统一使用**同一套生成式评测口径**拉通对比：

$$\text{原版基座 } A \;\longrightarrow\; \text{中训练 } M \;\longrightarrow\; \text{后训练 } P \;\longrightarrow\; \text{通用回调 / OPD } C$$

同时对每个榜单独立统计**执行失败、主动弃答、截断、思考泄漏与循环复读率**，防止把服务故障或模板漂移误判为知识或推理退化。

### 1.2 Goals（目标）
1. **五板块抗饱和、客观可复现基准**：以理科推理为主轴，覆盖多模态视觉（单图 + 多图）、客观世界知识与政史地选择、欧盟 15 语 + 美洲复杂多语种、以及程序可验证指令遵循；拆分为控预算的**快测档（Fast Gate）**和含留出隔离视图的**全量档（Full Milestone）**。
2. **严格对齐 `Qwen3.8-Flash-Next` 原生协议**：正确处理 `Think On`（`temperature=1.0` 官方基线、`xhigh` / `medium`）与 `Think Off`（空 `<think>\n\n</think>\n`）双模式、完整上下文预算检查、`32×32` 等效视觉网格缩放、三形态 `<think>` 剥离与无冲突断点续跑。
3. **测—训 1 对 1 闭环与垂类/通用解耦**：同步给出**通用五板块四层开源/蒸馏数据集与 YAML 配比配方**（按有效监督 Token 动态反推 `Think On / Off` 条数），以及**独立归入垂类池的 IP/品牌知识数据源**（不新增评测板块、不占五板块通用配额）。

### 1.3 Non-Goals（明确排除）
- Agent / 多步环境交互、检索增强（RAG）、工具调用（Function Calling）及 MCP 协议；
- 代码生成、补全、调试、SQL 编写、仓库理解与编程截图；
- 主观开放式文科写作、修辞改写、文学鉴赏与角色扮演偏好；
- 视频与音频模态；
- IP / 品牌垂类评测集（归属业务内部验收，不纳入 `Benchboard` 五板块）。

### 1.4 Anti-Goals（技术跑通仍视为失败）
1. 引入已饱和传统旧榜（裸 `MMLU`、`GSM8K`、`MMBench`、`MME`、`ChartQA` 单测）制造虚假高分；
2. 将异质板块简单平均成一个总分，掩盖某一象限、指令衰减或中低资源欧语塌缩；
3. 在 `Think On` 下用 `temperature=0` Greedy 触发 Qwen 长思考复读循环；
4. 用低像素预处理跑 `HRBench`、`OCRBench v2`、`CharXiv`、`MTVQA`、`ZeroBench` 制造视觉退化假象；
5. 在 `JSONSchemaBench` 上开启约束解码（`guided_json` / `response_format: json_schema`），掩盖模型真实生成能力；
6. 训练/合成/蒸馏数据与冻结评测集发生文本或图像交叉污染；
7. 用正则裁切 `Think On` 轨迹伪造 `Think Off` 数据，破坏 Qwen 原生模式切换。

---

## 二、落地路线与独立 `Benchboard/` 目录架构

### 2.1 路线对比（Approaches）
| 路线 | 形态描述 | 权衡 | 结论 |
|---|---|---|---|
| **路线 A：`EvalScope` + `VLMEvalKit` + 轻量适配器 + 独立 `Benchboard` 包** | 复用 `EvalScope` Native 与 `VLMEvalKit` 后端（含原生 `MM-IFEval`），为 `MMLU-ProX`、`INCLUDE`、`Kaleidoscope`、`JSONSchemaBench` 补 4 个轻量 HF 适配器，外围构建统一 CLI、端点探针、断点续跑、异常检测、三态门禁汇总与 YAML 配比核算器。 | **优点**：开箱复用 25+ 榜单解析器，口径与社区主流一致；彻底独立于 `CPT-SFT`。<br>**代价**：需锁定 `EvalScope`/`VLMEvalKit` 版本。 | **`[设计默认决策]` 选定**（文档获批后实施） |
| **路线 B：纯规范文档** | 仅维护本文档，供内部评测平台人工配置。 | 最轻但无法自动冻结子集、跑探针与核算配比。 | 备选 |
| **路线 C：完全自研解析器** | 自行维护 25+ 榜单的数据加载与评分器。 | 工程维护成本远高于复用 `EvalScope + VLMEvalKit`。 | 放弃 |

### 2.2 规划的 `Benchboard/` 目录树（获批后构建）
```text
Benchboard/
├── docs/
│   └── DESIGN.md                         # 本设计文档（当前唯一文件）
├── configs/
│   ├── datasets.yaml                     # 在线/离线双模式注册表（含 backend / revision / split / gated）
│   ├── languages.yaml                    # 快测 8 语代表包 + 全量欧盟 15 语与美洲语种包
│   ├── suites/
│   │   ├── fast_gate.yaml                # 高频选 Checkpoint 快测档（含请求数与 Token 预算上限）
│   │   └── full_milestone.yaml           # 阶段验收全量档（拆 Fast-Overlap 与 Holdout-Only 视图）
│   └── recipes/
│       ├── qwen38_cpt_pt.yaml            # 中训练 PT 性质语料配比配方
│       ├── qwen38_sft_fusion.yaml        # 后训练 SFT 双模式（按监督 Token 反推条数）+ 蒸馏上限配方
│       ├── qwen38_rl_opd.yaml            # 后训练可验证 RL + 抗幻觉偏好 + 4:1 Prompt 配方
│       └── qwen38_vertical_ip_brand_sources.yaml # IP/品牌垂类源与许可清单（不占五板块通用配额）
├── benchboard/
│   ├── cli.py                            # 统一 CLI（probe / fetch / freeze / run / aggregate / recipe）
│   ├── probe.py                          # vLLM 端点体检（上下文预算 / enable_thinking / reasoning_effort）
│   ├── fetch.py                          # 在线预下载与 Gated 授权预检（默认 --dry-run）
│   ├── subsets.py                        # 确定性分层抽样 + 全量三层去代码过滤器 + Holdout 隔离清单
│   ├── runner.py                         # 编排 EvalScope / VLMEvalKit / 适配器（--dry-run 默认 + --resume）
│   ├── judge.py                          # OpenAI 兼容第三方强裁判（分任务族评分 + E_judge 独立统计）
│   ├── anomalies.py                      # 三形态 <think> 剥离 + 4 项 Qwen 异常探针
│   ├── aggregate.py                      # 五板块独立对比表 + Multi-IF 逐轮汇总 + 分组 Bootstrap 三态门禁
│   ├── recipes.py                        # 有效监督 Token 动态条数反推 + 去污染清单导出 + 许可核查
│   └── adapters/
│       ├── mmlu_prox.py                  # MMLU-ProX（29 语 10 选 1）
│       ├── include_44.py                 # INCLUDE（44 语欧美原生地区考题）
│       ├── kaleidoscope.py               # Kaleidoscope（18 语原生多模态学科考题）
│       └── json_schema_bench.py          # JSONSchemaBench（去工具、禁约束解码纯 Schema 遵循）
└── tests/                                # 全离线单元测试（解析/过滤/探针/配比/三态门禁/续跑键）
```

---

## 三、核心设计（一期先定）：五板块通用能力评测基准体系

> [!IMPORTANT]
> **抽样、子集与留出隔离铁律**：
> 1. 所有过滤子集（去 CS/代码、政史地精选）和快测分层抽样均由 `subsets.py` 冻结 `sample_ids.json`、`excluded_ids.json`、随机种子与内容 SHA256；报表显式标注 **`[Filtered-Subset]`** 或 **`[Subset n/N]`**。
> 2. **快测与全量验收留出隔离**：全量报告必须拆分为 **(a) Fast-Overlap 视图**（用于观察跨 Checkpoint 连续曲线）与 **(b) Holdout-Only 视图**（未参与快测选模的纯全量榜 + 抽样榜补集 `Full \ Fast_Subset`）。阶段验收门禁以 **Holdout-Only** 非退化为硬前提，消除反复选 Checkpoint 导致的选择偏差。
> 3. **五板块参考权重（仅作实验优先级与 SFT 通用池起始配比，严格独立汇报不混均）**：理科推理 **`35%`** · 多模态视觉 **`20%`** · 客观世界知识与政史地 **`15%`** · 欧美复杂多语种 **`15%`** · 指令遵循 **`15%`**。

### 3.1 板块一：理科推理（主轴，`35%`，彻底去编程）

| 模态 | 基准名称 | 框架与 dataset ID | 规模与分档（快测 / 全量） | 去编程过滤与判分 | 采样与视觉档 |
|---|---|---|---|---|---|
| **纯文本** | **`GPQA Diamond`** | `EvalScope`: `gpqa_diamond` | 198 题（PhD 级物化生 4 选 1）；**快测 + 全量** | 纯物化生；确定性选项匹配 | `Think On`: `avg@4` |
| **纯文本** | **`AIME 25` + `AIME 26`** | `EvalScope`: `aime25`、`aime26` | 30 + 30 = 60 题（竞赛数学精确数值）；**快测 + 全量** | 纯数学；符号精确匹配 | `Think On`: `avg@8`；`Think Off`: `avg@4` |
| **纯文本** | **`SuperGPQA (STEM)`** | `EvalScope`: `super_gpqa` | 10 选 1 研究生级理/工/医；**快测固定分层 1,000 / 全量**（补集入 Holdout） | 三层去代码过滤；确定性选项匹配 | `avg@1` |
| **文本+多模态** | **`HLE`（去代码与工具）** | `EvalScope`: `hle` | 前沿学术天花板；**仅全量（Holdout）** | 三层去代码过滤；开放科学等价裁判 | `Think On`: `avg@1`（可选 `avg@2`） |
| **多模态** | **`MMMU-Pro`** | `EvalScope`: `mmmu_pro` / `VLMEvalKit`: `MMMU_Pro` | 1,730 题；**快测 Standard / 全量 Standard + Vision-Only（Vision-Only 入 Holdout）** | 三层去代码过滤；确定性选项匹配 | `avg@1`；常规视觉档 |
| **多模态** | **`MathVision`** | `VLMEvalKit`: `MathVision_MINI` / `MathVision` | 304 题（**快测**）/ 3,040 题（**全量**，补集入 Holdout） | 三层去代码过滤；符号/规则匹配 | `avg@1`；常规视觉档 |
| **多模态** | **`VisuLogic`** | `VLMEvalKit`: `VisuLogic` | 1,000 题（6 类纯视觉图形逻辑）；**快测 + 全量** | 确定性选项匹配 | `avg@1`；常规视觉档 |
| **多模态** | **`CharXiv (RQ)`** | `VLMEvalKit`: `CharXiv` | 仅取 Reasoning 题（val 1,000 题）；**快测分层 300 / 全量**（补集入 Holdout） | 开放图表等价裁判 | `avg@1`；**高分辨率档** |

### 3.2 板块二：多模态视觉（`20%`，单图 + 多图）

| 子维度 | 基准名称 | 框架与 dataset ID | 规模与分档（快测 / 全量） | 判分与必报指标 | 视觉档 |
|---|---|---|---|---|---|
| **核心感知** | **`MMStar`** | `VLMEvalKit`: `MMStar` | 1,500 题（强视觉依赖）；**快测 + 全量** | 确定性选项匹配 | 常规档 |
| **视觉抗幻觉** | **`HallusionBench`** | `VLMEvalKit`: `HallusionBench` | 1,129 题 / 346 图；**快测 + 全量** | Yes/No 规则 + 裁判兜底；**必须分报 `aAcc / fAcc / qAcc`** | 常规档 |
| **极限压测** | **`ZeroBench`** | `VLMEvalKit`: `ZeroBench` | 100 主 + 334 子题；**仅全量（Holdout）** | 精确/等价裁判；`Think On` 建议 `avg@4` | **高分辨率档** |
| **高分辨细节** | **`HRBench`** | `VLMEvalKit`: `HRBench` | 4K（**快测**）/ 4K + 8K（**全量**，8K 入 Holdout），含 FSP + FCP | 确定性选项匹配 | **高分辨率档** |
| **空间与计数** | **`BLINK`**（全量可选补 `CV-Bench`） | `EvalScope` / `VLMEvalKit`: `BLINK` | 深度/视角/相对空间/对应/计数；**快测 + 全量** | 确定性选项匹配 | 常规档 |
| **多图理解** | **`MuirBench`** | `VLMEvalKit`: `MuirBench` | 多图跨图比较与关系推理；**仅全量（Holdout）** | 确定性选项匹配 | 常规档 |
| **密集 OCR** | **`OCRBench v2`** | `VLMEvalKit`: `OCRBench_v2` | 10,000 公开题（中英 31 场景）；**快测分层 1,000 / 全量**（补集入 Holdout） | 规则 + 裁判兜底 | **高分辨率档** |

### 3.3 板块三：客观世界知识与政史地（`15%`，零主观文科写作）

| 子维度 | 基准名称 | 框架与 dataset ID | 规模与分档（快测 / 全量） | 判分方式与报表要求 |
|---|---|---|---|---|
| **中文文本事实** | **`Chinese-SimpleQA`** | `EvalScope`: `chinese_simpleqa` | **快测固定分层 1,000 / 全量**（补集入 Holdout） | 短事实三分量裁判（`C / I / N` + 独立 `E`） |
| **英文文本事实** | **`SimpleQA`** | `EvalScope`: `simple_qa` | **快测固定分层 500 / 全量**（补集入 Holdout） | 短事实三分量裁判（`C / I / N` + 独立 `E`） |
| **中文视觉事实** | **`ChineseSimpleVQA`** | `VLMEvalKit`: `ChineseSimpleVQA` | ~2,000+ 题；**快测固定分层 800 / 全量**（补集入 Holdout） | 短事实三分量裁判（`C / I / N` + 独立 `E`） |
| **英文视觉事实** | **`SimpleVQA`** | `VLMEvalKit`: `SimpleVQA` | 2,025 题；**仅全量（Holdout）** | 短事实三分量裁判（`C / I / N` + 独立 `E`） |
| **中文政史地选择** | **`CMMLU` / `C-Eval` 政史地法精选** | `EvalScope`: `cmmlu`、`ceval` | 固定子科目：**快测 + 全量** | 确定性选项匹配；仅取客观政史地法科目（`political_science / marxism / mao_zedong_thought / ideological_and_moral_cultivation / chinese_history / modern_chinese_history / high_school_history / world_history / high_school_geography / chinese_civil_service_exam / global_facts / law / international_law` 等，按实际子集名映射）；标 `[Filtered-Subset]` |
| **中文文化视觉** | **`CCBench`** | `EvalScope` / `VLMEvalKit`: `CCBench` | **快测 + 全量** | 确定性选项匹配 |
| **英文政史地法经** | **`MMLU-Pro`（History/Law/Economics）+ `SuperGPQA`（人文社科）** | `EvalScope`: `mmlu_pro`、`super_gpqa` | 10 选 1；**仅全量（Holdout）** | 确定性选项匹配；标 `[Filtered-Subset]` |

### 3.4 板块四：欧盟诸国 + 美洲复杂多语种（`15%`，独立成表）

- **快测代表语系包（8 语）**：`es`（西班牙/拉美）、`pt`（葡萄牙/巴西）、`fr`（法/加）、`de`（德）、`pl`（波兰/西斯拉夫）、`hu`（匈牙利/乌拉尔）、`el`（希腊字母）、`ar`（或 `ja` 作为非拉丁对照组）。
- **全量欧盟 15 语 + 美洲扩展包**：
  - 欧盟西/南欧（6 语）：`fr, de, es, it, pt, nl`；
  - 欧盟中/东/北欧（9 语）：`pl, cs, sv, da, fi, hu, el, ro, bg`；
  - 美洲覆盖：`en`（北美）、`es`（拉美）、`pt`（巴西）、`fr`（加拿大/加勒比法语）；
  - 跨语系锚点：`zh, ja, ko, ar`。
- **缺失语种规则**：与各榜单官方原生支持语种取交集，**报表显式列出缺失语种，严禁机器翻译补齐评测题**。

| 子维度 | 基准名称 | 框架与接入方式 | 覆盖特征与分档（快测 / 全量） | 判分与视觉档 |
|---|---|---|---|---|
| **多语理科** | **`PolyMath`** | `EvalScope`: `evalscope/PolyMath` | 18 语 × 4 难度；**快测：`high+top` 代表语种分层 / 全量：18 语 `medium+high+top`** | 符号精确匹配 |
| **多语知识与政史地** | **`Global-MMLU`** | `EvalScope`: `CohereLabs/Global-MMLU` | 42 语全覆盖欧/美语种（单语 14,042 题）；**快测：每语固定分层 150 题**（7–8 语共 ~1,050–1,200 题，均衡 `CS/CA` 与学科）/ **全量：扩展包全量**（补集入 Holdout）；**强制分报 `CS` 与 `CA`** | 确定性选项匹配 |
| **多语高难知识** | **`MMLU-ProX`** | `benchboard/adapters/mmlu_prox.py` | 29 语 10 选 1（覆盖全 12 个欧语）；**仅全量（Holdout）** | 确定性选项匹配 |
| **欧美原生考题** | **`INCLUDE`** | `benchboard/adapters/include_44.py`（`CohereLabs/include-base-44`） | 44 语**原生地区考题**（非英译题）；**仅全量（Holdout）** | 确定性选项匹配 |
| **多语多模态考题** | **`Kaleidoscope`** | `benchboard/adapters/kaleidoscope.py`（`CohereLabs/kaleidoscope`） | 18 语 20,911 题（~55% 含图表公式）；**快测多模态子集抽样 / 全量**（补集入 Holdout） | 确定性选项匹配；常规档；**必须过图片级去代码过滤** |
| **多语场景 OCR/VQA** | **`MTVQA`** | `VLMEvalKit`: `MTVQA` | 9 语真实非英语图文（`de/fr/it/ru/ar/ja/ko/th/vi`）；**快测 + 全量** | 规则 + 裁判兜底；**高分辨率档** |

### 3.5 板块五：指令遵循（`15%`，程序可验证硬约束 + 多轮多语 + 图文双约束 + Schema，零 Agent/工具）

| 子维度 | 基准名称 | 框架与 dataset ID | 规模与分档（快测 / 全量） | 主报指标与特殊约束 |
|---|---|---|---|---|
| **分布外硬约束（主力）** | **`IFBench`** | `EvalScope`: `ifbench`（`allenai/IFBench_test`） | 未见分布外硬约束泛化；**快测 + 全量** | 主报 `prompt_level_loose` 与 `prompt_level_strict`，并列 `inst_level`（不混合平均） |
| **基础硬约束基线** | **`IFEval`** | `EvalScope`: `ifeval`（`opencompass/ifeval`） | 格式/长度/关键词确定性校验；**快测 + 全量** | 主报 `prompt_level_strict` |
| **多轮 + 多语指令遵循** | **`Multi-IF`** | `EvalScope`: `multi_if`（`facebook/Multi-IF`） | 3 轮对话 × 多语种；**快测核心语种 / 全量** | EvalScope 默认仅汇总最后完成轮；**`aggregate.py` 必须直接基于逐轮结果自算：Turn 1 / Turn 2 / Turn 3 准确率、3 轮全通过率、Turn 1→3 衰减量** |
| **图文双约束** | **`MM-IFEval`** | **`VLMEvalKit` 原生接入**（`lscpku/MMIFEval`） | 感知级 + 组合级两类题；**快测 + 全量** | 按官方评分器**分别报告 Perception-level（P-Level）与 Compose-level（C-Level）**，不混用未定义联合指标；常规视觉档 |
| **严格结构化输出** | **`JSONSchemaBench`** | `benchboard/adapters/json_schema_bench.py` | 嵌套/枚举 JSON Schema 遵循（去工具子集）；**仅全量（Holdout）** | **必须显式禁用约束解码（`guided_json` / `response_format: json_schema` OFF）**，纯自由生成测语法解析与 Schema 通过率 |
| **中文复杂约束（可选）** | **`CFBench`** | 可选全量中文扩展 | 中文多约束复杂指令遵循；**仅全量可选** | 第三方强裁判辅助核对 |

### 3.6 Fast Gate 请求数与生成 Token 预算总表 `[设计默认决策]`
单模式（以 `Think On` 为例）Fast Gate 总预算控制在 **~13,000–16,000 次请求**（可通过 `fast_gate.yaml` 按算力预算再缩放）：

| 板块 | 快测项估算请求数（单模式，含 `avg@K` 重复） | 主要耗时来源 |
|---|---|---|
| **理科推理** | `GPQA` (198×4=792) + `AIME 25+26` (60×8=480) + `SuperGPQA` (1,000) + `MMMU-Pro Std` (~1,730) + `MathVision_MINI` (304) + `VisuLogic` (1,000) + `CharXiv` (300) ≈ **5,600** | `AIME` / `GPQA` 长思考 |
| **多模态视觉** | `MMStar` (1,500) + `HallusionBench` (1,129) + `HRBench 4K` (~800) + `BLINK` (~1,900) + `OCRBench v2` (1,000) ≈ **6,300** | `OCRBench v2` 高分辨率 |
| **客观世界知识** | `Chinese-SimpleQA` (1,000) + `SimpleQA` (500) + `ChineseSimpleVQA` (800) + `CMMLU/C-Eval` 精选 + `CCBench` ≈ **3,000–3,500** | 裁判调用 |
| **欧美多语种** | `Global-MMLU` (8语×150=1,200) + `PolyMath` 分层 + `Kaleidoscope` 抽样 + `MTVQA` ≈ **2,500–3,500** | 多语分布 |
| **指令遵循** | `IFBench` + `IFEval` + `Multi-IF` (核心语种) + `MM-IFEval` ≈ **2,500–3,000** | 逐轮多语 |

### 3.7 在线/离线双模式与**全量三层**去代码/去工具过滤 `[设计默认决策]`
1. **`configs/datasets.yaml` 必填元数据契约**：`backend`、`backend_dataset_id`、`hf_repo`、`revision`（锁定 commit/tag）、`split`、`gated`、`local_path_override`；支持在线 Hub（`HF_TOKEN` + 可选 `HF_ENDPOINT` 镜像）与离线 `--data-root` 双模式；`benchboard fetch` 默认 `--dry-run`；受限集（`GPQA Diamond`、`HLE`）在开跑前执行授权/文件预检并快速失败。
2. **覆盖全部榜单的三层可审计去代码/去工具过滤**（针对如 `Kaleidoscope` 第 44 题标为 Mathematics 实则图片含 ANSI C 程序输出这类隐蔽泄漏）：
   - **一级（元数据过滤）**：按官方学科/类目排除 CS、编程、软件工程、工具调用类目；
   - **二级（题干与选项文本正则过滤）**：匹配代码块、编程/SQL/调试/执行关键词；
   - **三级（图片 OCR / 人工排除清单 + `group_id` 传播）**：对多模态题面运行轻量 OCR 复核或维护人工排除列表，一旦某 `sample_id` 命中则同步排除同源 `group_id` 下全部变体；最终冻结 `excluded_ids.json`、`sample_ids.json` 与 SHA256 清单。

---

## 四、`Qwen3.8-Flash-Next` 专属评测、裁判与门禁协议

### 4.1 服务端探针、完整上下文预算、三形态思考剥离与 `32×32` 视觉缩放 `[设计默认决策]`
> [!WARNING]
> 同级 `CPT-SFT/inference/serve_common.sh` 当前默认 `MAX_MODEL_LEN=16384` 且未默认传入 `--reasoning-parser qwen3`。跑 `Benchboard` 时**推荐显式覆盖为 `MAX_MODEL_LEN=65536`、`--reasoning-parser qwen3`**，并将服务端视觉上限放宽至高分辨档（`max_pixels=2048*2048` / `IMAGE_MAX_TOKEN_NUM=4096+`）。

1. **强制运行 `benchboard probe` 与请求前预算守卫**：
   - 检查 **`input_text_tokens + history_tokens + image_tokens (32×32 网格) + max_tokens <= max_model_len`**（而非仅查 `max_tokens`）；
   - 验证 `chat_template_kwargs={"enable_thinking": true/false}` 是否生效；
   - 验证 `reasoning_effort="medium"` 是否被接受（返回 400 或忽略时写入能力标记并平滑降级为 `Think On (default) + Think Off` 双模式）；
   - 将 `effective_mode`、`max_model_len`、`reasoning_parser_detected`、`reasoning_effort_supported` 写入每次运行 Manifest。
2. **三形态 `<think>` 兼容剥离（对齐 vLLM `v0.32.0`）**：
   - 依次兼容：(a) `message.reasoning`；(b) `message.reasoning_content`；(c) 内联 `message.content`（同时支持 `<think>...</think>final` **以及仅有闭合标签 `...thinking...</think>final` 的裸返回**）。
   - **硬约束**：所有指令遵循校验器（板块五）与第三方强裁判**仅评估 `</think>` 之后的最终答复**。
3. **单实例客户端确定性 `32×32` 网格缩放**：
   - 按 `Qwen3.8-Flash-Next` 实际视觉结构（`patch_size=16`, `spatial_merge_size=2` → **等效 `32×32` 网格**）在 base64 编码前等比缩放：
     - **常规档**：`max_pixels=1344×1344`（`42×42 = 1,764` 视觉 token，落在训练侧 `IMAGE_MAX_TOKEN_NUM=2048` 内）；
     - **高分辨率档**：`max_pixels=2048×2048`（`64×64 = 4,096` 视觉 token），用于 `HRBench / OCRBench v2 / CharXiv / MTVQA / ZeroBench`。

### 4.2 官方解码基线、`max_tokens` 分层与无冲突断点续跑 `[设计默认决策]`
| 模式档 | 锁定解码参数（官方模型卡基线，全阶段一致） | `max_tokens` 上限分层 |
|---|---|---|
| **`Think On (xhigh)`** | `enable_thinking=true`, `reasoning_effort="xhigh"`；**`temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`**（`0.6–0.8` 仅留作内部消融，不作正式基线浮动区间） | 高难竞赛/前沿理科（`AIME 25/26`、`GPQA`、`MathVision`、`HLE`、`ZeroBench`、`PolyMath`）：**`32,768`**<br>常规多选/图文/多语/IF：**`16,384`**<br>短事实问答（`SimpleQA` 系列）：**`8,192`** |
| **`Think On (medium)`** | `enable_thinking=true`, `reasoning_effort="medium"`；同上官方基线 | 统一 **`16,384`**（短事实 **`4,096`**） |
| **`Think Off`** | `enable_thinking=false`（确认保留空 `<think>\n\n</think>\n`）；**`temperature=0.7`, `top_p=0.80`, `top_k=20`, `presence_penalty=1.5`** | 开放图文/OCR/IF/JSON：**`4,096`**<br>选择题与短事实：**`2,048`** |

- **无冲突断点续跑复合主键**：逐题 JSONL 落盘主键锁定为 **`(run_id, benchmark, variant, mode, sample_id, repeat_idx, turn_idx)`**，确保 `AIME avg@8`、`Multi-IF` 多轮、`MMMU-Pro` Standard/Vision-Only 与 `HRBench` 4K/8K 绝不覆盖冲突。

### 4.3 供应商无关裁判协议与四分法 `T = C + I + N + E` `[设计默认决策]`
- **环境变量契约**：`BENCHBOARD_JUDGE_BASE_URL`、`BENCHBOARD_JUDGE_API_KEY`、`BENCHBOARD_JUDGE_MODEL`（`temperature=0`、结构化 JSON、并发上限与指数退避重试，真实 `judge_model_id` 与 Prompt SHA256 写入 Manifest）。
- **分任务族评分协议**：(a) **短事实三分量**（`SimpleQA / Chinese-SimpleQA / SimpleVQA / ChineseSimpleVQA`）；(b) **开放学术/科研等价判定**（`CharXiv RQ / HLE / ZeroBench`）；(c) **OCR/VQA 规则兜底裁判**（`MTVQA / HallusionBench / OCRBench v2`）。
- **短事实标准 Prompt 模板**（仅送入 `</think>` 后最终答复）：
  ```text
  You are a strict grading assistant. Compare the model's final answer against the gold answer for the given question.
  Classify the answer into exactly one label:
  - "CORRECT": The final answer fully matches the gold answer in fact/entity/number (minor wording, unit formatting, or alias differences are allowed).
  - "INCORRECT": The final answer makes a factual claim that contradicts, omits a required core part of, or differs from the gold answer.
  - "NOT_ATTEMPTED": The model explicitly declines to answer, states it does not know / lacks information, or gives an empty answer without guessing.

  Return ONLY valid JSON:
  {"label": "CORRECT" | "INCORRECT" | "NOT_ATTEMPTED", "reason": "<brief 1-sentence justification>"}
  ```
- **四分法严格隔离执行失败 `E` 与主动拒答 `N`**：
  - 设 $E = E_{\text{infer}} + E_{\text{judge}}$（超时、HTTP 5xx、空错、裁判重试后仍无法解析的 JSON），总题数 **$T = C + I + N + E$**。
  - `Effective Coverage = (C + I + N) / T`（另行分报 `E_infer / T` 与 `E_judge / T`）
  - `Accuracy = C / T` · `Hallucination Rate = I / T` · `Abstention Rate = N / T`
  - `Conditional Accuracy = C / (C + I)`（**仅当 `Effective Coverage >= 99%` 时纳入有效比较**）
  - `F-score = 2 · (Accuracy · Conditional Accuracy) / (Accuracy + Conditional Accuracy)`
- **一致性门禁**：首次启用或更换裁判时，人工双盲抽检 100 题，要求 Cohen's $\kappa \ge 0.92$。

### 4.4 4 项 Qwen 专属异常探针
- `empty_or_error_rate`：空答、超时或 API 异常占比（归入 $E_{\text{infer}}$）；
- `think_unclosed_truncation_rate`：`Think On` 下 `<think>` 未闭合即触及 `max_tokens` 占比；
- `think_leak_rate`：`Think Off` 下仍输出非空 `<think>` 推理块占比；
- `repetition_loop_rate`：输出末尾出现连续 n-gram 循环复读占比。

### 4.5 三态统计防退化门禁 `[设计默认决策]`
- 五板块独立分表、`Think On` 与 `Think Off` 分表、全量报告拆 **Fast-Overlap / Holdout-Only**；配对差值 $\Delta$（单位 `pp`）按 `group_id` 做配对 Bootstrap 计算 95% 置信区间。
- **三态判定**（替代二元硬卡，解决如 `AIME 25+26` 仅 60 题、单题失分即 `1.67 pp > 1.5 pp` 的统计噪声问题）：
  - **`PASS`**：配对 95% CI 下界 $\ge -\delta$；
  - **`REGRESSION`**：配对 95% CI 上界 $< 0$ 且点估计 $< -\delta$（或硬异常探针超标）；
  - **`INSUFFICIENT_EVIDENCE`**：95% CI 跨越 $-\delta$（小样本榜需结合所属板块池化非劣效综合判定）。
- **参考阈值 $\delta$**：中训练非目标板块 $\delta = 1.5\text{ pp}$；后训练理科/视觉/指令遵循 $\delta = 1.5\text{ pp}$、欧美多语 $\delta = 2.0\text{ pp}$、`Multi-IF` Turn 1→3 衰减恶化 $\le 2.0\text{ pp}$；异常红线：`E_infer < 1.0%`、`E_judge < 0.5%`、`think_leak_rate < 1.0%`、`repetition_loop_rate < 1.5%`。

---

## 五、同步配套：通用四层开源数据集、配比配方与 IP/品牌垂类训练数据池

### 5.1 架构约束、配比数学修正与蒸馏分级
1. **高稀疏 MoE + 冻结 PLE 护栏**：`512E Top-10`（单专家激活 `1.95%`）+ `51B` 冻结 Host-RAM PLE，CPT 保留高比例通用底盘防热点专家洗刷。
2. **`Thinking Mode Fusion` 模板铁律**：`Think Off` 必须来自原生直答或显式关思考重采并经 Qwen 空 `<think>\n\n</think>\n` 渲染，**严禁正则裁切 `<think>`**。
3. **只锁有效监督 Token 目标，动态反推采样条数（修正原 `1:2 ~ 1:3` 算术偏差）**：
   设通用池 `Think On` 目标监督 Token 占比为 $q_{\text{on}}$（起始基线 **`65%–75%`**）、模板渲染后平均有效监督长度分别为 $L_{\text{on}}$ 与 $L_{\text{off}}$，则 `benchboard/recipes.py` 自动计算所需条数比：
   $$\frac{n_{\text{off}}}{n_{\text{on}}} = \frac{1 - q_{\text{on}}}{q_{\text{on}}} \cdot \frac{L_{\text{on}}}{L_{\text{off}}}$$
   *算例（取 $q_{\text{on}} = 70\%$）*：当 $L_{\text{on}} / L_{\text{off}} = 10$ 时，条数比须为 **`1 : 4.3`**；当 $L_{\text{on}} / L_{\text{off}} = 20$ 时，条数比须为 **`1 : 8.6`**。
4. **强模型蒸馏三档优先级**：
   - **Tier 1（首选，最低 KL）**：同系更强 Qwen 旗舰对去污染问题库做双模式拒绝采样 + 符号验真，或「参数线性插值合并原版权重 → 同系教师 OPD → 短跑 RL」。
   - **Tier 2（Qwen 血统开源蒸馏）**：`open-thoughts/OpenThoughts3-1.2M`（QwQ Math+Science 子集，去 Code）、`nvidia/Nemotron-Post-Training-Dataset-v2` 中**按 generator/source 元数据拆分出的 Qwen 生成子集**（去 Code/Tool）。
   - **Tier 3（异源 DeepSeek-R1 / GPT-4V 蒸馏）**：占通用 `Think On` 监督 token **`≤ 25–30%`**，包含 `Nemotron v2` 中的 **DeepSeek-R1 生成子集**及 R1/GPT-4V 视觉蒸馏集；入训前做长度截尾、去口头禅并统一 Qwen `<think>` 模板。

### 5.2 通用五板块四层开源数据集全表（全部剔除 Code / Agent / Tool）

| 阶段层 | 板块 | 开源数据集（HF Repo ID） | 属性 / 过滤要点 |
|---|---|---|---|
| **PT（中训练）** | 理科 | `HuggingFaceTB/finemath`（`4plus`）、`nvidia/Nemotron-CC-v2`、`BAAI/CCI4.0-M2-Base`（arXiv/数理） | 无对话外壳、无 `<think>`、剥离代码 |
| **PT（中训练）** | 多模态视觉 | `allenai/pixmo-cap`、`HuggingFaceM4/FineVision`（转客观图注）、`BAAI/Infinity-MM`（Stage 1/2） | 客观视觉描述，不混入审核指令词 |
| **PT（中训练）** | 世界知识与政史地 | `BAAI/CCI4.0-M2-Base`（百科/教育）、`HuggingFaceFW/fineweb-edu`、多语 `Wikipedia + Wikidata + WIT` | 干净的政史地事实与视觉实体底座 |
| **PT（中训练）** | 欧盟 15 语 + 美洲多语 | `HuggingFaceFW/fineweb-2`（`FineWeb2-HQ`）、原生多语 `Wikipedia + WIT` | 按欧盟 15 语 + 美洲 `es/pt/fr/en` 抽取 |
| **SFT · `Think On`** | 理科与多语（蒸馏） | `open-thoughts/OpenThoughts3-1.2M`（Tier 2，QwQ）；`nvidia/Nemotron-Post-Training-Dataset-v2`（**Qwen 子集 Tier 2；DeepSeek-R1 子集 Tier 3**） | 按 generator 字段拆分定级，剔除 Code/Tool |
| **SFT · `Think On`** | 理科（R1 蒸馏 + 非蒸馏） | `open-r1/OpenR1-Math-220k`、`a-m-team/AM-DeepSeek-R1-Distilled-1.4M`、`Congliu/Chinese-DeepSeek-R1-Distill-data-110k`（Tier 3）；`MegaScience/MegaScience`、`EricLu/SCP-116K`、`zwhe99/DeepMath-103K` | 异源 R1 计入上限；补齐物化生高难推理 |
| **SFT · `Think On`** | 多模态理科（蒸馏） | `Osilly/Vision-R1-cold`、`Fancy-MLLM/R1-Onevision`、`Xkev/LLaVA-CoT-100k`、`MAmmoTH-VL/MAmmoTH-VL-Instruct-12M`（STEM CoT 子集） | 图像 pHash + 题干严格排重 |
| **SFT · `Think On`** | 指令遵循 | `nvidia/Nemotron-Post-Training-Dataset-v2`（IF `Reasoning ON`，按 generator 定级）；`nvidia/Nemotron-System-User-Instruction-Hierarchy-v1`（**仅含题面与校验规约，无目标回答，须用同系 Qwen 教师补采并验真**） | 剔除 Code/Tool |
| **SFT · `Think Off`** | 纯文本与政史地直答 | `nvidia/Llama-Nemotron-Post-Training-Dataset` & `v2`（原生 `Reasoning OFF`）、`HuggingFaceTB/smoltalk2`（`no_think`）、`m-a-p/COIG-CQIA`（`wiki/zhihu/exam`）、`BAAI/Infinity-Instruct`（去 Code） | 渲染空 `<think>\n\n</think>\n`；与 `CMMLU/C-Eval` 排重 |
| **SFT · `Think Off`** | 欧美多语直答 | `CohereForAI/aya_dataset` & `aya_collection` | 按目标欧/美语种筛客观问答 |
| **SFT · `Think Off`** | 多模态感知/多图/空间/OCR/多语视觉 | `FreedomIntelligence/ALLaVA-4V`、`HuggingFaceM4/FineVision`（直答）、`HuggingFaceM4/Docmatix`、`TIGER-Lab/Mantis-Instruct`、`jasonzhango/SPAR-7M`、`neulab/PangeaInstruct`、`Encyclopedic-VQA`（仅训练集） | 核对混合集子集许可；`allenai/pixmo-points` 仅研究用途 |
| **SFT · `Think Off`** | 指令遵循 | `allenai/tulu-3-sft-personas-instruction-following`、`ChrisDing1105/MMIF-23k`（**仅 `v1/sft` 切分**）、`nvidia/Nemotron-Post-Training-Dataset-v2`（IF `Reasoning OFF`）；`Instruction-Hierarchy-v1` 补采直答 | 严禁与 `IFEval/IFBench/MM-IFEval` 题干重合 |
| **RL** | 纯文本/多语理科可验证 | `SynthLabsAI/Big-Math-RL-Verified`、`zwhe99/DeepMath-103K`、`BytedTsinghua-SIA/DAPO-Math-17k`、`EricLu/SCP-116K`（可验子集）；中低资源欧语翻译题干复用符号真值 | 精确/符号验真奖励 |
| **RL** | 多模态理科与抗幻觉 | `TIGER-Lab/ViRL39K`、`FanqingM/MM-Eureka-Dataset`；`openbmb/RLAIF-V-Dataset`、`yifanzhang114/MM-RLHF` | 规则奖励 / 视觉忠实度防幻觉 |
| **RL** | 指令遵循可验证 RL | 基于与 `IFEval/IFBench` 独立的多约束组合与严格 JSON Schema 构造程序可验证 Prompt | 100% 确定性程序校验奖励 |

### 5.3 `Qwen3.8-Flash-Next` 分阶段起始配比表（实验起点，垂类/通用比例为待验证参数）
| 阶段 | 垂域 : 通用比例（实验参数） | 通用池内部起始结构 | 关键护栏 |
|---|---|---|---|
| **CPT（PT 性质）** | `45–55%` : **`45–55%`**（Token 比） | 视觉 PT `35%` · 世界知识与欧美多语 PT `35%` · 理科/LaTeX PT `30%`（**不含 IF 对话数据**） | 零 `<think>`、零对话外壳 |
| **SFT（双模式融合）** | `65–75%` : **`25–35%`**（**有效监督 Token 比**） | **仅锁 Token 目标 `q_on=65–75% : q_off=25–35%`**，条数比由 `recipes.py` 按真实 $L_{\text{on}}/L_{\text{off}}$ 反推；五板块：**理科 `35%` / 多模态视觉 `20%` / 欧美多语 `15%` / 客观世界知识政史地 `15%` / 指令遵循 `15%`** | 异源 R1 蒸馏占通用 `Think On` token `≤ 25–30%`；保留短/中/长三档推理长度 |
| **RL / OPD** | 垂域可验证 + 通用防退化 | Prompt 比 **`Thinking : Non-Thinking ≈ 4 : 1`** | 非零 KL 锚（`beta=0.02`）+ CHORD SFT 托底 |

### 5.4 垂类训练数据池：IP 知识与品牌知识（不新增评测板块，不占用五板块通用配额）

```text
训练数据池
├── 垂类数据（不新增 Benchboard 评测板块，与 IP Flywheel / DLC / Assert 通过实体 ID 与来源清单对齐）
│   ├── 既有业务数据
│   ├── IP 知识（作品、系列、角色、别名、形态、皮肤、服饰、道具、官方形象与视觉特征）
│   └── 品牌知识（品牌、企业、产品线、型号、Logo、字标、图形标、包装、纹样、经典产品外观）
└── 通用数据
    └── 保留五板块设计（SFT 起始配比 35 / 20 / 15 / 15 / 15，不被垂类数据摊薄）
```

> [!IMPORTANT]
> **监督边界护栏**：CPT 学习实体事实及客观视觉特征；SFT 学习识别、描述与证据表达。**严禁将“角色身份”“原创 vs 二创关系”“最终业务处置结论”混成同一个监督标签。**

#### (A) 动漫、游戏、影视 IP 知识
| 数据集 | 规模与核心内容 | 推荐用途与清洗/许可边界 |
|---|---|---|
| **`Wikidata`** | 多语言实体、别名、角色、作品、系列关系 | **CPT 首选（CC0）**，建立多语实体知识骨架 |
| **`Bangumi Archive`**（`bangumi/Archive`） | 中日文作品名、角色介绍、角色与作品关系、声优关系 | **CPT 首选**，补充中文二次元知识（遵守 Bangumi 版权声明） |
| **`Danbooru Dataset CSV`**（`StoryAura/Danbooru-Dataset-csv`） | `danbooru_character_tags_corrected.csv`（329,747 行：角色/作品/别名/本体与变体）+ `danbooru_character_appearance_corrected.csv`（74,162 行：外貌/服饰/换装） | **CPT + SFT 优先引入**；部分标签来自自动统计与模型推断，入训前须清洗 |
| **`AniGamePersonaCaps`**（`mrzjy/AniGamePersonaCaps`） | 约 63.4 万条角色记录，来自 3,860 个 Fandom Wiki 站点 | **条件候选（图文 CPT / 视觉描述 SFT）**；人工外貌描述覆盖率仅约 18%，且须核对 Wiki 许可 |

#### (B) 品牌、商标与商品知识
| 数据集 | 规模与核心内容 | 推荐用途与清洗/许可边界 |
|---|---|---|
| **`Amazon Berkeley Objects (ABO)`** | 147,702 件商品、398,212 张商品图，含品牌、型号、材质、品类 | **图文 CPT + SFT 首选**（AWS 官方确认 2023 年起全部资产为 **CC BY 4.0**） |
| **`Wikidata (P1716)`** | 品牌、制造商、所有者、产品关系 | **CPT 首选（CC0）** |
| **`USPTO Trademark`** | 截至 2024 年 3 月约 1,270 万条美国商标申请/注册记录 | **CPT 补充**（商标、主体与商品类别知识） |
| **`USDA Branded`** | 品牌所有者、商品条码、食品类别 | **CPT 补充（CC0）** |
| **`Open Food Facts`**（`openfoodfacts/product-database`） | 商品品牌、包装、条码、品类、多语信息 | 消费品知识与包装 OCR（遵守相关许可） |
| **`LogoDet-3K`**（`Wangjing1551/LogoDet-3K-Dataset`） | 3,000 类 Logo、158,652 张图片、194,261 个标注框 | **暂列候选**（原作者仓库未明确图片商训许可，不直入生产） |

### 5.5 YAML 配方 Schema 与防污染红线
- `configs/recipes/*.yaml` 统一声明 `stage`、`target_model`、`accounting_unit`、`q_on_target`（而非硬编码条数比）、`pillar_weights`、`distill_tier_caps`、`sources[]`（含 `generator_family`、`tier`、`license_status`）与 `decontam_targets`（自动引用五板块全部冻结评测集，含 `IFEval / IFBench / Multi-IF / MM-IFEval / JSONSchemaBench`）。
- **防污染排重**：文本三路（精确哈希 + 13-gram + 跨语种语义近邻）+ 图像二路（SHA256 + pHash/视觉嵌入近邻）；混合集（如 `FineVision`）逐子集登记许可；`LogoDet-3K`、`allenai/pixmo-points` 等未获商训许可数据默认拦截。

---

## 六、已定边界 vs 留给后续 `writing-plans`

- **本文档已定死**：独立根目录 `Benchboard/` 架构、五板块快/全档与 Holdout 留出视图、EU 15 语 + 美洲语种包、Fast Gate 预算控量、三层全量去代码过滤（含图片 OCR）、`32×32` 网格与完整上下文预检、三形态 `<think>` 剥离、官方 `temperature=1.0` Thinking 基线、无冲突续跑主键、`T=C+I+N+E` 四分法、三态统计门禁、Token 驱动的 `Think On/Off` 条数反推公式、修正后的蒸馏分级，以及 IP/品牌垂类训练数据池。
- **留给文档获批后的实施计划（`writing-plans`）**：创建 `Benchboard` 包与配置文件、锁定 `EvalScope` / `VLMEvalKit` 版本、实现 `probe / fetch / subsets / runner / judge / anomalies / aggregate / recipes` 与 4 个轻量 HF 适配器、生成 3 份通用配方 + 1 份 IP/品牌垂类源清单 YAML、补齐全离线单元测试并跑通冒烟验证。
