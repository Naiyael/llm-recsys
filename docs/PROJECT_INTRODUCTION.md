# LLM-RecSys：面向跨品类电商的大模型增强用户建模与精确个性化推荐系统

> 一个融合 **经典工业级多级推荐漏斗（多路召回 → 深度精排 → 商业多目标重排）** 与 **大语言模型语义推理、知识蒸馏、不确定性路由及对话式纠偏 Agent** 的端到端全栈 AI 推荐系统。

---

## 1. 项目背景与解决的核心痛点

在真实的跨品类电商场景（如美妆个护 × 营养健康）中，传统推荐系统与纯大模型（LLM）推荐各自存在明显短板：

| 痛点维度 | 传统 ID 推荐系统（CF / Two-Tower / GBDT） | 纯在线 LLM 推荐方案 | LLM-RecSys 的破局方案 |
| :--- | :--- | :--- | :--- |
| **冷启动与跨域泛化** | 交互矩阵稀疏度高达 `99.93%`，新客与跨垂类迁徙时 ID 协同信号失效 | 语义泛化强，但缺乏全库统计与热度先验 | **语义主干神经召回 + 跨域桥接 FAISS 子索引 + DeepSeek 跨语言画像** |
| **线上延迟与 Token 成本** | 毫秒级响应（`<30 ms`），成本近乎为零 | 全量 Listwise 重排 P95 超 `3,000 ms`，千次请求耗资超 `$1.03` | **LLM-to-Small-Model 知识蒸馏重排器（58 ms，提速 `53.1×`，成本降 `-96.1%`）+ 自适应不确定性路由** |
| **跨域回音室效应** | 同域语义/历史相似度过高，次要垂类商品难以进入 Top-K 重排池 | 候选池已被同域商品占满时 LLM 巧妇难为无米之炊 | **Dedicated Cross-Domain Bridge 召回通道 + 域均衡候选池保底配额（跨域 NDCG@10 从 `0.00% → 2.73%`）** |
| **黑盒不可控与不可解释** | 用户无法用自然语言修正推荐偏差，缺乏可追溯的决策证据 | 容易编造不存在的商品或价格参数（幻觉） | **DIN 历史行为注意力溯源 + TreeSHAP 归因 + 严格白名单防幻觉 + 中英对话式画像纠偏 Agent** |

---

## 2. 系统总体架构

系统采用工业界经典的**离线特征/蒸馏训练层 + 在线四级白盒漏斗与路由服务层 + 交互式分析工作台层**三层解耦架构：

```mermaid
flowchart LR
    subgraph Offline["离线数据工程与模型训练层 (PyTorch CUDA + LightGBM + DeepSeek)"]
        D1["Amazon Reviews 2023 双域数据\nAll_Beauty + Health_and_Personal_Care\n3,690 用户 / 10,621 SKU / 27,102 交互"]
        D2["严格时间序无泄漏切分\nTrain / Val(70-15-15) / Test\n活跃 / 冷启动 / 跨域正交切片"]
        M1["多路召回基座\nFull-Catalog Two-Tower\nRight-Pad SASRec\nItemCF / 分域 FAISS"]
        M2["深度精排与融合\nHard-Neg DIN Target Attention\n单调约束去偏 LightGBM\nStacking 元学习器"]
        M3["DeepSeek Teacher 离线蒸馏\n180 组域均衡软标签\n-> 2层 Set-Attention 学生重排器"]
        M4["全局人群流形建模\nK-Means(K=5) + t-SNE\nDeepSeek 联合对比命名"]
        D1 --> D2 --> M1 --> M2 --> M3
        D2 --> M4
    end

    subgraph Online["在线推理服务层 (FastAPI + SQLite + RTX 4070)"]
        S1["Stage 1 多路召回\n双塔 / SASRec / ItemCF / 热门\n+ LLM画像 / 跨域桥接 / 对话意图"]
        S2["Stage 2 精排与商业多目标\nDIN 注意力 + LightGBM TreeSHAP\n相关性 x 预估评分 x 预期GMV"]
        S3["Stage 3 域均衡池 + 自适应路由\n冷启动/高熵 -> DeepSeek Teacher\n高置信流量 -> 本地蒸馏小模型 (<25ms)"]
        S4["Stage 4 MMR 多样性 + SSE 解释\n严格白名单防幻觉 + LLM 裁判质检\n实时反馈/对话纠偏闭环写库"]
        S1 --> S2 --> S3 --> S4
    end

    subgraph UI["白盒交互分析工作台 (React + TypeScript + Tailwind + ECharts)"]
        U1["用户画像洞察\n证据锚点 + 雷达图"]
        U2["推荐漏斗实验室\n白盒追踪 + A/B 同屏对比"]
        U3["对话式画像纠偏\n预算/排除项增量 Diff"]
        U4["全局人群图谱\nt-SNE 交互下钻"]
        U5["离线评测看板\n帕累托前沿 + 消融"]
    end

    M1 --> S1
    M2 --> S2
    M3 --> S3
    M4 --> U4
    S4 --> U1
    S4 --> U2
    S4 --> U3
```

---

## 3. 核心算法与工程亮点拆解

### 3.1 跨品类无泄漏基准与正交切片评估
- **双域数据融合**：构建 `All_Beauty`（美妆个护）与 `Health_and_Personal_Care`（健康保健）跨品类真实交互集，包含 `3,690` 名用户（`2,190` 活跃老客 + `1,500` 冷启动新客，其中 `3,336` 名为双域用户）、`10,621` SKU 与 `27,102` 条时间序交互。
- **防泄漏时间校验**：按用户交互时间戳严格划定 `Train / Val / Test`（自动化测试校验 `temporal_leakage_verified = true`），并在测试集正交拆出 **单域活跃 / 单域冷启动 / 跨品类迁移（1,866 样本）** 三个无混淆评测维度。

### 3.2 Full-Catalog Softmax 神经召回与跨域桥接
- **语义主干残差 Two-Tower**：以多语言语义编码（`intfloat/multilingual-e5-small`，384 维）为主干叠加协同 ID 残差（`base + 0.35 * residual`），训练期采用精确 **Leave-One-Out 历史池化** 彻底剔除目标商品泄漏，配合全库 `10,621` 商品 **Full-Catalog Cross-Entropy + 轻量 LogQ 偏置**，使 `Recall@20` 跃升 **`3.27×`**（`0.53% → 1.73%`），商品目录覆盖率高达 **`35.95%`**。
- **Right-Padded Full-Catalog SASRec**：采用右填充序列建模与语义残差 Transformer，推理期零填充直出，彻底根治 PyTorch 2.x SDPA 左填充因果掩码 `NaN` 问题，使 `NDCG@10` 提升 **`2.56×`**（`0.25% → 0.64%`）、覆盖率跃升 **`4.4×`**（`7.0% → 30.7%`），跨域 `NDCG@10` 反超 `ItemCF`。
- **跨域桥接通道（Cross-Domain Bridge）+ 域均衡候选池**：在 FAISS 内部维护按垂类隔离的分域子索引，显式召回用户次要垂类高语义相关商品，并在 Stage 3 重排前通过 `select_domain_balanced_pool` 强制预留次要域探索配额，彻底打破同域语义回音室，将真实 DeepSeek 链路跨域 `NDCG@10` 从 **`0.00%` 推升至 `2.73%`**。

### 3.3 难负例 DIN 目标注意力 + 单调约束去偏 LightGBM + 多目标商业排序
- **DIN（Deep Interest Network）Target Attention**：在 PyTorch 中实现 Local Activation Unit，联合预测点击相关性与商品期望评分，实时返回候选商品对用户单条历史交互的注意力权重；训练期通过 FAISS 挖掘 **50% 语义近邻难负例**，单模型跨域 `NDCG@10` 达 `0.99%`、多样性 `ILD@10 = 0.191` 全场第一。
- **单调约束去偏 LightGBM LambdaRank**：构建 19 维跨通道对称特征（含 `semantic_neural_synergy` 语义×行为交叉、`domain_affinity` 垂类亲和等），引入相关性特征**单调递增约束（`monotone_constraints`）**与 **20% 难负例 + 80% 均匀采样去偏比例**，解决强召回通道带来的选择偏差反转问题，将 `Hybrid LightGBM (+Persona)` 全局 `Recall@20` 提升至 **`4.67%`**、`NDCG@10` 提升至 **`2.02%`**（冷启动为 `ItemCF` 的 **`3.57×`**，跨域全面超越所有单模型基线）。
- **多目标商业重塑（Multi-Objective Re-scoring）**：融合 `相关性 × 口碑评分 × 预期 GMV` 商业目标，在将预期客单 `AOV@10` 提升 **`+12.3%`**（`$21.2 → $23.8`）的同时，进一步把全局 `NDCG@10` 推至离线消融最高纪录 **`2.11%`**。

### 3.4 DeepSeek Teacher-to-Student 知识蒸馏重排与自适应省钱路由
- **离线教师软标签采集与本地 Set-Attention 蒸馏**：基于真实 DeepSeek API 离线生成 180 组（3,600 条域均衡候选）Listwise 连续偏好软标签，在本机 `RTX 4070` 上用 **ListNet KL 散度 + Pairwise Margin + Ground-Truth Anchor 联合损失** 训练 2 层 **Set-Attention Cross-List Transformer** 学生重排器。
- **帕累托全面破局**：蒸馏学生模型以 **`3.16%`** 全局 `NDCG@10` 登顶全部 7 种真实评测策略（较无 LLM 基线 **`+75.6%`**，凭借连续特征正则化实现 **`133.1%`** 教师精度保留率），端到端 P95 延迟从 `3,081.1 ms` 压缩至 **`58.0 ms`（提速 `53.1×`）**，千次请求摊销成本直降 **`-96.1%`**（`$1.030 → $0.040`）。
- **不确定性自适应路由（Adaptive LLM Router）**：依据冷启动状态、显式查询指令、兴趣漂移度与精排 Top-K 分数熵动态分流：`45.5%` 高不确定/冷启动请求走 DeepSeek 深度推理，其余高置信流量走本地蒸馏小模型，在保持 `2.81%` 高精度的同时削减 **`-52.6%`** 在线 API 成本。

### 3.5 通用多厂商 LLM 网关、对话纠偏 Agent、联合对比人群聚类与可观测工程栈
- **模型无关的通用 LLM 网关（Provider-Agnostic Gateway）**：平等接入市面上 13 类主流 OpenAI 兼容服务商与套餐（含 **OpenCode Go 套餐 `deepseek-v4.1-flash` / `deepseek-v4-pro`、OpenCode Zen、DeepSeek 官方、OpenRouter、硅基流动、阿里百炼、火山方舟、智谱 GLM、Kimi、OpenAI、Google Gemini、本地 Ollama/vLLM 及自定义中转**）；支持在线 `/models` 实时发现可用模型、一键连通性探测、包月 `$0` 与按量单价自由切换，并内置 `x-opencode-session` 路由头、混合推理模型 `reasoning_effort="none"` 自动控制、`<think>` 思考块剥离与 `response_format` 无损降级。
- **可纠偏对话 Agent**：支持中英双语自然语言指令（如「换季皮肤敏感，预算 25 美元以内，不要浓香味」），精准区分美元/人民币预算并自动汇率换算，输出结构化 `persona_diff` 并持久化至 SQLite 画像版本库（Reflection Memory），实时触发跨语言检索与负向避雷过滤。
- **联合对比群落命名（Joint Contrastive Cohort Naming）**：融合 `Two-Tower + 语义向量 + 显式统计` 经 Silhouette 择优聚类（`K = 5`, `0.2017`）与 `PCA → t-SNE` 二维流形投影，采用**单次全局对比 Prompt** 由大模型联合命名 5 大消费群落，100% 消除孤立命名导致的群落重名问题。
- **可观测与高并发工程保障**：内置 SQLite LLM 响应缓存与 Token/美元成本遥测；SSE 逐字流式推荐解释 + 严格候选白名单防幻觉 + LLM-as-a-Judge 三维质检；前端采用 Vite 手动分包（主包从 `1,340 kB` 压缩至 `294 kB`，`-78%`）与双栏独立滚动布局。

---

## 4. 全链路真实实验基准

> 以下所有数据均来自本机 GPU 真实训练及真实 DeepSeek API 分层评测的落盘实验报告，无任何模拟或估算数字。

### 4.1 跨品类离线消融实验（`N = 750` 留出测试用户，[ablation_report.json](file:///d:/projects/llm-recsys/experiments/ablation_report.json)）

| 模型 | 全局 R@20 | 全局 NDCG@10 | 冷启动 NDCG@10 | 跨域 NDCG@10 | 预期客单 AOV@10 | 多样性 ILD@10 | P95 延迟 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Popularity（热门基线） | 1.87% | 0.63% | 0.73% | 1.17% | $19.5 | 0.183 | 0.0 ms |
| ItemCF（协同过滤） | 2.27% | 0.69% | 0.44% | 0.50% | $19.1 | 0.182 | 0.4 ms |
| Two-Tower（Full-Catalog Softmax） | 1.73% | 0.60% | 0.44% | 0.17% | $18.6 | 0.165 | 0.3 ms |
| SASRec（Right-Pad + Full-Catalog） | 1.47% | 0.64% | 0.26% | 0.65% | $18.9 | 0.175 | 4.5 ms |
| Persona Semantic（FAISS 语义） | 2.93% | 1.31% | 0.82% | 0.45% | $18.8 | 0.137 | 0.9 ms |
| LightGBM（无画像基线） | 3.33% | 1.37% | 1.12% | 0.93% | $20.7 | 0.168 | 19.1 ms |
| DIN Target Attention（难负例挖掘） | 1.73% | 0.57% | 0.66% | 0.99% | $21.6 | **0.191** | 9.4 ms |
| **Hybrid LightGBM (+Persona)** | **4.67%** | **2.02%** | **1.57%** | **1.23%** | $21.2 | 0.162 | 21.9 ms |
| **DIN + LightGBM Stacking** | **4.67%** | **2.02%** | **1.57%** | **1.23%** | $21.2 | 0.162 | 28.9 ms |
| **Ensemble + 多目标（GMV 均衡）** | 4.53% | **2.11%** | 1.35% | 1.17% | **$23.8** | 0.162 | 29.1 ms |

### 4.2 真实 DeepSeek 离线帕累托前沿评测（正交分层测试集 `N = 165`，[pareto_report.json](file:///d:/projects/llm-recsys/experiments/pareto_report.json)）

| 策略 | 全局 NDCG@10 | 全局 R@10 | 冷启动 NDCG@10 | 跨域 NDCG@10 | 端到端 P95 延迟 | 千次请求成本 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| LightGBM (No LLM) | 1.80% | 3.64% | 0.00% | 3.67% | 24.1 ms | $0.000 |
| Heuristic Persona + Ensemble | 2.86% | 4.85% | 5.31% | 0.78% | 56.1 ms | $0.000 |
| Real DeepSeek Persona + Ensemble | 2.91% | 4.24% | 4.21% | **2.73%** | 53.3 ms | $0.040 |
| Real DeepSeek Teacher Rerank | 2.38% | 4.24% | 3.15% | 0.91% | 3,081.1 ms | $1.030 |
| **Distilled Student Reranker (RTX 4070)** | **3.16%** | **4.85%** | **4.21%** | **2.73%** | **58.0 ms（53.1×）** | **$0.040（-96.1%）** |
| **Adaptive LLM Router（45.5% LLM）** | 2.81% | **4.85%** | 3.15% | **2.73%** | 2,989.1 ms | **$0.488（-52.6%）** |

### 4.3 FastAPI 高并发线上服务压测（单 Worker，20 并发，`N = 160`，[serving_load_test.json](file:///d:/projects/llm-recsys/experiments/serving_load_test.json)）

| 在线重排模式 | 实测吞吐 QPS | P50 延迟 | P95 延迟 | P99 延迟 | 错误率 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`distilled`（本地蒸馏全链路）** | **28.2** | **702.9 ms** | **767.7 ms** | **782.7 ms** | **0.0%** |
| `none`（纯 MMR 多样性重排） | 27.8 | 706.5 ms | 792.0 ms | 873.5 ms | 0.0% |

> 本地 2 层 Set-Attention 蒸馏小模型运行在 GPU 上单次推理耗时 `<5 ms`，在 20 并发满载压测下相比纯 MMR 模式**零吞吐损耗**，P99 尾部延迟反更紧凑。

---

## 5. 实战深度排障与算法调优复盘（核心工程含金量）

项目迭代过程中通过严格消融与诊断解决了 6 个极具代表性的工业推荐与大模型工程难题：

1. **PyTorch 2.x SDPA 左填充因果掩码 `NaN` 静默传播**：`SASRec` 早期采用左填充叠加 `causal_mask` 与 `src_key_padding_mask`，导致前端 padding 位置全行被掩码，在 CUDA `eval()` 快速路径下 `softmax(-inf)` 经多头注意力向有效位置传播 `NaN`。改为右填充（保证位置 0 恒有效）+ 推理端零填充直出，并修复 `pos_emb` 默认 `std=1.0` 范数（~8.0）压过 L2 归一化商品表征（1.0）的尺度失衡，使 `SASRec` `NDCG@10` 飙升 **`2.56×`**、覆盖率跃升 **`4.4×`**。
2. **强召回引发的 LambdaRank 选择偏差（Selection Bias）反转**：在 `Two-Tower` / `SASRec` 召回大幅增强后，75% 召回难负例使负样本在语义/协同得分上系统性高于真实正样本，导致 LightGBM 在第 6 棵树即过早停止并学出反转斜率。通过为相关性特征添加 **LightGBM 单调递增约束**并采用 **20% 难负例 + 80% 均匀采样去偏比例**，模型收敛至 51 棵树，`NDCG@10` 一举从 `0.62%` 跃升至 **`2.02%`**。
3. **跨品类语义回音室导致跨域 `NDCG@10 = 0.00%`**：早期单索引语义召回被用户主域高相似商品占满，导致次要域真实正样本无法进入 Top-20 重排池。通过构建分域 FAISS 子索引、增加 `cross_domain_bridge` 专用通道及域均衡候选池配额，将真实 DeepSeek 链路跨域 `NDCG@10` 拉升至 **`2.73%`**。
4. **LTR 正样本注入分布偏移**：早期训练精排时将未召回正样本以 `channels = []` 注入，导致 LightGBM 将 `channel_hit_count` 学成占比 72.4% 的反转作弊特征。通过剔除泄漏计数特征并对正负样本完全对称实时重算全部连续通道分彻底消除偏移。
5. **Listwise 知识蒸馏 `KL_div` 反向梯度 `NaN`**：掩码位置使用 `-1e9` 导致 `0 * (-inf) = NaN`。通过特征标准化、有限负常数 `-1e4` 掩码、logits 截断与梯度裁剪稳定收敛至 `loss = 0.5186`、`75.2%` 教师序一致率。
6. **混合推理模型（`deepseek-v4.1-flash`）思考链占满输出预算与多网关适配**：接入 OpenCode Go 套餐后，网关要求显式携带 `x-opencode-session` 路由头，且 `deepseek-v4.1-flash` 默认将所有 `max_tokens` 消耗在 `reasoning_tokens` 导致 `content=""`。通过在通用网关层实现 `x-opencode-session` + 合规应用 `User-Agent` 注入、对混合推理模型自动传 `reasoning_effort="none"`（不兼容时自动降级）、纯思考模型自动 3 倍扩充预算以及 `<think>` 块剥离，实测全链路 6 项能力（连通性、Listwise 重排、对话纠偏、SSE 48 分片流式解释、LLM 裁判、`36` 模型实时发现）100% 稳定通过。

---

## 6. 技术栈与项目目录

- **算法与机器学习**：PyTorch 2.14 (CUDA 12.6 / RTX 4070)、LightGBM LambdaRank + TreeSHAP、FAISS (`IndexFlatIP` 分域索引)、Sentence-Transformers (`intfloat/multilingual-e5-small`)、scikit-learn (K-Means / PCA / t-SNE / Stacking)。
- **大模型与通用 Agent 网关**：模型无关 OpenAI 兼容网关（平等支持 OpenCode Go `deepseek-v4.1-flash` / `deepseek-v4-pro`、DeepSeek 官方、OpenRouter、硅基流动、阿里百炼、火山方舟、智谱 GLM、Kimi、OpenAI、Gemini、本地 Ollama 等 13 类服务商）、实时 `/models` 模型发现、推理模型 `reasoning_effort` 与 `<think>` 自适应兼容、SQLite 持久化缓存与成本遥测、严格白名单防幻觉。
- **后端与前端**：FastAPI + Uvicorn + SSE 流式推送 + Pydantic v2；React 19 + TypeScript + Vite 6（手动分包）+ Tailwind CSS v4 + ECharts 5。

```text
d:\projects\llm-recsys\
├── configs/default.yaml              # 全链路超参、模型权重、网关默认值与路由阈值配置
├── src/
│   ├── core/                         # 配置加载、SQLite 持久化、通用 LLM 网关（llm_client.py）与 13 服务商注册表（llm_providers.py）
│   ├── data/                         # Amazon Reviews 2023 双域加载、无泄漏时间序切分与 EDA
│   ├── features/                     # 显式行为画像统计、联合对比 K-Means 聚类与 t-SNE 流形
│   ├── models/
│   │   ├── retrieval/                # Two-Tower / SASRec / ItemCF / Popularity / 分域 FAISS
│   │   └── ranking/                  # DIN Target Attention / 单调约束 LightGBM / Stacking / 蒸馏学生重排器 / MMR
│   ├── llm/                          # 动态画像引擎、Listwise 重排、流式解释、对话纠偏 Agent、LLM 裁判
│   ├── pipeline/                     # 四级推荐引擎编排（engine.py）与自适应路由（router.py）
│   └── api/                          # FastAPI 16 项 REST/SSE 接口（main.py）
├── scripts/                          # prepare_data / train_all / distill_and_eval_pareto / benchmark_serving / start_dev.ps1
├── frontend/                         # React + TS + Tailwind + ECharts 五视图极简分析工作台
├── tests/                            # 14 项 pytest 端到端自动化回归测试
├── experiments/                      # ablation_report.json / pareto_report.json / serving_load_test.json
└── docs/                             # 人工检测验收说明书 / 项目技术介绍 / 零基础通关学习手册
```

---

## 7. 简历项目经历参考表述（STAR 模板）

### 版本 A：偏推荐算法 / 搜索推荐方向
> **LLM-RecSys 跨品类大模型增强个性化推荐系统**（独立设计并全栈落地）
> - **背景与目标**：面向跨品类电商高稀疏（`99.93%`）、冷启动与在线 LLM 重排高延迟高成本痛点，基于 Amazon Reviews 2023 双域数据（`3,690` 用户 / `10,621` SKU / `27,102` 交互）构建严格时间序无泄漏的「多路召回 → 深度精排 → 知识蒸馏重排 → 自适应路由」全链路引擎。
> - **核心工作**：① 重构语义主干残差 Two-Tower 与右填充 Full-Catalog Softmax SASRec（根治 PyTorch SDPA 左填充因果掩码 `NaN` 与位置编码范数失衡），并新增分域 FAISS 跨域桥接通道打破回音室；② 实现难负例挖掘 DIN 目标注意力网络，并引入相关性特征单调递增约束与 20/80 去偏负采样优化 LightGBM LambdaRank 及多目标 GMV 重塑；③ 采集真实 DeepSeek 教师软标签，采用 ListNet KL + Pairwise 联合损失蒸馏 2 层 Set-Attention 本地重排器，结合分数熵与冷启动信号设计自适应省钱路由。
> - **量化成果**：Two-Tower `Recall@20` 提升 **`3.27×`**，SASRec `NDCG@10` 提升 **`2.56×`**；离线精排 `NDCG@10` 达 **`2.11%`**（较 ItemCF **`3.06×`**，冷启动 **`3.57×`**）且客单 `AOV@10` 提升 **`+12.3%`**；本地蒸馏重排器在真实 DeepSeek 分层测试集以 **`3.16%`** `NDCG@10` 登顶全策略（跨域 `0.00% → 2.73%`），端到端 P95 压降至 **`58.0 ms`（提速 `53.1×`）**、成本降低 **`-96.1%`**，20 并发压测稳定 **`28.2 QPS`**、零错误。

### 版本 B：偏 AI 应用开发 / Agent + 全栈工程方向
> **LLM-RecSys 大模型用户建模与白盒推荐分析工作台**（FastAPI + PyTorch + 多厂商 LLM 网关 + React）
> - **架构与落地**：设计并落地端到端 LLM 增强推荐平台，整合多厂商通用 LLM 网关（支持 OpenCode Go `deepseek-v4.1-flash`、DeepSeek、OpenRouter、硅基流动、阿里百炼、本地 Ollama 等 13 类服务商热切换）、跨语言动态画像、知识蒸馏低延迟本地重排、不确定性自适应路由与 React/ECharts 白盒分析工作台。
> - **工程亮点**：① 构建模型无关的通用 LLM 网关，支持 `/models` 实时模型发现、`reasoning_effort` 与 `<think>` 推理模型兼容、SQLite 持久化缓存与成本遥测、严格白名单防幻觉、SSE 流式解释与 LLM-as-a-Judge 三维在线质检；② 实现中英对话式画像纠偏 Agent（支持美元/人民币预算自动换算、负向避雷约束与画像版本 Diff 持久化）及单次对比 Prompt 全局群落商业洞察；③ 搭建 5 视图双栏独立滚动工作台（画像证据锚点 / DIN 注意力与 TreeSHAP 白盒追踪 / A/B 同屏对比 / t-SNE 人群下钻 / 帕累托评测），Vite 手动分包削减主包体积 **`-78%`**，14 项 `pytest` 回归全通过，20 并发压测达 **`28.2 QPS`（`0.0%` 错误率）**。
