<div align="center">

# LLM-RecSys

**面向跨品类电商的大模型增强用户建模与精确个性化推荐引擎**

*Cross-Domain Multi-Channel Retrieval · DIN + Monotonic LambdaRank · Teacher-to-Student Distillation · Adaptive LLM Router · Universal Multi-Provider Gateway*

<p>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/PyTorch-CUDA%2012.6-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch CUDA" />
  <img src="https://img.shields.io/badge/LightGBM-LambdaRank%20%2B%20TreeSHAP-2E8540" alt="LightGBM" />
  <img src="https://img.shields.io/badge/FastAPI-16%20REST%2FSSE%20Endpoints-009688?logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/React%2019-TypeScript%20%2B%20ECharts-61DAFB?logo=react&logoColor=111318" alt="React 19" />
  <img src="https://img.shields.io/badge/Pytest-14%2F14%20Passed-0D6E5D" alt="Tests Passing" />
</p>

</div>

---

## 核心量化指标一览

> 全部基于 **Amazon Reviews 2023 跨品类真实数据**（`All_Beauty + Health_and_Personal_Care`，`3,690` 用户 / `10,621` SKU / `27,102` 时间序交互，零时间泄漏校验通过）在 **RTX 4070 GPU** 与真实大模型 API 上实测产出。

| 维度 | 核心成果 | 对比基线 |
| :--- | :--- | :--- |
| **本地蒸馏重排精度** | **`3.16%`** 全局 `NDCG@10`（全部 7 策略第一） | 较无 LLM 基线 **`+75.6%`**，`133.1%` 教师保留率 |
| **端到端推理提速 & 降本** | **`58.0 ms`** P95 延迟 · **`$0.040 / 1K Req`** | 较在线 DeepSeek 重排提速 **`53.1×`**、成本降 **`-96.1%`** |
| **打破跨域语义回音室** | 真实 LLM 链路跨域 `NDCG@10` **`2.73%`** | 从 **`0.00%` → `2.73%`**，达规则画像 `3.50×` |
| **神经召回与多目标精排** | 离线精排 `NDCG@10` **`2.11%`** · 客单 `AOV@10` **`$23.8`** | 较 ItemCF **`3.06×`**（冷启动 **`3.57×`**），客单 **`+12.3%`** |
| **高并发线上服务吞吐** | **`28.2 QPS`**（20 并发单 Worker 全链路） | `P99 = 782.7 ms`，错误率 **`0.0%`**，较纯 MMR 零损耗 |

---

## 交互式白盒分析工作台预览

### 1. 推荐漏斗白盒实验室（多路召回分布 × DIN 注意力溯源 × LightGBM TreeSHAP × 自适应路由）
![推荐漏斗白盒追踪](docs/assets/funnel_whitebox.png)

### 2. 全局消费群落流形图谱与联合对比商业洞察（K-Means + t-SNE 交互下钻）
![全局消费群落图谱](docs/assets/cohort_atlas.png)

### 3. 真实大模型知识蒸馏与离线帕累托前沿评测看板（精度 × 延迟 × 成本）
![离线消融与帕累托前沿](docs/assets/pareto_benchmarks.png)

---

## 系统总体架构

```mermaid
flowchart LR
    subgraph Offline["离线数据工程与 GPU 蒸馏训练层 (PyTorch CUDA + LightGBM + LLM)"]
        D1["Amazon Reviews 2023 双域数据\n3,690 用户 / 10,621 SKU / 27,102 交互"]
        D2["严格时间序无泄漏切分\nTrain / Val(70-15-15) / Test\n活跃 · 冷启动 · 跨域正交切片"]
        M1["多路召回基座\nFull-Catalog Two-Tower\nRight-Pad SASRec\nItemCF · 分域 FAISS"]
        M2["深度精排与多目标\nHard-Neg DIN Target Attention\n单调约束去偏 LightGBM\nStacking 元学习器"]
        M3["Teacher-to-Student 蒸馏\n180 组域均衡教师软标签\n-> 2层 Set-Attention 重排器"]
        M4["全局人群流形建模\nK-Means(K=5) + t-SNE\n单次联合对比命名"]
        D1 --> D2 --> M1 --> M2 --> M3
        D2 --> M4
    end

    subgraph Online["在线四级漏斗与通用 LLM 网关服务层 (FastAPI + SQLite + RTX 4070)"]
        S1["Stage 1 六路召回\n双塔 · SASRec · ItemCF · 热门\n+ LLM画像 · 跨域桥接 · 对话意图"]
        S2["Stage 2 精排与商业多目标\nDIN 注意力 + LightGBM TreeSHAP\n相关性 x 预估评分 x 预期GMV"]
        S3["Stage 3 域均衡池 + 自适应路由\n冷启动/高熵 -> 在线 LLM 重排\n高置信流量 -> 本地蒸馏小模型 (<25ms)"]
        S4["Stage 4 MMR 去重 + SSE 解释\n严格白名单防幻觉 · LLM 裁判质检\n13 服务商通用网关 · 对话纠偏写库"]
        S1 --> S2 --> S3 --> S4
    end

    subgraph UI["白盒交互工作台 (React 19 + TS + Tailwind v4 + ECharts)"]
        U1["用户画像洞察"]
        U2["推荐漏斗与 A/B 对比"]
        U3["对话式画像纠偏"]
        U4["人群 t-SNE 图谱"]
        U5["帕累托与消融看板"]
    end

    M1 --> S1
    M2 --> S2
    M3 --> S3
    M4 --> U4
    S4 --> U1
    S4 --> U2
    S4 --> U3
    M3 --> U5
```

---

## 核心技术与工程创新

1. **Full-Catalog Softmax 神经召回 + 分域 FAISS 跨域桥接**
   - **Two-Tower & SASRec**：以多语言语义向量（`intfloat/multilingual-e5-small`）为主干叠加协同 ID 残差，采用精确 Leave-One-Out 去泄漏池化与全库 `10,621` 商品 **Full-Catalog Softmax** 消除负采样方差；重构 `SASRec` 为右填充序列并修正位置编码初始化范数，使 `Two-Tower` `Recall@20` 提升 **`3.27×`**（覆盖率 `35.95%`），`SASRec` `NDCG@10` 提升 **`2.56×`**（覆盖率跃升 **`4.4×`** 至 `30.7%`）。
   - **打破跨域回音室**：在 FAISS 内部维护按垂类隔离的子索引（`All_Beauty` / `Health_and_Personal_Care`）并增设 `cross_domain_bridge` 专用召回通道，在 Stage 3 重排前执行 `select_domain_balanced_pool` 次要域配额保底，将真实 LLM 链路跨域 `NDCG@10` 从 **`0.00%` 提升至 `2.73%`**。

2. **难负例 DIN 目标注意力 + 单调约束去偏 LightGBM + 商业多目标**
   - **DIN（Deep Interest Network）**：结合 FAISS Top-35 语义近邻 **50% 难负例挖掘**，联合预测相关性与期望评分，在线实时输出历史行为注意力溯源权重（单模型多样性 `ILD@10 = 0.191` 全场第一）。
   - **单调约束去偏 LambdaRank**：为相关性与语义交叉特征引入 **LightGBM 单调递增约束（`monotone_constraints`）** 与 **20% 难负例 + 80% 均匀采样** 去偏策略，彻底消除强召回选择偏差；叠加「相关性 × 口碑评分 × 预期 GMV」多目标后，离线 `NDCG@10` 创 **`2.11%`** 新高且预期客单 `AOV@10` 同步提升 **`+12.3%`**（`$21.2 → $23.8`）。

3. **LLM-to-Small-Model 知识蒸馏重排器与自适应省钱路由**
   - 离线采集 180 组（3,600 条域均衡候选）真实 DeepSeek Listwise 连续软标签，在 RTX 4070 上基于 **ListNet KL 散度 + Pairwise Margin + Anchor 联合损失** 训练 2 层 **Set-Attention Cross-List Transformer** 本地重排器，实现 **`53.1×` 提速**、**`-96.1%` 成本削减**与 **`133.1%` 教师精度保留率**。
   - **Adaptive LLM Router**：综合冷启动标签、对话纠偏标记、兴趣漂移度与精排 Top-K 分数分布熵动态路由，`45.5%` 高不确定流量走在线大模型，其余走本地蒸馏模型，削减 **`-52.6%`** 在线 Token 成本。

4. **模型无关的通用多厂商 LLM 网关（13 类主流服务商平等接入）**
   - 内置 [llm_providers.py](src/core/llm_providers.py) 注册表，支持在前端弹窗中一键切换 **OpenCode Go 套餐（`deepseek-v4.1-flash` / `deepseek-v4-pro`）、OpenCode Zen、DeepSeek 官方、OpenRouter、硅基流动、阿里百炼、火山方舟、智谱 GLM、月之暗面 Kimi、OpenAI、Google Gemini、本地 Ollama/vLLM 及任意自定义中转网关**。
   - 支持 **在线 `/models` 自动发现可用模型**、一键连通性探测、包月 `$0` 与按量单价自由配置；底层内置 `x-opencode-session` 路由头注入、混合推理模型 `reasoning_effort="none"` 自动防思考链耗尽、`<think>` 块自动剥离、`response_format` 降级容错与 SQLite 持久化缓存遥测。

5. **对话式画像纠偏、联合对比群落洞察与工程级前端**
   - 中英双语对话纠偏 Agent（精准区分美元/人民币预算并自动汇率换算），支持 `persona_diff` 版本化落盘与实时排除过滤；单次对比 Prompt 联合命名 5 大消费群落（100% 互异无撞名）；工作台采用双栏独立滚动与 Vite 手动分包（主包体积 `-78%`）。

---

## 全链路真实实验基准

### 1. 跨品类离线消融实验（`N = 750` 留出测试用户，[ablation_report.json](experiments/ablation_report.json)）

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

### 2. 真实 DeepSeek 离线帕累托前沿评测（正交分层测试集 `N = 165`，[pareto_report.json](experiments/pareto_report.json)）

| 策略 | 全局 NDCG@10 | 全局 R@10 | 冷启动 NDCG@10 | 跨域 NDCG@10 | 端到端 P95 延迟 | 成本（USD / 1K Req） |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| LightGBM (No LLM) | 1.80% | 3.64% | 0.00% | 3.67% | 24.1 ms | $0.000 |
| Heuristic Persona + Ensemble | 2.86% | 4.85% | 5.31% | 0.78% | 56.1 ms | $0.000 |
| Real DeepSeek Persona + Ensemble | 2.91% | 4.24% | 4.21% | **2.73%** | 53.3 ms | $0.040 |
| Real DeepSeek Teacher Rerank | 2.38% | 4.24% | 3.15% | 0.91% | 3,081.1 ms | $1.030 |
| **Distilled Student Reranker (RTX 4070)** | **3.16%** | **4.85%** | **4.21%** | **2.73%** | **58.0 ms（53.1×）** | **$0.040（-96.1%）** |
| **Adaptive LLM Router（45.5% LLM）** | 2.81% | **4.85%** | 3.15% | **2.73%** | 2,989.1 ms | **$0.488（-52.6%）** |

### 3. FastAPI 高并发线上压测（单 Worker，20 并发，`N = 160`，[serving_load_test.json](experiments/serving_load_test.json)）

| 在线重排模式 | 实测吞吐 QPS | P50 延迟 | P95 延迟 | P99 延迟 | 错误率 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`distilled`（本地蒸馏全链路）** | **28.2** | **702.9 ms** | **767.7 ms** | **782.7 ms** | **0.0%** |
| `none`（纯 MMR 多样性重排） | 27.8 | 706.5 ms | 792.0 ms | 873.5 ms | 0.0% |

---

<details>
<summary><strong>实战排障与算法调优复盘（点击展开 6 个典型工程与模型疑难定位）</strong></summary>

1. **PyTorch 2.x SDPA 左填充因果掩码 `NaN` 静默传播 + `pos_emb` 范数失衡**：`SASRec` 原左填充叠加 `causal_mask` 使前端 padding 行全掩码产生 `NaN`，且 `pos_emb` 默认初始化范数（~8.0）淹没 L2 归一化商品表征（1.0）。重构为右填充 + 推理零填充直出 + `std=0.02` 缩放后，`SASRec` `NDCG@10` 提升 **`2.56×`**、覆盖率跃升 **`4.4×`**。
2. **强召回引发的 LambdaRank 选择偏差（Selection Bias）反转**：75% 召回难负例导致负样本检索分高于正样本，LightGBM 在第 6 棵树早停。改为相关性特征**单调递增约束** + **20/80 去偏负采样**后，收敛至 51 棵树，`NDCG@10` 从 `0.62%` 跃升至 **`2.02%`**。
3. **跨品类同域语义回音室**：单索引检索使次要域商品难以进入 Top-20 重排池。通过分域 FAISS 子索引 + `cross_domain_bridge` + 域均衡池配额，真实 LLM 链路跨域 `NDCG@10` 从 `0.00%` 提升至 **`2.73%`**。
4. **LTR 正样本注入通道计数泄漏**：剔除 `channel_hit_count` 并对正负样本对称计算全部连续召回分，消除 72.4% 反转作弊增益。
5. **知识蒸馏 `KL_div` 反向梯度 `NaN`**：采用特征标准化、有限负常数 `-1e4` 掩码、logits 截断与梯度裁剪，稳定收敛至 `loss = 0.5186`、`75.2%` 教师序一致率。
6. **混合推理模型（`deepseek-v4.1-flash`）思考链占满预算与网关路由头适配**：自动注入 `x-opencode-session` 与合规 `User-Agent`，在线任务默认传 `reasoning_effort="none"`（不兼容时自动降级缓存，纯思考模型 3 倍扩充预算），全链路 6 项能力实测稳定通过。

</details>

---

## 快速开始与完整复现

### 环境要求
- Python `3.12+`（推荐配备 NVIDIA GPU / CUDA，亦完整兼容 CPU 自动降级）
- Node.js `20+`
- 任意 OpenAI 兼容 LLM API Key（OpenCode Go、DeepSeek、OpenRouter、硅基流动、阿里百炼、智谱、Kimi、OpenAI、Gemini）或本机 `Ollama`（免密免费）

### 1. 安装依赖与配置网关
```powershell
# 克隆仓库并安装 Python 依赖
python -m venv .venv
.\.venv\Scripts\pip.exe install -e ".[dev]"

# 安装前端依赖
Set-Location .\frontend; npm install; Set-Location ..

# 复制环境变量模板（亦可在前端右上角「通用 LLM 网关配置」弹窗中动态配置、拉取模型并一键测速）
Copy-Item .env.example .env
```

### 2. 数据构建、模型训练与真实蒸馏评测
```powershell
# Step 1: 下载并清洗 Amazon Reviews 2023 双域数据 + 严格时间序无泄漏切分
.\.venv\Scripts\python.exe -m scripts.prepare_data

# Step 2: GPU 全量训练（Two-Tower / SASRec / DIN / 单调约束 LightGBM / Stacking / 联合对比群落）与 10 模型消融
.\.venv\Scripts\python.exe -m scripts.train_all

# Step 3: 真实 LLM 教师软标签采集 + Set-Attention 学生重排器蒸馏 + 7 策略帕累托前沿评测
.\.venv\Scripts\python.exe -m scripts.distill_and_eval_pareto
```

### 3. 启动工作台、运行自动化测试与并发压测
```powershell
# 一键启动后端（8000，自动等待模型加载就绪）与前端工作台（5173）
powershell -ExecutionPolicy Bypass -File .\scripts\start_dev.ps1

# 运行全部 14 项端到端自动化回归测试
.\.venv\Scripts\pytest.exe -v

# 在后端运行状态下，执行 20 并发全链路压测
.\.venv\Scripts\python.exe -m scripts.benchmark_serving
```

- 前端交互工作台：`http://localhost:5173`
- FastAPI 交互文档（16 项 REST / SSE 接口）：`http://127.0.0.1:8000/docs`

---

## 目录结构与延伸文档

```text
llm-recsys/
├── configs/default.yaml              # 全链路超参、多目标权重、路由阈值与默认网关配置
├── src/
│   ├── core/                         # 配置加载、SQLite 持久化、通用多厂商 LLM 网关与 13 服务商注册表
│   ├── data/                         # Amazon Reviews 2023 双域构建、时间序防泄漏切分与 EDA
│   ├── features/                     # 显式行为画像、联合对比 K-Means 聚类与 t-SNE 流形投影
│   ├── models/
│   │   ├── retrieval/                # Full-Catalog Two-Tower / Right-Pad SASRec / ItemCF / 分域 FAISS
│   │   └── ranking/                  # Hard-Neg DIN / 单调约束 LightGBM / Stacking / Set-Attention 蒸馏器
│   ├── llm/                          # 动态画像、Listwise 重排、MMR、SSE 流式解释、对话纠偏 Agent、LLM 裁判
│   ├── pipeline/                     # 四级白盒推荐引擎（engine.py）与自适应路由（router.py）
│   └── api/main.py                   # FastAPI 16 项 REST / SSE 接口
├── frontend/                         # React 19 + TypeScript + Tailwind v4 + ECharts 五视图分析工作台
├── scripts/                          # 完整离线训练、蒸馏评测、20 并发压测与一键启动脚本
├── tests/                            # 14 项 pytest 自动化回归测试
├── experiments/                      # 真实落盘实验报告 JSON（消融 / 帕累托 / 并发压测）
└── docs/
    ├── PROJECT_INTRODUCTION.md       # 项目深度技术介绍与架构细节
    ├── MANUAL_QA_CHECKLIST.md        # 全链路人工验收检测说明书
    └── assets/                       # 工作台高清实机演示截图
```

- 深度架构说明：[docs/PROJECT_INTRODUCTION.md](docs/PROJECT_INTRODUCTION.md)
- 全链路人工测试手册：[docs/MANUAL_QA_CHECKLIST.md](docs/MANUAL_QA_CHECKLIST.md)
