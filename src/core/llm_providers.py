"""Curated registry of OpenAI-compatible LLM providers, subscription plans, and local runtimes."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class LLMProviderSpec:
    id: str
    label: str
    category: str  # subscription | aggregator | domestic | global | local | custom
    base_url: str
    default_model: str
    suggested_models: list[str]
    billing_mode: str  # subscription | payg | free_local
    default_input_cost_per_1m: float
    default_output_cost_per_1m: float
    requires_api_key: bool = True
    key_placeholder: str = "sk-..."
    note: str = ""


LLM_PROVIDERS: list[LLMProviderSpec] = [
    LLMProviderSpec(
        id="opencode_go",
        label="OpenCode Go 套餐",
        category="subscription",
        base_url="https://opencode.ai/zen/go/v1",
        default_model="deepseek-v4.1-flash",
        suggested_models=["deepseek-v4.1-flash", "deepseek-v4-pro"],
        billing_mode="subscription",
        default_input_cost_per_1m=0.0,
        default_output_cost_per_1m=0.0,
        key_placeholder="粘贴 OpenCode Go API Key",
        note="包月订阅套餐（已自动附带 x-opencode-session 路由头；请遵守 OpenCode Go 使用条款）",
    ),
    LLMProviderSpec(
        id="opencode_zen",
        label="OpenCode Zen（按量网关）",
        category="aggregator",
        base_url="https://opencode.ai/zen/v1",
        default_model="deepseek-v4.1-flash",
        suggested_models=["deepseek-v4.1-flash", "deepseek-v4-pro"],
        billing_mode="payg",
        default_input_cost_per_1m=0.27,
        default_output_cost_per_1m=1.10,
        key_placeholder="粘贴 OpenCode Zen API Key",
        note="OpenCode 按量付费多模型聚合网关（自动附带 x-opencode-session）",
    ),
    LLMProviderSpec(
        id="deepseek",
        label="DeepSeek 官方",
        category="domestic",
        base_url="https://api.deepseek.com",
        default_model="deepseek-chat",
        suggested_models=["deepseek-chat", "deepseek-reasoner"],
        billing_mode="payg",
        default_input_cost_per_1m=0.27,
        default_output_cost_per_1m=1.10,
        key_placeholder="sk-...",
        note="官方直连按量计费",
    ),
    LLMProviderSpec(
        id="openrouter",
        label="OpenRouter 聚合",
        category="aggregator",
        base_url="https://openrouter.ai/api/v1",
        default_model="deepseek/deepseek-chat",
        suggested_models=[
            "deepseek/deepseek-chat",
            "google/gemini-2.5-flash",
            "openai/gpt-4o-mini",
            "anthropic/claude-sonnet-4",
        ],
        billing_mode="payg",
        default_input_cost_per_1m=0.30,
        default_output_cost_per_1m=1.20,
        key_placeholder="sk-or-v1-...",
        note="全球多模型统一聚合网关",
    ),
    LLMProviderSpec(
        id="siliconflow",
        label="硅基流动 SiliconFlow",
        category="aggregator",
        base_url="https://api.siliconflow.cn/v1",
        default_model="deepseek-ai/DeepSeek-V3",
        suggested_models=[
            "deepseek-ai/DeepSeek-V3",
            "deepseek-ai/DeepSeek-R1",
            "Qwen/Qwen2.5-72B-Instruct",
        ],
        billing_mode="payg",
        default_input_cost_per_1m=0.28,
        default_output_cost_per_1m=1.12,
        key_placeholder="sk-...",
        note="国内高并发开源模型托管",
    ),
    LLMProviderSpec(
        id="dashscope",
        label="阿里百炼 DashScope",
        category="domestic",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        default_model="qwen-plus",
        suggested_models=["qwen-plus", "qwen-turbo", "qwen-max", "deepseek-v3"],
        billing_mode="payg",
        default_input_cost_per_1m=0.12,
        default_output_cost_per_1m=0.36,
        key_placeholder="sk-...",
        note="阿里云通义千问与第三方托管 OpenAI 兼容接口",
    ),
    LLMProviderSpec(
        id="volcengine_ark",
        label="火山方舟 Ark（豆包）",
        category="domestic",
        base_url="https://ark.cn-beijing.volces.com/api/v3",
        default_model="doubao-1-5-pro-32k-250115",
        suggested_models=["doubao-1-5-pro-32k-250115", "deepseek-v3-250324"],
        billing_mode="payg",
        default_input_cost_per_1m=0.15,
        default_output_cost_per_1m=0.45,
        key_placeholder="粘贴火山方舟 API Key",
        note="模型 ID 可填官方模型名或自定义推理接入点 ep-xxx",
    ),
    LLMProviderSpec(
        id="zhipu",
        label="智谱 BigModel (GLM)",
        category="domestic",
        base_url="https://open.bigmodel.cn/api/paas/v4",
        default_model="glm-4-flash",
        suggested_models=["glm-4-flash", "glm-4-air", "glm-4-plus"],
        billing_mode="payg",
        default_input_cost_per_1m=0.05,
        default_output_cost_per_1m=0.15,
        key_placeholder="粘贴智谱 API Key",
        note="支持免费/低价 Flash 与高配 Plus 套餐",
    ),
    LLMProviderSpec(
        id="moonshot",
        label="月之暗面 Kimi",
        category="domestic",
        base_url="https://api.moonshot.cn/v1",
        default_model="moonshot-v1-8k",
        suggested_models=["moonshot-v1-8k", "kimi-k2-turbo-preview"],
        billing_mode="payg",
        default_input_cost_per_1m=0.30,
        default_output_cost_per_1m=1.20,
        key_placeholder="sk-...",
        note="长上下文中文理解表现优秀",
    ),
    LLMProviderSpec(
        id="openai",
        label="OpenAI 官方",
        category="global",
        base_url="https://api.openai.com/v1",
        default_model="gpt-4o-mini",
        suggested_models=["gpt-4o-mini", "gpt-4.1-mini", "gpt-4o"],
        billing_mode="payg",
        default_input_cost_per_1m=0.15,
        default_output_cost_per_1m=0.60,
        key_placeholder="sk-proj-...",
        note="OpenAI 官方接口",
    ),
    LLMProviderSpec(
        id="gemini_openai",
        label="Google Gemini (兼容)",
        category="global",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        default_model="gemini-2.5-flash",
        suggested_models=["gemini-2.5-flash", "gemini-2.5-pro"],
        billing_mode="payg",
        default_input_cost_per_1m=0.15,
        default_output_cost_per_1m=0.60,
        key_placeholder="AIza...",
        note="Google AI Studio 官方 OpenAI 兼容端点",
    ),
    LLMProviderSpec(
        id="ollama_local",
        label="本地模型 (Ollama / vLLM)",
        category="local",
        base_url="http://127.0.0.1:11434/v1",
        default_model="qwen2.5:7b",
        suggested_models=["qwen2.5:7b", "deepseek-r1:8b", "llama3.1:8b"],
        billing_mode="free_local",
        default_input_cost_per_1m=0.0,
        default_output_cost_per_1m=0.0,
        requires_api_key=False,
        key_placeholder="本地运行无需真实 Key（可留空或填 ollama）",
        note="本机私有化部署，零网络依赖、零 API 费用",
    ),
    LLMProviderSpec(
        id="custom",
        label="自定义 OpenAI 兼容网关",
        category="custom",
        base_url="https://your-gateway.example.com/v1",
        default_model="deepseek-v4.1-flash",
        suggested_models=[],
        billing_mode="subscription",
        default_input_cost_per_1m=0.0,
        default_output_cost_per_1m=0.0,
        key_placeholder="任意 One-API / New-API / 第三方套餐 Key",
        note="平等接入任意中转站、企业私有网关或自建代理",
    ),
]

PROVIDER_BY_ID: dict[str, LLMProviderSpec] = {p.id: p for p in LLM_PROVIDERS}


def infer_provider_id(base_url: str, explicit_provider: str | None = None) -> str:
    if explicit_provider and explicit_provider in PROVIDER_BY_ID and explicit_provider != "custom":
        # Trust explicit provider when base_url matches or user chose custom
        spec = PROVIDER_BY_ID[explicit_provider]
        if spec.base_url.rstrip("/").lower() == base_url.strip().rstrip("/").lower():
            return explicit_provider

    u = (base_url or "").strip().lower()
    if "opencode.ai/zen/go" in u:
        return "opencode_go"
    if "opencode.ai" in u:
        return "opencode_zen"
    if "api.deepseek.com" in u:
        return "deepseek"
    if "openrouter.ai" in u:
        return "openrouter"
    if "siliconflow" in u:
        return "siliconflow"
    if "dashscope.aliyuncs.com" in u:
        return "dashscope"
    if "volces.com" in u:
        return "volcengine_ark"
    if "bigmodel.cn" in u:
        return "zhipu"
    if "moonshot.cn" in u:
        return "moonshot"
    if "api.openai.com" in u:
        return "openai"
    if "generativelanguage.googleapis.com" in u:
        return "gemini_openai"
    if "127.0.0.1" in u or "localhost" in u or "0.0.0.0" in u:
        return "ollama_local"
    return "custom"


def get_provider_label(provider_id: str) -> str:
    spec = PROVIDER_BY_ID.get(provider_id)
    return spec.label if spec else "自定义 LLM 网关"


def list_provider_dicts() -> list[dict]:
    return [asdict(p) for p in LLM_PROVIDERS]
