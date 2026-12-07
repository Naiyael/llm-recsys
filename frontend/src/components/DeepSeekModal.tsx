import { useEffect, useMemo, useState } from 'react';
import { RefreshCw, X } from 'lucide-react';
import { api } from '../api';
import type { LLMProviderSpec } from '../types';

interface DeepSeekModalProps {
  open: boolean;
  configured: boolean;
  currentProvider?: string;
  currentModel: string;
  currentBaseUrl?: string;
  currentInputCost?: number;
  currentOutputCost?: number;
  llmStats?: {
    total_calls: number;
    cache_hits: number;
    live_calls: number;
    prompt_tokens: number;
    completion_tokens: number;
    estimated_cost_usd: number;
  };
  onClose: () => void;
  onConfigured: () => Promise<void>;
}

const CATEGORY_ORDER: Array<{ key: LLMProviderSpec['category']; title: string }> = [
  { key: 'subscription', title: '包月 / 订阅套餐' },
  { key: 'aggregator', title: '多模型聚合平台' },
  { key: 'domestic', title: '国内主流厂商' },
  { key: 'global', title: '国际主流厂商' },
  { key: 'local', title: '本地私有部署' },
  { key: 'custom', title: '自定义中转 / 代理' },
];

export function DeepSeekModal({
  open,
  configured,
  currentProvider,
  currentModel,
  currentBaseUrl,
  currentInputCost,
  currentOutputCost,
  llmStats,
  onClose,
  onConfigured,
}: DeepSeekModalProps) {
  const [providers, setProviders] = useState<LLMProviderSpec[]>([]);
  const [selectedProvider, setSelectedProvider] = useState(currentProvider || 'opencode_go');
  const [baseUrl, setBaseUrl] = useState(currentBaseUrl || 'https://opencode.ai/zen/go/v1');
  const [model, setModel] = useState(currentModel || 'deepseek-v4.1-flash');
  const [apiKey, setApiKey] = useState('');
  const [zeroCostPlan, setZeroCostPlan] = useState((currentInputCost ?? 0) === 0 && (currentOutputCost ?? 0) === 0);
  const [inputCost, setInputCost] = useState(String(currentInputCost ?? 0));
  const [outputCost, setOutputCost] = useState(String(currentOutputCost ?? 0));
  const [saveToEnv, setSaveToEnv] = useState(true);

  const [discoveredModels, setDiscoveredModels] = useState<string[]>([]);
  const [loadingModels, setLoadingModels] = useState(false);
  const [saving, setSaving] = useState(false);
  const [testing, setTesting] = useState(false);
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);

  useEffect(() => {
    if (!open) return;
    setSelectedProvider(currentProvider || 'opencode_go');
    if (currentBaseUrl) setBaseUrl(currentBaseUrl);
    if (currentModel) setModel(currentModel);
    const inC = currentInputCost ?? 0;
    const outC = currentOutputCost ?? 0;
    setZeroCostPlan(inC === 0 && outC === 0);
    setInputCost(String(inC));
    setOutputCost(String(outC));
    setDiscoveredModels([]);
    setMsg(null);

    api
      .getLlmProviders()
      .then((res) => setProviders(res.providers))
      .catch(() => {});
  }, [open, currentProvider, currentBaseUrl, currentModel, currentInputCost, currentOutputCost]);

  const activeSpec = useMemo(
    () => providers.find((p) => p.id === selectedProvider),
    [providers, selectedProvider]
  );

  if (!open) return null;

  const isLocal = /127\.0\.0\.1|localhost|0\.0\.0\.0/i.test(baseUrl);

  const handleProviderChange = (nextId: string) => {
    setSelectedProvider(nextId);
    setDiscoveredModels([]);
    setMsg(null);
    const spec = providers.find((p) => p.id === nextId);
    if (!spec) return;
    if (nextId !== 'custom') {
      setBaseUrl(spec.base_url);
      setModel(spec.default_model);
    }
    const isFree = spec.billing_mode === 'subscription' || spec.billing_mode === 'free_local';
    setZeroCostPlan(isFree);
    setInputCost(String(spec.default_input_cost_per_1m));
    setOutputCost(String(spec.default_output_cost_per_1m));
  };

  const handleDiscoverModels = async () => {
    setLoadingModels(true);
    setMsg(null);
    try {
      const res = await api.discoverLlmModels(apiKey.trim() || undefined, baseUrl.trim());
      if (res.ok && res.models.length > 0) {
        setDiscoveredModels(res.models);
        setMsg({ ok: true, text: `已拉取 ${res.models.length} 个可用模型，可在下方直接点选` });
      } else {
        setMsg({
          ok: false,
          text: res.error ? `拉取失败（可手动填写模型 ID）：${res.error}` : '该网关未开放 /models 列表，请直接输入模型 ID',
        });
      }
    } catch (err) {
      setMsg({ ok: false, text: `拉取异常：${err instanceof Error ? err.message : String(err)}` });
    } finally {
      setLoadingModels(false);
    }
  };

  const handleTest = async () => {
    setTesting(true);
    setMsg(null);
    try {
      const res = await api.testLlmConnection(apiKey.trim() || undefined, baseUrl.trim(), model.trim());
      if (res.ok) {
        setMsg({ ok: true, text: `连通成功（${res.model} · ${res.latency_ms} ms）` });
      } else {
        setMsg({ ok: false, text: `连通失败：${res.error || '未知错误'}` });
      }
    } catch (err) {
      setMsg({ ok: false, text: `测试异常：${err instanceof Error ? err.message : String(err)}` });
    } finally {
      setTesting(false);
    }
  };

  const handleSave = async () => {
    if (!isLocal && !configured && apiKey.trim().length < 8) return;
    setSaving(true);
    setMsg(null);
    try {
      const res = await api.configureLlm({
        provider: selectedProvider,
        apiKey: apiKey.trim() || undefined,
        baseUrl: baseUrl.trim(),
        model: model.trim(),
        inputCostPer1m: zeroCostPlan ? 0 : parseFloat(inputCost) || 0,
        outputCostPer1m: zeroCostPlan ? 0 : parseFloat(outputCost) || 0,
        saveToEnv,
      });
      setMsg({ ok: true, text: `已切换至 ${res.provider_label} · ${res.model}（${res.masked_key}）` });
      setApiKey('');
      await onConfigured();
      setTimeout(onClose, 800);
    } catch (err) {
      setMsg({ ok: false, text: `保存失败：${err instanceof Error ? err.message : String(err)}` });
    } finally {
      setSaving(false);
    }
  };

  const suggested = activeSpec?.suggested_models || [];
  const canSubmit = isLocal || configured || apiKey.trim().length >= 8;

  return (
    <div className="fixed inset-0 z-50 bg-[#111318]/35 flex items-center justify-center p-4">
      <div className="bg-white border border-[#D8DCE3] rounded w-full max-w-xl max-h-[92vh] overflow-y-auto p-6 space-y-5">
        <div className="flex items-center justify-between border-b border-[#E5E7EB] pb-3.5">
          <div>
            <h3 className="font-editorial text-base font-semibold text-[#111318]">通用 LLM 网关配置</h3>
            <p className="text-[11px] text-[#868C98] mt-0.5">
              平等接入市面上所有 OpenAI 兼容 API 套餐、聚合平台、本地 Ollama 与自建中转
            </p>
          </div>
          <button onClick={onClose} className="text-[#868C98] hover:text-[#111318] cursor-pointer">
            <X className="w-4 h-4" />
          </button>
        </div>

        {llmStats && (
          <div className="grid grid-cols-3 gap-3 py-2.5 px-3 bg-[#F7F8FA] border border-[#E5E7EB] rounded text-xs">
            <div>
              <div className="text-[11px] text-[#868C98]">调用 / 缓存命中</div>
              <div className="font-mono-num font-medium text-[#111318] mt-0.5">
                {llmStats.total_calls} / {llmStats.cache_hits}
              </div>
            </div>
            <div>
              <div className="text-[11px] text-[#868C98]">缓存命中率</div>
              <div className="font-mono-num font-medium text-[#0D6E5D] mt-0.5">
                {llmStats.total_calls > 0
                  ? `${((llmStats.cache_hits / llmStats.total_calls) * 100).toFixed(0)}%`
                  : '—'}
              </div>
            </div>
            <div>
              <div className="text-[11px] text-[#868C98]">本次会话成本</div>
              <div className="font-mono-num font-medium text-[#1F3A8A] mt-0.5">
                ${(llmStats.estimated_cost_usd ?? 0).toFixed(4)}
              </div>
            </div>
          </div>
        )}

        <div className="space-y-3.5">
          <div>
            <label className="block text-xs font-medium text-[#111318] mb-1">服务商 / 套餐网关</label>
            <select
              value={selectedProvider}
              onChange={(e) => handleProviderChange(e.target.value)}
              className="w-full text-xs px-3 py-2 border border-[#D8DCE3] rounded bg-white focus:outline-none focus:border-[#1F3A8A]"
            >
              {CATEGORY_ORDER.map(({ key, title }) => {
                const group = providers.filter((p) => p.category === key);
                if (group.length === 0) return null;
                return (
                  <optgroup key={key} label={title}>
                    {group.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.label}
                      </option>
                    ))}
                  </optgroup>
                );
              })}
            </select>
            {activeSpec?.note && <p className="text-[11px] text-[#868C98] mt-1">{activeSpec.note}</p>}
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div>
              <label className="block text-xs font-medium text-[#111318] mb-1">API Base URL</label>
              <input
                type="text"
                value={baseUrl}
                onChange={(e) => setBaseUrl(e.target.value)}
                placeholder="https://opencode.ai/zen/go/v1"
                className="w-full text-xs font-mono-num px-3 py-2 border border-[#D8DCE3] rounded focus:outline-none focus:border-[#1F3A8A]"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-[#111318] mb-1">
                API Key{' '}
                {isLocal ? (
                  <span className="font-normal text-[#0D6E5D]">（本地免密）</span>
                ) : configured ? (
                  <span className="font-normal text-[#868C98]">（同网关可留空）</span>
                ) : null}
              </label>
              <input
                type="password"
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
                placeholder={activeSpec?.key_placeholder || 'sk-...'}
                className="w-full text-xs font-mono-num px-3 py-2 border border-[#D8DCE3] rounded focus:outline-none focus:border-[#1F3A8A]"
              />
            </div>
          </div>

          <div>
            <div className="flex items-center justify-between mb-1">
              <label className="text-xs font-medium text-[#111318]">模型 ID</label>
              <button
                type="button"
                onClick={handleDiscoverModels}
                disabled={loadingModels || !canSubmit}
                className="inline-flex items-center gap-1 text-[11px] text-[#1F3A8A] hover:underline disabled:opacity-40 cursor-pointer"
              >
                <RefreshCw className={`w-3 h-3 ${loadingModels ? 'animate-spin' : ''}`} />
                {loadingModels ? '正在拉取 /models…' : '自动拉取该 Key 可用模型'}
              </button>
            </div>

            <input
              type="text"
              value={model}
              onChange={(e) => setModel(e.target.value)}
              placeholder="输入任意模型 ID，如 deepseek-v4.1-flash"
              className="w-full text-xs font-mono-num px-3 py-2 border border-[#D8DCE3] rounded focus:outline-none focus:border-[#1F3A8A]"
            />

            {discoveredModels.length > 0 ? (
              <div className="mt-2">
                <select
                  value={discoveredModels.includes(model) ? model : ''}
                  onChange={(e) => e.target.value && setModel(e.target.value)}
                  className="w-full text-xs font-mono-num px-2.5 py-1.5 border border-[#0D6E5D] rounded bg-[#F2FAF8] text-[#111318]"
                >
                  <option value="">-- 从接口实时返回的 {discoveredModels.length} 个模型中选择 --</option>
                  {discoveredModels.map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </select>
              </div>
            ) : suggested.length > 0 ? (
              <div className="flex flex-wrap gap-1.5 mt-2">
                {suggested.map((m) => (
                  <button
                    key={m}
                    type="button"
                    onClick={() => setModel(m)}
                    className={`text-[11px] font-mono-num px-2 py-0.5 rounded border cursor-pointer ${
                      model === m
                        ? 'border-[#0D6E5D] text-[#0D6E5D] bg-[#F2FAF8]'
                        : 'border-[#E5E7EB] text-[#525866] hover:border-[#111318]'
                    }`}
                  >
                    {m}
                  </button>
                ))}
              </div>
            ) : null}
          </div>

          <div className="pt-1 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[#525866]">
              <label className="inline-flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={zeroCostPlan}
                  onChange={(e) => setZeroCostPlan(e.target.checked)}
                  className="accent-[#0D6E5D]"
                />
                包月订阅 / 免费额度 / 本地模型（边际成本记为 $0）
              </label>

              <label className="inline-flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={saveToEnv}
                  onChange={(e) => setSaveToEnv(e.target.checked)}
                  className="accent-[#1F3A8A]"
                />
                持久化写入 `.env`
              </label>
            </div>

            {!zeroCostPlan && (
              <div className="grid grid-cols-2 gap-3 pt-1">
                <div>
                  <label className="block text-[11px] text-[#868C98] mb-0.5">输入单价（$/1M Tokens）</label>
                  <input
                    type="number"
                    step="0.01"
                    min="0"
                    value={inputCost}
                    onChange={(e) => setInputCost(e.target.value)}
                    className="w-full text-xs font-mono-num px-2.5 py-1.5 border border-[#D8DCE3] rounded"
                  />
                </div>
                <div>
                  <label className="block text-[11px] text-[#868C98] mb-0.5">输出单价（$/1M Tokens）</label>
                  <input
                    type="number"
                    step="0.01"
                    min="0"
                    value={outputCost}
                    onChange={(e) => setOutputCost(e.target.value)}
                    className="w-full text-xs font-mono-num px-2.5 py-1.5 border border-[#D8DCE3] rounded"
                  />
                </div>
              </div>
            )}
          </div>
        </div>

        {msg && (
          <div className={`text-xs font-medium break-words ${msg.ok ? 'text-[#0D6E5D]' : 'text-[#B91C1C]'}`}>
            {msg.text}
          </div>
        )}

        <div className="flex items-center justify-between pt-3 border-t border-[#E5E7EB]">
          <button
            type="button"
            onClick={handleTest}
            disabled={testing || !canSubmit}
            className="px-3 py-1.5 text-xs border border-[#0D6E5D] text-[#0D6E5D] rounded hover:bg-[#F2FAF8] disabled:opacity-40 cursor-pointer transition-colors"
          >
            {testing ? '连通检测中…' : '测试连通性'}
          </button>

          <div className="flex gap-2.5">
            <button
              type="button"
              onClick={onClose}
              className="px-3.5 py-1.5 text-xs border border-[#D8DCE3] rounded text-[#525866] hover:text-[#111318] cursor-pointer"
            >
              关闭
            </button>
            <button
              type="button"
              onClick={handleSave}
              disabled={saving || !canSubmit || !model.trim() || !baseUrl.trim()}
              className="px-4 py-1.5 text-xs font-medium bg-[#111318] text-white rounded hover:bg-[#1F3A8A] disabled:opacity-40 cursor-pointer transition-colors"
            >
              {saving ? '保存中…' : '保存并生效'}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
