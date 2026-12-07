import type {
  ABCompareResponse,
  ABStrategyConfig,
  BenchmarksResponse,
  ChatSteerResponse,
  CohortsResponse,
  FullUserProfile,
  HealthResponse,
  JudgeResult,
  LLMProviderSpec,
  RecommendationResponse,
  UserSummary,
} from './types';

const API_BASE = '/api/v1';

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
    ...init,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`HTTP ${res.status}: ${text}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getHealth: () => request<HealthResponse>('/health'),

  getLlmProviders: () =>
    request<{
      active_provider: string;
      active_base_url: string;
      active_model: string;
      providers: LLMProviderSpec[];
    }>('/config/llm/providers'),

  configureLlm: (payload: {
    provider?: string;
    apiKey?: string;
    baseUrl?: string;
    model: string;
    inputCostPer1m?: number;
    outputCostPer1m?: number;
    saveToEnv: boolean;
  }) =>
    request<{
      configured: boolean;
      masked_key: string;
      provider: string;
      provider_label: string;
      model: string;
      base_url: string;
    }>('/config/llm', {
      method: 'POST',
      body: JSON.stringify({
        provider: payload.provider || null,
        api_key: payload.apiKey || null,
        base_url: payload.baseUrl || null,
        model: payload.model,
        input_cost_per_1m: payload.inputCostPer1m ?? null,
        output_cost_per_1m: payload.outputCostPer1m ?? null,
        save_to_env: payload.saveToEnv,
      }),
    }),

  discoverLlmModels: (apiKey?: string, baseUrl?: string) =>
    request<{ ok: boolean; base_url: string; models: string[]; total?: number; error?: string | null }>(
      '/config/llm/models',
      {
        method: 'POST',
        body: JSON.stringify({
          api_key: apiKey || null,
          base_url: baseUrl || null,
        }),
      }
    ),

  testLlmConnection: (apiKey?: string, baseUrl?: string, model?: string) =>
    request<{
      ok: boolean;
      model: string;
      base_url: string;
      latency_ms: number;
      reply_preview?: string;
      error?: string | null;
    }>('/config/llm/test', {
      method: 'POST',
      body: JSON.stringify({
        api_key: apiKey || null,
        base_url: baseUrl || null,
        model: model || null,
      }),
    }),

  listUsers: (segment = 'all', search = '', limit = 40) =>
    request<{ users: UserSummary[]; total: number }>(
      `/users?segment=${encodeURIComponent(segment)}&search=${encodeURIComponent(search)}&limit=${limit}`
    ),

  getUserProfile: (userId: string, refreshPersona = false) =>
    request<FullUserProfile>(
      `/users/${encodeURIComponent(userId)}/profile?refresh_persona=${refreshPersona ? 'true' : 'false'}`
    ),

  recommend: (payload: {
    user_id: string;
    top_k: number;
    use_llm_persona: boolean;
    use_llm_rerank: boolean;
    rerank_mode?: 'auto' | 'none' | 'distilled' | 'deepseek' | 'adaptive';
    ranking_model?: 'ensemble' | 'lgbm' | 'din';
    objective_mode?: 'precision' | 'quality' | 'gmv_balanced';
    generate_explanations: boolean;
    mmr_lambda: number;
    query_override?: string | null;
  }) =>
    request<RecommendationResponse>('/recommend', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  compareAB: (userId: string, strategyA: ABStrategyConfig, strategyB: ABStrategyConfig, topK = 8) =>
    request<ABCompareResponse>('/recommend/ab-compare', {
      method: 'POST',
      body: JSON.stringify({ user_id: userId, top_k: topK, strategy_a: strategyA, strategy_b: strategyB }),
    }),

  getCohorts: (maxPoints = 1200) => request<CohortsResponse>(`/cohorts?max_points=${maxPoints}`),

  submitFeedback: (userId: string, itemId: string, action: string, note = '') =>
    request<{ status: string; persona_updated: boolean; new_persona_version?: number }>(
      `/users/${encodeURIComponent(userId)}/feedback`,
      {
        method: 'POST',
        body: JSON.stringify({ item_id: itemId, action, note }),
      }
    ),

  clearFeedback: (userId: string) =>
    request<{ status: string }>(`/users/${encodeURIComponent(userId)}/feedback`, {
      method: 'DELETE',
    }),

  chatSteer: (userId: string, message: string, persistToPersona = true, topK = 8) =>
    request<ChatSteerResponse>(`/users/${encodeURIComponent(userId)}/chat-steer`, {
      method: 'POST',
      body: JSON.stringify({ message, persist_to_persona: persistToPersona, top_k: topK }),
    }),

  judgeExplanation: (userId: string, itemId: string, explanation: string) =>
    request<JudgeResult>('/eval/judge', {
      method: 'POST',
      body: JSON.stringify({ user_id: userId, item_id: itemId, explanation }),
    }),

  getBenchmarks: () => request<BenchmarksResponse>('/benchmarks'),

  streamExplanation: (userId: string, itemId: string, onChunk: (chunk: string) => void, onDone: () => void) => {
    const es = new EventSource(
      `${API_BASE}/recommend/explain/stream?user_id=${encodeURIComponent(userId)}&item_id=${encodeURIComponent(itemId)}`
    );
    es.addEventListener('token', (evt) => {
      try {
        const data = JSON.parse((evt as MessageEvent).data);
        if (data.chunk) onChunk(data.chunk);
      } catch {
        // ignore
      }
    });
    es.addEventListener('done', () => {
      es.close();
      onDone();
    });
    es.onerror = () => {
      es.close();
      onDone();
    };
    return () => es.close();
  },
};
