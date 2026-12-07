import { useMemo, useState } from 'react';
import { Play, ThumbsUp, Heart, ThumbsDown, RotateCcw, Columns2 } from 'lucide-react';
import type { ABCompareResponse, ABStrategyConfig, JudgeResult, RecommendationResponse } from '../types';
import { api } from '../api';
import { EChartBox } from './EChartBox';

interface FunnelViewProps {
  userId: string;
  rec: RecommendationResponse | null;
  loading: boolean;
  useLlmPersona: boolean;
  rerankMode: 'auto' | 'none' | 'distilled' | 'deepseek' | 'adaptive';
  rankingModel: 'ensemble' | 'lgbm' | 'din';
  objectiveMode: 'precision' | 'quality' | 'gmv_balanced';
  mmrLambda: number;
  onChangeParams: (next: {
    useLlmPersona?: boolean;
    rerankMode?: 'auto' | 'none' | 'distilled' | 'deepseek' | 'adaptive';
    rankingModel?: 'ensemble' | 'lgbm' | 'din';
    objectiveMode?: 'precision' | 'quality' | 'gmv_balanced';
    mmrLambda?: number;
  }) => void;
  onRunRecommend: () => void;
  onFeedback: (itemId: string, action: 'click' | 'favorite' | 'dislike') => Promise<void>;
  onResetFeedback: () => Promise<void>;
}

const CHANNEL_LABEL: Record<string, string> = {
  two_tower: 'Two-Tower',
  sasrec: 'SASRec',
  llm_persona: 'LLM 画像',
  cross_domain_bridge: '跨域桥接',
  itemcf: 'ItemCF',
  popularity: '热门兜底',
  steer_query: '对话意图',
};

const AB_PRESETS: Record<string, ABStrategyConfig> = {
  baseline_lgbm: {
    label: 'A · 纯算法基线（LightGBM 无画像）',
    use_llm_persona: false,
    ranking_model: 'lgbm',
    rerank_mode: 'none',
    objective_mode: 'precision',
    mmr_lambda: 0.72,
  },
  din_distilled: {
    label: 'B · DIN+LGBM + 蒸馏小模型（<25ms）',
    use_llm_persona: true,
    ranking_model: 'ensemble',
    rerank_mode: 'distilled',
    objective_mode: 'precision',
    mmr_lambda: 0.72,
  },
  adaptive_router: {
    label: 'B · DIN+LGBM + 自适应路由',
    use_llm_persona: true,
    ranking_model: 'ensemble',
    rerank_mode: 'adaptive',
    objective_mode: 'precision',
    mmr_lambda: 0.72,
  },
  deepseek_gmv: {
    label: 'B · DeepSeek 重排 + GMV 多目标',
    use_llm_persona: true,
    ranking_model: 'ensemble',
    rerank_mode: 'deepseek',
    objective_mode: 'gmv_balanced',
    mmr_lambda: 0.72,
  },
};

export function FunnelView({
  userId,
  rec,
  loading,
  useLlmPersona,
  rerankMode,
  rankingModel,
  objectiveMode,
  mmrLambda,
  onChangeParams,
  onRunRecommend,
  onFeedback,
  onResetFeedback,
}: FunnelViewProps) {
  const [viewMode, setViewMode] = useState<'single' | 'ab'>('single');
  const [streamingMap, setStreamingMap] = useState<Record<string, string>>({});
  const [streamingBusy, setStreamingBusy] = useState<Record<string, boolean>>({});
  const [judgeMap, setJudgeMap] = useState<Record<string, JudgeResult>>({});
  const [judgeBusy, setJudgeBusy] = useState<Record<string, boolean>>({});
  const [feedbackBusy, setFeedbackBusy] = useState<string | null>(null);

  const [presetA, setPresetA] = useState<string>('baseline_lgbm');
  const [presetB, setPresetB] = useState<string>('din_distilled');
  const [abResult, setAbResult] = useState<ABCompareResponse | null>(null);
  const [abLoading, setAbLoading] = useState(false);

  const channelChartOption = useMemo(() => {
    const counts = rec?.channel_contribution_counts || {};
    const entries = Object.entries(counts).sort((a, b) => b[1] - a[1]);
    return {
      grid: { left: 82, right: 32, top: 6, bottom: 18 },
      tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
      xAxis: {
        type: 'value',
        splitLine: { lineStyle: { color: '#F0F1F4' } },
        axisLabel: { fontSize: 11, color: '#868C98' },
      },
      yAxis: {
        type: 'category',
        data: entries.map(([k]) => CHANNEL_LABEL[k] || k),
        axisLabel: { fontSize: 11, color: '#2A2F3A' },
        axisLine: { lineStyle: { color: '#E5E7EB' } },
        axisTick: { show: false },
      },
      series: [
        {
          type: 'bar',
          barWidth: 11,
          data: entries.map(([k, v]) => ({
            value: v,
            itemStyle: { color: k === 'llm_persona' || k === 'steer_query' ? '#0D6E5D' : '#1F3A8A' },
          })),
          label: { show: true, position: 'right', fontSize: 11, color: '#525866' },
        },
      ],
    };
  }, [rec?.channel_contribution_counts]);

  const handleStreamExplain = (itemId: string) => {
    setStreamingBusy((prev) => ({ ...prev, [itemId]: true }));
    setStreamingMap((prev) => ({ ...prev, [itemId]: '' }));
    api.streamExplanation(
      userId,
      itemId,
      (chunk) => setStreamingMap((prev) => ({ ...prev, [itemId]: (prev[itemId] || '') + chunk })),
      () => setStreamingBusy((prev) => ({ ...prev, [itemId]: false }))
    );
  };

  const handleJudge = async (itemId: string, explanation: string) => {
    setJudgeBusy((prev) => ({ ...prev, [itemId]: true }));
    try {
      const res = await api.judgeExplanation(userId, itemId, explanation);
      setJudgeMap((prev) => ({ ...prev, [itemId]: res }));
    } finally {
      setJudgeBusy((prev) => ({ ...prev, [itemId]: false }));
    }
  };

  const triggerFeedback = async (itemId: string, action: 'click' | 'favorite' | 'dislike') => {
    setFeedbackBusy(`${itemId}:${action}`);
    try {
      await onFeedback(itemId, action);
    } finally {
      setFeedbackBusy(null);
    }
  };

  const runABCompare = async () => {
    if (!userId) return;
    setAbLoading(true);
    try {
      const res = await api.compareAB(userId, AB_PRESETS[presetA], AB_PRESETS[presetB], 8);
      setAbResult(res);
    } finally {
      setAbLoading(false);
    }
  };

  return (
    <div className="space-y-8">
      {/* Header & Mode Switch */}
      <header className="pb-6 border-b border-[#E5E7EB] space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-baseline gap-6">
            <h1 className="font-editorial text-2xl font-semibold tracking-tight text-[#111318]">
              推荐漏斗与策略实验室
            </h1>
            <div className="flex items-center gap-4 text-xs">
              <button
                onClick={() => setViewMode('single')}
                className={`pb-1 border-b-[1.5px] cursor-pointer ${
                  viewMode === 'single'
                    ? 'border-[#111318] text-[#111318] font-medium'
                    : 'border-transparent text-[#525866] hover:text-[#111318]'
                }`}
              >
                白盒单流追踪
              </button>
              <button
                onClick={() => {
                  setViewMode('ab');
                  if (!abResult && userId) runABCompare();
                }}
                className={`inline-flex items-center gap-1 pb-1 border-b-[1.5px] cursor-pointer ${
                  viewMode === 'ab'
                    ? 'border-[#1F3A8A] text-[#111318] font-medium'
                    : 'border-transparent text-[#525866] hover:text-[#111318]'
                }`}
              >
                <Columns2 className="w-3.5 h-3.5" />
                A/B 双策略同屏对比
              </button>
            </div>
          </div>

          {viewMode === 'single' ? (
            <div className="flex items-center gap-2.5">
              <button
                onClick={onResetFeedback}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs text-[#525866] border border-[#D8DCE3] rounded hover:text-[#111318] hover:border-[#111318] cursor-pointer"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                重置反馈
              </button>
              <button
                onClick={onRunRecommend}
                disabled={loading}
                className="inline-flex items-center gap-1.5 px-4 py-1.5 text-xs font-medium bg-[#111318] text-white rounded hover:bg-[#1F3A8A] disabled:opacity-45 cursor-pointer transition-colors"
              >
                <Play className="w-3.5 h-3.5" />
                {loading ? '计算中…' : '运行漏斗'}
              </button>
            </div>
          ) : (
            <button
              onClick={runABCompare}
              disabled={abLoading}
              className="inline-flex items-center gap-1.5 px-4 py-1.5 text-xs font-medium bg-[#1F3A8A] text-white rounded hover:bg-[#111318] disabled:opacity-45 cursor-pointer transition-colors"
            >
              <Play className="w-3.5 h-3.5" />
              {abLoading ? '对比运行中…' : '执行 A/B 同屏对比'}
            </button>
          )}
        </div>

        {/* SINGLE MODE CONTROLS */}
        {viewMode === 'single' && (
          <>
            <div className="flex flex-wrap items-center gap-x-6 gap-y-3 text-xs text-[#2A2F3A]">
              <div className="inline-flex items-center gap-2">
                <span className="text-[#868C98]">精排模型</span>
                <select
                  value={rankingModel}
                  onChange={(e) => onChangeParams({ rankingModel: e.target.value as 'ensemble' | 'lgbm' | 'din' })}
                  className="px-2 py-1 border border-[#D8DCE3] rounded bg-white text-xs focus:outline-none focus:border-[#1F3A8A]"
                >
                  <option value="ensemble">DIN + LightGBM 融合</option>
                  <option value="lgbm">LightGBM LambdaRank</option>
                  <option value="din">DIN 目标注意力</option>
                </select>
              </div>

              <div className="inline-flex items-center gap-2">
                <span className="text-[#868C98]">重排路由</span>
                <select
                  value={rerankMode}
                  onChange={(e) =>
                    onChangeParams({
                      rerankMode: e.target.value as 'auto' | 'none' | 'distilled' | 'deepseek' | 'adaptive',
                    })
                  }
                  className="px-2 py-1 border border-[#D8DCE3] rounded bg-white text-xs focus:outline-none focus:border-[#0D6E5D]"
                >
                  <option value="adaptive">自适应智能路由 (Adaptive)</option>
                  <option value="distilled">本地蒸馏小模型 (&lt;25ms)</option>
                  <option value="deepseek">DeepSeek 全量重排 (Teacher)</option>
                  <option value="none">仅精排 + MMR</option>
                </select>
              </div>

              <div className="inline-flex items-center gap-2">
                <span className="text-[#868C98]">商业多目标</span>
                <select
                  value={objectiveMode}
                  onChange={(e) =>
                    onChangeParams({ objectiveMode: e.target.value as 'precision' | 'quality' | 'gmv_balanced' })
                  }
                  className="px-2 py-1 border border-[#D8DCE3] rounded bg-white text-xs focus:outline-none focus:border-[#1F3A8A]"
                >
                  <option value="precision">精准优先</option>
                  <option value="quality">口碑评分加权</option>
                  <option value="gmv_balanced">GMV 客单均衡</option>
                </select>
              </div>

              <label className="inline-flex items-center gap-1.5 cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={useLlmPersona}
                  onChange={(e) => onChangeParams({ useLlmPersona: e.target.checked })}
                  className="accent-[#0D6E5D]"
                />
                LLM 画像特征
              </label>

              <div className="inline-flex items-center gap-2">
                <span className="text-[#868C98]">MMR λ</span>
                <input
                  type="range"
                  min={0.35}
                  max={1.0}
                  step={0.05}
                  value={mmrLambda}
                  onChange={(e) => onChangeParams({ mmrLambda: parseFloat(e.target.value) })}
                  className="w-20 accent-[#1F3A8A]"
                />
                <span className="font-mono-num font-medium w-7">{mmrLambda.toFixed(2)}</span>
              </div>
            </div>

            {rec?.route_reason && (
              <div className="text-xs text-[#2A2F3A] pl-3 border-l-2 border-[#0D6E5D] py-0.5 flex flex-wrap items-center justify-between gap-2">
                <span>
                  <strong className="text-[#0D6E5D] mr-1.5">路由决策 [{rec.rerank_mode_used}]</strong>
                  {rec.route_reason}
                </span>
                <span className="font-mono-num text-[#525866]">
                  预期客单 ${rec.expected_aov?.toFixed(1) ?? '—'} · 列表多样性 ILD {rec.list_ild?.toFixed(3) ?? '—'}
                </span>
              </div>
            )}

            {rec && (
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 pt-4 border-t border-[#F0F1F4]">
                <div className="lg:col-span-5 grid grid-cols-2 gap-y-3.5 gap-x-6 content-center">
                  <div>
                    <div className="text-xs text-[#868C98]">多路召回</div>
                    <div className="text-xl font-mono-num font-medium text-[#111318] mt-0.5">
                      {rec.latency.retrieval_ms.toFixed(1)} <span className="text-xs text-[#868C98]">ms</span>
                    </div>
                  </div>
                  <div>
                    <div className="text-xs text-[#868C98]">DIN + LightGBM 精排</div>
                    <div className="text-xl font-mono-num font-medium text-[#1F3A8A] mt-0.5">
                      {rec.latency.ranking_ms.toFixed(1)} <span className="text-xs text-[#868C98]">ms</span>
                    </div>
                  </div>
                  <div>
                    <div className="text-xs text-[#868C98]">重排阶段 ({rec.rerank_mode_used})</div>
                    <div className="text-xl font-mono-num font-medium text-[#0D6E5D] mt-0.5">
                      {rec.latency.rerank_ms.toFixed(1)} <span className="text-xs text-[#868C98]">ms</span>
                    </div>
                  </div>
                  <div>
                    <div className="text-xs text-[#868C98]">端到端总耗时</div>
                    <div className="text-xl font-mono-num font-medium text-[#111318] mt-0.5">
                      {rec.latency.total_ms.toFixed(1)} <span className="text-xs text-[#868C98]">ms</span>
                    </div>
                  </div>
                </div>

                <div className="lg:col-span-7 lg:pl-6 lg:border-l lg:border-[#E5E7EB]">
                  <div className="text-xs text-[#525866] mb-1">多路召回候选分布</div>
                  <EChartBox option={channelChartOption} height={128} />
                </div>
              </div>
            )}
          </>
        )}

        {/* A/B COMPARE CONTROLS */}
        {viewMode === 'ab' && (
          <div className="space-y-4">
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
              <div className="flex items-center gap-2.5">
                <span className="font-semibold text-[#525866] shrink-0">左栏策略 A</span>
                <select
                  value={presetA}
                  onChange={(e) => setPresetA(e.target.value)}
                  className="flex-1 px-2.5 py-1.5 border border-[#D8DCE3] rounded bg-white text-xs"
                >
                  {Object.entries(AB_PRESETS).map(([k, v]) => (
                    <option key={k} value={k}>
                      {v.label}
                    </option>
                  ))}
                </select>
              </div>
              <div className="flex items-center gap-2.5">
                <span className="font-semibold text-[#1F3A8A] shrink-0">右栏策略 B</span>
                <select
                  value={presetB}
                  onChange={(e) => setPresetB(e.target.value)}
                  className="flex-1 px-2.5 py-1.5 border border-[#D8DCE3] rounded bg-white text-xs"
                >
                  {Object.entries(AB_PRESETS).map(([k, v]) => (
                    <option key={k} value={k}>
                      {v.label}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            {abResult && (
              <div className="grid grid-cols-2 md:grid-cols-4 gap-4 pt-4 border-t border-[#F0F1F4]">
                <div>
                  <div className="text-xs text-[#868C98]">列表重合度 (Jaccard)</div>
                  <div className="text-xl font-mono-num font-medium text-[#111318] mt-0.5">
                    {(abResult.overlap_jaccard * 100).toFixed(1)}%
                  </div>
                </div>
                <div>
                  <div className="text-xs text-[#868C98]">预期客单价变化 (B − A)</div>
                  <div
                    className={`text-xl font-mono-num font-medium mt-0.5 ${
                      abResult.aov_delta_usd >= 0 ? 'text-[#0D6E5D]' : 'text-[#9A5B13]'
                    }`}
                  >
                    {abResult.aov_delta_usd >= 0 ? '+' : ''}${abResult.aov_delta_usd.toFixed(2)}
                  </div>
                </div>
                <div>
                  <div className="text-xs text-[#868C98]">列表多样性变化 (ΔILD)</div>
                  <div className="text-xl font-mono-num font-medium text-[#1F3A8A] mt-0.5">
                    {abResult.ild_delta >= 0 ? '+' : ''}
                    {abResult.ild_delta.toFixed(3)}
                  </div>
                </div>
                <div>
                  <div className="text-xs text-[#868C98]">端到端耗时差 (B − A)</div>
                  <div className="text-xl font-mono-num font-medium text-[#525866] mt-0.5">
                    {abResult.latency_delta_ms >= 0 ? '+' : ''}
                    {abResult.latency_delta_ms.toFixed(1)} ms
                  </div>
                </div>
              </div>
            )}
          </div>
        )}
      </header>

      {/* SINGLE STRATEGY RANKED LEDGER */}
      {viewMode === 'single' && (
        <section className="divide-y divide-[#E5E7EB]">
          {!rec ? (
            <div className="py-20 text-center text-sm text-[#868C98]">正在计算推荐列表…</div>
          ) : (
            rec.items.map((entry) => {
              const { item, trace } = entry;
              const liveExplanation = streamingMap[item.item_id] ?? entry.explanation;
              const judge = judgeMap[item.item_id];
              const shapEntries = Object.entries(trace.top_feature_contributions || {}).slice(0, 4);
              const maxAbsShap = Math.max(0.05, ...shapEntries.map(([, v]) => Math.abs(v)));
              const dinEvidence = trace.din_attention_evidence || [];

              return (
                <article key={item.item_id} className="py-5 grid grid-cols-1 lg:grid-cols-12 gap-5">
                  {/* Rank + Product Info (5 cols) */}
                  <div className="lg:col-span-5 flex gap-3.5">
                    <div className="w-10 shrink-0 pt-0.5">
                      <div className="font-mono-num text-lg font-semibold text-[#111318] leading-none">
                        {String(entry.final_rank).padStart(2, '0')}
                      </div>
                      <div className="mt-1.5 font-mono-num text-[11px]">
                        {trace.rank_delta > 0 ? (
                          <span className="text-[#0D6E5D] font-medium">↑{trace.rank_delta}</span>
                        ) : trace.rank_delta < 0 ? (
                          <span className="text-[#9A5B13]">↓{Math.abs(trace.rank_delta)}</span>
                        ) : (
                          <span className="text-[#B3B9C5]">—</span>
                        )}
                      </div>
                    </div>

                    {item.image_url ? (
                      <img
                        src={item.image_url}
                        alt={item.title}
                        className="w-16 h-16 rounded object-cover border border-[#ECEEF2] shrink-0 bg-white"
                      />
                    ) : (
                      <div className="w-16 h-16 rounded bg-[#F7F8FA] border border-[#ECEEF2] shrink-0" />
                    )}

                    <div className="min-w-0 flex-1 space-y-1.5">
                      <div className="flex flex-wrap items-center gap-x-2.5 gap-y-0.5 text-xs text-[#525866]">
                        <span>{item.category}</span>
                        <span className="text-[#868C98]">{item.brand}</span>
                        <span className="font-mono-num text-[#111318] font-medium">${item.price.toFixed(2)}</span>
                        <span className="font-mono-num">
                          {item.average_rating.toFixed(1)}★
                        </span>
                      </div>

                      <h3 className="text-[14px] font-medium text-[#111318] leading-snug line-clamp-2">
                        {item.title}
                      </h3>

                      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 pt-0.5 text-[11px] text-[#525866]">
                        {trace.channels.map((ch) => {
                          const sc = trace.channel_scores[ch];
                          const isLlm = ch === 'llm_persona' || ch === 'steer_query';
                          return (
                            <span key={ch} className="inline-flex items-center gap-1">
                              <span
                                className={`w-1.5 h-1.5 rounded-full ${isLlm ? 'bg-[#0D6E5D]' : 'bg-[#1F3A8A]'}`}
                              />
                              <span>{CHANNEL_LABEL[ch] || ch}</span>
                              {sc !== undefined && <span className="font-mono-num text-[#868C98]">{sc.toFixed(2)}</span>}
                            </span>
                          );
                        })}
                      </div>
                    </div>
                  </div>

                  {/* Explanation + DIN Target Attention + Live Feedback (4 cols) */}
                  <div className="lg:col-span-4 lg:pl-4 lg:border-l lg:border-[#F0F1F4] flex flex-col justify-between gap-3">
                    <div className="space-y-2.5">
                      <p className="text-[13px] text-[#2A2F3A] leading-relaxed">{liveExplanation}</p>

                      {/* DIN Target Attention Behavioral Provenance */}
                      {dinEvidence.length > 0 && (
                        <div className="pt-2 border-t border-[#F0F1F4] space-y-1.5">
                          <div className="flex items-center justify-between text-[11px]">
                            <span className="font-medium text-[#1F3A8A]">DIN 行为注意力溯源</span>
                            <span className="font-mono-num text-[#868C98]">
                              DIN {trace.din_score?.toFixed(3)} · 预估评分 {trace.pred_rating?.toFixed(1)}★
                            </span>
                          </div>
                          {dinEvidence.slice(0, 2).map((ev) => (
                            <div key={ev.item_id} className="flex items-center gap-2 text-[11px]">
                              <span className="font-mono-num text-[#1F3A8A] w-9 shrink-0">
                                {(ev.attention_weight * 100).toFixed(0)}%
                              </span>
                              <div className="w-12 h-[3px] bg-[#ECEEF2] shrink-0">
                                <div
                                  className="h-full bg-[#1F3A8A]"
                                  style={{ width: `${Math.min(100, ev.attention_weight * 140)}%` }}
                                />
                              </div>
                              <span className="text-[#525866] truncate">{ev.title}</span>
                            </div>
                          ))}
                        </div>
                      )}

                      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs">
                        <button
                          onClick={() => handleStreamExplain(item.item_id)}
                          disabled={streamingBusy[item.item_id]}
                          className="text-[#0D6E5D] hover:underline cursor-pointer disabled:opacity-45"
                        >
                          {streamingBusy[item.item_id] ? '流式生成中…' : '流式重写理由'}
                        </button>
                        <button
                          onClick={() => handleJudge(item.item_id, liveExplanation)}
                          disabled={judgeBusy[item.item_id]}
                          className="text-[#1F3A8A] hover:underline cursor-pointer disabled:opacity-45"
                        >
                          {judgeBusy[item.item_id] ? '质检中…' : 'LLM 裁判质检'}
                        </button>
                      </div>

                      {judge && (
                        <div className="text-xs flex flex-wrap items-center gap-x-3 gap-y-1 text-[#525866]">
                          <span className="font-mono-num text-[#111318]">相关 {judge.relevance.toFixed(1)}</span>
                          <span className="font-mono-num text-[#0D6E5D]">忠实 {judge.faithfulness.toFixed(1)}</span>
                          <span className="font-mono-num text-[#1F3A8A]">说服 {judge.persuasiveness.toFixed(1)}</span>
                        </div>
                      )}
                    </div>

                    <div className="flex items-center gap-4 pt-2 border-t border-[#F0F1F4] text-xs text-[#525866]">
                      <button
                        onClick={() => triggerFeedback(item.item_id, 'click')}
                        disabled={feedbackBusy !== null}
                        className="inline-flex items-center gap-1 hover:text-[#1F3A8A] cursor-pointer"
                      >
                        <ThumbsUp className="w-3 h-3" />
                        感兴趣
                      </button>
                      <button
                        onClick={() => triggerFeedback(item.item_id, 'favorite')}
                        disabled={feedbackBusy !== null}
                        className="inline-flex items-center gap-1 hover:text-[#0D6E5D] cursor-pointer"
                      >
                        <Heart className="w-3 h-3" />
                        收藏
                      </button>
                      <button
                        onClick={() => triggerFeedback(item.item_id, 'dislike')}
                        disabled={feedbackBusy !== null}
                        className="inline-flex items-center gap-1 hover:text-[#B91C1C] cursor-pointer"
                      >
                        <ThumbsDown className="w-3 h-3" />
                        排除
                      </button>
                    </div>
                  </div>

                  {/* TreeSHAP Attribution (3 cols) */}
                  <div className="lg:col-span-3 lg:pl-4 lg:border-l lg:border-[#F0F1F4] space-y-2">
                    <div className="flex items-baseline justify-between text-xs">
                      <span className="text-[#525866]">LightGBM TreeSHAP</span>
                      <span className="font-mono-num text-[#111318]">#{trace.ranking_rank}</span>
                    </div>
                    <div className="space-y-1.5">
                      {shapEntries.map(([featLabel, val]) => {
                        const pct = Math.min(100, (Math.abs(val) / maxAbsShap) * 100);
                        const positive = val >= 0;
                        return (
                          <div key={featLabel} className="space-y-0.5">
                            <div className="flex justify-between text-[11px]">
                              <span className="text-[#525866] truncate">{featLabel}</span>
                              <span className={`font-mono-num ${positive ? 'text-[#1F3A8A]' : 'text-[#B91C1C]'}`}>
                                {positive ? '+' : ''}
                                {val.toFixed(3)}
                              </span>
                            </div>
                            <div className="h-[3px] bg-[#ECEEF2]">
                              <div
                                className={`h-full ${positive ? 'bg-[#1F3A8A]' : 'bg-[#B91C1C]'}`}
                                style={{ width: `${Math.max(4, pct)}%` }}
                              />
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                </article>
              );
            })
          )}
        </section>
      )}

      {/* A/B DUAL-STRATEGY SIDE-BY-SIDE VIEW */}
      {viewMode === 'ab' && abResult && (
        <section className="grid grid-cols-1 lg:grid-cols-2 gap-8 lg:divide-x lg:divide-[#E5E7EB]">
          {(
            [
              { label: abResult.label_a, res: abResult.result_a, otherRes: abResult.result_b, side: 'A' },
              { label: abResult.label_b, res: abResult.result_b, otherRes: abResult.result_a, side: 'B' },
            ] as const
          ).map(({ label, res, otherRes, side }) => {
            const otherRankMap = new Map(otherRes.items.map((x) => [x.item.item_id, x.final_rank]));
            return (
              <div key={side} className={side === 'B' ? 'lg:pl-8 space-y-3' : 'space-y-3'}>
                <div className="pb-2.5 border-b border-[#111318] space-y-1">
                  <h3 className={`text-sm font-semibold ${side === 'B' ? 'text-[#1F3A8A]' : 'text-[#111318]'}`}>
                    {label}
                  </h3>
                  <div className="text-xs font-mono-num text-[#525866]">
                    耗时 {res.latency.total_ms.toFixed(1)} ms · 预期客单 ${res.expected_aov?.toFixed(1)} · 多样性 ILD {res.list_ild?.toFixed(3)}
                  </div>
                </div>

                <div className="divide-y divide-[#F0F1F4]">
                  {res.items.map((entry) => {
                    const otherRank = otherRankMap.get(entry.item.item_id);
                    const isNew = otherRank === undefined;
                    return (
                      <div
                        key={entry.item.item_id}
                        className={`py-3 pl-2.5 flex gap-3 border-l-2 ${
                          isNew && side === 'B' ? 'border-l-[#0D6E5D]' : 'border-l-transparent'
                        }`}
                      >
                        <div className="w-7 shrink-0 font-mono-num text-sm font-semibold text-[#111318]">
                          {String(entry.final_rank).padStart(2, '0')}
                        </div>
                        {entry.item.image_url ? (
                          <img
                            src={entry.item.image_url}
                            alt={entry.item.title}
                            className="w-11 h-11 rounded object-cover border border-[#ECEEF2] shrink-0"
                          />
                        ) : (
                          <div className="w-11 h-11 rounded bg-[#F7F8FA] border border-[#ECEEF2] shrink-0" />
                        )}
                        <div className="min-w-0 flex-1">
                          <div className="text-xs font-medium text-[#111318] line-clamp-1">{entry.item.title}</div>
                          <div className="flex flex-wrap items-center gap-x-3 text-[11px] text-[#868C98] mt-0.5">
                            <span>{entry.item.category}</span>
                            <span className="font-mono-num text-[#111318]">${entry.item.price.toFixed(2)}</span>
                            <span>
                              {isNew ? (
                                <span className={side === 'B' ? 'text-[#0D6E5D] font-medium' : 'text-[#868C98]'}>
                                  {side === 'B' ? '策略 B 新增召回' : '仅策略 A'}
                                </span>
                              ) : (
                                <span className="font-mono-num">
                                  对侧 #{otherRank}
                                </span>
                              )}
                            </span>
                          </div>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            );
          })}
        </section>
      )}
    </div>
  );
}
