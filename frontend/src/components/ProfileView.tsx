import { useMemo } from 'react';
import { RefreshCw } from 'lucide-react';
import type { FullUserProfile } from '../types';
import { EChartBox } from './EChartBox';

interface ProfileViewProps {
  profile: FullUserProfile;
  refreshing: boolean;
  onRefreshPersona: () => void;
}

const PRICE_SENSITIVITY_CN: Record<string, string> = {
  value_driven: '平价优先',
  balanced: '中端均衡',
  quality_first: '品质功效',
  luxury_oriented: '高端奢护',
};

const SOURCE_MODE_TEXT: Record<string, string> = {
  deepseek_live: 'DeepSeek 实时推理',
  deepseek_cached: 'DeepSeek 缓存',
  heuristic_fallback: '本地语义先验',
};

export function ProfileView({ profile, refreshing, onRefreshPersona }: ProfileViewProps) {
  const { explicit_profile: exp, llm_persona: persona, persona_versions, interaction_timeline } = profile;

  const radarOption = useMemo(() => {
    const entries = Object.entries(exp.radar_dimensions);
    return {
      tooltip: { trigger: 'item' },
      radar: {
        radius: '68%',
        splitNumber: 4,
        axisName: { color: '#525866', fontSize: 12, fontWeight: 500 },
        splitLine: { lineStyle: { color: '#E5E7EB' } },
        splitArea: { show: false },
        axisLine: { lineStyle: { color: '#E5E7EB' } },
        indicator: entries.map(([name]) => ({ name, max: 100 })),
      },
      series: [
        {
          type: 'radar',
          data: [
            {
              value: entries.map(([, v]) => v),
              name: '显式行为特征',
              symbol: 'circle',
              symbolSize: 5,
              lineStyle: { color: '#1F3A8A', width: 1.75 },
              itemStyle: { color: '#1F3A8A' },
              areaStyle: { color: 'rgba(31, 58, 138, 0.08)' },
            },
          ],
        },
      ],
    };
  }, [exp.radar_dimensions]);

  const evidenceSet = useMemo(() => new Set(persona.evidence_item_ids), [persona.evidence_item_ids]);

  return (
    <div className="space-y-9">
      {/* Editorial Dossier Hero Header */}
      <header className="pb-7 border-b border-[#E5E7EB]">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-2 max-w-[78ch]">
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-[#525866]">
              <span className="font-mono-num text-[#111318] font-medium">{profile.user_id}</span>
              <span className="inline-flex items-center gap-1.5">
                <span
                  className={`w-1.5 h-1.5 rounded-full ${
                    exp.segment === 'warm' ? 'bg-[#1F3A8A]' : 'bg-[#9A5B13]'
                  }`}
                />
                {exp.segment === 'warm' ? '活跃用户' : '冷启动用户'}
              </span>
              <span className="text-[#0D6E5D]">
                {SOURCE_MODE_TEXT[persona.source_mode] || '语义画像'}
              </span>
              <span className="font-mono-num text-[#868C98]">
                置信度 {(persona.confidence * 100).toFixed(0)}%
              </span>
              <span className="font-mono-num text-[#868C98]">v{persona_versions[0]?.version ?? 1}</span>
            </div>

            <h1 className="font-editorial text-[28px] leading-tight font-semibold tracking-tight text-[#111318]">
              {persona.persona_title}
            </h1>

            <p className="text-[14px] leading-7 text-[#374151] pt-1">{persona.persona_summary}</p>
          </div>

          <button
            onClick={onRefreshPersona}
            disabled={refreshing}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-[#111318] bg-white border border-[#D8DCE3] rounded hover:border-[#111318] disabled:opacity-45 cursor-pointer transition-colors shrink-0"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${refreshing ? 'animate-spin' : ''}`} />
            {refreshing ? '推理中…' : '重算语义画像'}
          </button>
        </div>

        {/* Cross-lingual Vector Query Line */}
        {persona.english_search_query && (
          <div className="mt-4 pt-3.5 border-t border-[#F0F1F4] flex flex-wrap items-baseline gap-2.5 text-xs">
            <span className="text-[#868C98] shrink-0">跨语言检索查询</span>
            <span className="font-mono-num text-[#0D6E5D] break-words">{persona.english_search_query}</span>
          </div>
        )}
      </header>

      {/* Continuous Architectural Stat Row (No Boxed Grey Tiles) */}
      <section className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-y-5 lg:divide-x lg:divide-[#E5E7EB] pb-7 border-b border-[#E5E7EB]">
        <div className="lg:pr-5">
          <div className="text-xs text-[#868C98]">历史交互</div>
          <div className="text-2xl font-mono-num font-medium text-[#111318] mt-1">{exp.interaction_count}</div>
        </div>
        <div className="lg:px-5">
          <div className="text-xs text-[#868C98]">客单均价</div>
          <div className="text-2xl font-mono-num font-medium text-[#111318] mt-1">${exp.avg_price.toFixed(1)}</div>
        </div>
        <div className="lg:px-5">
          <div className="text-xs text-[#868C98]">平均评分</div>
          <div className="text-2xl font-mono-num font-medium text-[#111318] mt-1">{exp.avg_rating.toFixed(2)}</div>
        </div>
        <div className="lg:px-5">
          <div className="text-xs text-[#868C98]">类目探索熵</div>
          <div className="text-2xl font-mono-num font-medium text-[#1F3A8A] mt-1">{exp.exploration_entropy.toFixed(2)}</div>
        </div>
        <div className="lg:px-5">
          <div className="text-xs text-[#868C98]">兴趣漂移</div>
          <div className="text-2xl font-mono-num font-medium text-[#0D6E5D] mt-1">{exp.interest_drift_score.toFixed(2)}</div>
        </div>
        <div className="lg:pl-5">
          <div className="text-xs text-[#868C98]">价格层级</div>
          <div className="text-base font-medium text-[#111318] mt-2">
            {PRICE_SENSITIVITY_CN[exp.price_sensitivity] || exp.price_sensitivity}
          </div>
        </div>
      </section>

      {/* Main 2-Column Analytical Body */}
      <section className="grid grid-cols-1 xl:grid-cols-12 gap-10 pb-8 border-b border-[#E5E7EB]">
        {/* Left: Statistical Radar + Category Distribution (5 cols) */}
        <div className="xl:col-span-5 space-y-7 xl:pr-6 xl:border-r xl:border-[#E5E7EB]">
          <div>
            <h2 className="text-sm font-semibold text-[#111318]">显式行为特征</h2>
            <div className="mt-2">
              <EChartBox option={radarOption} height={240} />
            </div>
          </div>

          <div className="space-y-3 pt-4 border-t border-[#F0F1F4]">
            <h3 className="text-xs font-semibold text-[#525866]">历史品类分布</h3>
            <div className="space-y-2.5">
              {Object.entries(exp.category_distribution)
                .slice(0, 6)
                .map(([cat, share]) => (
                  <div key={cat} className="space-y-1">
                    <div className="flex justify-between text-xs">
                      <span className="text-[#2A2F3A] truncate">{cat}</span>
                      <span className="font-mono-num text-[#525866]">{(share * 100).toFixed(1)}%</span>
                    </div>
                    <div className="h-[3px] bg-[#ECEEF2] overflow-hidden">
                      <div className="h-full bg-[#1F3A8A]" style={{ width: `${Math.max(2, share * 100)}%` }} />
                    </div>
                  </div>
                ))}
            </div>
          </div>
        </div>

        {/* Right: Structured Semantic Dimensions (7 cols) */}
        <div className="xl:col-span-7 space-y-7">
          {/* Long-term Interests */}
          <div className="space-y-3">
            <h2 className="text-sm font-semibold text-[#111318]">长期稳定偏好</h2>
            <div className="divide-y divide-[#F0F1F4]">
              {persona.long_term_interests.map((tag, i) => (
                <div key={i} className="py-2.5 flex items-baseline justify-between gap-6">
                  <div className="min-w-0">
                    <div className="text-[13px] font-medium text-[#111318]">{tag.topic}</div>
                    {tag.evidence && <div className="text-xs text-[#868C98] mt-0.5">{tag.evidence}</div>}
                  </div>
                  <div className="flex items-center gap-3 shrink-0 w-32">
                    <div className="flex-1 h-[3px] bg-[#ECEEF2]">
                      <div className="h-full bg-[#0D6E5D]" style={{ width: `${tag.weight * 100}%` }} />
                    </div>
                    <span className="font-mono-num text-xs text-[#525866] w-9 text-right">
                      {(tag.weight * 100).toFixed(0)}%
                    </span>
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Short-term Intents & Implicit Traits side-by-side */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-7 pt-5 border-t border-[#F0F1F4]">
            <div className="space-y-2.5">
              <h3 className="text-xs font-semibold text-[#525866]">近期瞬时意图</h3>
              <ul className="space-y-2">
                {persona.short_term_intents.map((intent, idx) => (
                  <li key={idx} className="text-[13px] text-[#2A2F3A] leading-relaxed pl-3 border-l-2 border-[#0D6E5D]">
                    {intent}
                  </li>
                ))}
              </ul>
            </div>

            <div className="space-y-2.5">
              <h3 className="text-xs font-semibold text-[#525866]">隐性消费特征</h3>
              <dl className="divide-y divide-[#F0F1F4] text-xs">
                <div className="py-1.5 flex justify-between gap-4">
                  <dt className="text-[#868C98] shrink-0">价格偏好</dt>
                  <dd className="text-[#111318] text-right">{persona.price_preference}</dd>
                </div>
                {Object.entries(persona.implicit_traits).map(([k, v]) => (
                  <div key={k} className="py-1.5 flex justify-between gap-4">
                    <dt className="text-[#868C98] shrink-0">{k}</dt>
                    <dd className="text-[#111318] text-right">{v}</dd>
                  </div>
                ))}
              </dl>
            </div>
          </div>

          {/* Negative Guardrails — Restrained Left-Border Callout */}
          <div className="pt-5 border-t border-[#F0F1F4] space-y-2">
            <h3 className="text-xs font-semibold text-[#B91C1C]">负向排除约束</h3>
            {persona.negative_preferences.length > 0 ? (
              <ul className="space-y-1.5 pl-3 border-l-2 border-[#B91C1C]">
                {persona.negative_preferences.map((neg, i) => (
                  <li key={i} className="text-xs text-[#2A2F3A]">
                    {neg}
                  </li>
                ))}
              </ul>
            ) : (
              <p className="text-xs text-[#868C98]">暂无排除项。对推荐商品点踩或在对话中指定避雷条件后自动生效。</p>
            )}
          </div>

          {/* Persona Version Strip */}
          {persona_versions.length > 0 && (
            <div className="pt-5 border-t border-[#F0F1F4] space-y-2">
              <h3 className="text-xs font-semibold text-[#525866]">画像演进记录</h3>
              <div className="flex flex-wrap gap-x-5 gap-y-1.5 text-xs">
                {persona_versions.slice(0, 5).map((ver) => (
                  <span key={ver.version} className="inline-flex items-baseline gap-1.5 text-[#525866]">
                    <span className="font-mono-num font-semibold text-[#111318]">v{ver.version}</span>
                    <span className="max-w-[200px] truncate">{ver.trigger_reason}</span>
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>
      </section>

      {/* Clean Scannable Purchase Ledger (Replaces 10 Repetitive Green Cards) */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-baseline justify-between gap-3">
          <div className="flex items-baseline gap-4">
            <h2 className="text-sm font-semibold text-[#111318]">历史交互账本</h2>
            <span className="inline-flex items-center gap-1.5 text-xs text-[#868C98]">
              <span className="inline-block w-2.5 h-[2px] bg-[#0D6E5D]" />
              左侧青线标记为画像引用证据
            </span>
          </div>
          <span className="text-xs font-mono-num text-[#868C98]">共展示最近 {interaction_timeline.length} 笔</span>
        </div>

        <div className="border-t border-[#E5E7EB] divide-y divide-[#F0F1F4]">
          {interaction_timeline.map((ev, idx) => {
            const isEvidence = evidenceSet.has(ev.item_id);
            return (
              <div
                key={`${ev.item_id}-${idx}`}
                className={`py-3.5 pl-3.5 pr-1 flex flex-col sm:flex-row sm:items-center gap-3.5 border-l-2 ${
                  isEvidence ? 'border-l-[#0D6E5D]' : 'border-l-transparent'
                }`}
              >
                {ev.image_url ? (
                  <img
                    src={ev.image_url}
                    alt={ev.title}
                    className="w-11 h-11 rounded object-cover border border-[#ECEEF2] shrink-0 bg-white"
                  />
                ) : (
                  <div className="w-11 h-11 rounded bg-[#F7F8FA] border border-[#ECEEF2] shrink-0" />
                )}

                <div className="min-w-0 flex-1">
                  <div className="text-[13px] font-medium text-[#111318] line-clamp-1">{ev.title}</div>
                  {(ev.review_title || ev.review_text) && (
                    <p className="text-xs text-[#525866] mt-0.5 line-clamp-1">
                      “{ev.review_title}
                      {ev.review_text ? ` — ${ev.review_text}` : ''}”
                    </p>
                  )}
                </div>

                <div className="flex items-center gap-6 text-xs shrink-0 sm:text-right">
                  <div className="w-32 truncate text-[#525866]">
                    <div>{ev.category}</div>
                    <div className="text-[11px] text-[#868C98] truncate">{ev.brand}</div>
                  </div>
                  <div className="w-16 font-mono-num text-[#111318]">${ev.price.toFixed(2)}</div>
                  <div
                    className={`w-12 font-mono-num font-medium ${
                      ev.rating >= 4 ? 'text-[#0D6E5D]' : ev.rating <= 3 ? 'text-[#B91C1C]' : 'text-[#9A5B13]'
                    }`}
                  >
                    {ev.rating.toFixed(1)} ★
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
}
