import { useMemo, useState } from 'react';
import type { CohortsResponse } from '../types';
import { EChartBox } from './EChartBox';

interface CohortViewProps {
  data: CohortsResponse | null;
  onSelectUser: (userId: string) => void;
}

const COHORT_COLORS = ['#1F3A8A', '#0D6E5D', '#9A5B13', '#6D28D9', '#BE123C', '#0369A1', '#4D7C0F', '#475569'];

export function CohortView({ data, onSelectUser }: CohortViewProps) {
  const cohorts = data?.cohorts || [];
  const points = data?.points || [];
  const [selectedCohortId, setSelectedCohortId] = useState<number | null>(null);

  const activeCohort = useMemo(() => {
    if (cohorts.length === 0) return null;
    if (selectedCohortId === null) return cohorts[0];
    return cohorts.find((c) => c.cohort_id === selectedCohortId) || cohorts[0];
  }, [cohorts, selectedCohortId]);

  const scatterOption = useMemo(() => {
    const colorById = new Map<number, string>();
    cohorts.forEach((c, idx) => colorById.set(c.cohort_id, COHORT_COLORS[idx % COHORT_COLORS.length]));

    const series = cohorts.map((c, idx) => {
      const pts = points.filter((p) => p.cohort_id === c.cohort_id);
      const dimmed = selectedCohortId !== null && selectedCohortId !== c.cohort_id;
      return {
        name: c.cohort_name,
        type: 'scatter',
        symbolSize: (val: unknown[]) => {
          const cnt = Number(val[4] || 2);
          return Math.min(13, Math.max(5, 4 + Math.sqrt(cnt) * 1.4));
        },
        itemStyle: {
          color: colorById.get(c.cohort_id) || COHORT_COLORS[idx % COHORT_COLORS.length],
          opacity: dimmed ? 0.14 : 0.78,
        },
        data: pts.map((p) => [
          p.x,
          p.y,
          p.user_id,
          p.top_category,
          p.interaction_count,
          p.avg_price,
          p.segment,
          p.churn_risk,
          c.cohort_id,
        ]),
      };
    });

    return {
      tooltip: {
        trigger: 'item',
        formatter: (params: { seriesName: string; data: unknown[] }) => {
          const d = params.data;
          if (!Array.isArray(d)) return '';
          return [
            `<strong>${params.seriesName}</strong>`,
            `用户: ${String(d[2]).slice(0, 14)} (${d[6] === 'warm' ? '活跃' : '冷启动'})`,
            `主品类: ${d[3]}`,
            `交互: ${d[4]} 次 · 均价: $${Number(d[5]).toFixed(1)}`,
            `流失风险: ${(Number(d[7]) * 100).toFixed(0)}%`,
            `<span style="color:#1F3A8A">点击跳转该用户画像</span>`,
          ].join('<br/>');
        },
      },
      grid: { left: 26, right: 20, top: 18, bottom: 26 },
      xAxis: {
        type: 'value',
        splitLine: { lineStyle: { color: '#F0F1F4' } },
        axisLabel: { show: false },
        axisLine: { lineStyle: { color: '#E5E7EB' } },
      },
      yAxis: {
        type: 'value',
        splitLine: { lineStyle: { color: '#F0F1F4' } },
        axisLabel: { show: false },
        axisLine: { lineStyle: { color: '#E5E7EB' } },
      },
      series,
    };
  }, [cohorts, points, selectedCohortId]);

  if (!data || !data.available || cohorts.length === 0) {
    return (
      <div className="py-24 text-center text-sm text-[#868C98]">
        暂无群落分析数据，请先运行 V2 训练管道 `python -m scripts.train_all`。
      </div>
    );
  }

  return (
    <div className="space-y-9">
      <header className="pb-6 border-b border-[#E5E7EB]">
        <h1 className="font-editorial text-2xl font-semibold tracking-tight text-[#111318]">
          全局消费群落图谱与商业洞察
        </h1>
        <p className="text-xs text-[#525866] mt-1">
          融合 Two-Tower 行为向量、多语言语义表征与显式统计特征，经轮廓系数自动择优聚类并由 DeepSeek 提炼群落画像
        </p>
      </header>

      {/* Top Architectural Telemetry */}
      <section className="grid grid-cols-2 lg:grid-cols-4 gap-y-4 lg:divide-x lg:divide-[#E5E7EB] pb-6 border-b border-[#E5E7EB]">
        <div className="lg:pr-6">
          <div className="text-xs text-[#868C98]">最优消费群落数</div>
          <div className="text-2xl font-mono-num font-medium text-[#111318] mt-1">K = {data.optimal_k}</div>
        </div>
        <div className="lg:px-6">
          <div className="text-xs text-[#868C98]">Silhouette 轮廓系数</div>
          <div className="text-2xl font-mono-num font-medium text-[#1F3A8A] mt-1">
            {(data.silhouette_score ?? 0).toFixed(4)}
          </div>
        </div>
        <div className="lg:px-6">
          <div className="text-xs text-[#868C98]">覆盖建模用户</div>
          <div className="text-2xl font-mono-num font-medium text-[#111318] mt-1">{data.total_users}</div>
        </div>
        <div className="lg:pl-6">
          <div className="text-xs text-[#868C98]">流形投影方法</div>
          <div className="text-base font-mono-num font-medium text-[#0D6E5D] mt-2">
            {data.projection_method || 'PCA -> t-SNE'}
          </div>
        </div>
      </section>

      {/* Main Split: 2D Manifold Scatter + Selected Cohort Commercial Dossier */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-8 pb-8 border-b border-[#E5E7EB]">
        <div className="lg:col-span-7 lg:pr-6 lg:border-r lg:border-[#E5E7EB] space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-semibold text-[#111318]">用户语义流形散点（点击圆点下钻个体画像）</h2>
            {selectedCohortId !== null && (
              <button
                onClick={() => setSelectedCohortId(null)}
                className="text-xs text-[#1F3A8A] hover:underline cursor-pointer"
              >
                显示全部群落
              </button>
            )}
          </div>

          {/* Cluster Selector Strip */}
          <div className="flex flex-wrap gap-x-4 gap-y-2 text-xs">
            {cohorts.map((c, idx) => {
              const active = activeCohort?.cohort_id === c.cohort_id;
              const col = COHORT_COLORS[idx % COHORT_COLORS.length];
              return (
                <button
                  key={c.cohort_id}
                  onClick={() => setSelectedCohortId(c.cohort_id)}
                  className={`inline-flex items-center gap-1.5 pb-1 border-b-[1.5px] cursor-pointer transition-colors ${
                    active ? 'border-[#111318] text-[#111318] font-medium' : 'border-transparent text-[#525866] hover:text-[#111318]'
                  }`}
                >
                  <span className="w-2 h-2 rounded-full" style={{ backgroundColor: col }} />
                  <span>{c.cohort_name}</span>
                  <span className="font-mono-num text-[#868C98]">{(c.population_share * 100).toFixed(0)}%</span>
                </button>
              );
            })}
          </div>

          <EChartBox
            option={scatterOption}
            height={420}
            onPointClick={(params) => {
              const d = params.data;
              if (Array.isArray(d) && typeof d[2] === 'string') {
                onSelectUser(d[2]);
              }
            }}
          />
        </div>

        {/* Selected Cohort DeepSeek Commercial Dossier */}
        <div className="lg:col-span-5 space-y-6">
          {activeCohort && (
            <>
              <div className="space-y-1.5 pb-4 border-b border-[#F0F1F4]">
                <div className="flex items-center justify-between text-xs text-[#868C98]">
                  <span className="font-mono-num">
                    Cohort #{activeCohort.cohort_id} · {activeCohort.user_count} 人 ({(activeCohort.population_share * 100).toFixed(1)}%)
                  </span>
                  <span className="text-[#0D6E5D]">
                    {activeCohort.insight_source === 'deepseek' ? 'DeepSeek 洞察' : '统计洞察'}
                  </span>
                </div>
                <h2 className="font-editorial text-xl font-semibold text-[#111318]">{activeCohort.cohort_name}</h2>
                <p className="text-[13px] text-[#374151] leading-relaxed pt-1">{activeCohort.core_mindset}</p>
              </div>

              {/* Cohort Metric Grid */}
              <div className="grid grid-cols-3 gap-4 pb-4 border-b border-[#F0F1F4]">
                <div>
                  <div className="text-[11px] text-[#868C98]">客单均价</div>
                  <div className="text-lg font-mono-num font-medium text-[#111318]">
                    ${activeCohort.avg_price_usd.toFixed(1)}
                  </div>
                </div>
                <div>
                  <div className="text-[11px] text-[#868C98]">跨品类占比</div>
                  <div className="text-lg font-mono-num font-medium text-[#0D6E5D]">
                    {(activeCohort.cross_domain_ratio * 100).toFixed(0)}%
                  </div>
                </div>
                <div>
                  <div className="text-[11px] text-[#868C98]">流失风险均值</div>
                  <div
                    className={`text-lg font-mono-num font-medium ${
                      activeCohort.avg_churn_risk >= 0.55 ? 'text-[#B91C1C]' : 'text-[#111318]'
                    }`}
                  >
                    {(activeCohort.avg_churn_risk * 100).toFixed(0)}%
                  </div>
                </div>
              </div>

              {/* Strategy & Growth */}
              <div className="space-y-4 text-xs">
                <div className="pl-3 border-l-2 border-[#1F3A8A]">
                  <div className="font-semibold text-[#111318]">个性化排序策略建议</div>
                  <p className="text-[#374151] leading-relaxed mt-0.5">{activeCohort.personalization_strategy}</p>
                </div>
                <div className="pl-3 border-l-2 border-[#0D6E5D]">
                  <div className="font-semibold text-[#111318]">增长与跨域复购切入点</div>
                  <p className="text-[#374151] leading-relaxed mt-0.5">{activeCohort.growth_opportunity}</p>
                </div>
              </div>

              {/* Representative Users Drill-down */}
              <div className="pt-4 border-t border-[#F0F1F4] space-y-2">
                <div className="text-xs font-semibold text-[#525866]">典型中心样本（点击进入个体分析）</div>
                <div className="divide-y divide-[#F0F1F4]">
                  {activeCohort.representative_users.slice(0, 5).map((u) => (
                    <button
                      key={u.user_id}
                      onClick={() => onSelectUser(u.user_id)}
                      className="w-full py-2 flex items-center justify-between text-xs hover:bg-[#F7F8FA] px-1.5 rounded cursor-pointer transition-colors"
                    >
                      <span className="font-mono-num text-[#1F3A8A] font-medium">{u.user_id.slice(0, 14)}</span>
                      <span className="text-[#525866] truncate max-w-[140px]">{u.top_category}</span>
                      <span className="font-mono-num text-[#868C98]">
                        {u.interaction_count} 次 · ${u.avg_price.toFixed(1)}
                      </span>
                    </button>
                  ))}
                </div>
              </div>
            </>
          )}
        </div>
      </section>

      {/* Full Cohort Comparison Table */}
      <section className="space-y-3">
        <h2 className="text-sm font-semibold text-[#111318]">全部消费群落量化明细</h2>
        <div className="overflow-x-auto border-t border-[#111318]">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-[#E5E7EB] text-[#525866]">
              <tr>
                <th className="py-3 pr-4 font-medium">群落名称</th>
                <th className="py-3 px-3 font-medium text-right">人数 / 占比</th>
                <th className="py-3 px-3 font-medium text-right">均值交互</th>
                <th className="py-3 px-3 font-medium text-right">客单均价</th>
                <th className="py-3 px-3 font-medium text-right">美妆 / 健康域</th>
                <th className="py-3 px-3 font-medium text-right">跨域占比</th>
                <th className="py-3 px-3 font-medium text-right">冷启动占比</th>
                <th className="py-3 pl-3 font-medium text-right">流失风险</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#F0F1F4]">
              {cohorts.map((c) => (
                <tr
                  key={c.cohort_id}
                  onClick={() => setSelectedCohortId(c.cohort_id)}
                  className={`cursor-pointer ${
                    activeCohort?.cohort_id === c.cohort_id ? 'bg-[#F7F9FC] font-medium' : 'hover:bg-[#FAFAFB]'
                  }`}
                >
                  <td className="py-3 pr-4 text-[#111318]">{c.cohort_name}</td>
                  <td className="py-3 px-3 text-right font-mono-num">
                    {c.user_count} ({(c.population_share * 100).toFixed(1)}%)
                  </td>
                  <td className="py-3 px-3 text-right font-mono-num">{c.avg_interactions.toFixed(1)}</td>
                  <td className="py-3 px-3 text-right font-mono-num">${c.avg_price_usd.toFixed(1)}</td>
                  <td className="py-3 px-3 text-right font-mono-num text-[#525866]">
                    {(c.beauty_domain_share * 100).toFixed(0)}% / {(c.health_domain_share * 100).toFixed(0)}%
                  </td>
                  <td className="py-3 px-3 text-right font-mono-num text-[#0D6E5D]">
                    {(c.cross_domain_ratio * 100).toFixed(0)}%
                  </td>
                  <td className="py-3 px-3 text-right font-mono-num">
                    {(c.cold_start_ratio * 100).toFixed(0)}%
                  </td>
                  <td
                    className={`py-3 pl-3 text-right font-mono-num ${
                      c.avg_churn_risk >= 0.55 ? 'text-[#B91C1C]' : 'text-[#525866]'
                    }`}
                  >
                    {(c.avg_churn_risk * 100).toFixed(0)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
