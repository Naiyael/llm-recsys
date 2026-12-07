import { useMemo } from 'react';
import type { BenchmarksResponse } from '../types';
import { EChartBox } from './EChartBox';

interface BenchmarkViewProps {
  data: BenchmarksResponse | null;
}

export function BenchmarkView({ data }: BenchmarkViewProps) {
  const eda = (data?.eda || {}) as Record<string, unknown>;
  const ablation = data?.ablation || {};
  const pareto = data?.pareto;
  const models = ablation.models || {};
  const modelNames = Object.keys(models);

  const paretoStrategies = pareto?.strategies || {};
  const paretoNames = Object.keys(paretoStrategies);

  // Real DeepSeek Pareto Frontier Scatter: X = P95 Latency (log), Y = Overall NDCG@10 (%), Bubble = Cost/1K Req
  const paretoChartOption = useMemo(() => {
    const LABEL_CONFIG: Record<string, { short: string; pos: string }> = {
      'LightGBM (No LLM)': { short: 'LightGBM (No LLM)', pos: 'right' },
      'DIN + LightGBM Ensemble (No LLM)': { short: 'DIN+LGBM (No LLM)', pos: 'bottom' },
      'Heuristic Persona + Ensemble': { short: 'Heuristic Persona', pos: 'left' },
      'Real DeepSeek Persona + Ensemble': { short: 'DeepSeek Persona', pos: 'bottom' },
      'Real DeepSeek Teacher Rerank': { short: 'DeepSeek Teacher', pos: 'bottom' },
      'Distilled Student Reranker (<25ms)': { short: 'Distilled Student', pos: 'right' },
      'Adaptive LLM Router (Cost-Optimal)': { short: 'Adaptive Router', pos: 'top' },
    };

    const pts = paretoNames.map((name) => {
      const e = paretoStrategies[name];
      const ndcg = Number(((e.metrics?.overall?.['ndcg@10'] || 0) * 100).toFixed(2));
      const p95 = Math.max(1, Number(e.latency_ms?.p95 || 1));
      const cost = Number(e.cost_per_1k_req_usd || 0);
      const isHighlight = name.includes('Distilled') || name.includes('Adaptive');
      const isTeacher = name.includes('Teacher');
      const lcfg = LABEL_CONFIG[name] || { short: name, pos: 'top' };
      return {
        name,
        value: [p95, ndcg, cost],
        symbolSize: Math.min(30, Math.max(11, 11 + Math.sqrt(cost * 140) * 3.0)),
        itemStyle: {
          color: isHighlight ? '#0D6E5D' : isTeacher ? '#9A5B13' : '#1F3A8A',
          borderColor: '#FFFFFF',
          borderWidth: 1.5,
        },
        label: {
          show: true,
          position: lcfg.pos,
          distance: 6,
          fontSize: 10,
          color: isHighlight ? '#0D6E5D' : '#111318',
          fontWeight: isHighlight ? 600 : 400,
          formatter: lcfg.short,
        },
      };
    });

    return {
      tooltip: {
        trigger: 'item',
        formatter: (p: { name: string; value: number[] }) =>
          `<strong>${p.name}</strong><br/>NDCG@10: ${p.value[1]}%<br/>P95 延迟: ${p.value[0]} ms<br/>千次成本: $${p.value[2].toFixed(3)}`,
      },
      grid: { left: 56, right: 112, top: 36, bottom: 48 },
      xAxis: {
        type: 'log',
        min: 10,
        max: 5000,
        name: 'P95 延迟 (ms，对数刻度，越左越快)',
        nameLocation: 'middle',
        nameGap: 30,
        nameTextStyle: { fontSize: 11, color: '#525866' },
        splitLine: { lineStyle: { color: '#F0F1F4' } },
        axisLabel: { fontSize: 11, color: '#868C98' },
      },
      yAxis: {
        type: 'value',
        max: (val: { max: number }) => Math.ceil((val.max + 0.6) * 2) / 2,
        name: 'NDCG@10',
        nameTextStyle: { fontSize: 11, color: '#525866' },
        splitLine: { lineStyle: { color: '#F0F1F4' } },
        axisLabel: { fontSize: 11, color: '#868C98', formatter: '{value}%' },
      },
      series: [
        {
          type: 'scatter',
          data: pts,
          labelLayout: { moveOverlap: 'shiftY' },
        },
      ],
    };
  }, [paretoNames, paretoStrategies]);

  const recallChartOption = useMemo(() => {
    const overallR20 = modelNames.map((m) => Number(((models[m]?.metrics?.overall?.['recall@20'] || 0) * 100).toFixed(2)));
    const coldNdcg = modelNames.map((m) => Number(((models[m]?.metrics?.cold_start?.['ndcg@10'] || 0) * 100).toFixed(2)));
    const xdomNdcg = modelNames.map((m) => Number(((models[m]?.metrics?.cross_domain?.['ndcg@10'] || 0) * 100).toFixed(2)));

    return {
      tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
      legend: { top: 0, left: 0, textStyle: { fontSize: 11, color: '#525866' } },
      grid: { left: 48, right: 16, top: 38, bottom: 112 },
      xAxis: {
        type: 'category',
        data: modelNames,
        axisLine: { lineStyle: { color: '#E5E7EB' } },
        axisTick: { show: false },
        axisLabel: {
          rotate: 26,
          fontSize: 10,
          color: '#374151',
          interval: 0,
          formatter: (val: string) => (val.length > 24 ? `${val.slice(0, 22)}…` : val),
        },
      },
      yAxis: {
        type: 'value',
        splitLine: { lineStyle: { color: '#F0F1F4' } },
        axisLabel: { fontSize: 11, color: '#868C98', formatter: '{value}%' },
      },
      series: [
        { name: '全局 Recall@20', type: 'bar', data: overallR20, itemStyle: { color: '#1F3A8A' } },
        { name: '冷启动 NDCG@10', type: 'bar', data: coldNdcg, itemStyle: { color: '#0D6E5D' } },
        { name: '跨域迁移 NDCG@10', type: 'bar', data: xdomNdcg, itemStyle: { color: '#C58A3A' } },
      ],
    };
  }, [modelNames, models]);

  const featImpOption = useMemo(() => {
    const topFeats = (ablation.feature_importances || []).slice(0, 12).reverse();
    return {
      tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
      grid: { left: 122, right: 38, top: 10, bottom: 24 },
      xAxis: {
        type: 'value',
        axisLabel: { fontSize: 11, color: '#868C98', formatter: (v: number) => `${(v * 100).toFixed(0)}%` },
        splitLine: { lineStyle: { color: '#F0F1F4' } },
      },
      yAxis: {
        type: 'category',
        data: topFeats.map((f) => f.label),
        axisLine: { lineStyle: { color: '#E5E7EB' } },
        axisTick: { show: false },
        axisLabel: { fontSize: 11, color: '#2A2F3A' },
      },
      series: [
        {
          type: 'bar',
          barWidth: 12,
          data: topFeats.map((f) => ({
            value: f.gain_share,
            itemStyle: { color: f.feature.includes('persona') ? '#0D6E5D' : '#1F3A8A' },
          })),
          label: {
            show: true,
            position: 'right',
            fontSize: 10,
            color: '#525866',
            formatter: (p: { value: number }) => `${(p.value * 100).toFixed(1)}%`,
          },
        },
      ],
    };
  }, [ablation.feature_importances]);

  if (!data || modelNames.length === 0) {
    return (
      <div className="py-20 text-center text-sm text-[#868C98]">
        暂无离线评测报告，请先运行 `python -m scripts.train_all`。
      </div>
    );
  }

  const distSum = pareto?.distillation_summary;

  return (
    <div className="space-y-10">
      <header className="pb-6 border-b border-[#E5E7EB]">
        <h1 className="font-editorial text-2xl font-semibold tracking-tight text-[#111318]">
          离线消融、知识蒸馏与帕累托前沿评测
        </h1>
        <p className="text-xs text-[#525866] mt-1">
          跨品类留出测试集（{String(eda.dataset || 'All_Beauty + Health_and_Personal_Care')}，严格时间序零泄漏验证通过）
        </p>
      </header>

      {/* Dataset KPI Strip */}
      <section className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-y-5 lg:divide-x lg:divide-[#E5E7EB] pb-7 border-b border-[#E5E7EB]">
        <div className="lg:pr-5">
          <div className="text-xs text-[#868C98]">跨品类用户</div>
          <div className="text-2xl font-mono-num font-medium text-[#111318] mt-1">{String(eda.total_users ?? '—')}</div>
        </div>
        <div className="lg:px-5">
          <div className="text-xs text-[#868C98]">活跃 / 冷启动</div>
          <div className="text-lg font-mono-num font-medium text-[#111318] mt-1.5">
            {String(eda.warm_users ?? '—')} / {String(eda.cold_start_users ?? '—')}
          </div>
        </div>
        <div className="lg:px-5">
          <div className="text-xs text-[#868C98]">跨域迁移样本</div>
          <div className="text-2xl font-mono-num font-medium text-[#0D6E5D] mt-1">
            {String(eda.cross_domain_test_cases ?? '—')}
          </div>
        </div>
        <div className="lg:px-5">
          <div className="text-xs text-[#868C98]">商品目录</div>
          <div className="text-2xl font-mono-num font-medium text-[#111318] mt-1">{String(eda.total_items ?? '—')}</div>
        </div>
        <div className="lg:px-5">
          <div className="text-xs text-[#868C98]">交互总量</div>
          <div className="text-2xl font-mono-num font-medium text-[#1F3A8A] mt-1">
            {String(eda.total_interactions ?? '—')}
          </div>
        </div>
        <div className="lg:pl-5">
          <div className="text-xs text-[#868C98]">时间序校验</div>
          <div className="text-base font-medium text-[#0D6E5D] mt-2">无泄漏通过</div>
        </div>
      </section>

      {/* PART 1: REAL DEEPSEEK PARETO FRONTIER & DISTILLATION RESULTS */}
      {pareto && paretoNames.length > 0 && (
        <section className="space-y-6 pb-8 border-b border-[#E5E7EB]">
          <div className="flex flex-wrap items-baseline justify-between gap-3">
            <div>
              <h2 className="text-base font-semibold text-[#111318]">
                真实 DeepSeek 离线帕累托评测（精度 × 延迟 × 千次请求成本）
              </h2>
              <p className="text-xs text-[#525866] mt-0.5">
                分层测试集 N={pareto.evaluated_users?.overall}（活跃 / 冷启动 / 跨域迁移），真实调用 DeepSeek API 对比教师模型、蒸馏小模型与自适应路由
              </p>
            </div>
            {pareto.total_experiment_api_stats && (
              <span className="text-xs font-mono-num text-[#868C98]">
                {pareto.total_experiment_api_stats.actual_spend_usd > 0
                  ? `实测 API 耗资 $${pareto.total_experiment_api_stats.actual_spend_usd.toFixed(4)}`
                  : `SQLite 缓存复用 ${pareto.total_experiment_api_stats.cache_hits} 次（$0 复现）`}
              </span>
            )}
          </div>

          {distSum && (
            <div className="grid grid-cols-2 lg:grid-cols-4 gap-y-4 lg:divide-x lg:divide-[#E5E7EB] py-3 bg-[#F7F8FA] px-5 rounded border border-[#E5E7EB]">
              <div className="lg:pr-5">
                <div className="text-[11px] text-[#525866]">蒸馏学生 vs DeepSeek 提速</div>
                <div className="text-2xl font-mono-num font-semibold text-[#0D6E5D] mt-0.5">
                  {distSum.student_speedup_vs_teacher}×
                </div>
              </div>
              <div className="lg:px-5">
                <div className="text-[11px] text-[#525866]">学生 NDCG 保留率</div>
                <div className="text-2xl font-mono-num font-semibold text-[#1F3A8A] mt-0.5">
                  {distSum.student_ndcg_retention_pct}%
                </div>
              </div>
              <div className="lg:px-5">
                <div className="text-[11px] text-[#525866]">教师偏好序一致率</div>
                <div className="text-2xl font-mono-num font-semibold text-[#111318] mt-0.5">
                  {(distSum.val_teacher_pairwise_agreement * 100).toFixed(1)}%
                </div>
              </div>
              <div className="lg:pl-5">
                <div className="text-[11px] text-[#525866]">自适应路由成本节省</div>
                <div className="text-2xl font-mono-num font-semibold text-[#0D6E5D] mt-0.5">
                  {distSum.adaptive_router_cost_reduction_pct}%
                </div>
              </div>
            </div>
          )}

          <div className="grid grid-cols-1 xl:grid-cols-12 gap-8">
            <div className="xl:col-span-6">
              <div className="text-xs text-[#525866] mb-1">帕累托前沿（气泡大小 = 每千次请求成本，越左上越优）</div>
              <EChartBox option={paretoChartOption} height={310} />
            </div>

            <div className="xl:col-span-6 overflow-x-auto">
              <table className="w-full text-left text-xs border-t border-[#111318]">
                <thead className="border-b border-[#E5E7EB] text-[#525866]">
                  <tr>
                    <th className="py-2.5 pr-3 font-medium">策略（真实 LLM 评测）</th>
                    <th className="py-2.5 px-2 font-medium text-right">NDCG@10</th>
                    <th className="py-2.5 px-2 font-medium text-right">冷启动</th>
                    <th className="py-2.5 px-2 font-medium text-right">跨域</th>
                    <th className="py-2.5 px-2 font-medium text-right">P95 ms</th>
                    <th className="py-2.5 pl-2 font-medium text-right">$/1K Req</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#F0F1F4]">
                  {paretoNames.map((name) => {
                    const e = paretoStrategies[name];
                    const hl = name.includes('Distilled') || name.includes('Adaptive');
                    return (
                      <tr key={name} className={hl ? 'bg-[#F7F9FC] font-medium' : ''}>
                        <td className="py-2.5 pr-3 text-[#111318]">{name}</td>
                        <td className="py-2.5 px-2 text-right font-mono-num text-[#1F3A8A]">
                          {((e.metrics?.overall?.['ndcg@10'] || 0) * 100).toFixed(2)}%
                        </td>
                        <td className="py-2.5 px-2 text-right font-mono-num text-[#0D6E5D]">
                          {((e.metrics?.cold_start?.['ndcg@10'] || 0) * 100).toFixed(2)}%
                        </td>
                        <td className="py-2.5 px-2 text-right font-mono-num text-[#9A5B13]">
                          {((e.metrics?.cross_domain?.['ndcg@10'] || 0) * 100).toFixed(2)}%
                        </td>
                        <td className="py-2.5 px-2 text-right font-mono-num">{e.latency_ms.p95.toFixed(1)}</td>
                        <td className="py-2.5 pl-2 text-right font-mono-num text-[#525866]">
                          ${e.cost_per_1k_req_usd.toFixed(3)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      )}

      {/* PART 2: FULL CROSS-DOMAIN ABLATION + FEATURE IMPORTANCE */}
      <section className="grid grid-cols-1 xl:grid-cols-12 gap-10 pb-8 border-b border-[#E5E7EB]">
        <div className="xl:col-span-7 xl:pr-6 xl:border-r xl:border-[#E5E7EB]">
          <h2 className="text-sm font-semibold text-[#111318] mb-3">全链路跨品类消融实验（全局 / 冷启动 / 跨域迁移）</h2>
          <EChartBox option={recallChartOption} height={340} />
        </div>

        <div className="xl:col-span-5">
          <div className="mb-3">
            <h2 className="text-sm font-semibold text-[#111318]">LightGBM 精排特征增益占比</h2>
            <p className="text-xs text-[#868C98] mt-0.5">青色为语义画像信号，深蓝为神经与统计特征</p>
          </div>
          <EChartBox option={featImpOption} height={340} />
        </div>
      </section>

      {/* Full Metrics Table */}
      <section className="space-y-3">
        <h2 className="text-sm font-semibold text-[#111318]">全量模型评测明细（含跨域迁移与预期客单价）</h2>
        <div className="overflow-x-auto border-t border-[#111318]">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-[#E5E7EB] text-[#525866]">
              <tr>
                <th className="py-3 pr-4 font-medium">模型 / 策略</th>
                <th className="py-3 px-2.5 font-medium text-right">全局 R@20</th>
                <th className="py-3 px-2.5 font-medium text-right">全局 NDCG@10</th>
                <th className="py-3 px-2.5 font-medium text-right">冷启动 NDCG@10</th>
                <th className="py-3 px-2.5 font-medium text-right">跨域 NDCG@10</th>
                <th className="py-3 px-2.5 font-medium text-right">预期客单 AOV</th>
                <th className="py-3 px-2.5 font-medium text-right">多样性 ILD</th>
                <th className="py-3 pl-2.5 font-medium text-right">P95 延迟</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#F0F1F4]">
              {modelNames.map((m) => {
                const ov = models[m]?.metrics?.overall || {};
                const cd = models[m]?.metrics?.cold_start || {};
                const xd = models[m]?.metrics?.cross_domain || {};
                const lat = models[m]?.latency_ms || { p50: 0, p95: 0 };
                const highlight = m.includes('Ensemble');
                return (
                  <tr key={m} className={highlight ? 'bg-[#F7F9FC] font-medium' : 'hover:bg-[#FAFAFB]'}>
                    <td className="py-3 pr-4 text-[#111318]">{m}</td>
                    <td className="py-3 px-2.5 text-right font-mono-num">{((ov['recall@20'] || 0) * 100).toFixed(2)}%</td>
                    <td className="py-3 px-2.5 text-right font-mono-num text-[#1F3A8A]">
                      {((ov['ndcg@10'] || 0) * 100).toFixed(2)}%
                    </td>
                    <td className="py-3 px-2.5 text-right font-mono-num text-[#0D6E5D]">
                      {((cd['ndcg@10'] || 0) * 100).toFixed(2)}%
                    </td>
                    <td className="py-3 px-2.5 text-right font-mono-num text-[#9A5B13]">
                      {((xd['ndcg@10'] || 0) * 100).toFixed(2)}%
                    </td>
                    <td className="py-3 px-2.5 text-right font-mono-num">${(ov['expected_aov@10'] || 0).toFixed(1)}</td>
                    <td className="py-3 px-2.5 text-right font-mono-num">{(ov['ild@10'] || 0).toFixed(3)}</td>
                    <td className="py-3 pl-2.5 text-right font-mono-num text-[#525866]">{lat.p95.toFixed(1)} ms</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
