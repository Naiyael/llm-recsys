import { useEffect, useRef } from 'react';
import * as echarts from 'echarts';

interface EChartBoxProps {
  option: echarts.EChartsCoreOption;
  height?: number | string;
  className?: string;
  onPointClick?: (params: { data?: unknown; seriesName?: string }) => void;
}

export function EChartBox({ option, height = 280, className = '', onPointClick }: EChartBoxProps) {
  const ref = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<echarts.ECharts | null>(null);
  const clickCbRef = useRef(onPointClick);
  clickCbRef.current = onPointClick;

  useEffect(() => {
    if (!ref.current) return;
    const chart = echarts.init(ref.current);
    chartRef.current = chart;
    chart.on('click', (params: unknown) => {
      clickCbRef.current?.(params as { data?: unknown; seriesName?: string });
    });
    const ro = new ResizeObserver(() => {
      chart.resize();
    });
    ro.observe(ref.current);
    return () => {
      ro.disconnect();
      chart.dispose();
      chartRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (chartRef.current) {
      chartRef.current.setOption(option, { notMerge: true });
    }
  }, [option]);

  return <div ref={ref} style={{ height }} className={`w-full ${className}`} />;
}
