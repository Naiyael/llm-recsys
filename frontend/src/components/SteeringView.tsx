import { useState } from 'react';
import { Send } from 'lucide-react';
import type { ChatSteerResponse, FullUserProfile } from '../types';
import { api } from '../api';

interface SteeringViewProps {
  profile: FullUserProfile;
  onPersonaUpdated: () => Promise<void>;
}

const PRESET_PROMPTS = [
  '换季皮肤敏感，想找平价保湿精华，预算 25 美元以内，不要浓香味',
  '挑几款适合送礼的高口碑香氛或香水礼盒',
  '头皮容易出油且发尾干枯，推荐清爽护发洗护',
  '找持久防水、不易脱妆的日常彩妆单品',
];

export function SteeringView({ profile, onPersonaUpdated }: SteeringViewProps) {
  const [input, setInput] = useState('');
  const [persist, setPersist] = useState(true);
  const [sending, setSending] = useState(false);
  const [lastResult, setLastResult] = useState<ChatSteerResponse | null>(null);
  const [localMessages, setLocalMessages] = useState<Array<{ role: string; content: string }>>([]);

  const combinedHistory = [
    ...profile.chat_history.map((m) => ({ role: m.role, content: m.content })),
    ...localMessages,
  ];

  const handleSend = async (textOverride?: string) => {
    const msg = (textOverride ?? input).trim();
    if (!msg || sending) return;
    setSending(true);
    setInput('');
    setLocalMessages((prev) => [...prev, { role: 'user', content: msg }]);
    try {
      const res = await api.chatSteer(profile.user_id, msg, persist, 8);
      setLastResult(res);
      setLocalMessages([]);
      await onPersonaUpdated();
    } catch (err) {
      setLocalMessages((prev) => [
        ...prev,
        { role: 'assistant', content: `请求失败：${err instanceof Error ? err.message : String(err)}` },
      ]);
    } finally {
      setSending(false);
    }
  };

  return (
    <div className="space-y-6">
      <header className="pb-5 border-b border-[#E5E7EB]">
        <h1 className="font-editorial text-2xl font-semibold tracking-tight text-[#111318]">
          对话式画像纠偏
        </h1>
        <p className="text-xs text-[#525866] mt-1">
          直接输入中文或英文偏好、预算与排除项，系统将增量更新画像并重排推荐列表。
        </p>
      </header>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-8">
        {/* Left: Conversation Thread & Diff (5 cols) */}
        <section className="xl:col-span-5 xl:pr-6 xl:border-r xl:border-[#E5E7EB] flex flex-col min-h-[560px]">
          <div className="pb-3.5 border-b border-[#F0F1F4] flex flex-wrap gap-2">
            {PRESET_PROMPTS.map((p, i) => (
              <button
                key={i}
                onClick={() => handleSend(p)}
                disabled={sending}
                className="text-xs px-2.5 py-1 bg-[#F7F8FA] border border-[#E5E7EB] rounded text-[#2A2F3A] hover:border-[#111318] text-left cursor-pointer transition-colors"
              >
                {p.slice(0, 18)}…
              </button>
            ))}
          </div>

          <div className="flex-1 overflow-y-auto py-4 space-y-4 max-h-[420px]">
            {combinedHistory.length === 0 ? (
              <p className="text-xs text-[#868C98] py-8">
                点击上方示例或直接输入需求，即可触发实时意图解析与跨语言检索。
              </p>
            ) : (
              combinedHistory.map((m, idx) => (
                <div
                  key={idx}
                  className={`text-[13px] leading-relaxed ${
                    m.role === 'user'
                      ? 'pl-3 border-l-2 border-[#1F3A8A] text-[#111318] font-medium'
                      : 'pl-3 border-l-2 border-[#0D6E5D] text-[#374151]'
                  }`}
                >
                  <div className="text-[11px] text-[#868C98] mb-0.5">
                    {m.role === 'user' ? '用户指令' : 'DeepSeek Agent'}
                  </div>
                  {m.content}
                </div>
              ))
            )}

            {lastResult && Object.keys(lastResult.persona_diff).length > 0 && (
              <div className="pt-3 border-t border-[#F0F1F4] space-y-1.5">
                <div className="text-xs font-medium text-[#0D6E5D]">本轮画像增量变更</div>
                <pre className="text-[11px] font-mono-num text-[#374151] bg-[#F7F8FA] p-3 rounded border border-[#E5E7EB] whitespace-pre-wrap break-all">
                  {JSON.stringify(lastResult.persona_diff, null, 2)}
                </pre>
              </div>
            )}
          </div>

          <div className="pt-3.5 border-t border-[#E5E7EB] space-y-2.5">
            <div className="flex items-center justify-between text-xs text-[#525866]">
              <label className="inline-flex items-center gap-1.5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={persist}
                  onChange={(e) => setPersist(e.target.checked)}
                  className="accent-[#0D6E5D]"
                />
                持久化写入画像版本库
              </label>
              <span className="font-mono-num text-[11px] text-[#868C98]">{profile.user_id.slice(0, 14)}</span>
            </div>

            <div className="flex gap-2">
              <input
                type="text"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => e.key === 'Enter' && handleSend()}
                placeholder="输入预算、肤质或排除要求…"
                className="flex-1 text-xs px-3 py-2 border border-[#D8DCE3] rounded focus:outline-none focus:border-[#111318]"
              />
              <button
                onClick={() => handleSend()}
                disabled={sending || !input.trim()}
                className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium bg-[#111318] text-white rounded hover:bg-[#1F3A8A] disabled:opacity-40 cursor-pointer transition-colors"
              >
                <Send className="w-3.5 h-3.5" />
                {sending ? '重算中' : '发送'}
              </button>
            </div>
          </div>
        </section>

        {/* Right: Re-ranked Recommendations (7 cols) */}
        <section className="xl:col-span-7 space-y-4">
          <div className="flex items-baseline justify-between border-b border-[#F0F1F4] pb-3">
            <h2 className="text-sm font-semibold text-[#111318]">重算推荐结果</h2>
            {lastResult && (
              <span className="text-xs font-mono-num text-[#525866]">
                总耗时 {lastResult.recommendations.latency.total_ms.toFixed(1)} ms
              </span>
            )}
          </div>

          {!lastResult ? (
            <div className="py-20 text-center text-xs text-[#868C98]">
              发送一条自然语言偏好指令后，此处将即时展示约束过滤与重排后的商品列表。
            </div>
          ) : (
            <div className="divide-y divide-[#F0F1F4]">
              {lastResult.recommendations.items.map((rec) => (
                <div key={rec.item.item_id} className="py-4 flex gap-4">
                  <span className="font-mono-num text-sm font-semibold text-[#111318] w-6 shrink-0 pt-0.5">
                    {String(rec.final_rank).padStart(2, '0')}
                  </span>

                  {rec.item.image_url ? (
                    <img
                      src={rec.item.image_url}
                      alt={rec.item.title}
                      className="w-14 h-14 rounded object-cover border border-[#ECEEF2] shrink-0 bg-white"
                    />
                  ) : (
                    <div className="w-14 h-14 rounded bg-[#F7F8FA] border border-[#ECEEF2] shrink-0" />
                  )}

                  <div className="min-w-0 flex-1 space-y-1">
                    <div className="flex items-baseline justify-between gap-4">
                      <h3 className="text-[13px] font-medium text-[#111318] line-clamp-1">{rec.item.title}</h3>
                      <span className="font-mono-num text-xs font-semibold text-[#111318] shrink-0">
                        ${rec.item.price.toFixed(2)}
                      </span>
                    </div>
                    <div className="text-xs text-[#868C98]">
                      {rec.item.category} / {rec.item.brand} / {rec.item.average_rating.toFixed(1)}★
                    </div>
                    <p className="text-xs text-[#374151] leading-relaxed pt-0.5">{rec.explanation}</p>
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
