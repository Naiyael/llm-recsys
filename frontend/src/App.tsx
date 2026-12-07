import { useCallback, useEffect, useRef, useState } from 'react';
import { Search, AlertCircle } from 'lucide-react';
import { api } from './api';
import type {
  BenchmarksResponse,
  CohortsResponse,
  FullUserProfile,
  HealthResponse,
  RecommendationResponse,
  UserSummary,
} from './types';
import { ProfileView } from './components/ProfileView';
import { FunnelView } from './components/FunnelView';
import { SteeringView } from './components/SteeringView';
import { CohortView } from './components/CohortView';
import { BenchmarkView } from './components/BenchmarkView';
import { DeepSeekModal } from './components/DeepSeekModal';

type TabKey = 'profile' | 'funnel' | 'steering' | 'cohorts' | 'benchmarks';

const TABS: Array<{ key: TabKey; label: string }> = [
  { key: 'profile', label: '用户画像' },
  { key: 'funnel', label: '推荐漏斗' },
  { key: 'steering', label: '对话纠偏' },
  { key: 'cohorts', label: '人群图谱' },
  { key: 'benchmarks', label: '离线评测' },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<TabKey>(() => {
    const q = new URLSearchParams(window.location.search).get('tab') as TabKey | null;
    return q && ['profile', 'funnel', 'steering', 'cohorts', 'benchmarks'].includes(q) ? q : 'profile';
  });
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [users, setUsers] = useState<UserSummary[]>([]);
  const [segmentFilter, setSegmentFilter] = useState<'all' | 'warm' | 'cold_start'>('all');
  const [searchQuery, setSearchQuery] = useState('');
  const [selectedUserId, setSelectedUserId] = useState<string>('');
  const [profile, setProfile] = useState<FullUserProfile | null>(null);
  const [rec, setRec] = useState<RecommendationResponse | null>(null);
  const [cohorts, setCohorts] = useState<CohortsResponse | null>(null);
  const [benchmarks, setBenchmarks] = useState<BenchmarksResponse | null>(null);

  const [useLlmPersona, setUseLlmPersona] = useState(true);
  const [rerankMode, setRerankMode] = useState<'auto' | 'none' | 'distilled' | 'deepseek' | 'adaptive'>(() => {
    const r = new URLSearchParams(window.location.search).get('rerank');
    return r && ['auto', 'none', 'distilled', 'deepseek', 'adaptive'].includes(r)
      ? (r as 'auto' | 'none' | 'distilled' | 'deepseek' | 'adaptive')
      : 'adaptive';
  });
  const [rankingModel, setRankingModel] = useState<'ensemble' | 'lgbm' | 'din'>('ensemble');
  const [objectiveMode, setObjectiveMode] = useState<'precision' | 'quality' | 'gmv_balanced'>('precision');
  const [mmrLambda, setMmrLambda] = useState(0.72);

  const [loadingProfile, setLoadingProfile] = useState(false);
  const [refreshingPersona, setRefreshingPersona] = useState(false);
  const [loadingRec, setLoadingRec] = useState(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [modalOpen, setModalOpen] = useState(false);

  const mainScrollRef = useRef<HTMLElement | null>(null);

  const loadGlobalData = useCallback(async () => {
    try {
      const [h, bm, ch] = await Promise.all([api.getHealth(), api.getBenchmarks(), api.getCohorts(1200)]);
      setHealth(h);
      setBenchmarks(bm);
      setCohorts(ch);
      setErrorBanner(null);
    } catch (err) {
      setErrorBanner(
        `无法连接后端服务（http://127.0.0.1:8000）：${err instanceof Error ? err.message : String(err)}`
      );
    }
  }, []);

  const loadUsers = useCallback(async () => {
    try {
      const res = await api.listUsers(segmentFilter, searchQuery, 45);
      setUsers(res.users);
      if (!selectedUserId && res.users.length > 0) {
        setSelectedUserId(res.users[0].user_id);
      }
    } catch {
      // handled by health check banner
    }
  }, [segmentFilter, searchQuery, selectedUserId]);

  const loadUserProfile = useCallback(async (uid: string, forceRefresh = false) => {
    if (!uid) return;
    if (forceRefresh) setRefreshingPersona(true);
    else setLoadingProfile(true);
    try {
      const p = await api.getUserProfile(uid, forceRefresh);
      setProfile(p);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err));
    } finally {
      setLoadingProfile(false);
      setRefreshingPersona(false);
    }
  }, []);

  const runRecommend = useCallback(
    async (
      uid: string,
      opts?: {
        useLlmPersona?: boolean;
        rerankMode?: 'auto' | 'none' | 'distilled' | 'deepseek' | 'adaptive';
        rankingModel?: 'ensemble' | 'lgbm' | 'din';
        objectiveMode?: 'precision' | 'quality' | 'gmv_balanced';
        mmrLambda?: number;
      }
    ) => {
      if (!uid) return;
      setLoadingRec(true);
      const rMode = opts?.rerankMode ?? rerankMode;
      try {
        const res = await api.recommend({
          user_id: uid,
          top_k: 10,
          use_llm_persona: opts?.useLlmPersona ?? useLlmPersona,
          use_llm_rerank: rMode !== 'none',
          rerank_mode: rMode,
          ranking_model: opts?.rankingModel ?? rankingModel,
          objective_mode: opts?.objectiveMode ?? objectiveMode,
          generate_explanations: true,
          mmr_lambda: opts?.mmrLambda ?? mmrLambda,
        });
        setRec(res);
      } catch (err) {
        setErrorBanner(err instanceof Error ? err.message : String(err));
      } finally {
        setLoadingRec(false);
      }
    },
    [useLlmPersona, rerankMode, rankingModel, objectiveMode, mmrLambda]
  );

  useEffect(() => {
    loadGlobalData();
  }, [loadGlobalData]);

  useEffect(() => {
    loadUsers();
  }, [loadUsers]);

  useEffect(() => {
    if (!selectedUserId) return;
    loadUserProfile(selectedUserId, false);
    runRecommend(selectedUserId);
    mainScrollRef.current?.scrollTo({ top: 0 });
  }, [selectedUserId]); // eslint-disable-line react-hooks/exhaustive-deps

  const handleTabChange = (next: TabKey) => {
    setActiveTab(next);
    mainScrollRef.current?.scrollTo({ top: 0 });
  };

  const handleJumpToUser = (uid: string) => {
    setSelectedUserId(uid);
    setActiveTab('profile');
    mainScrollRef.current?.scrollTo({ top: 0 });
  };

  const handleFeedback = async (itemId: string, action: 'click' | 'favorite' | 'dislike') => {
    if (!selectedUserId) return;
    await api.submitFeedback(selectedUserId, itemId, action);
    await Promise.all([loadUserProfile(selectedUserId, false), runRecommend(selectedUserId)]);
  };

  const handleResetFeedback = async () => {
    if (!selectedUserId) return;
    await api.clearFeedback(selectedUserId);
    await Promise.all([loadUserProfile(selectedUserId, false), runRecommend(selectedUserId)]);
  };

  const hideRailParam = new URLSearchParams(window.location.search).get('rail') === '0';
  const showLeftRail = !hideRailParam && activeTab !== 'benchmarks' && activeTab !== 'cohorts';

  return (
    <div className="min-h-screen lg:h-screen lg:overflow-hidden flex flex-col bg-white text-[#111318]">
      {/* Architectural Top Bar */}
      <header className="h-12 bg-white border-b border-[#E5E7EB] px-5 flex items-center justify-between shrink-0 z-20">
        <div className="flex items-center gap-8 h-full">
          <div className="flex items-baseline gap-2.5">
            <span className="font-editorial text-[17px] font-semibold tracking-tight text-[#111318]">
              LLM-RecSys
            </span>
            <span className="hidden sm:inline text-xs text-[#868C98]">跨品类用户建模与个性化引擎</span>
          </div>

          <nav className="hidden md:flex items-center gap-6 h-full">
            {TABS.map(({ key, label }) => {
              const active = activeTab === key;
              return (
                <button
                  key={key}
                  onClick={() => handleTabChange(key)}
                  className={`relative h-full inline-flex items-center text-[13px] transition-colors cursor-pointer ${
                    active
                      ? 'text-[#111318] font-semibold'
                      : 'text-[#525866] hover:text-[#111318] font-normal'
                  }`}
                >
                  {label}
                  {active && <span className="absolute bottom-0 left-0 right-0 h-[2px] bg-[#1F3A8A]" />}
                </button>
              );
            })}
          </nav>
        </div>

        <div className="flex items-center gap-5 text-xs">
          {health && (
            <span className="hidden sm:inline-flex items-center gap-1.5 text-[#525866] font-mono-num">
              <span className="w-1.5 h-1.5 rounded-full bg-[#1F3A8A]" />
              {health.device.toUpperCase()}
            </span>
          )}

          <button
            type="button"
            data-testid="deepseek-config-btn"
            onClick={() => {
              setModalOpen(true);
              api.getHealth().then(setHealth).catch(() => {});
            }}
            className="inline-flex items-center gap-2 py-2 px-2 rounded text-xs text-[#111318] hover:text-[#1F3A8A] hover:bg-[#F7F8FA] transition-colors cursor-pointer"
          >
            <span
              className={`w-1.5 h-1.5 rounded-full ${
                health?.deepseek_configured ? 'bg-[#0D6E5D]' : 'bg-[#9A5B13]'
              }`}
            />
            <span className="font-medium">
              {health?.deepseek_configured
                ? `${health.llm_provider_label || health.llm_provider || 'LLM'} · ${health.llm_model || health.deepseek_model}`
                : '配置 LLM 网关'}
            </span>
          </button>
        </div>
      </header>

      {/* Mobile Tab Strip */}
      <div className="md:hidden bg-white border-b border-[#E5E7EB] px-4 flex gap-5 overflow-x-auto shrink-0">
        {TABS.map(({ key, label }) => {
          const active = activeTab === key;
          return (
            <button
              key={key}
              onClick={() => handleTabChange(key)}
              className={`py-2.5 text-xs whitespace-nowrap border-b-2 ${
                active ? 'border-[#1F3A8A] text-[#111318] font-semibold' : 'border-transparent text-[#525866]'
              }`}
            >
              {label}
            </button>
          );
        })}
      </div>

      {errorBanner && (
        <div className="bg-[#FEF2F2] border-b border-[#FECACA] px-5 py-2 text-xs text-[#991B1B] flex items-center gap-2 shrink-0">
          <AlertCircle className="w-3.5 h-3.5 shrink-0" />
          <span>{errorBanner}</span>
        </div>
      )}

      {/* Viewport-Locked Dual-Pane Body */}
      <div className="flex-1 min-h-0 flex flex-col lg:flex-row">
        {showLeftRail && (
          <aside className="w-full lg:w-[272px] lg:h-full bg-[#F7F8FA] border-b lg:border-b-0 lg:border-r border-[#E5E7EB] flex flex-col shrink-0 min-h-0">
            <div className="p-3.5 border-b border-[#E5E7EB] space-y-2.5 shrink-0">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-[#111318]">跨品类样本队列</span>
                <span className="text-[11px] font-mono-num text-[#868C98]">{users.length} 人</span>
              </div>

              <div className="relative">
                <Search className="w-3.5 h-3.5 text-[#868C98] absolute left-2.5 top-2" />
                <input
                  type="text"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="检索 ID、品类或画像"
                  className="w-full pl-8 pr-2.5 py-1.5 text-xs bg-white border border-[#D8DCE3] rounded focus:outline-none focus:border-[#1F3A8A] placeholder:text-[#868C98]"
                />
              </div>

              <div className="flex items-center gap-4 pt-0.5 text-xs">
                {(
                  [
                    ['all', '全部'],
                    ['warm', '活跃'],
                    ['cold_start', '冷启动'],
                  ] as const
                ).map(([seg, label]) => {
                  const active = segmentFilter === seg;
                  return (
                    <button
                      key={seg}
                      onClick={() => setSegmentFilter(seg)}
                      className={`pb-1 border-b-[1.5px] transition-colors cursor-pointer ${
                        active
                          ? 'border-[#111318] text-[#111318] font-medium'
                          : 'border-transparent text-[#525866] hover:text-[#111318]'
                      }`}
                    >
                      {label}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="flex-1 min-h-0 max-h-60 lg:max-h-none overflow-y-auto divide-y divide-[#ECEEF2]">
              {users.map((u) => {
                const selected = u.user_id === selectedUserId;
                return (
                  <button
                    key={u.user_id}
                    onClick={() => setSelectedUserId(u.user_id)}
                    className={`w-full text-left px-3.5 py-3 transition-colors cursor-pointer relative ${
                      selected ? 'bg-white' : 'hover:bg-[#F0F2F5]'
                    }`}
                  >
                    {selected && <span className="absolute left-0 top-0 bottom-0 w-[2.5px] bg-[#1F3A8A]" />}
                    <div className="flex items-center justify-between gap-2">
                      <span
                        className={`text-xs font-mono-num truncate ${
                          selected ? 'font-semibold text-[#111318]' : 'font-medium text-[#2A2F3A]'
                        }`}
                      >
                        {u.user_id.slice(0, 14)}
                      </span>
                      <span className="inline-flex items-center gap-1 text-[11px] text-[#525866] shrink-0">
                        <span
                          className={`w-1.5 h-1.5 rounded-full ${
                            u.segment === 'warm' ? 'bg-[#1F3A8A]' : 'bg-[#9A5B13]'
                          }`}
                        />
                        {u.segment === 'warm' ? '活跃' : '冷启动'}
                      </span>
                    </div>

                    <div className="text-xs text-[#525866] truncate mt-1">
                      {u.persona_title || u.top_category}
                    </div>

                    <div className="flex items-center justify-between mt-1.5 text-[11px] font-mono-num text-[#868C98]">
                      <span>
                        {u.interaction_count} 次{u.is_multi_domain ? ' · 跨域' : ''}
                      </span>
                      <span>均价 ${u.avg_price.toFixed(1)}</span>
                    </div>
                  </button>
                );
              })}
            </div>
          </aside>
        )}

        <main ref={mainScrollRef} className="flex-1 min-w-0 lg:h-full overflow-y-auto bg-white">
          <div className="max-w-[1280px] mx-auto px-6 lg:px-10 py-7">
            {activeTab === 'profile' &&
              (loadingProfile || !profile ? (
                <div className="py-24 text-center text-sm text-[#868C98]">正在载入用户模型数据…</div>
              ) : (
                <ProfileView
                  profile={profile}
                  refreshing={refreshingPersona}
                  onRefreshPersona={() => loadUserProfile(selectedUserId, true)}
                />
              ))}

            {activeTab === 'funnel' && (
              <FunnelView
                userId={selectedUserId}
                rec={rec}
                loading={loadingRec}
                useLlmPersona={useLlmPersona}
                rerankMode={rerankMode}
                rankingModel={rankingModel}
                objectiveMode={objectiveMode}
                mmrLambda={mmrLambda}
                onChangeParams={(next) => {
                  if (next.useLlmPersona !== undefined) setUseLlmPersona(next.useLlmPersona);
                  if (next.rerankMode !== undefined) setRerankMode(next.rerankMode);
                  if (next.rankingModel !== undefined) setRankingModel(next.rankingModel);
                  if (next.objectiveMode !== undefined) setObjectiveMode(next.objectiveMode);
                  if (next.mmrLambda !== undefined) setMmrLambda(next.mmrLambda);
                }}
                onRunRecommend={() => runRecommend(selectedUserId)}
                onFeedback={handleFeedback}
                onResetFeedback={handleResetFeedback}
              />
            )}

            {activeTab === 'steering' && profile && (
              <SteeringView
                profile={profile}
                onPersonaUpdated={async () => {
                  await Promise.all([loadUserProfile(selectedUserId, false), runRecommend(selectedUserId)]);
                }}
              />
            )}

            {activeTab === 'cohorts' && <CohortView data={cohorts} onSelectUser={handleJumpToUser} />}

            {activeTab === 'benchmarks' && <BenchmarkView data={benchmarks} />}
          </div>
        </main>
      </div>

      <DeepSeekModal
        open={modalOpen}
        configured={Boolean(health?.deepseek_configured)}
        currentProvider={health?.llm_provider || 'opencode_go'}
        currentModel={health?.llm_model || health?.deepseek_model || 'deepseek-v4.1-flash'}
        currentBaseUrl={health?.llm_base_url || health?.deepseek_base_url || 'https://opencode.ai/zen/go/v1'}
        currentInputCost={health?.llm_input_cost_per_1m}
        currentOutputCost={health?.llm_output_cost_per_1m}
        llmStats={health?.llm_stats}
        onClose={() => setModalOpen(false)}
        onConfigured={async () => {
          await loadGlobalData();
          if (selectedUserId) {
            await loadUserProfile(selectedUserId, true);
            await runRecommend(selectedUserId);
          }
        }}
      />
    </div>
  );
}
