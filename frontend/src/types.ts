export interface LLMProviderSpec {
  id: string;
  label: string;
  category: 'subscription' | 'aggregator' | 'domestic' | 'global' | 'local' | 'custom';
  base_url: string;
  default_model: string;
  suggested_models: string[];
  billing_mode: 'subscription' | 'payg' | 'free_local';
  default_input_cost_per_1m: number;
  default_output_cost_per_1m: number;
  requires_api_key: boolean;
  key_placeholder: string;
  note: string;
}

export interface HealthResponse {
  status: string;
  version?: string;
  device: string;
  models_loaded: boolean;
  has_din?: boolean;
  has_distilled?: boolean;
  has_cohorts?: boolean;
  deepseek_configured: boolean;
  deepseek_model: string;
  deepseek_base_url?: string;
  llm_configured?: boolean;
  llm_provider?: string;
  llm_provider_label?: string;
  llm_model?: string;
  llm_base_url?: string;
  llm_input_cost_per_1m?: number;
  llm_output_cost_per_1m?: number;
  llm_stats: {
    total_calls: number;
    cache_hits: number;
    live_calls: number;
    prompt_tokens: number;
    completion_tokens: number;
    estimated_cost_usd: number;
  };
  dataset_summary: {
    dataset?: string;
    total_users?: number;
    warm_users?: number;
    cold_start_users?: number;
    multi_domain_users?: number;
    cross_domain_test_cases?: number;
    total_items?: number;
    total_interactions?: number;
  };
}

export interface UserSummary {
  user_id: string;
  segment: 'warm' | 'cold_start';
  interaction_count: number;
  avg_price: number;
  avg_rating: number;
  top_category: string;
  is_multi_domain?: boolean;
  cohort_id?: number | null;
  interest_drift_score: number;
  exploration_entropy: number;
  persona_title: string;
}

export interface ExplicitUserProfile {
  user_id: string;
  segment: 'warm' | 'cold_start';
  interaction_count: number;
  positive_rate: number;
  avg_rating: number;
  avg_price: number;
  price_std: number;
  price_sensitivity: 'value_driven' | 'balanced' | 'quality_first' | 'luxury_oriented';
  category_distribution: Record<string, number>;
  brand_affinity: Record<string, number>;
  domain_distribution?: Record<string, number>;
  is_multi_domain?: boolean;
  exploration_entropy: number;
  interest_drift_score: number;
  recency_days: number;
  radar_dimensions: Record<string, number>;
}

export interface InterestTag {
  topic: string;
  weight: number;
  evidence: string;
}

export interface LLMUserPersona {
  user_id: string;
  persona_title: string;
  long_term_interests: InterestTag[];
  short_term_intents: string[];
  implicit_traits: Record<string, string>;
  price_preference: string;
  negative_preferences: string[];
  persona_summary: string;
  english_search_query: string;
  evidence_item_ids: string[];
  confidence: number;
  source_mode: 'deepseek_live' | 'deepseek_cached' | 'heuristic_fallback';
}

export interface PersonaVersionRecord {
  version: number;
  trigger_reason: string;
  created_at: string;
  persona: LLMUserPersona;
}

export interface InteractionTimelineItem {
  item_id: string;
  title: string;
  domain?: string;
  category: string;
  brand: string;
  price: number;
  image_url: string;
  rating: number;
  timestamp: number;
  review_title: string;
  review_text: string;
}

export interface FullUserProfile {
  user_id: string;
  explicit_profile: ExplicitUserProfile;
  llm_persona: LLMUserPersona;
  persona_versions: PersonaVersionRecord[];
  interaction_timeline: InteractionTimelineItem[];
  live_feedback: Array<{ item_id: string; action: string; note: string; created_at: string }>;
  chat_history: Array<{ role: string; content: string; metadata?: Record<string, unknown>; created_at: string }>;
  deepseek_configured: boolean;
}

export interface ItemMetadata {
  item_id: string;
  title: string;
  brand: string;
  domain?: string;
  category: string;
  subcategories: string[];
  price: number;
  price_tier: string;
  average_rating: number;
  rating_number: number;
  description: string;
  features_text: string;
  image_url: string;
}

export interface DINAttentionEvidence {
  item_id: string;
  title: string;
  category: string;
  attention_weight: number;
}

export interface CandidateTrace {
  item_id: string;
  channels: string[];
  channel_scores: Record<string, number>;
  merged_retrieval_score: number;
  retrieval_rank: number;
  lgbm_score?: number;
  din_score?: number;
  pred_rating?: number;
  ranking_score: number;
  ranking_rank: number;
  rerank_score: number;
  final_rank: number;
  rank_delta: number;
  top_feature_contributions: Record<string, number>;
  din_attention_evidence?: DINAttentionEvidence[];
}

export interface RecommendationItem {
  item: ItemMetadata;
  final_rank: number;
  final_score: number;
  explanation: string;
  evidence_tags: string[];
  trace: CandidateTrace;
}

export interface RecommendationResponse {
  request_id: string;
  user_id: string;
  user_segment: 'warm' | 'cold_start';
  items: RecommendationItem[];
  channel_contribution_counts: Record<string, number>;
  llm_rerank_applied: boolean;
  rerank_mode_used?: string;
  ranking_model_used?: string;
  objective_mode_used?: string;
  route_decision?: string;
  route_reason?: string;
  expected_aov?: number;
  list_ild?: number;
  fallback_triggered: boolean;
  fallback_reason: string | null;
  latency: {
    retrieval_ms: number;
    ranking_ms: number;
    rerank_ms: number;
    explanation_ms: number;
    total_ms: number;
  };
  token_usage: Record<string, unknown>;
}

export interface ABStrategyConfig {
  label: string;
  use_llm_persona: boolean;
  ranking_model: 'ensemble' | 'lgbm' | 'din';
  rerank_mode: 'none' | 'distilled' | 'deepseek' | 'adaptive';
  objective_mode: 'precision' | 'quality' | 'gmv_balanced';
  mmr_lambda: number;
}

export interface ABCompareResponse {
  user_id: string;
  label_a: string;
  label_b: string;
  result_a: RecommendationResponse;
  result_b: RecommendationResponse;
  overlap_jaccard: number;
  shared_item_ids: string[];
  aov_delta_usd: number;
  ild_delta: number;
  latency_delta_ms: number;
}

export interface CohortSummary {
  cohort_id: number;
  cohort_name: string;
  user_count: number;
  population_share: number;
  avg_interactions: number;
  avg_price_usd: number;
  avg_rating: number;
  cold_start_ratio: number;
  cross_domain_ratio: number;
  beauty_domain_share: number;
  health_domain_share: number;
  avg_exploration_entropy: number;
  avg_interest_drift: number;
  avg_churn_risk: number;
  top_categories: Record<string, number>;
  core_mindset: string;
  personalization_strategy: string;
  growth_opportunity: string;
  key_tags: string[];
  insight_source: string;
  centroid: { x: number; y: number };
  representative_users: Array<{
    user_id: string;
    segment: string;
    interaction_count: number;
    avg_price: number;
    top_category: string;
  }>;
}

export interface CohortScatterPoint {
  user_id: string;
  cohort_id: number;
  x: number;
  y: number;
  segment: string;
  interaction_count: number;
  avg_price: number;
  top_category: string;
  is_multi_domain: boolean;
  churn_risk: number;
}

export interface CohortsResponse {
  available: boolean;
  optimal_k?: number;
  silhouette_score?: number;
  silhouette_by_k?: Record<string, number>;
  total_users?: number;
  projection_method?: string;
  cohorts: CohortSummary[];
  points: CohortScatterPoint[];
}

export interface ChatSteerResponse {
  user_id: string;
  assistant_reply: string;
  extracted_intent: Record<string, unknown>;
  persona_diff: Record<string, unknown>;
  updated_persona: LLMUserPersona;
  recommendations: RecommendationResponse;
}

export interface JudgeResult {
  relevance: number;
  faithfulness: number;
  persuasiveness: number;
  comment: string;
  judge_mode: string;
}

export interface ParetoStrategyEntry {
  metrics: Record<string, Record<string, number>>;
  latency_ms: { p50: number; p95: number };
  cost_per_1k_req_usd: number;
  llm_call_rate: number;
}

export interface BenchmarksResponse {
  eda: Record<string, unknown>;
  ablation: {
    generated_at?: string;
    dataset?: string;
    device?: string;
    evaluated_users?: { overall: number; warm: number; cold_start: number; cross_domain?: number };
    feature_importances?: Array<{ feature: string; label: string; gain_share: number }>;
    models?: Record<
      string,
      {
        metrics: Record<string, Record<string, number>>;
        latency_ms: { p50: number; p95: number };
      }
    >;
  };
  pareto?: {
    generated_at?: string;
    evaluated_users?: { overall: number; warm: number; cold_start: number; cross_domain: number };
    distillation_summary?: {
      num_teacher_lists: number;
      final_distill_loss: number;
      val_teacher_pairwise_agreement: number;
      student_speedup_vs_teacher: number;
      student_ndcg_retention_pct: number;
      adaptive_router_llm_rate_pct: number;
      adaptive_router_cost_reduction_pct: number;
    };
    total_experiment_api_stats?: {
      live_calls: number;
      cache_hits: number;
      total_tokens: number;
      actual_spend_usd: number;
    };
    strategies?: Record<string, ParetoStrategyEntry>;
  };
}
