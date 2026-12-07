export type Action = "ALLOW" | "WARN" | "HOLD";

export interface Reason {
  feature: string;
  label: string;
  contribution: number;
  direction: "increases_risk" | "reduces_risk";
  text: string;
}

export interface Decision {
  decision_id: string;
  payment_id: string;
  customer_id: string;
  payee_id: string;
  payee_name: string | null;
  created_at: string;
  scored_at: string;
  amount: number;
  action: Action;
  probability: number;
  likely_typology: string;
  typology_probs: Record<string, number>;
  expected_costs: Record<Action, number>;
  reasons: Reason[];
  warning_text: string | null;
  risk_floor_applied: boolean;
  capacity_downgraded: boolean;
  model_version: string;
  latency_ms: number;
  status: string;
  review_outcome: string | null;
  review_note: string | null;
  reviewed_at: string | null;
  replayed: boolean;
}

export interface DecisionDetail extends Decision {
  request: Record<string, unknown> & { session?: Record<string, unknown> };
  features: Record<string, number | null>;
}

export interface Page<T> { items: T[]; total: number; limit: number; offset: number }

export interface CustomerHistory {
  customer_id: string;
  display_name: string;
  age_band: string;
  vulnerable: boolean;
  customer_since: string;
  payments: { decision_id: string; created_at: string; amount: number; payee_id: string; payee_name: string | null; action: Action; probability: number }[];
}

export interface DailyStat { date: string; ALLOW: number; WARN: number; HOLD: number; amount: number }

export interface AlertMetrics { alert_rate: number; precision: number; recall: number; value_recall: number }
export interface ModelMetrics {
  title: string;
  pr_auc: number;
  roc_auc: number;
  at_0_5pct: AlertMetrics;
  at_1pct: AlertMetrics;
  at_2pct: AlertMetrics;
  ece?: number;
  brier?: number;
  ece_uncalibrated?: number;
  pr_auc_ci?: { low: number; high: number };
}

export interface PolicyResult {
  description: string;
  cost: number;
  cost_per_10k_payments: number;
  cost_avoided: number;
  holds_per_day: number;
  warns_per_day: number;
  hold_precision: number;
  scams_held: number;
  scams_warned: number;
  scams_no_intervention: number;
  scam_value_no_intervention: number;
  genuine_held_per_day: number;
}

export interface PolicyConfig {
  cap: number; sending_share: number; reimbursement_rate: number; vulnerable_rate: number;
  customer_harm_weight: number; warn_friction: number; warn_stop: Record<string, number>;
  review_cost: number; hold_friction: number; hold_stop: Record<string, number>;
  holds_per_day: number; alpha: number;
}

export interface FittedPolicy {
  hold_shadow_price: number; risk_floor: number; alpha: number; calibration_scams: number; calibration_miss_rate: number;
}

export interface ModelCard {
  version: string;
  trained_at: string;
  windows: Record<string, [number, number]> & { concept_drift_day: number; telemetry_shift_day: number };
  params: Record<string, unknown>;
  policy: { config: PolicyConfig } & FittedPolicy;
  data: { payments: number; scam_payments: number; splits: Record<string, { payments: number; scams: number }>; scams_by_typology: Record<string, number> };
  models: Record<string, ModelMetrics>;
  periods: Record<string, Record<string, number>>;
  by_typology: { typology: string; variant: string; payments: number; recall_at_1pct: number }[];
  curves: { pr: Record<string, { recall: number; precision: number }[]>; reliability: Record<string, { predicted: number; observed: number; n: number }[]> };
  importance: { feature: string; mean_abs_shap: number }[];
  typology_model: { accuracy: number; labels: string[]; confusion: number[][]; trained_on_scams: number };
  policy_comparison: Record<string, PolicyResult>;
  weekly_no_intervention: { week: number; first_day: number; scams: number; no_intervention_share: number | null }[];
  selection: { lightgbm: Record<string, number>[]; logistic: Record<string, number>[]; chosen: Record<string, number> };
}

export interface WhatIfResponse { config: PolicyConfig; fitted: FittedPolicy; comparison: Record<string, PolicyResult> }

export interface MonitoringWeek {
  week: number; start: string; payments: number; score_psi: number; feature_psi: Record<string, number>;
  mean_probability: number; reported_scams: number; reported_scam_rate: number;
  reported_no_intervention_share: number | null; reported_held_share: number | null;
  reported_by_typology: Record<string, number>; missed_by_typology: Record<string, number>;
}
export interface Monitoring {
  generated_at: string; model_version: string; reference_scam_rate: number; alpha: number; reference_window: [number, number];
  refresh_enabled: boolean;
  features: { feature: string; label: string; peak_psi: number }[];
  weeks: MonitoringWeek[];
  daily: { date: string; payments: number; allow: number; warn: number; hold: number; capacity_downgraded: number; risk_floor: number; reported_scams: number }[];
}

export class ApiError extends Error {
  constructor(public status: number, public detail: unknown) {
    super(typeof detail === "string" ? detail : `Request failed (${status})`);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...init });
  const body = res.headers.get("content-type")?.includes("json") ? await res.json() : await res.text();
  if (!res.ok) throw new ApiError(res.status, (body as { detail?: unknown })?.detail ?? body);
  return body as T;
}

export const api = {
  clock: () => request<{ latest_event: string | null }>("/api/v1/clock"),
  daily: (days = 35) => request<DailyStat[]>(`/api/v1/stats/daily?days=${days}`),
  decisions: (params: Record<string, string | number | undefined>) => {
    const q = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => v !== undefined && v !== "" && q.set(k, String(v)));
    return request<Page<Decision>>(`/api/v1/decisions?${q.toString()}`);
  },
  decision: (id: string) => request<DecisionDetail>(`/api/v1/decisions/${id}`),
  review: (id: string, outcome: "RELEASE" | "CONFIRM_SCAM", note: string) =>
    request<Decision>(`/api/v1/decisions/${id}/review`, { method: "POST", body: JSON.stringify({ outcome, note }) }),
  customer: (id: string) => request<CustomerHistory>(`/api/v1/customers/${id}`),
  customers: () => request<{ customer_id: string; display_name: string; last_payment: string }[]>("/api/v1/customers?limit=30"),
  score: (payload: unknown) => request<Decision>("/api/v1/payments/score", { method: "POST", body: JSON.stringify(payload) }),
  model: () => request<ModelCard>("/api/v1/model"),
  whatIf: (body: Record<string, number>) => request<WhatIfResponse>("/api/v1/policy/what-if", { method: "POST", body: JSON.stringify(body) }),
  monitoring: () => request<Monitoring>("/api/v1/monitoring"),
  refreshMonitoring: () => request<{ id: number }>("/api/v1/monitoring/refresh", { method: "POST" }),
};
