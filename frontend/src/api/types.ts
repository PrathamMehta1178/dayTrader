// Shapes returned by the FastAPI backend (backend/daytrader/api/schemas.py).
// The backend allows extra fields on proposals, so every proposal type is open-ended.

export type ProposalStatus =
  | "PROPOSED"
  | "APPROVED"
  | "REJECTED"
  | "EXPIRED"
  | "SUBMITTED"
  | "FILLED"
  | "CLOSED"
  | "CANCELLED"
  | "SHADOW"
  | (string & {});

export interface ProposalSummary {
  id: number;
  symbol: string;
  strategy: string;
  side: "long" | "short" | (string & {});
  status: ProposalStatus;
  created_at: string | null;
  expires_at: string | null;
  decided_at?: string | null;
  entry: number;
  stop: number;
  target: number;
  shares: number;
  ml_score?: number | null;
  model_version?: string | null;
  reject_reason?: string | null;
  risk_per_share?: number | null;
  reward_risk?: number | null;
  has_rationale?: boolean;
  last_audit_id?: number | null;
  [extra: string]: unknown;
}

export interface Check {
  name: string;
  passed: boolean;
  value: unknown;
  threshold: string;
  detail?: string;
}

export interface Contribution {
  feature: string;
  label?: string;
  value?: number | null;
  contribution: number;
}

export interface MLTrail {
  score?: number | null;
  probability?: number | null;
  expected_r?: number | null;
  threshold?: number | null;
  passed?: boolean | null;
  model_version?: string | null;
  contributions?: Contribution[];
  base_value?: number | null;
  score_label?: string | null;
  probability_label?: string | null;
  model_sha256?: string | null;
  inputs?: Record<string, number | null>;
  [extra: string]: unknown;
}

export interface RiskTrail {
  approved?: boolean;
  shares?: number;
  checks?: Check[];
  sizing?: Record<string, unknown> & { steps?: string[] };
}

/** trail.explanation: who wrote the rationale (backend daytrader/explain). */
export interface ExplanationMeta {
  source?: "llm" | "template" | (string & {});
  model?: string | null;
  latency_ms?: number | null;
  fallback_reason?: string | null;
  unsupported_numbers?: string[];
  attempts?: number;
  generated_at?: string;
}

export interface Trail {
  setup?: Record<string, unknown>;
  checks?: Check[];
  features?: Record<string, number | null>;
  risk?: RiskTrail;
  ml?: MLTrail | null;
  rationale?: string | null;
  explanation?: ExplanationMeta | null;
  [extra: string]: unknown;
}

export interface AuditEvent {
  id: number;
  at: string | null;
  from_status: string | null;
  to_status: string;
  actor: string;
  note?: string | null;
}

export interface ProposalDetail extends ProposalSummary {
  rationale?: string | null;
  trail: Trail;
  orders: Record<string, unknown>[];
  audit: AuditEvent[];
  actions: string[];
}

export interface ProposalList {
  items: ProposalSummary[];
  count: number;
}

export interface Bar {
  time: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  vwap: number | null;
}

export interface Level {
  name: string;
  price: number;
  source: string;
}

export interface BarsResponse {
  proposal_id: number;
  symbol: string;
  session_date: string;
  feed: string;
  proposal_time: number | null;
  bars: Bar[];
  levels: Level[];
}

export interface Health {
  status: string;
  time: string;
  paper_only: boolean;
  db: string;
  broker_configured: boolean;
  ws_clients: number;
}

export type ProposalEvent = {
  type: "proposal.created" | "proposal.updated";
  at?: string;
  proposal: ProposalSummary;
};

export type ServerMessage =
  | ProposalEvent
  | { type: "hello"; at?: string }
  | { type: "pong"; at?: string }
  | { type: string; [k: string]: unknown };

export interface ListResponse<T> {
  items: T[];
  count: number;
}

/** One dayTrader trade (a proposal with its order) from GET /api/pnl. */
export interface JournalTrade {
  proposal_id: number;
  symbol: string;
  side: string;
  strategy: string;
  status: string;
  shares: number;
  entry: number;
  stop: number;
  target: number;
  broker_order_id?: string | null;
  submitted_at?: string | null;
  filled_at?: string | null;
  filled_qty?: number | null;
  filled_avg_price?: number | null;
  exit_price?: number | null;
  exit_at?: string | null;
  exit_reason?: string | null;
  realized_pnl?: number | null;
}

export interface PnlResponse {
  journal: { realized_pl_today: number; closed_today: JournalTrade[]; open: JournalTrade[] };
  broker: {
    equity: number;
    day_pl: number;
    unrealized_pl: number;
    unrealized_intraday_pl: number;
    realized_pl_today: number;
    open_positions: number;
  } | null;
  broker_error: string | null;
}

export interface ClosePositionResponse {
  symbol: string;
  cancelled_orders: string[];
  close_order: Record<string, unknown>;
}

/** GET /api/auth/status (#23). */
export interface AuthStatus {
  auth_required: boolean;
  authenticated: boolean;
  local_only: boolean;
  session_hours: number;
}

/** Journal & stats (#34): one proposal with its actual or hypothetical outcome. */
export interface WashSale {
  flag: boolean;
  loss: number;
  matches: { proposal_id: number; entry_at: string; days: number }[];
  window_days: number;
  note: string;
}

export interface JournalRow {
  proposal_id: number;
  day: string;
  created_at: string | null;
  symbol: string;
  strategy: string;
  side: string;
  status: string;
  /** trade | open | pending | working | shadow | rejected | expired | cancelled */
  kind: string;
  shares: number;
  entry: number;
  stop: number;
  target: number;
  source: "actual" | "hypothetical" | null;
  outcome_status: "ok" | "skipped" | "pending" | null;
  skip_reason: string | null;
  outcome: string | null;
  entry_at: string | null;
  entry_price: number | null;
  exit_at: string | null;
  exit_price: number | null;
  qty: number | null;
  pnl: number | null;
  r: number | null;
  hold_min: number | null;
  reject_reason: string | null;
  notes: string | null;
  tags: string[];
  wash_sale: WashSale | null;
  link: string;
}

export interface Labeling {
  pending: number;
  running: boolean;
  last_error: string | null;
}

export interface JournalList {
  items: JournalRow[];
  count: number;
  total: number;
  labeling: Labeling;
  wash_sale_note: string;
}

export interface OutcomeStats {
  count: number;
  wins: number;
  losses: number;
  win_rate: number | null;
  avg_r: number | null;
  total_r: number;
  avg_pnl: number | null;
  total_pnl: number;
  max_drawdown: number;
  max_drawdown_r: number;
  avg_hold_min: number | null;
}

export interface ActualStats extends OutcomeStats {
  proposed: number;
  approved: number;
  rejected: number;
  expired: number;
  cancelled: number;
  pending: number;
  approval_rate: number | null;
  open: number;
}

export interface HypotheticalStats extends OutcomeStats {
  signals: number;
  unlabeled: number;
  skipped: Record<string, number>;
}

export type Grouped<T> = T & { key: string };

export interface StatsResponse {
  range: { start: string | null; end: string | null };
  actual: {
    overall: ActualStats;
    by_day: Grouped<ActualStats>[];
    by_strategy: Grouped<ActualStats>[];
    by_side: Grouped<ActualStats>[];
  };
  hypothetical: {
    overall: HypotheticalStats;
    by_kind: Grouped<HypotheticalStats>[];
    by_day: Grouped<HypotheticalStats>[];
    by_strategy: Grouped<HypotheticalStats>[];
    by_side: Grouped<HypotheticalStats>[];
  };
  wash_sales: number;
  labeling: Labeling;
  method: string;
  wash_sale_note: string;
}

/** One reconciliation finding from GET /api/health/broker (#32). */
export interface BrokerWarning {
  code: string;
  severity: "info" | "warn" | "error";
  message: string;
  symbol?: string | null;
  proposal_id?: number | null;
}

/** End-of-day flatten schedule and progress (#33). Times are ISO (UTC). */
export interface FlattenStatus {
  enabled: boolean;
  state: "disabled" | "starting" | "unknown" | "closed" | "waiting" | "flattening" | "flat" | string;
  minutes_before_close: number;
  cutoff_minutes_before_close: number;
  market_open: boolean | null;
  close_at: string | null;
  flatten_at: string | null;
  cutoff_at: string | null;
  last_run_at: string | null;
  error: string | null;
  remaining: { proposal_id: number; symbol: string; status: string }[];
  left_alone: { kind: string; symbol: string | null; detail: string }[];
  actions: { at: string; proposal_id: number | null; symbol: string | null; action: string; detail: string }[];
  errors: { at: string; proposal_id: number | null; symbol: string | null; message: string }[];
}

export interface BrokerHealth {
  paper_only: boolean;
  monitoring: boolean;
  detail: string | null;
  ok: boolean;
  warnings: BrokerWarning[];
  reconcile: { checked_at: string; ok: boolean; market_open: boolean | null; fixes: { proposal_id: number; symbol: string; fix: string }[] } | null;
  flatten: FlattenStatus | null;
}
