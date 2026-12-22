import type { ProposalDetail, ProposalSummary } from "../api/types";

export function summary(over: Partial<ProposalSummary> = {}): ProposalSummary {
  const now = Date.now();
  return {
    id: 1,
    symbol: "AAPL",
    strategy: "orb",
    side: "long",
    status: "PROPOSED",
    created_at: new Date(now - 60_000).toISOString(),
    expires_at: new Date(now + 240_000).toISOString(),
    decided_at: null,
    entry: 100,
    stop: 99,
    target: 102,
    shares: 250,
    ml_score: 0.12,
    model_version: "m1",
    reject_reason: null,
    risk_per_share: 1,
    reward_risk: 2,
    has_rationale: false,
    last_audit_id: 1,
    ...over,
  };
}

export function detail(over: Partial<ProposalDetail> = {}): ProposalDetail {
  return {
    ...summary(),
    rationale: null,
    trail: { checks: [], features: {}, risk: { checks: [], sizing: {} }, ml: null },
    orders: [],
    audit: [{ id: 1, at: new Date().toISOString(), from_status: null, to_status: "PROPOSED", actor: "engine", note: null }],
    actions: ["approve", "reject"],
    ...over,
  };
}
