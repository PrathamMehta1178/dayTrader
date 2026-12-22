// Feed state: proposals keyed by id, merged from REST loads and websocket events.
// Pure functions so they can be tested without React.
import type { ProposalEvent, ProposalSummary } from "../api/types";

export interface FeedState {
  byId: Record<number, ProposalSummary>;
  /** ids that arrived live and should animate in; value = arrival time (ms) */
  fresh: Record<number, number>;
  loaded: boolean;
}

export type FeedAction =
  | { type: "loaded"; items: ProposalSummary[] }
  | { type: "event"; event: ProposalEvent; now?: number }
  | { type: "settle"; id: number };

export const initialFeed: FeedState = { byId: {}, fresh: {}, loaded: false };

/** Keep `existing` only when it is strictly newer (a stale event arrived late). */
function newer(existing: ProposalSummary | undefined, incoming: ProposalSummary): ProposalSummary {
  if (!existing) return incoming;
  const a = existing.last_audit_id ?? -1;
  const b = incoming.last_audit_id ?? -1;
  return a > b ? existing : { ...existing, ...incoming };
}

export function feedReducer(state: FeedState, action: FeedAction): FeedState {
  switch (action.type) {
    case "loaded": {
      const byId = { ...state.byId };
      for (const p of action.items) byId[p.id] = newer(byId[p.id], p);
      return { ...state, byId, loaded: true };
    }
    case "event": {
      const p = action.event.proposal;
      if (!p || typeof p.id !== "number") return state;
      const existing = state.byId[p.id];
      const merged = newer(existing, p);
      if (merged === existing) return state;
      const fresh =
        !existing && action.event.type === "proposal.created"
          ? { ...state.fresh, [p.id]: action.now ?? Date.now() }
          : state.fresh;
      return { ...state, byId: { ...state.byId, [p.id]: merged }, fresh };
    }
    case "settle": {
      if (!(action.id in state.fresh)) return state;
      const fresh = { ...state.fresh };
      delete fresh[action.id];
      return { ...state, fresh };
    }
    default:
      return state;
  }
}

export const isShadow = (p: Pick<ProposalSummary, "status">) => String(p.status).toUpperCase() === "SHADOW";
export const isPending = (p: Pick<ProposalSummary, "status">) => p.status === "PROPOSED";

export type SortKey = "time" | "score";
export type StatusFilter = "all" | "pending" | "decided";

export interface FeedView {
  showShadow: boolean;
  sort: SortKey;
  filter: StatusFilter;
}

const ts = (s: string | null | undefined) => (s ? Date.parse(s) : 0);

function byTime(a: ProposalSummary, b: ProposalSummary) {
  return ts(b.created_at) - ts(a.created_at) || b.id - a.id;
}

export function selectFeed(state: FeedState, view: FeedView): ProposalSummary[] {
  let items = Object.values(state.byId);
  if (!view.showShadow) items = items.filter((p) => !isShadow(p));
  if (view.filter === "pending") items = items.filter(isPending);
  else if (view.filter === "decided") items = items.filter((p) => !isPending(p) && !isShadow(p));
  if (view.sort === "score") {
    return items.sort((a, b) => {
      const sa = a.ml_score ?? -Infinity;
      const sb = b.ml_score ?? -Infinity;
      return sb === sa ? byTime(a, b) : sb > sa ? 1 : -1;
    });
  }
  return items.sort(byTime);
}

export function countShadow(state: FeedState): number {
  return Object.values(state.byId).filter(isShadow).length;
}
