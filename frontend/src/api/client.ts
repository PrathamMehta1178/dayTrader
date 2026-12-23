// Thin fetch wrapper for the dashboard API. Everything goes through the backend:
// the frontend never talks to Alpaca directly.
import type {
  BarsResponse,
  BrokerHealth,
  ClosePositionResponse,
  Health,
  ListResponse,
  PnlResponse,
  ProposalDetail,
  ProposalList,
} from "./types";

/** Error with the HTTP status and FastAPI's `detail` (string or object). */
export class ApiError extends Error {
  status: number;
  detail: unknown;
  constructor(status: number, detail: unknown, message?: string) {
    super(message ?? describeDetail(detail) ?? `HTTP ${status}`);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

/** 409 body from approve/reject: {detail: {error, message, status}}. */
export interface ConflictDetail {
  error: "illegal_transition" | "expired" | string;
  message: string;
  status: string;
}

export function conflictOf(e: unknown): ConflictDetail | null {
  if (e instanceof ApiError && e.status === 409 && e.detail && typeof e.detail === "object") {
    const d = e.detail as Partial<ConflictDetail>;
    if (typeof d.error === "string") {
      return { error: d.error, message: d.message ?? "", status: d.status ?? "" };
    }
  }
  return null;
}

function describeDetail(detail: unknown): string | undefined {
  if (typeof detail === "string") return detail;
  if (detail && typeof detail === "object" && "message" in detail) {
    return String((detail as { message: unknown }).message);
  }
  if (Array.isArray(detail)) return detail.map((d) => d?.msg ?? String(d)).join("; ");
  return undefined;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    ...init,
    headers: { Accept: "application/json", ...(init?.body ? { "Content-Type": "application/json" } : {}), ...init?.headers },
  });
  if (!res.ok) {
    let detail: unknown = undefined;
    try {
      const body = await res.json();
      detail = body?.detail ?? body;
    } catch {
      detail = res.statusText;
    }
    throw new ApiError(res.status, detail);
  }
  return (await res.json()) as T;
}

export interface ListParams {
  status?: string;
  date?: string;
  limit?: number;
}

export const api = {
  health: () => request<Health>("/api/health"),
  listProposals: (p: ListParams = {}) => {
    const q = new URLSearchParams();
    if (p.status) q.set("status", p.status);
    if (p.date) q.set("date", p.date);
    if (p.limit) q.set("limit", String(p.limit));
    const qs = q.toString();
    return request<ProposalList>(`/api/proposals${qs ? `?${qs}` : ""}`);
  },
  getProposal: (id: number) => request<ProposalDetail>(`/api/proposals/${id}`),
  getBars: (id: number) => request<BarsResponse>(`/api/proposals/${id}/bars`),
  approve: (id: number, note?: string) =>
    request<ProposalDetail>(`/api/proposals/${id}/approve`, {
      method: "POST",
      body: JSON.stringify(note ? { note } : {}),
    }),
  reject: (id: number, note?: string) =>
    request<ProposalDetail>(`/api/proposals/${id}/reject`, {
      method: "POST",
      body: JSON.stringify(note ? { note } : {}),
    }),
  account: () => request<Record<string, unknown>>("/api/account"),
  positions: () => request<ListResponse<Record<string, unknown>>>("/api/positions"),
  orders: (status: "open" | "closed" | "all" = "all") =>
    request<ListResponse<Record<string, unknown>>>(`/api/orders?status=${status}`),
  pnl: () => request<PnlResponse>("/api/pnl"),
  /** Reconciliation warnings and the end-of-day flatten schedule (never calls the broker). */
  brokerHealth: () => request<BrokerHealth>("/api/health/broker"),
  /** Paper account only: cancels the symbol's open orders, then closes at market. */
  closePosition: (symbol: string) =>
    request<ClosePositionResponse>(`/api/positions/${encodeURIComponent(symbol)}/close`, { method: "POST" }),
};

export type Api = typeof api;
