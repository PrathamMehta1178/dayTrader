// Thin fetch wrapper for the dashboard API. Everything goes through the backend:
// the frontend never talks to Alpaca directly.
import type {
  AuthStatus,
  BarsResponse,
  BrokerHealth,
  ClosePositionResponse,
  Health,
  JournalList,
  JournalRow,
  ListResponse,
  PnlResponse,
  ProposalDetail,
  ProposalList,
  StatsResponse,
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

/** Fired on any 401 from the API (session missing or expired): the auth gate shows the login page. */
export const UNAUTHORIZED_EVENT = "daytrader:unauthorized";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    credentials: "same-origin",
    ...init,
    headers: {
      Accept: "application/json",
      // marks the request as the dashboard's own (with the session cookie's SameSite=Strict, CSRF protection)
      "X-Requested-With": "daytrader",
      ...(init?.body ? { "Content-Type": "application/json" } : {}),
      ...init?.headers,
    },
  });
  if (res.status === 401 && !path.startsWith("/api/auth/")) {
    window.dispatchEvent(new Event(UNAUTHORIZED_EVENT));
  }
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

export interface JournalParams {
  start?: string;
  end?: string;
  scope?: "all" | "shown" | "trades" | "shadow";
  strategy?: string;
  side?: string;
  symbol?: string;
  limit?: number;
}

function qs(p: object): string {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(p)) if (v !== undefined && v !== null && v !== "") q.set(k, String(v));
  const s = q.toString();
  return s ? `?${s}` : "";
}

export const api = {
  authStatus: () => request<AuthStatus>("/api/auth/status"),
  login: (password: string) =>
    request<{ ok: boolean }>("/api/auth/login", { method: "POST", body: JSON.stringify({ password }) }),
  logout: () => request<{ ok: boolean }>("/api/auth/logout", { method: "POST" }),
  journal: (p: JournalParams = {}) => request<JournalList>(`/api/journal${qs(p)}`),
  journalStats: (p: { start?: string; end?: string } = {}) => request<StatsResponse>(`/api/journal/stats${qs(p)}`),
  saveJournal: (id: number, body: { notes?: string; tags?: string[] }) =>
    request<Pick<JournalRow, "notes" | "tags"> & { proposal_id: number }>(`/api/journal/${id}`, {
      method: "PUT",
      body: JSON.stringify(body),
    }),
  /** Plain link (the browser downloads it with the session cookie). */
  journalCsvUrl: (p: JournalParams = {}) => `/api/journal/export.csv${qs(p)}`,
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
  /** `shares` (optional) approves fewer shares than proposed; the server re-checks risk and caps it. */
  approve: (id: number, note?: string, shares?: number) =>
    request<ProposalDetail>(`/api/proposals/${id}/approve`, {
      method: "POST",
      body: JSON.stringify({ ...(note ? { note } : {}), ...(shares !== undefined ? { shares } : {}) }),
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
