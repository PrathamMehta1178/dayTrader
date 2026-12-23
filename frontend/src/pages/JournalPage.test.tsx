import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../api/client";
import type { ActualStats, HypotheticalStats, JournalList, JournalRow, StatsResponse } from "../api/types";
import JournalPage, { etDate, pct, rMult } from "./JournalPage";

vi.mock("../api/client", async (orig) => {
  const mod = await orig<typeof import("../api/client")>();
  return { ...mod, api: { ...mod.api, journal: vi.fn(), journalStats: vi.fn(), saveJournal: vi.fn() } };
});
const m = vi.mocked(api);

const actual: ActualStats = {
  count: 4, wins: 2, losses: 2, win_rate: 0.5, avg_r: 0.375, total_r: 1.5, avg_pnl: 37.5, total_pnl: 150,
  max_drawdown: 100, max_drawdown_r: 1, avg_hold_min: 25, proposed: 6, approved: 4, rejected: 1, expired: 1,
  cancelled: 0, pending: 0, approval_rate: 0.6667, open: 0,
};  // prettier-ignore
const hypo: HypotheticalStats = {
  count: 10, wins: 3, losses: 7, win_rate: 0.3, avg_r: -0.21, total_r: -2.1, avg_pnl: -12, total_pnl: -120,
  max_drawdown: 200, max_drawdown_r: 3.4, avg_hold_min: 40, signals: 12, unlabeled: 1, skipped: { gapped: 1 },
};  // prettier-ignore

function stats(over: Partial<StatsResponse> = {}): StatsResponse {
  return {
    range: { start: null, end: null },
    actual: { overall: actual, by_day: [{ key: "2026-12-01", ...actual }], by_strategy: [{ key: "orb", ...actual }], by_side: [{ key: "long", ...actual }] },
    hypothetical: {
      overall: hypo,
      by_kind: [{ key: "shadow", ...hypo }],
      by_day: [{ key: "2026-12-01", ...hypo }],
      by_strategy: [{ key: "vwap_reversion", ...hypo }],
      by_side: [{ key: "short", ...hypo }],
    },
    wash_sales: 1,
    labeling: { pending: 0, running: false, last_error: null },
    method: "Hypothetical outcomes use the backtest fill model.",
    wash_sale_note: "Informational only. Paper trades have no tax effect.",
    ...over,
  };
}

const base: JournalRow = {
  proposal_id: 7, day: "2026-12-01", created_at: "2026-12-01T15:00:00+00:00", symbol: "AAPL", strategy: "orb", side: "long",
  status: "CLOSED", kind: "trade", shares: 10, entry: 100, stop: 99, target: 102, source: "actual", outcome_status: null,
  skip_reason: null, outcome: "stop", entry_at: "2026-12-01T15:01:00+00:00", entry_price: 100, exit_at: "2026-12-01T15:11:00+00:00",
  exit_price: 99.5, qty: 10, pnl: -5, r: -0.5, hold_min: 10, reject_reason: null, notes: null, tags: [],
  wash_sale: { flag: true, loss: -5, matches: [{ proposal_id: 9, entry_at: "2026-12-05T15:00:00+00:00", days: 4 }], window_days: 30, note: "Informational only." },
  link: "/proposals/7",
};  // prettier-ignore
const shadowRow: JournalRow = {
  ...base, proposal_id: 8, status: "SHADOW", kind: "shadow", source: "hypothetical", outcome_status: "ok", outcome: "target",
  pnl: 19.8, r: 1.98, wash_sale: null, link: "/proposals/8", tags: ["late"], notes: "would have worked",
};  // prettier-ignore

function list(items: JournalRow[]): JournalList {
  return { items, count: items.length, total: items.length, labeling: { pending: 0, running: false, last_error: null }, wash_sale_note: "x" };
}

beforeEach(() => {
  vi.clearAllMocks();
  m.journalStats.mockResolvedValue(stats());
  m.journal.mockResolvedValue(list([base, shadowRow]));
  m.saveJournal.mockResolvedValue({ proposal_id: 7, notes: "chased it", tags: ["fomo", "late"] });
});

function renderPage(pollMs = 0) {
  render(
    <MemoryRouter>
      <JournalPage pollMs={pollMs} />
    </MemoryRouter>,
  );
  return userEvent.setup();
}

describe("formatters", () => {
  it("formats percent, R and ET dates", () => {
    expect(pct(0.5)).toBe("50.0%");
    expect(pct(null)).toBe("–");
    expect(rMult(0.375)).toBe("+0.38R");
    expect(rMult(-1)).toBe("-1.00R");
    expect(etDate(0, new Date("2026-12-02T03:00:00Z"))).toBe("2026-12-01"); // still Dec 1 in New York
  });
});

describe("JournalPage", () => {
  it("shows executed-trade stats, hypothetical outcomes and the journal", async () => {
    renderPage();
    const act = await screen.findByRole("region", { name: "Executed paper trades" });
    expect(within(act).getByText("Win rate", { selector: "dt" }).nextSibling).toHaveTextContent("50.0%");
    expect(within(act).getByText("Total P&L", { selector: "dt" }).nextSibling).toHaveTextContent("+$150.00");
    expect(within(act).getByText("Approval rate", { selector: "dt" }).nextSibling).toHaveTextContent("66.7%");
    expect(within(act).getByText("Max drawdown", { selector: "dt" }).nextSibling).toHaveTextContent("-$100.00");
    expect(within(act).getByRole("table", { name: "By strategy" })).toHaveTextContent("orb");

    const hyp = screen.getByRole("region", { name: "What would have happened" });
    const kinds = within(hyp).getByRole("table", { name: "By kind" });
    expect(kinds).toHaveTextContent("shadow");
    expect(kinds).toHaveTextContent("-0.21R");
    expect(kinds).toHaveTextContent("1 gapped");

    const rows = screen.getByRole("table", { name: "Journal entries" });
    expect(within(rows).getByRole("link", { name: "Decision trail for #7" })).toHaveAttribute("href", "/proposals/7");
    expect(within(rows).getByText("wash sale?")).toHaveAttribute("title", expect.stringContaining("#9 (+4 d)"));
    expect(within(rows).getByText("hypothetical")).toBeInTheDocument();
    expect(within(rows).getByText("would have worked")).toBeInTheDocument();
    expect(screen.getByText(/Paper trades have no tax effect/)).toBeInTheDocument();
  });

  it("loads the last 30 days and exports the same range as CSV", async () => {
    renderPage();
    await screen.findByRole("table", { name: "Journal entries" });
    const start = etDate(29);
    const end = etDate(0);
    expect(m.journalStats).toHaveBeenCalledWith({ start, end });
    expect(m.journal).toHaveBeenCalledWith({ start, end, scope: "shown" });
    expect(screen.getByRole("link", { name: "Export CSV" })).toHaveAttribute(
      "href",
      `/api/journal/export.csv?start=${start}&end=${end}&scope=shown`,
    );
  });

  it("changes range and scope", async () => {
    const user = renderPage();
    await screen.findByRole("table", { name: "Journal entries" });
    await user.click(screen.getByRole("button", { name: "All" }));
    expect(m.journalStats).toHaveBeenLastCalledWith({ start: undefined, end: undefined });
    await user.selectOptions(screen.getByRole("combobox", { name: "Journal rows" }), "shadow");
    expect(m.journal).toHaveBeenLastCalledWith({ start: undefined, end: undefined, scope: "shadow" });
  });

  it("edits notes and tags", async () => {
    const user = renderPage();
    await user.click(await screen.findByRole("button", { name: "Edit notes for #7" }));
    const form = screen.getByRole("form", { name: "Journal for #7" });
    await user.type(within(form).getByLabelText("Notes"), "chased it");
    await user.type(within(form).getByLabelText("Tags (comma-separated)"), "fomo, late ,");
    await user.click(within(form).getByRole("button", { name: "Save" }));
    expect(m.saveJournal).toHaveBeenCalledWith(7, { notes: "chased it", tags: ["fomo", "late"] });
    expect(await screen.findByText("chased it")).toBeInTheDocument();
    expect(screen.queryByRole("form", { name: "Journal for #7" })).not.toBeInTheDocument();
    expect(screen.getByText("fomo")).toHaveClass("tag");
  });

  it("refreshes while hypothetical outcomes are being labeled", async () => {
    m.journalStats
      .mockResolvedValueOnce(stats({ labeling: { pending: 3, running: true, last_error: null } }))
      .mockResolvedValue(stats());
    renderPage(5);
    expect(await screen.findByText("Simulating outcomes…")).toBeInTheDocument();
    await vi.waitFor(() => expect(m.journalStats).toHaveBeenCalledTimes(2));
    await vi.waitFor(() => expect(screen.queryByText("Simulating outcomes…")).not.toBeInTheDocument());
  });

  it("explains when bars are missing", async () => {
    m.journalStats.mockResolvedValue(stats({ labeling: { pending: 2, running: false, last_error: "bars for AAPL: no keys" } }));
    renderPage(5);
    expect(await screen.findByText("Some outcomes could not be simulated yet")).toBeInTheDocument();
    expect(screen.getByText(/no keys/)).toBeInTheDocument();
  });
});
