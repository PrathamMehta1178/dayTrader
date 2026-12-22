import { act, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../api/client";
import { TestLiveProvider } from "../api/live";
import type { ServerMessage } from "../api/types";
import { summary } from "../test/fixtures";
import FeedPage from "./FeedPage";

vi.mock("../api/client", async (orig) => {
  const mod = await orig<typeof import("../api/client")>();
  return { ...mod, api: { ...mod.api, listProposals: vi.fn() } };
});
const list = vi.mocked(api.listProposals);

const items = [
  summary({ id: 1, symbol: "AAPL" }),
  summary({ id: 2, symbol: "NVDA", status: "SHADOW" }),
  summary({ id: 3, symbol: "TSLA", status: "REJECTED", side: "short" }),
];

beforeEach(() => {
  list.mockReset();
  list.mockResolvedValue({ items, count: items.length });
});

function renderFeed() {
  let emit: (m: ServerMessage) => void = () => {};
  render(
    <MemoryRouter>
      <TestLiveProvider register={(e) => (emit = e)}>
        <FeedPage />
      </TestLiveProvider>
    </MemoryRouter>,
  );
  return { emit: (m: ServerMessage) => act(() => emit(m)), user: userEvent.setup() };
}

describe("FeedPage", () => {
  it("hides shadow signals by default and shows them when toggled", async () => {
    const { user } = renderFeed();
    expect(await screen.findByText("AAPL")).toBeInTheDocument();
    expect(screen.queryByText("NVDA")).not.toBeInTheDocument();

    const toggle = screen.getByRole("checkbox", { name: /show shadow signals \(1\)/i });
    expect(toggle).not.toBeChecked();
    await user.click(toggle);
    const row = screen.getByTestId("row-2");
    expect(within(row).getByText("NVDA")).toBeInTheDocument();
    expect(within(row).getByText("shadow")).toBeInTheDocument();
    expect(row).toHaveClass("shadow");
    expect(localStorage.getItem("daytrader.showShadow")).toBe("1");

    await user.click(toggle);
    expect(screen.queryByText("NVDA")).not.toBeInTheDocument();
  });

  it("inserts a proposal pushed over the websocket and animates it in", async () => {
    const { emit } = renderFeed();
    await screen.findByText("AAPL");
    emit({ type: "proposal.created", proposal: summary({ id: 10, symbol: "AMD" }) });
    const row = await screen.findByTestId("row-10");
    expect(within(row).getByText("AMD")).toBeInTheDocument();
    expect(row).toHaveClass("fresh");
  });

  it("updates a row's status from a websocket event", async () => {
    const { emit } = renderFeed();
    await screen.findByText("AAPL");
    emit({ type: "proposal.updated", proposal: summary({ id: 1, symbol: "AAPL", status: "APPROVED", last_audit_id: 2 }) });
    expect(within(screen.getByTestId("row-1")).getByText("approved")).toBeInTheDocument();
  });

  it("a shadow signal pushed live stays hidden while the toggle is off", async () => {
    const { emit } = renderFeed();
    await screen.findByText("AAPL");
    emit({ type: "proposal.created", proposal: summary({ id: 11, symbol: "META", status: "SHADOW" }) });
    expect(screen.queryByText("META")).not.toBeInTheDocument();
    expect(screen.getByRole("checkbox", { name: /show shadow signals \(2\)/i })).toBeInTheDocument();
  });

  it("refetches on (re)connect hello", async () => {
    const { emit } = renderFeed();
    await screen.findByText("AAPL");
    expect(list).toHaveBeenCalledTimes(1);
    emit({ type: "hello" });
    expect(list).toHaveBeenCalledTimes(2);
  });
});
