import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { ApiError, api } from "../api/client";
import type { PnlResponse } from "../api/types";
import BrokerPage from "./BrokerPage";

vi.mock("../api/client", async (orig) => {
  const mod = await orig<typeof import("../api/client")>();
  return {
    ...mod,
    api: {
      ...mod.api,
      account: vi.fn(),
      positions: vi.fn(),
      orders: vi.fn(),
      pnl: vi.fn(),
      closePosition: vi.fn(),
    },
  };
});
const m = vi.mocked(api);

const pnl: PnlResponse = {
  journal: {
    realized_pl_today: 19.5,
    closed_today: [
      {
        proposal_id: 7, symbol: "MSFT", side: "long", strategy: "orb", status: "CLOSED", shares: 10, entry: 100, stop: 99,
        target: 102, filled_qty: 10, filled_avg_price: 100.05, exit_price: 102, exit_reason: "target", realized_pnl: 19.5,
      },
    ],
    open: [],
  },
  broker: { equity: 100250, day_pl: 250, unrealized_pl: -40, unrealized_intraday_pl: -30, realized_pl_today: 280, open_positions: 1 },
  broker_error: null,
};

beforeEach(() => {
  vi.clearAllMocks();
  m.account.mockResolvedValue({ equity: 100250, cash: 50000, buying_power: 200000, status: "ACTIVE", paper: true });
  m.positions.mockResolvedValue({
    items: [{ symbol: "AAPL", side: "long", qty: 10, avg_entry_price: 100, current_price: 96, market_value: 960, unrealized_pl: -40, unrealized_plpc: -0.04 }],
    count: 1,
  });
  m.orders.mockResolvedValue({
    items: [{ id: "o1", symbol: "AAPL", side: "buy", type: "limit", status: "filled", qty: 10, legs: [{ type: "stop", stop_price: 99, status: "held" }] }],
    count: 1,
  });
  m.pnl.mockResolvedValue(pnl);
  m.closePosition.mockResolvedValue({ symbol: "AAPL", cancelled_orders: ["leg1", "leg2"], close_order: {} });
});

function renderPage() {
  render(
    <MemoryRouter>
      <BrokerPage refreshMs={0} />
    </MemoryRouter>,
  );
  return userEvent.setup();
}

describe("BrokerPage", () => {
  it("shows positions, orders with legs, P&L and dayTrader trades", async () => {
    renderPage();
    const positions = await screen.findByRole("region", { name: "Positions" });
    expect(await within(positions).findByText("AAPL")).toBeInTheDocument();
    expect(within(positions).getByText("-$40.00")).toHaveClass("pl-neg");

    const orders = screen.getByRole("region", { name: "Orders" });
    expect(await within(orders).findByText("stop 99.00 (held)")).toBeInTheDocument();

    const p = screen.getByRole("region", { name: "P&L" });
    expect(await within(p).findByText("+$250.00")).toHaveClass("pl-pos");
    expect(within(p).getByText("+$280.00")).toBeInTheDocument();

    const trades = screen.getByRole("region", { name: "dayTrader trades" });
    expect(within(trades).getByRole("link", { name: "#7" })).toHaveAttribute("href", "/proposals/7");
    expect(within(trades).getByText("target")).toBeInTheDocument();
  });

  it("closes a position only after confirming", async () => {
    const user = renderPage();
    await user.click(await screen.findByRole("button", { name: "Close AAPL position" }));
    const dialog = screen.getByRole("alertdialog");
    expect(within(dialog).getByText("Close 10 AAPL at market?")).toBeInTheDocument();
    expect(m.closePosition).not.toHaveBeenCalled();

    await user.click(within(dialog).getByRole("button", { name: "Cancel" }));
    expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Close AAPL position" }));
    await user.click(screen.getByRole("button", { name: "Confirm close" }));
    expect(m.closePosition).toHaveBeenCalledWith("AAPL");
    expect(await screen.findByText(/Close order sent for AAPL \(cancelled 2 open order/)).toBeInTheDocument();
    expect(m.positions).toHaveBeenCalledTimes(2); // refreshed after closing
  });

  it("shows why a close failed", async () => {
    m.closePosition.mockRejectedValue(new ApiError(502, "paper broker error closing AAPL: insufficient qty"));
    const user = renderPage();
    await user.click(await screen.findByRole("button", { name: "Close AAPL position" }));
    await user.click(screen.getByRole("button", { name: "Confirm close" }));
    expect(await screen.findByText(/insufficient qty/)).toBeInTheDocument();
  });

  it("explains a missing broker connection", async () => {
    m.account.mockRejectedValue(new ApiError(503, "paper broker not configured"));
    m.pnl.mockResolvedValue({ ...pnl, broker: null, broker_error: "paper broker not configured" });
    renderPage();
    expect(await screen.findByText("Paper broker not connected")).toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "Positions" })).not.toBeInTheDocument();
    expect(await screen.findByText(/Broker figures unavailable/)).toBeInTheDocument();
  });
});
