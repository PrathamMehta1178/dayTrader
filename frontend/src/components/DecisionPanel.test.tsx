import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { ApiError, api } from "../api/client";
import { detail } from "../test/fixtures";
import DecisionPanel from "./DecisionPanel";

vi.mock("../api/client", async (orig) => {
  const mod = await orig<typeof import("../api/client")>();
  return { ...mod, api: { ...mod.api, approve: vi.fn(), reject: vi.fn() } };
});

const approve = vi.mocked(api.approve);
const reject = vi.mocked(api.reject);

beforeEach(() => {
  approve.mockReset();
  reject.mockReset();
});

function setup(over = {}) {
  const onDecided = vi.fn();
  const onRefresh = vi.fn().mockResolvedValue(undefined);
  const p = detail({ shares: 250, entry: 100, stop: 98.5, risk_per_share: 1.5, ...over });
  render(<DecisionPanel proposal={p} onDecided={onDecided} onRefresh={onRefresh} />);
  return { onDecided, onRefresh, user: userEvent.setup() };
}

describe("DecisionPanel approve flow", () => {
  it("asks for confirmation showing max loss = shares × risk per share, then approves", async () => {
    const { user, onDecided } = setup();
    approve.mockResolvedValue(detail({ status: "APPROVED", actions: [] }));

    await user.click(screen.getByRole("button", { name: "Approve…" }));
    expect(approve).not.toHaveBeenCalled();
    const dialog = screen.getByRole("alertdialog");
    expect(dialog).toHaveTextContent("BUY 250 AAPL");
    expect(dialog).toHaveTextContent("$375.00"); // 250 × 1.50
    expect(screen.getByRole("button", { name: "Confirm approve" })).toHaveFocus();

    await user.click(screen.getByRole("button", { name: "Confirm approve" }));
    expect(approve).toHaveBeenCalledWith(1, undefined);
    expect(onDecided).toHaveBeenCalledWith(expect.objectContaining({ status: "APPROVED" }));
    expect(await screen.findByText(/Approved\. Status is now APPROVED/)).toBeInTheDocument();
  });

  it("approves fewer shares than proposed and updates the max loss (#27)", async () => {
    const { user } = setup();
    approve.mockResolvedValue(detail({ status: "APPROVED", actions: [] }));
    await user.click(screen.getByRole("button", { name: "Approve…" }));
    const input = screen.getByLabelText("Shares");
    await user.clear(input);
    await user.type(input, "100");
    const dialog = screen.getByRole("alertdialog");
    expect(dialog).toHaveTextContent("BUY 100 AAPL");
    expect(dialog).toHaveTextContent("$150.00"); // 100 × 1.50
    await user.click(screen.getByRole("button", { name: "Confirm approve" }));
    expect(approve).toHaveBeenCalledWith(1, undefined, 100);
  });

  it("refuses a share count outside 1..proposed", async () => {
    const { user } = setup();
    await user.click(screen.getByRole("button", { name: "Approve…" }));
    const input = screen.getByLabelText("Shares");
    for (const bad of ["0", "251", "2.5"]) {
      await user.clear(input);
      await user.type(input, bad);
      expect(screen.getByRole("button", { name: "Confirm approve" })).toBeDisabled();
    }
    expect(approve).not.toHaveBeenCalled();
  });

  it("cancel closes the confirm step without calling the API", async () => {
    const { user } = setup();
    await user.click(screen.getByRole("button", { name: "Approve…" }));
    await user.click(screen.getByRole("button", { name: "Cancel" }));
    expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument();
    expect(approve).not.toHaveBeenCalled();
  });

  it("on 409 expired: refreshes and explains that it expired", async () => {
    const { user, onRefresh, onDecided } = setup();
    approve.mockRejectedValue(new ApiError(409, { error: "expired", message: "proposal 1: cannot go PROPOSED -> APPROVED", status: "EXPIRED" }));
    await user.click(screen.getByRole("button", { name: "Approve…" }));
    await user.click(screen.getByRole("button", { name: "Confirm approve" }));
    expect(onRefresh).toHaveBeenCalled();
    expect(onDecided).not.toHaveBeenCalled();
    expect(await screen.findByText(/Too late: this proposal expired/)).toBeInTheDocument();
    expect(screen.getByText(/now EXPIRED; nothing was sent/)).toBeInTheDocument();
  });

  it("on 409 illegal_transition: refreshes and says it was already decided", async () => {
    const { user, onRefresh } = setup();
    approve.mockRejectedValue(new ApiError(409, { error: "illegal_transition", message: "cannot go REJECTED -> APPROVED", status: "REJECTED" }));
    await user.click(screen.getByRole("button", { name: "Approve…" }));
    await user.click(screen.getByRole("button", { name: "Confirm approve" }));
    expect(onRefresh).toHaveBeenCalled();
    expect(await screen.findByText(/already REJECTED/)).toBeInTheDocument();
  });

  it("reject sends the note as the reason", async () => {
    const { user } = setup();
    reject.mockResolvedValue(detail({ status: "REJECTED", actions: [] }));
    await user.type(screen.getByRole("textbox"), "spread too wide");
    await user.click(screen.getByRole("button", { name: "Reject…" }));
    await user.click(screen.getByRole("button", { name: "Confirm reject" }));
    expect(reject).toHaveBeenCalledWith(1, "spread too wide");
  });

  it("disables buttons that are not in actions", () => {
    setup({ status: "APPROVED", actions: [] });
    expect(screen.getByRole("button", { name: "Approve…" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Reject…" })).toBeDisabled();
  });

  it("only reject when the server offers only reject (e.g. after expiry time)", () => {
    setup({ actions: ["reject"] });
    expect(screen.getByRole("button", { name: "Approve…" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Reject…" })).toBeEnabled();
  });

  it("never offers approval for a shadow signal, even if actions say so", () => {
    setup({ status: "SHADOW", actions: ["approve", "reject"] });
    expect(screen.queryByRole("button", { name: /Approve/ })).not.toBeInTheDocument();
    expect(screen.getByText(/never tradable/)).toBeInTheDocument();
  });
});

describe("DecisionPanel shadow reason", () => {
  it("shows why the engine kept the signal in shadow mode", () => {
    setup({ status: "SHADOW", actions: [], trail: { shadow_reason: "strategy_disabled: no demonstrated net edge" } });
    expect(screen.getByText("strategy_disabled: no demonstrated net edge")).toBeInTheDocument();
  });
});
