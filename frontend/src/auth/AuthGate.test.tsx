import { act, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AuthControl } from "../App";
import { ApiError, UNAUTHORIZED_EVENT, api } from "../api/client";
import AuthGate from "./AuthGate";

vi.mock("../api/client", async (orig) => {
  const mod = await orig<typeof import("../api/client")>();
  return { ...mod, api: { ...mod.api, authStatus: vi.fn(), login: vi.fn(), logout: vi.fn() } };
});
const m = vi.mocked(api);
const status = (auth_required: boolean, authenticated: boolean) => ({ auth_required, authenticated, local_only: !auth_required, session_hours: 12 });

beforeEach(() => {
  vi.clearAllMocks();
  m.login.mockResolvedValue({ ok: true });
  m.logout.mockResolvedValue({ ok: true });
});

function renderGate() {
  render(
    <AuthGate>
      <p>dashboard</p>
      <AuthControl />
    </AuthGate>,
  );
  return userEvent.setup();
}

describe("AuthGate", () => {
  it("shows the login page until the password is accepted", async () => {
    m.authStatus.mockResolvedValueOnce(status(true, false)).mockResolvedValue(status(true, true));
    const user = renderGate();
    expect(await screen.findByRole("heading", { name: "dayTrader" })).toBeInTheDocument();
    expect(screen.queryByText("dashboard")).not.toBeInTheDocument();
    expect(screen.getByText("Paper trading — fake money only")).toBeInTheDocument();

    await user.type(screen.getByLabelText("Password"), "hunter2");
    await user.click(screen.getByRole("button", { name: "Sign in" }));
    expect(m.login).toHaveBeenCalledWith("hunter2");
    expect(await screen.findByText("dashboard")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Sign out" })).toBeInTheDocument();
  });

  it("says when the password is wrong or throttled", async () => {
    m.authStatus.mockResolvedValue(status(true, false));
    m.login.mockRejectedValueOnce(new ApiError(401, "wrong password")).mockRejectedValueOnce(new ApiError(429, "too many"));
    const user = renderGate();
    await user.type(await screen.findByLabelText("Password"), "nope");
    await user.click(screen.getByRole("button", { name: "Sign in" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Wrong password.");
    await user.click(screen.getByRole("button", { name: "Sign in" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(/Too many failed attempts/);
  });

  it("shows a visible note when no password is set", async () => {
    m.authStatus.mockResolvedValue(status(false, true));
    renderGate();
    expect(await screen.findByText("dashboard")).toBeInTheDocument();
    expect(screen.getByText("No auth (localhost only)")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Sign out" })).not.toBeInTheDocument();
  });

  it("goes back to the login page on any 401", async () => {
    m.authStatus.mockResolvedValue(status(true, true));
    renderGate();
    expect(await screen.findByText("dashboard")).toBeInTheDocument();
    act(() => {
      window.dispatchEvent(new Event(UNAUTHORIZED_EVENT));
    });
    expect(await screen.findByLabelText("Password")).toBeInTheDocument();
    expect(screen.queryByText("dashboard")).not.toBeInTheDocument();
  });

  it("signs out", async () => {
    m.authStatus.mockResolvedValue(status(true, true));
    const user = renderGate();
    await user.click(await screen.findByRole("button", { name: "Sign out" }));
    expect(m.logout).toHaveBeenCalled();
    expect(await screen.findByLabelText("Password")).toBeInTheDocument();
  });

  it("still shows the dashboard when the API is offline", async () => {
    m.authStatus.mockRejectedValue(new TypeError("Failed to fetch"));
    renderGate();
    expect(await screen.findByText("dashboard")).toBeInTheDocument();
  });
});

describe("api client", () => {
  const fetchMock = vi.fn();
  beforeEach(() => {
    vi.stubGlobal("fetch", fetchMock);
  });
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("sends the dashboard header and announces a 401", async () => {
    const { api: real } = await vi.importActual<typeof import("../api/client")>("../api/client");
    fetchMock.mockResolvedValue(new Response(JSON.stringify({ detail: "login required" }), { status: 401 }));
    const seen = vi.fn();
    window.addEventListener(UNAUTHORIZED_EVENT, seen);
    await expect(real.health()).rejects.toMatchObject({ status: 401 });
    window.removeEventListener(UNAUTHORIZED_EVENT, seen);
    expect(seen).toHaveBeenCalledTimes(1);
    const [, init] = fetchMock.mock.calls[0];
    expect(init.headers["X-Requested-With"]).toBe("daytrader");
    expect(init.credentials).toBe("same-origin");
  });
});

