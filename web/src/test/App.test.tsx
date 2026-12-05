import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { App } from "../app/App";
import fixture from "./report.fixture.json";

const serve = (body: unknown, status = 200) =>
  vi.stubGlobal("fetch", vi.fn(() => Promise.resolve(new Response(JSON.stringify(body), { status }))));

afterEach(() => vi.unstubAllGlobals());

describe("console", () => {
  it("shows a loading state first", () => {
    vi.stubGlobal("fetch", vi.fn(() => new Promise(() => {})));
    render(<App />);
    expect(screen.getByRole("status", { name: "Loading the report" })).toBeInTheDocument();
  });

  it("explains an error and retries", async () => {
    serve({}, 500);
    render(<App />);
    expect(await screen.findByRole("alert")).toHaveTextContent("did not load");
    serve(fixture);
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(await screen.findByRole("heading", { level: 1 })).toBeInTheDocument();
  });

  it("shows an empty state before any run", async () => {
    serve({ primary: "dev" });
    render(<App />);
    expect(await screen.findByText("No results yet")).toBeInTheDocument();
  });

  it("labels every system on the chart, whatever the measure", async () => {
    serve(fixture);
    render(<App />);
    await screen.findByRole("heading", { level: 1 });
    const fig = screen.getByRole("figure", { name: "Systems compared" });
    await userEvent.click(within(fig).getByRole("radio", { name: "Wrong answers" }));
    ["BM25", "Agent (links, parameter search)", "Hybrid + cross-encoder"].forEach((l) => expect(within(fig).getByText(l)).toBeInTheDocument());
  });

  it("picking a judge redraws its estimates", async () => {
    serve(fixture);
    render(<App />);
    await screen.findByRole("heading", { level: 1 });
    await userEvent.click(screen.getByRole("button", { name: "Two systems agree" }));
    expect(screen.getByRole("figure", { name: /Two systems agree/ })).toBeInTheDocument();
  });

  it("question tiers switch and show outcomes in words", async () => {
    serve(fixture);
    render(<App />);
    await screen.findByRole("heading", { level: 1 });
    await userEvent.click(screen.getByRole("tab", { name: /No answer exists/ }));
    const panel = screen.getByRole("tabpanel");
    expect(within(panel).getAllByText(/Abstained|Right|Wrong/).length).toBeGreaterThan(0);
  });
});
