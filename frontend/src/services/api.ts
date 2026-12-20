import cfg from "../generated/config.json";
import type { Diagnosis, Explanation, Health, HistoryItem } from "../types";

const BASE = import.meta.env.VITE_API_URL ?? "";

async function call<T>(path: string, init?: RequestInit, ms = 20000): Promise<T> {
  const res = await fetch(`${BASE}/api${path}`, { ...init, signal: AbortSignal.timeout(ms) });
  if (res.status === 204) return undefined as T;
  const body = await res.json().catch(() => null);
  if (!res.ok || body === null) throw new Error(body?.error?.message ?? `The server answered ${res.status}.`);
  return body as T;
}

const json = (body: unknown): RequestInit => ({ method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

export const api = {
  health: () => call<Health>("/health", undefined, 4000),
  diagnose: (file: Blob) => {
    const f = new FormData();
    f.append("file", file, "leaf");
    return call<Diagnosis>("/diagnose", { method: "POST", body: f });
  },
  explain: (class_name: string, confidence: number, question: string) =>
    call<Explanation>("/explain", json({ class_name, confidence, question })),
  history: () => call<HistoryItem[]>("/history"),
  addHistory: (h: HistoryItem) => call<unknown>("/history", json(h)),
  clearHistory: () => call<void>("/history", { method: "DELETE" }),
};

/** Used only when the API cannot be reached: the class's notes, verbatim, clearly labelled. */
export function offlineExplanation(class_name: string, confidence: number): Explanation {
  const tau = cfg.thresholds.decision.abstain_below;
  if (!(confidence >= tau))
    return { status: "withheld", source: "policy", claims: [], passages: [], trace: [],
      notice: `Confidence ${confidence.toFixed(2)} is below the ${tau.toFixed(2)} cutoff, so no advice is given.` };
  const notes = cfg.notes.filter((n) => n.class === class_name);
  return {
    status: "answered", source: "offline notes",
    claims: notes.map((n) => ({ text: n.text, citations: [n.id], overlap: 1, supported: true })),
    passages: notes.map((n) => ({ id: n.id, title: n.title, text: n.text, bm25: 0, dense: 0, fused: 0 })),
    trace: [{ agent: "retriever", status: "fallback", detail: "server unreachable: notes looked up by class, not ranked", ms: 0 }],
    notice: "Project-written notes, not reviewed by an agronomist. Confirm with a local expert before treating.",
  };
}
