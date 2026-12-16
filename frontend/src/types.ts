/** Mirrors src/leafwitness/schemas/domain.py */
export type Status = "confident" | "abstain" | "rejected";
export interface Quality { brightness: number; sharpness: number; leaf_fraction: number }
export interface Diagnosis {
  status: Status; issues: string[]; top: { class_name: string; probability: number }[];
  cam: number[][]; quality: Quality; tau: number; timings_ms: Record<string, number>;
}
export interface Passage { id: string; title: string; text: string; bm25: number; dense: number; fused: number }
export interface Claim { text: string; citations: string[]; overlap: number; supported: boolean }
export interface AgentStep { agent: string; status: "ok" | "fallback" | "skipped"; detail: string; ms: number }
export interface Explanation {
  status: "answered" | "withheld"; source: string; claims: Claim[]; passages: Passage[]; trace: AgentStep[]; notice: string;
}
export interface HistoryItem {
  id: string; created_at: string; class_name: string; confidence: number; status: Status; mode: "local" | "browser";
}
export interface Health { status: string; mode: "local" | "vercel"; server_inference: boolean; llm_providers: string[] }
