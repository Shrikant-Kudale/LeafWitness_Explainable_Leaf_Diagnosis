import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import { diagnoseInBrowser } from "../lib/engine";
import { idbAdd } from "../lib/history";
import type { Rgb } from "../lib/image";
import { api, offlineExplanation } from "../services/api";
import type { Diagnosis, Explanation, Health } from "../types";

export interface Case { url: string; name: string; diagnosis: Diagnosis; engine: "local" | "browser"; explanation?: Explanation; question: string }
interface State {
  health: Health | null | undefined; // undefined: checking, null: no API
  current: Case | null; busy: "" | "diagnose" | "explain"; error: string; notice: string;
  analyse: (blob: Blob, name: string) => Promise<void>;
  explain: (question: string) => Promise<void>;
}
const Ctx = createContext<State | null>(null);
export const useApp = () => useContext(Ctx)!;

async function pixels(blob: Blob): Promise<Rgb> {
  const bmp = await createImageBitmap(blob);
  if (Math.max(bmp.width, bmp.height) > 8000) throw new Error("Image sides must be at most 8000 pixels.");
  const c = new OffscreenCanvas(bmp.width, bmp.height), g = c.getContext("2d")!;
  g.drawImage(bmp, 0, 0);
  const { data } = g.getImageData(0, 0, bmp.width, bmp.height);
  const out = new Float64Array(bmp.width * bmp.height * 3);
  for (let i = 0; i < bmp.width * bmp.height; i++) for (let k = 0; k < 3; k++) out[i * 3 + k] = data[i * 4 + k];
  return { data: out, width: bmp.width, height: bmp.height };
}

export function AppProvider({ children }: { children: ReactNode }) {
  const [health, setHealth] = useState<Health | null | undefined>(undefined);
  const [current, setCurrent] = useState<Case | null>(null);
  const [busy, setBusy] = useState<State["busy"]>("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const healthRef = useRef<Promise<Health | null>>(null);
  const latest = useRef(0); // ignore results from a superseded image

  healthRef.current ??= api.health().catch(() => null);
  useEffect(() => { void healthRef.current!.then(setHealth); }, []);

  const analyse = useCallback(async (blob: Blob, name: string) => {
    const ticket = ++latest.current;
    setBusy("diagnose"); setError(""); setNotice("");
    try {
      if (!["image/jpeg", "image/png", "image/webp"].includes(blob.type)) throw new Error("Choose a JPEG, PNG or WebP photo.");
      if (blob.size > 8 * 1024 * 1024) throw new Error("The photo is larger than 8 MB.");
      const h = await healthRef.current;
      let engine: "local" | "browser" = h?.server_inference ? "local" : "browser";
      let diagnosis: Diagnosis;
      try {
        diagnosis = engine === "local" ? await api.diagnose(blob) : await diagnoseInBrowser(await pixels(blob));
      } catch (e) {
        if (engine !== "local") throw e;
        engine = "browser";
        diagnosis = await diagnoseInBrowser(await pixels(blob));
        setNotice("The local engine did not answer, so this photo was analysed in your browser.");
      }
      if (ticket !== latest.current) return;
      setCurrent((old) => {
        if (old) URL.revokeObjectURL(old.url);
        return { url: URL.createObjectURL(blob), name, diagnosis, engine, question: "" };
      });
      const item = { id: crypto.randomUUID(), created_at: new Date().toISOString(), class_name: diagnosis.top[0].class_name,
        confidence: diagnosis.top[0].probability, status: diagnosis.status, mode: engine };
      // History is off the decision path: a failed write is reported, never blocks the result.
      (h?.server_inference ? api.addHistory(item) : idbAdd(item)).catch(() => setNotice("This result could not be saved to history."));
    } catch (e) {
      if (ticket === latest.current) setError(e instanceof Error ? e.message : "The photo could not be analysed.");
    } finally {
      if (ticket === latest.current) setBusy("");
    }
  }, []);

  const explain = useCallback(async (question: string) => {
    if (!current || current.diagnosis.status !== "confident") return;
    const ticket = latest.current, { class_name, probability } = current.diagnosis.top[0];
    setBusy("explain"); setError("");
    let explanation: Explanation;
    try {
      explanation = await api.explain(class_name, probability, question);
    } catch (e) {
      explanation = offlineExplanation(class_name, probability);
      setNotice(`Advice service unavailable (${e instanceof Error ? e.message : "no answer"}). Showing the stored notes.`);
    }
    if (ticket !== latest.current) return;
    setCurrent((c) => c && { ...c, explanation, question });
    setBusy("");
  }, [current]);

  return <Ctx.Provider value={{ health, current, busy, error, notice, analyse, explain }}>{children}</Ctx.Provider>;
}
