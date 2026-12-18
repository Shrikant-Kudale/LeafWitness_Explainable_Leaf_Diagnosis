import { useEffect, useRef, useState, type ReactNode } from "react";
import cfg from "../generated/config.json";

export const pct = (v: number | null | undefined, d = 1) => (v == null ? "n/a" : `${(v * 100).toFixed(d)}%`);
export const label = (c: string) => c.replace("___", ": ").replace(/_/g, " ").replace(/\s+/g, " ").trim();

export function Section({ title, hint, children }: { title: string; hint?: string; children: ReactNode }) {
  const ref = useRef<HTMLElement>(null);
  const [seen, setSeen] = useState(false);
  useEffect(() => {
    const io = new IntersectionObserver(([e]) => { if (e.isIntersecting) { setSeen(true); io.disconnect(); } });
    io.observe(ref.current!);
    return () => io.disconnect();
  }, []);
  return (
    <section ref={ref} className={`reveal ${seen ? "in" : ""} border-t-2 border-ink pt-3`}>
      <h2 className="text-xl font-bold">{title}</h2>
      {hint && <p className="text-soft max-w-[68ch] mt-1">{hint}</p>}
      <div className="mt-4">{children}</div>
    </section>
  );
}

/** A threshold or formula from configs/thresholds.yaml, expandable for its justification. */
export function Formula({ name, expr, children }: { name: string; expr: string; children: ReactNode }) {
  return (
    <details className="inline-block align-top border border-tag/40 bg-sheet rounded-sm text-sm">
      <summary className="cursor-pointer px-2 py-1"><span className="text-tag font-bold">{name}</span> <code>{expr}</code></summary>
      <div className="px-2 pb-2 max-w-[46ch] text-soft">{children}</div>
    </details>
  );
}

export function TauBadge() {
  return (
    <Formula name="Answer cutoff" expr={`p ≥ ${cfg.thresholds.decision.abstain_below.toFixed(2)}`}>
      p = softmax(logits / {cfg.thresholds.model.temperature}). The cutoff is the lowest value giving at least 99% accuracy on
      validation photos, never below 0.70. Below it the app gives no advice. It was chosen on lab photos and does not hold for outdoor ones.
    </Formula>
  );
}

export function Bar({ value, tone = "bg-leaf", mark }: { value: number; tone?: string; mark?: number }) {
  return (
    <div className="relative h-3 bg-rule/60" role="img" aria-label={pct(value)}>
      <div className={`h-full ${tone} transition-[width] duration-300`} style={{ width: `${Math.max(0, Math.min(1, value)) * 100}%` }} />
      {mark !== undefined && <div className="absolute -top-1 -bottom-1 w-0.5 bg-ink" style={{ left: `${mark * 100}%` }} />}
    </div>
  );
}

export function download(name: string, text: string, type: string) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
