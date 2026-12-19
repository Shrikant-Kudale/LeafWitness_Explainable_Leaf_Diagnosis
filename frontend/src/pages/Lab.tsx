import { useState } from "react";
import { Formula, Section, download, label, pct } from "../components/ui";
import cfg from "../generated/config.json";

const NAMES: Record<string, string> = { majority_class: "Always guess the commonest class", colour_histogram_lr: "Colour histogram + logistic regression",
  frozen_backbone_lr: "Frozen network + logistic regression", fine_tuned: "Fine-tuned network (this app)" };

function Curve({ points, at }: { points: { x: number; y: number }[]; at?: number }) {
  const X = (v: number) => 40 + v * 250, Y = (v: number) => 170 - v * 150;
  return (
    <svg viewBox="0 0 300 195" className="w-full max-w-md" role="img" aria-label="line chart">
      {[0, 0.25, 0.5, 0.75, 1].map((t) => <g key={t}><line x1="40" x2="290" y1={Y(t)} y2={Y(t)} stroke="var(--color-rule)" /><text x="34" y={Y(t) + 3} fontSize="9" textAnchor="end">{t * 100}%</text><text x={X(t)} y="185" fontSize="9" textAnchor="middle">{t}</text></g>)}
      <polyline fill="none" stroke="var(--color-leaf)" strokeWidth="2.5" points={points.map((p) => `${X(p.x)},${Y(p.y)}`).join(" ")} />
      {at !== undefined && <line x1={X(at)} x2={X(at)} y1="20" y2="170" stroke="var(--color-lesion)" strokeWidth="2" strokeDasharray="4 3" />}
    </svg>
  );
}

export default function Lab() {
  const m = cfg.metrics;
  const [set, setSet] = useState<"test" | "field">("test");
  const s = m.sets[set];
  const curve = s.selective_curve;
  const [i, setI] = useState(Math.min(curve.length - 1, Math.round(m.tau / 0.03)));
  const pick = curve[i];
  return (
    <div className="space-y-9">
      <div>
        <h1 className="text-3xl font-extrabold">Evaluation lab</h1>
        <p className="text-soft">Measured {m.environment.measured}. These are stored results from <code>eval/results/</code>, not live numbers.</p>
        <div className="flex gap-2 mt-3">
          {(["test", "field"] as const).map((k) => <button key={k} className={`btn ${set === k ? "btn-primary" : ""}`} aria-pressed={set === k} onClick={() => setSet(k)}>{k === "test" ? "Lab photos" : "Field photos"}</button>)}
          <button className="btn" onClick={() => download("leafwitness-metrics.json", JSON.stringify(m, null, 2), "application/json")}>Download metrics</button>
        </div>
      </div>
      <Section title="Baseline ladder">
        <div className="overflow-x-auto"><table><thead><tr><th>Model</th><th>Accuracy</th><th>95% CI</th><th>Macro F1</th></tr></thead>
          <tbody>{Object.entries(s.ladder).map(([k, v]) => <tr key={k} className={k === "fine_tuned" ? "font-bold" : ""}><td>{NAMES[k]}</td><td>{pct(v.accuracy)}</td><td>{pct(v.ci95[0])} to {pct(v.ci95[1])}</td><td>{v.macro_f1.toFixed(3)}</td></tr>)}</tbody></table></div>
      </Section>
      <Section title="Move the cutoff" hint="Raising it answers fewer photos but gets more of them right. This explores stored results; it does not change the app's cutoff.">
        <input type="range" min={0} max={curve.length - 1} value={i} onChange={(e) => setI(+e.target.value)} className="w-full max-w-md accent-lesion" aria-label="Confidence cutoff" />
        <p>At cutoff <b>{pick.tau.toFixed(2)}</b> it answers <b>{pct(pick.coverage)}</b> of photos and is right on <b>{pct(pick.accuracy_when_answered)}</b> of those. The app uses {m.tau.toFixed(2)}.</p>
        <div className="grid md:grid-cols-2 gap-6 mt-3">
          <figure className="m-0"><figcaption className="font-bold">Share answered, by cutoff</figcaption><Curve points={curve.map((c) => ({ x: c.tau, y: c.coverage }))} at={pick.tau} /></figure>
          <figure className="m-0"><figcaption className="font-bold">Accuracy when answered, by cutoff</figcaption><Curve points={curve.filter((c) => c.accuracy_when_answered !== null).map((c) => ({ x: c.tau, y: c.accuracy_when_answered! }))} at={pick.tau} /></figure>
        </div>
      </Section>
      <Section title="Is the confidence honest?" hint={`Accuracy against stated confidence; a perfect model follows the diagonal. Expected calibration error ${s.ece.toFixed(3)} (before temperature scaling ${s.ece_uncalibrated.toFixed(3)}).`}>
        <Curve points={s.reliability.map((r) => ({ x: r[0], y: r[1] }))} />
        <Formula name="ECE" expr="Σ (nᵦ/n)·|accᵦ − confᵦ|">Ten equal-width confidence bins.</Formula>
      </Section>
      <Section title="Does the heatmap point at what matters?" hint={`${m.faithfulness.n} lab photos: blank about 20% of each, either the highlighted cells or random ones.`}>
        <p>Confidence fell by <b>{pct(m.faithfulness.mean_drop_highlighted)}</b> when the highlighted cells were removed and <b>{pct(m.faithfulness.mean_drop_random)}</b> for random cells (difference, 95% CI {pct(m.faithfulness.difference_ci95[0])} to {pct(m.faithfulness.difference_ci95[1])}).</p>
      </Section>
      <Section title="Fault injection" hint="500 lab photos, damaged on purpose.">
        <div className="overflow-x-auto"><table><thead><tr><th>Damage</th><th>Accuracy if forced</th><th>Rejected by checks</th><th>Answered</th><th>Accuracy when answered</th></tr></thead>
          <tbody>{Object.entries(m.faults).map(([k, v]) => <tr key={k}><td>{k}</td><td>{pct(v.accuracy)}</td><td>{pct(v.rejected)}</td><td>{pct(v.coverage)}</td><td>{pct(v.accuracy_when_answered)}</td></tr>)}</tbody></table></div>
      </Section>
      <Section title="Retrieval" hint={`${cfg.retrieval.n_queries} questions over ${cfg.retrieval.n_notes} notes, written by the notes' author, so this is an easy test.`}>
        <table><thead><tr><th>Method</th><th>Recall@1</th><th>Recall@3</th><th>MRR</th></tr></thead>
          <tbody>{Object.entries(cfg.retrieval.methods).map(([k, v]) => <tr key={k}><td>{k}</td><td>{pct(v["recall@1"])}</td><td>{pct(v["recall@3"])}</td><td>{v.mrr.toFixed(3)}</td></tr>)}</tbody></table>
      </Section>
      <Section title="Speed" hint={`Python engine, ${m.environment.cpu_threads} CPU threads, ${m.environment.input}. Browser speed varies by device.`}>
        <table><thead><tr><th>Stage</th><th>p50 ms</th><th>p95 ms</th></tr></thead><tbody>{Object.entries(m.latency_ms).map(([k, v]) => <tr key={k}><td>{k}</td><td>{v.p50.toFixed(1)}</td><td>{v.p95.toFixed(1)}</td></tr>)}</tbody></table>
      </Section>
      <Section title="Weakest classes" hint="Recall per class, lowest ten.">
        <table><thead><tr><th>Class</th><th>Photos</th><th>Recall</th></tr></thead><tbody>{Object.entries(s.per_class).sort((a, b) => a[1].recall - b[1].recall).slice(0, 10).map(([k, v]) => <tr key={k}><td>{label(k)}</td><td>{v.n}</td><td>{pct(v.recall)}</td></tr>)}</tbody></table>
      </Section>
    </div>
  );
}
