import Advice from "../components/Advice";
import { Bar, Formula, Section, TauBadge, label, pct } from "../components/ui";
import { useApp } from "../context/app";
import cfg from "../generated/config.json";

export default function Trace({ go }: { go: (p: string) => void }) {
  const { current } = useApp();
  if (!current)
    return <div><h1 className="text-3xl font-extrabold">Nothing to inspect yet</h1><button className="btn btn-primary mt-4" onClick={() => go("sandbox")}>Analyse a leaf</button></div>;
  const d = current.diagnosis, q = cfg.thresholds.quality, e = current.explanation;
  const checks: [string, number, string, boolean][] = [
    ["Brightness", d.quality.brightness, `${q.min_brightness} to ${q.max_brightness}`, d.quality.brightness >= q.min_brightness && d.quality.brightness <= q.max_brightness],
    ["Sharpness", d.quality.sharpness, `at least ${q.min_sharpness}`, d.quality.sharpness >= q.min_sharpness],
    ["Leaf-coloured share", d.quality.leaf_fraction, `at least ${q.min_leaf_fraction}`, d.quality.leaf_fraction >= q.min_leaf_fraction],
  ];
  return (
    <div className="space-y-9">
      <div>
        <h1 className="text-3xl font-extrabold">How it decided: {current.name}</h1>
        <p className="text-soft">Ran on {current.engine === "local" ? "the local Python engine" : "your browser"} using the same ONNX model file.</p>
      </div>
      <Section title="1. Photo checks">
        <table><thead><tr><th>Check</th><th>Measured</th><th>Required</th><th>Result</th></tr></thead>
          <tbody>{checks.map(([n, v, r, ok]) => <tr key={n}><td>{n}</td><td>{v.toFixed(n.startsWith("Leaf") ? 2 : 1)}</td><td>{r}</td><td className={ok ? "text-leaf font-bold" : "text-lesion font-bold"}>{ok ? "pass" : "fail"}</td></tr>)}</tbody>
        </table>
      </Section>
      <Section title="2. Prediction and gate">
        {d.top.map((t, i) => <div key={t.class_name} className="mb-2"><div className="flex justify-between text-sm"><span>{label(t.class_name)}</span><span>{t.probability.toFixed(4)}</span></div><Bar value={t.probability} mark={i ? undefined : d.tau} /></div>)}
        <p className="my-2">Decision: <b>{d.status}</b>. Preprocessing took {d.timings_ms.preprocess.toFixed(0)} ms, the network {d.timings_ms.inference.toFixed(0)} ms.</p>
        <TauBadge />
      </Section>
      <Section title="3. Attribution grid" hint="The raw Grad-CAM values behind the heatmap, scaled so the strongest cell is 1.">
        <div className="grid grid-cols-7 gap-px max-w-sm" role="table">
          {d.cam.flat().map((v, i) => <span key={i} className="aspect-square grid place-items-center text-xs" style={{ background: `color-mix(in srgb, var(--color-lesion) ${Math.round(v * 100)}%, var(--color-sheet))`, color: v > 0.5 ? "white" : "inherit" }}>{v.toFixed(2)}</span>)}
        </div>
        <div className="mt-3"><Formula name="Grad-CAM" expr="M = ReLU(Σₖ gₖ·Aₖ)">Aₖ are the last 7×7 feature maps and gₖ is the gradient of the top score with respect to each map, computed in closed form inside the model.</Formula></div>
      </Section>
      <Section title="4. Retrieval and agents" hint="Ask for advice to fill this in.">
        <Advice />
        {e && (<div className="mt-5 space-y-5 overflow-x-auto">
          <table><thead><tr><th>Note</th><th>BM25</th><th>LSA cosine</th><th>Fused rank score</th></tr></thead>
            <tbody>{e.passages.map((p) => <tr key={p.id}><td><b className="text-tag">{p.id}</b> {p.title}</td><td>{p.bm25.toFixed(2)}</td><td>{p.dense.toFixed(3)}</td><td>{p.fused.toFixed(4)}</td></tr>)}</tbody></table>
          <table><thead><tr><th>Step</th><th>Outcome</th><th>Detail</th><th>ms</th></tr></thead>
            <tbody>{e.trace.map((s, i) => <tr key={i}><td>{s.agent.replace("_", " ")}</td><td className={s.status === "ok" ? "text-leaf font-bold" : "text-lesion font-bold"}>{s.status}</td><td>{s.detail}</td><td>{s.ms.toFixed(0)}</td></tr>)}</tbody></table>
          <table><thead><tr><th>Claim</th><th>Cites</th><th>Word overlap</th></tr></thead>
            <tbody>{e.claims.map((c, i) => <tr key={i}><td>{c.text}</td><td>{c.citations.join(", ")}</td><td>{pct(c.overlap, 0)}</td></tr>)}</tbody></table>
          <Formula name="Grounding rule" expr={`|claim ∩ note| / |claim| ≥ ${cfg.thresholds.grounding.min_overlap}`}>A generated sentence is shown only if it cites a retrieved note and shares enough words with it. This checks wording, not meaning, and the cutoff has not been tuned.</Formula>
        </div>)}
      </Section>
    </div>
  );
}
