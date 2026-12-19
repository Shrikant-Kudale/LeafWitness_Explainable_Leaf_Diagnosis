import { useCallback, useEffect, useState } from "react";
import { Bar, Section, download, label, pct } from "../components/ui";
import { useApp } from "../context/app";
import cfg from "../generated/config.json";
import { idbClear, idbList } from "../lib/history";
import { api } from "../services/api";
import type { HistoryItem } from "../types";

export default function Explorer() {
  const { health } = useApp();
  const server = !!health?.server_inference;
  const [rows, setRows] = useState<HistoryItem[]>([]);
  const [problem, setProblem] = useState("");
  const [status, setStatus] = useState("all");
  const [find, setFind] = useState("");
  const load = useCallback(() => {
    if (health === undefined) return;
    (server ? api.history() : idbList()).then((r) => { setRows(r); setProblem(""); }).catch(() => setProblem("History could not be read."));
  }, [health, server]);
  useEffect(load, [load]);

  const shown = rows.filter((r) => status === "all" || r.status === status);
  const csv = () => "created_at,class_name,confidence,status,mode\n" + shown.map((r) => [r.created_at, `"${r.class_name}"`, r.confidence.toFixed(4), r.status, r.mode].join(",")).join("\n");
  const match = (s: string) => label(s).toLowerCase().includes(find.toLowerCase());
  const counts = cfg.dataset.counts.filter((c) => match(c.class_name));
  const max = Math.max(...cfg.dataset.counts.map((c) => c.available));
  const notes = cfg.notes.filter((n) => find && (match(n.class) || n.text.toLowerCase().includes(find.toLowerCase())));

  return (
    <div className="space-y-9">
      <h1 className="text-3xl font-extrabold">Your results, the data and the notes</h1>
      <Section title="Result history" hint={server ? "Stored in SQLite on this machine." : "Stored only in this browser."}>
        <div className="flex flex-wrap gap-2 mb-3 items-center">
          <label>Show <select value={status} onChange={(e) => setStatus(e.target.value)} className="border border-rule bg-sheet rounded px-2 py-1">
            {["all", "confident", "abstain", "rejected"].map((s) => <option key={s}>{s}</option>)}</select></label>
          <button className="btn text-sm" onClick={load}>Refresh</button>
          <button className="btn text-sm" disabled={!shown.length} onClick={() => download("leafwitness-history.csv", csv(), "text/csv")}>Export CSV</button>
          <button className="btn text-sm" disabled={!shown.length} onClick={() => download("leafwitness-history.json", JSON.stringify(shown, null, 2), "application/json")}>Export JSON</button>
          <button className="btn text-sm" disabled={!rows.length} onClick={() => { if (confirm("Delete all saved results?")) (server ? api.clearHistory() : idbClear()).then(load).catch(() => setProblem("History could not be cleared.")); }}>Delete all</button>
        </div>
        {problem && <p className="text-lesion font-bold">{problem}</p>}
        {shown.length === 0 ? <p className="text-soft">No saved results match. Analyse a leaf and it will appear here.</p> : (
          <div className="overflow-x-auto"><table><thead><tr><th>When</th><th>Top class</th><th>Confidence</th><th>Outcome</th></tr></thead>
            <tbody>{shown.slice(0, 50).map((r) => <tr key={r.id}><td>{new Date(r.created_at).toLocaleString()}</td><td>{label(r.class_name)}</td><td>{pct(r.confidence)}</td><td>{r.status}</td></tr>)}</tbody></table></div>)}
      </Section>
      <label className="block">Search classes and notes <input value={find} onChange={(e) => setFind(e.target.value)} placeholder="tomato, rust, whitefly…" className="border border-rule bg-sheet rounded px-3 py-2 ml-2" /></label>
      {find && <Section title={`Matching notes (${notes.length})`}>{notes.slice(0, 15).map((n) => <p key={n.id} className="mb-2"><b className="text-tag">{n.id}</b> <b>{n.title}.</b> {n.text}</p>)}{!notes.length && <p className="text-soft">No note mentions that.</p>}</Section>}
      <Section title="Photos per class" hint={`Full bar: photos available in PlantVillage. Dark part: photos used for training (capped, split by leaf; seed ${cfg.dataset.seed}).`}>
        <div className="grid md:grid-cols-2 gap-x-8 gap-y-2">
          {counts.map((c) => (
            <div key={c.class_name} className="text-sm">
              <div className="flex justify-between gap-2"><span>{label(c.class_name)}</span><span className="text-soft">{c.train} of {c.available}</span></div>
              <div className="h-2 bg-rule/50 relative"><div className="h-full bg-soft/50" style={{ width: `${(c.available / max) * 100}%` }} /><div className="h-full bg-leaf absolute inset-y-0 left-0" style={{ width: `${(c.train / max) * 100}%` }} /></div>
            </div>
          ))}
        </div>
        {!counts.length && <p className="text-soft">No class matches.</p>}
        <div className="mt-3"><Bar value={cfg.dataset.leaf_map_share} /><p className="text-sm text-soft mt-1">{pct(cfg.dataset.leaf_map_share)} of photos have a recorded leaf ID. The rest are grouped by consecutive shot numbers, so some leakage between splits cannot be ruled out.</p></div>
      </Section>
    </div>
  );
}
