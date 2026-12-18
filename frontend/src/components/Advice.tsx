import { useState } from "react";
import { useApp } from "../context/app";

export default function Advice() {
  const { current, busy, explain } = useApp();
  const [q, setQ] = useState("");
  if (!current) return null;
  if (current.diagnosis.status !== "confident")
    return <p className="text-soft">No advice for this photo: the app only advises when the photo passes its checks and the confidence clears the cutoff.</p>;
  const e = current.explanation;
  return (
    <div>
      <form className="flex gap-2 flex-wrap" onSubmit={(ev) => { ev.preventDefault(); void explain(q); }}>
        <input value={q} maxLength={300} onChange={(ev) => setQ(ev.target.value)} placeholder="Optional question, e.g. how do I stop it spreading?"
          className="flex-1 min-w-52 border border-rule bg-sheet rounded px-3 py-2" aria-label="Question about this diagnosis" />
        <button className="btn btn-primary" disabled={busy !== ""}>{busy === "explain" ? "Reading the notes…" : "Get advice"}</button>
      </form>
      {e && (
        <div className="mt-4 bg-sheet p-4 page">
          <p className="text-sm text-soft">
            {e.source === "template" || e.source === "offline notes" ? "Quoted straight from the notes (no language model used)." : `Written by ${e.source}, then checked against the notes.`}
          </p>
          <ul className="mt-2 space-y-2 pl-5 list-disc">
            {e.claims.map((c, i) => <li key={i}>{c.text} <span className="text-tag text-sm font-bold">[{c.citations.join(", ")}]</span></li>)}
          </ul>
          <details className="mt-3"><summary className="cursor-pointer font-bold">Sources cited</summary>
            {e.passages.map((p) => <p key={p.id} className="mt-2 text-sm"><b className="text-tag">{p.id}</b> {p.title}. {p.text}</p>)}
          </details>
          <p className="mt-3 text-sm text-lesion">{e.notice}</p>
        </div>
      )}
    </div>
  );
}
