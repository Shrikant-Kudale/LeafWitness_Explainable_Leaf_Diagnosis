import cfg from "../generated/config.json";
import type { Diagnosis } from "../types";
import { Bar, label, pct } from "./ui";

const HEAD = {
  confident: { word: "Best match", tone: "bg-leaf" },
  abstain: { word: "Not sure enough", tone: "bg-sulphur" },
  rejected: { word: "Retake the photo", tone: "bg-lesion" },
} as const;

export default function Verdict({ d }: { d: Diagnosis }) {
  const h = HEAD[d.status];
  return (
    <div className="tag bg-sheet" aria-live="polite">
      <div className={`${h.tone} ${d.status === "abstain" ? "text-ink" : "text-white"} flex items-center gap-3 px-4 py-2`}>
        <span className="hole" /> <span className="font-bold">{h.word}</span>
      </div>
      <div className="p-4">
        {d.status === "confident" && <h3 className="text-3xl font-bold leading-tight">{label(d.top[0].class_name)}</h3>}
        {d.status === "confident" && (
          <p className="mt-2 text-sm border-l-4 border-lesion pl-2">Reliable only for a single leaf on a plain background. On outdoor photos, answers
            this confident were right just {pct(cfg.metrics.sets.field.gate.accuracy_when_answered, 0)} of the time.</p>
        )}
        {d.status === "abstain" && <p>Its best guess is below the answer cutoff, so it gives no diagnosis or advice.</p>}
        {d.issues.map((i) => <p key={i} className="text-lesion font-bold">{i}</p>)}
        <ol className="mt-3 space-y-2 list-none p-0">
          {d.top.map((t, i) => (
            <li key={t.class_name}>
              <div className="flex justify-between gap-2 text-sm"><span>{label(t.class_name)}</span><span>{pct(t.probability)}</span></div>
              <Bar value={t.probability} mark={i === 0 ? d.tau : undefined} tone={i === 0 ? h.tone : "bg-soft"} />
            </li>
          ))}
        </ol>
      </div>
    </div>
  );
}
