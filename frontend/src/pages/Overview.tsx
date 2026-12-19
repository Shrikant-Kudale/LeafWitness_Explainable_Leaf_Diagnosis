import { useEffect, useRef } from "react";
import LeafStage from "../components/LeafStage";
import Verdict from "../components/Verdict";
import { Section, TauBadge, pct } from "../components/ui";
import { useApp } from "../context/app";
import cfg from "../generated/config.json";

export default function Overview({ go }: { go: (p: string) => void }) {
  const { current, busy, error, analyse } = useApp();
  const started = useRef(false);
  useEffect(() => {
    // Open on a real result, computed now, not a screenshot of one.
    if (current || started.current) return;
    started.current = true;
    const s = cfg.samples[0];
    fetch(s.file).then((r) => r.blob()).then((b) => analyse(b, s.title)).catch(() => {});
  }, [current, analyse]);

  const m = cfg.metrics, lab = m.sets.test.ladder.fine_tuned, field = m.sets.field.ladder.fine_tuned;
  return (
    <div className="space-y-10">
      <div className="grid gap-8 lg:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)] items-start">
        <div>
          {current ? <LeafStage src={current.url} cam={current.diagnosis.cam} alt={current.name} />
            : <div className="aspect-square bg-ink text-sheet grid place-items-center p-6 text-center">{error || (busy ? "Loading the model and reading a sample leaf…" : "No leaf loaded yet.")}</div>}
        </div>
        <div className="space-y-5">
          <h1 className="text-4xl sm:text-5xl font-extrabold leading-[1.02]">It shows where it looked. Trust it on lab photos, not yet in your garden.</h1>
          <p className="max-w-[56ch]">LeafWitness reads a leaf photo, highlights the pixels behind its answer, and only then offers advice with numbered sources.</p>
          {current && <Verdict d={current.diagnosis} />}
          <div className="flex flex-wrap gap-2 items-center">
            <button className="btn btn-primary" onClick={() => go("sandbox")}>Try your own leaf</button>
            <button className="btn" onClick={() => go("trace")}>See how it decided</button>
            <TauBadge />
          </div>
        </div>
      </div>

      <Section title="How far to trust it" hint="The same network, measured on two sets of photos it never trained on.">
        <div className="grid sm:grid-cols-[1.4fr_1fr] gap-6">
          <div className="border-l-8 border-leaf pl-4">
            <p className="text-5xl font-display font-bold">{pct(lab.accuracy)}</p>
            <p>correct on {lab.n.toLocaleString()} lab photos (95% CI {pct(lab.ci95[0])} to {pct(lab.ci95[1])}): single leaves on plain backgrounds.</p>
          </div>
          <div className="border-l-8 border-lesion pl-4">
            <p className="text-5xl font-display font-bold text-lesion">{pct(field.accuracy)}</p>
            <p>correct on {field.n.toLocaleString()} field photos from PlantDoc. It still answers {pct(m.sets.field.gate.coverage, 0)} of them, and only {pct(m.sets.field.gate.accuracy_when_answered, 0)} of those answers are right. High confidence does not protect you here.</p>
          </div>
        </div>
      </Section>

      <Section title="What happens to a photo">
        <ol className="grid md:grid-cols-5 gap-px bg-rule list-decimal list-inside">
          {[["Check", "Brightness, focus and leaf-colour tests reject unusable photos."], ["Predict", "A small convolutional network scores 38 classes."],
            ["Explain", "Grad-CAM marks the regions that drove the top score."], ["Gate", "Below the cutoff, the app stops here."],
            ["Advise", "Notes are retrieved, written up, and checked sentence by sentence."]].map(([t, d]) => (
            <li key={t} className="bg-sheet p-3 marker:font-bold"><b>{t}</b><p className="text-sm text-soft mt-1">{d}</p></li>
          ))}
        </ol>
      </Section>
    </div>
  );
}
