import { useRef, useState } from "react";
import Advice from "../components/Advice";
import LeafStage from "../components/LeafStage";
import Verdict from "../components/Verdict";
import { Formula, Section } from "../components/ui";
import { useApp } from "../context/app";
import cfg from "../generated/config.json";

const NONE = { blur: 0, brightness: 1, rotate: 0, cover: 0 };

async function inject(blob: Blob, f: typeof NONE): Promise<Blob> {
  const bmp = await createImageBitmap(blob);
  const k = Math.min(1, 1024 / Math.max(bmp.width, bmp.height));
  const c = document.createElement("canvas");
  c.width = Math.round(bmp.width * k); c.height = Math.round(bmp.height * k);
  const g = c.getContext("2d")!;
  g.fillStyle = "#777"; g.fillRect(0, 0, c.width, c.height);
  g.filter = `blur(${f.blur}px) brightness(${f.brightness})`;
  g.translate(c.width / 2, c.height / 2); g.rotate((f.rotate * Math.PI) / 180);
  g.drawImage(bmp, -c.width / 2, -c.height / 2, c.width, c.height);
  g.setTransform(1, 0, 0, 1, 0, 0); g.filter = "none";
  const side = Math.min(c.width, c.height) * f.cover;
  g.fillRect((c.width - side) / 2, (c.height - side) / 2, side, side);
  return new Promise((ok, fail) => c.toBlob((b) => (b ? ok(b) : fail(new Error("could not render"))), "image/jpeg", 0.95));
}

export default function Sandbox() {
  const { current, busy, error, analyse } = useApp();
  const source = useRef<{ blob: Blob; name: string } | null>(null);
  const [faults, setFaults] = useState(NONE);
  const [has, setHas] = useState(false);
  const [drag, setDrag] = useState(false);

  const use = (blob: Blob, name: string) => {
    source.current = { blob, name }; setFaults(NONE); setHas(true); void analyse(blob, name);
  };
  const apply = async (f: typeof NONE) => {
    const s = source.current;
    if (!s) return;
    const changed = JSON.stringify(f) !== JSON.stringify(NONE);
    void analyse(changed ? await inject(s.blob, f) : s.blob, s.name);
  };
  const slider = (key: keyof typeof NONE, name: string, min: number, max: number, step: number, unit: string) => (
    <label className="block text-sm">
      <span className="flex justify-between"><span>{name}</span><span>{faults[key]}{unit}</span></span>
      <input type="range" min={min} max={max} step={step} value={faults[key]} disabled={!has} className="w-full accent-lesion"
        onChange={(e) => setFaults({ ...faults, [key]: +e.target.value })}
        onPointerUp={() => void apply(faults)} onKeyUp={() => void apply(faults)} />
    </label>
  );

  return (
    <div className="space-y-8">
      <h1 className="text-3xl font-extrabold">Test a leaf, then try to break it</h1>
      <div className={`border-2 border-dashed p-5 bg-sheet ${drag ? "border-leaf" : "border-rule"}`}
        onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); const f = e.dataTransfer.files[0]; if (f) use(f, f.name); }}>
        <label className="btn btn-primary inline-block">
          Choose a photo
          <input type="file" accept="image/jpeg,image/png,image/webp" className="sr-only"
            onChange={(e) => { const f = e.target.files?.[0]; if (f) use(f, f.name); e.target.value = ""; }} />
        </label>
        <span className="ml-3 text-soft">or drop one here. One leaf, filling the frame, works best.</span>
        <p className="text-sm text-soft mt-4">Or try a sample. Each name is the true label, so you can see when the model is wrong.</p>
        <div className="flex gap-3 overflow-x-auto mt-2 pb-1">
          {cfg.samples.map((s) => (
            <button key={s.file} className="shrink-0 w-28 text-left cursor-pointer" title={s.title}
              onClick={() => fetch(s.file).then((r) => r.blob()).then((b) => use(b, s.title))}>
              <img src={s.file} alt="" className="w-28 h-28 object-cover" />
              <span className="text-xs block">{s.title}</span>
            </button>
          ))}
        </div>
      </div>
      {error && <p role="alert" className="text-lesion font-bold">{error}</p>}
      {busy === "diagnose" && <p role="status">Analysing…</p>}
      {current && (
        <div className="grid grid-cols-1 gap-8 md:grid-cols-2 lg:grid-cols-[1fr_1fr_14rem] items-start">
          <LeafStage src={current.url} cam={current.diagnosis.cam} alt={current.name} />
          <Verdict d={current.diagnosis} />
          <div role="group" aria-labelledby="faults" className="min-w-0 space-y-3 border-t-2 border-ink pt-2">
            <h2 id="faults" className="font-bold text-lg">Damage the photo</h2>
            {slider("blur", "Blur", 0, 12, 1, " px")}
            {slider("brightness", "Brightness", 0.1, 2.5, 0.1, "×")}
            {slider("rotate", "Rotate", -180, 180, 15, "°")}
            {slider("cover", "Cover the centre", 0, 0.8, 0.1, "")}
            <button className="btn text-sm" disabled={!has} onClick={() => { setFaults(NONE); void apply(NONE); }}>Reset photo</button>
            {!has && <p className="text-sm text-soft">Pick a photo above to enable these.</p>}
            <Formula name="Focus check" expr={`var(∇²) ≥ ${cfg.thresholds.quality.min_sharpness}`}>Variance of the Laplacian on the 224 px image. Also required: brightness {cfg.thresholds.quality.min_brightness} to {cfg.thresholds.quality.max_brightness}, leaf-coloured share ≥ {cfg.thresholds.quality.min_leaf_fraction}.</Formula>
          </div>
        </div>
      )}
      {current && <Section title="Advice with sources"><Advice /></Section>}
    </div>
  );
}
