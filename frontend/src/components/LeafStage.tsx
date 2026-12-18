import { useEffect, useRef, useState } from "react";

/** The specimen with its witness lens: move over the leaf to see what the model looked at. */
export default function LeafStage({ src, cam, alt }: { src: string; cam?: number[][]; alt: string }) {
  const heat = useRef<HTMLCanvasElement>(null);
  const [lens, setLens] = useState<{ x: number; y: number } | null>(null);
  const [opacity, setOpacity] = useState(0);

  useEffect(() => {
    const c = heat.current!, g = c.getContext("2d")!;
    g.clearRect(0, 0, 7, 7);
    cam?.forEach((row, y) => row.forEach((v, x) => {
      // one hue family, dark red to sulphur, so intensity reads in order
      g.fillStyle = `rgba(${Math.round(150 + 105 * v)}, ${Math.round(20 + 170 * v * v)}, 0, ${0.15 + 0.8 * v})`;
      g.fillRect(x, y, 1, 1);
    }));
  }, [cam]);

  const mask = opacity > 0 ? undefined : `radial-gradient(circle 74px at ${lens ? `${lens.x}px ${lens.y}px` : "62% 42%"}, #000 98%, transparent 100%)`;
  return (
    <figure className="m-0">
      <div className="relative aspect-square bg-ink overflow-hidden touch-none"
        onPointerMove={(e) => { const r = e.currentTarget.getBoundingClientRect(); setLens({ x: e.clientX - r.left, y: e.clientY - r.top }); }}>
        {/* the model sees the centre square, so the display crops the same way */}
        <img src={src} alt={alt} className="absolute inset-0 w-full h-full object-cover" />
        <canvas ref={heat} width={7} height={7} className="absolute inset-0 w-full h-full"
          style={{ opacity: opacity > 0 ? opacity : 1, maskImage: mask, WebkitMaskImage: mask }} />
      </div>
      {cam && (
        <figcaption className="mt-2 text-sm text-soft">
          <label className="flex items-center gap-3">
            <span className="whitespace-nowrap">Full heatmap</span>
            <input type="range" min={0} max={1} step={0.05} value={opacity} onChange={(e) => setOpacity(+e.target.value)} className="flex-1 accent-lesion" />
          </label>
          At zero, move over the leaf to use the lens. Brighter means more influence on the top class (Grad-CAM, 7×7).
        </figcaption>
      )}
    </figure>
  );
}
