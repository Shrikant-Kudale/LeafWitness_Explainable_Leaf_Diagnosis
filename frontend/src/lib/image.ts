/** Line-for-line mirror of core/preprocess.py, core/validation.py and core/policy.py (parity-tested). */
import type { Quality, Status } from "../types";

export const SIZE = 224;
export interface Rgb { data: Float64Array; width: number; height: number }
export interface Limits { min_brightness: number; max_brightness: number; min_sharpness: number; min_leaf_fraction: number }

function spans(nIn: number, nOut: number): [number, number[]][] {
  const scale = nIn / nOut;
  return Array.from({ length: nOut }, (_, o) => {
    const lo = o * scale, hi = (o + 1) * scale, first = Math.floor(lo), w: number[] = [];
    for (let i = first; i < Math.min(nIn, Math.ceil(hi)); i++) w.push(Math.max(0, Math.min(hi, i + 1) - Math.max(lo, i)) / scale);
    return [first, w];
  });
}

export function squareResize(src: Rgb, size = SIZE): Rgb {
  const s = Math.min(src.width, src.height);
  const top = Math.floor((src.height - s) / 2), left = Math.floor((src.width - s) / 2);
  const w = spans(s, size);
  const mid = new Float64Array(size * s * 3);
  for (let y = 0; y < size; y++) {
    const [first, ws] = w[y];
    ws.forEach((wt, k) => {
      const row = ((top + first + k) * src.width + left) * 3;
      for (let x = 0; x < s * 3; x++) mid[y * s * 3 + x] += wt * src.data[row + x];
    });
  }
  const out = new Float64Array(size * size * 3);
  for (let y = 0; y < size; y++)
    for (let x = 0; x < size; x++) {
      const [first, ws] = w[x];
      for (let c = 0; c < 3; c++) {
        let v = 0;
        for (let k = 0; k < ws.length; k++) v += ws[k] * mid[(y * s + first + k) * 3 + c];
        out[(y * size + x) * 3 + c] = v;
      }
    }
  return { data: out, width: size, height: size };
}

export function toTensor(img: Rgb): Float32Array {
  const n = img.width * img.height, t = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) t[c * n + i] = img.data[i * 3 + c] / 255;
  return t;
}

export function qualityMetrics({ data, width, height }: Rgb): Quality {
  const n = width * height, gray = new Float64Array(n);
  let sum = 0, leaf = 0;
  for (let i = 0; i < n; i++) {
    const r = data[i * 3], g = data[i * 3 + 1], b = data[i * 3 + 2];
    if (![r, g, b].every(Number.isFinite)) throw new Error("image contains non-finite pixel values");
    gray[i] = 0.299 * r + 0.587 * g + 0.114 * b;
    sum += gray[i];
    const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
    if (mx - mn > 0.12 * mx && mx > 30 && g >= b && (g >= r || r >= b)) leaf++;
  }
  const lap: number[] = [];
  for (let y = 1; y < height - 1; y++)
    for (let x = 1; x < width - 1; x++) {
      const i = y * width + x;
      lap.push(gray[i - width] + gray[i + width] + gray[i - 1] + gray[i + 1] - 4 * gray[i]);
    }
  const mean = lap.reduce((a, v) => a + v, 0) / lap.length;
  return { brightness: sum / n, sharpness: lap.reduce((a, v) => a + (v - mean) ** 2, 0) / lap.length, leaf_fraction: leaf / n };
}

export function qualityIssues(m: Quality, l: Limits): string[] {
  for (const [k, v] of Object.entries(m)) if (!Number.isFinite(v)) return [`${k} is not a finite number`];
  const out: string[] = [], f = (v: number) => v.toFixed(0), pct = (v: number) => `${Math.round(v * 100)}%`;
  if (m.brightness < l.min_brightness) out.push(`Too dark: brightness ${f(m.brightness)}, needs at least ${f(l.min_brightness)}`);
  if (m.brightness > l.max_brightness) out.push(`Too bright: brightness ${f(m.brightness)}, needs at most ${f(l.max_brightness)}`);
  if (m.sharpness < l.min_sharpness) out.push(`Too blurry: sharpness ${f(m.sharpness)}, needs at least ${f(l.min_sharpness)}`);
  if (m.leaf_fraction < l.min_leaf_fraction)
    out.push(`No leaf found: ${pct(m.leaf_fraction)} leaf-coloured pixels, needs ${pct(l.min_leaf_fraction)}`);
  return out;
}

export function softmax(logits: ArrayLike<number>, temperature: number): number[] {
  if (!Number.isFinite(temperature) || temperature <= 0) throw new Error("temperature must be a positive finite number");
  const z = Array.from(logits, (v) => v / temperature);
  if (!z.every(Number.isFinite)) throw new Error("model produced non-finite logits");
  const mx = Math.max(...z), e = z.map((v) => Math.exp(v - mx)), s = e.reduce((a, v) => a + v, 0);
  return e.map((v) => v / s);
}

export function decide(confidence: number, issues: string[], tau: number): Status {
  if (issues.length) return "rejected";
  if (!Number.isFinite(confidence) || confidence < 0 || confidence > 1 || confidence < tau) return "abstain";
  return "confident";
}
