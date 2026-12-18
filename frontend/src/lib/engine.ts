/** In-browser inference (used when no Python server can run the model, e.g. on Vercel). */
import * as ort from "onnxruntime-web/wasm";
import wasmUrl from "onnxruntime-web/ort-wasm-simd-threaded.wasm?url";
import cfg from "../generated/config.json";
import type { Diagnosis } from "../types";
import { decide, qualityIssues, qualityMetrics, softmax, squareResize, toTensor, type Rgb } from "./image";

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = { wasm: wasmUrl };
let session: Promise<ort.InferenceSession> | null = null;

function load() {
  session ??= ort.InferenceSession.create("/model/leafnet.onnx").catch((e) => {
    session = null; // allow a retry after a failed download
    throw e;
  });
  return session;
}

export async function diagnoseInBrowser(rgb: Rgb): Promise<Diagnosis> {
  if (Math.min(rgb.width, rgb.height) < 64 || Math.max(rgb.width, rgb.height) > 8000)
    throw new Error("Image sides must be between 64 and 8000 pixels.");
  const s = await load();
  const t0 = performance.now();
  const small = squareResize(rgb);
  const quality = qualityMetrics(small);
  const issues = qualityIssues(quality, cfg.thresholds.quality);
  const t1 = performance.now();
  const out = await s.run({ image: new ort.Tensor("float32", toTensor(small), [1, 3, 224, 224]) });
  const t2 = performance.now();
  const probs = softmax(out.logits.data as Float32Array, cfg.thresholds.model.temperature);
  const top = probs.map((p, i) => ({ class_name: cfg.classes[i], probability: p })).sort((a, b) => b.probability - a.probability).slice(0, 3);
  const cam = Array.from(out.cam.data as Float32Array);
  if (!cam.every(Number.isFinite)) throw new Error("model produced a non-finite attribution map");
  const max = Math.max(...cam, 1e-9), tau = cfg.thresholds.decision.abstain_below;
  return {
    status: decide(top[0].probability, issues, tau), issues, top, tau, quality,
    cam: Array.from({ length: 7 }, (_, r) => cam.slice(r * 7, r * 7 + 7).map((v) => v / max)),
    timings_ms: { preprocess: t1 - t0, inference: t2 - t1 },
  };
}
