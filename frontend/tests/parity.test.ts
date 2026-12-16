import { describe, expect, it } from "vitest";
import { decide, qualityIssues, qualityMetrics, softmax, squareResize } from "../src/lib/image";
import fx from "./parity.json";

const { width, height } = fx;
const data = Float64Array.from({ length: width * height * 3 }, (_, i) => (i * 7919 + (i % 3) * 101) % 256);

describe("browser code matches the Python core", () => {
  const small = squareResize({ data, width, height });
  it("resizes identically", () => fx.probe.forEach((v, i) => expect(small.data[i * 4999]).toBeCloseTo(v, 8)));
  it("measures quality identically", () => {
    const m = qualityMetrics(small);
    for (const [k, v] of Object.entries(fx.quality)) expect(m[k as keyof typeof m]).toBeCloseTo(v, 6);
  });
  it("computes softmax identically", () => softmax(fx.logits, 0.8).forEach((p, i) => expect(p).toBeCloseTo(fx.softmax[i], 12)));
  it("fails closed", () => {
    expect(() => softmax([NaN, 1], 1)).toThrow();
    expect(decide(NaN, [], 0.7)).toBe("abstain");
    expect(decide(0.9, ["x"], 0.7)).toBe("rejected");
    expect(qualityIssues({ brightness: NaN, sharpness: 1, leaf_fraction: 1 }, { min_brightness: 0, max_brightness: 1, min_sharpness: 0, min_leaf_fraction: 0 })).toHaveLength(1);
  });
});
