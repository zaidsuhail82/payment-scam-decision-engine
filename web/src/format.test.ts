import { describe, expect, it } from "vitest";
import { count, maskAccount, money, pct, prob } from "./format";

describe("format", () => {
  it("formats pounds with pence below ten thousand", () => {
    expect(money(1234.5)).toBe("£1,234.50");
    expect(money(12345.67)).toBe("£12,346");
  });

  it("keeps significant figures for small probabilities", () => {
    expect(prob(0.00002)).toBe("<0.01%");
    expect(prob(0.0042)).toBe("0.42%");
    expect(prob(0.31)).toBe("31.0%");
  });

  it("handles missing values", () => {
    expect(pct(null)).toBe("–");
    expect(money(Number.NaN)).toBe("–");
    expect(count(Number.POSITIVE_INFINITY)).toBe("–");
  });

  it("masks account identifiers", () => {
    expect(maskAccount("PY0A1B2C3D4E")).toBe("•••• 3D4E");
  });
});

import { logTicks } from "./components/charts";

describe("logTicks", () => {
  it("uses 1-2-5 steps over a short range and decades over a long one", () => {
    expect(logTicks([8, 300])).toEqual([10, 20, 50, 100, 200]);
    expect(logTicks([5, 50_000])).toEqual([10, 100, 1000, 10000]);
  });
});
