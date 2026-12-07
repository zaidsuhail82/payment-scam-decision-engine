const gbp = new Intl.NumberFormat("en-GB", { style: "currency", currency: "GBP" });
const gbp0 = new Intl.NumberFormat("en-GB", { style: "currency", currency: "GBP", maximumFractionDigits: 0 });
const int = new Intl.NumberFormat("en-GB");

export const TYPOLOGY_TITLES: Record<string, string> = {
  purchase: "Purchase",
  impersonation: "Impersonation",
  investment: "Investment",
  romance: "Romance",
  advance_fee: "Advance fee",
};

export function money(value: number, whole = false): string {
  if (!Number.isFinite(value)) return "–";
  return whole || Math.abs(value) >= 10_000 ? gbp0.format(value) : gbp.format(value);
}

export function count(value: number): string {
  return Number.isFinite(value) ? int.format(Math.round(value)) : "–";
}

export function pct(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "–";
  return `${(value * 100).toFixed(digits)}%`;
}

/** Probabilities span several orders of magnitude, so small values keep two significant figures. */
export function prob(value: number): string {
  if (!Number.isFinite(value)) return "–";
  if (value < 0.0001) return "<0.01%";
  if (value < 0.01) return `${(value * 100).toPrecision(2)}%`;
  return `${(value * 100).toFixed(1)}%`;
}

export function fixed(value: number | null | undefined, digits = 3): string {
  return value === null || value === undefined || !Number.isFinite(value) ? "–" : value.toFixed(digits);
}

export function dateTime(iso: string): string {
  const d = new Date(iso);
  return d.toLocaleString("en-GB", { day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit", timeZone: "UTC" });
}

export function dateOnly(iso: string): string {
  return new Date(iso).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
}

export function maskAccount(payeeId: string): string {
  return `•••• ${payeeId.slice(-4)}`;
}

export function shortId(id: string, n = 8): string {
  return id.length > n ? id.slice(0, n) : id;
}
