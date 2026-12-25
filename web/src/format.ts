import type { Estimate, RunStatus } from "./types";

/** Whole numbers with separators; large ones to three significant digits, like the report text. */
export function count(value: number): string {
  const whole = Math.round(value);
  if (whole < 1000) return String(whole);
  const step = 10 ** (String(whole).length - 3);
  return (Math.round(whole / step) * step).toLocaleString("en-GB");
}

export const amount = (value: number, unit: string): string =>
  unit === "km2" ? (value >= 100 ? value.toFixed(0) : value.toFixed(1)) : count(value);

export const percent = (share: number, digits = 0): string => `${(share * 100).toFixed(digits)}%`;

const UTC: Intl.DateTimeFormatOptions = { timeZone: "UTC" };

export const day = (iso: string): string =>
  new Date(iso).toLocaleDateString("en-GB", { ...UTC, day: "numeric", month: "short", year: "numeric" });

export const moment = (iso: string): string =>
  `${day(iso)}, ${new Date(iso).toLocaleTimeString("en-GB", { ...UTC, hour: "2-digit", minute: "2-digit" })} UTC`;

export const clock = (iso: string): string =>
  new Date(iso).toLocaleTimeString("en-GB", { ...UTC, hour: "2-digit", minute: "2-digit", second: "2-digit" });

export const words = (key: string): string => {
  const plain = key.replaceAll("_", " ").replace(/\.(?=\S)/g, ": ");
  return plain.charAt(0).toUpperCase() + plain.slice(1);
};

export const STATUS: Record<RunStatus, string> = {
  queued: "Queued",
  running: "Running",
  monitoring: "Monitoring",
  awaiting_approval: "Waiting for approval",
  changes_requested: "Changes requested",
  rejected: "Rejected",
  approved: "Approved",
  disseminated: "Released",
  failed: "Failed",
};

/** Positions of an interval on a square-root scale, so small and large ranges stay readable. */
export function span(e: Pick<Estimate, "value" | "lower" | "upper">, max: number): { left: number; width: number; at: number } {
  const place = (v: number) => (max > 0 ? Math.sqrt(Math.min(Math.max(v, 0), max) / max) * 100 : 0);
  const left = place(e.lower);
  return { left, width: Math.max(place(e.upper) - left, 0.8), at: place(e.value) };
}

/** Split text into plain parts and `[C1, C2]` citations. */
export function citations(text: string): { text: string; ids: string[] }[] {
  const parts: { text: string; ids: string[] }[] = [];
  let from = 0;
  for (const match of text.matchAll(/\s*\[(C\d+(?:,\s*C\d+)*)\]/g)) {
    parts.push({ text: text.slice(from, match.index), ids: match[1]!.split(",").map((s) => s.trim()) });
    from = match.index + match[0].length;
  }
  if (from < text.length) parts.push({ text: text.slice(from), ids: [] });
  return parts;
}

export function plural(n: number, noun: string): string {
  return `${n} ${noun}${n === 1 ? "" : "s"}`;
}
