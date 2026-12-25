export type Triple = [number, number, number];
export type Role = "analyst" | "commander";

export interface Session {
  name: string;
  role: Role;
}

export type RunStatus =
  | "queued"
  | "running"
  | "monitoring"
  | "awaiting_approval"
  | "changes_requested"
  | "rejected"
  | "approved"
  | "disseminated"
  | "failed";

export interface Step {
  id: string;
  label: string;
  state: "waiting" | "running" | "done" | "failed";
  seconds: number | null;
}

export interface RunSummary {
  id: string;
  incident_id: string;
  status: RunStatus;
  as_of: string;
  created_by: string;
  created_at: string;
  steps: Step[];
  error: string | null;
  alert_level: string | null;
}

export interface Estimate {
  value: number;
  lower: number;
  upper: number;
  level: number;
  unit: string;
  method: string;
}

export interface Claim {
  id: string;
  section: string;
  text: string;
  estimate: Estimate | null;
  evidence_ids: string[];
  status: "verified" | "unsupported" | "override";
  issues: string[];
  override_reason: string | null;
}

export interface Conflict {
  id: string;
  kind: string;
  severity: "info" | "warning" | "critical";
  summary: string;
  detail: string;
  evidence_ids: string[];
  sector: string | null;
}

export interface Refusal {
  topic: string;
  reason: string;
  needed: string;
  evidence_ids: string[];
}

export interface Action {
  id: string;
  kind: string;
  title: string;
  detail: string;
  quantity: number | null;
  unit: string | null;
  location: { lat: number; lon: number } | null;
  policy_refs: string[];
  evidence_ids: string[];
  included: boolean;
}

export interface Report {
  title: string;
  as_of: string;
  alert_level: string;
  summary: string;
  claims: Claim[];
  conflicts: Conflict[];
  refusals: Refusal[];
  actions: Action[];
  plan_id: string | null;
  narrative_source: string;
}

export interface PlanRoute {
  sector: string;
  name: string;
  people: number;
  minutes: number;
  km: number;
  reliability: number;
  choice: "fast" | "reliable";
  path: [number, number][];
}

export interface PlanSite {
  id: string;
  name: string;
  kind: string;
  capacity: number;
  lon: number;
  lat: number;
  people: number;
  routes: PlanRoute[];
}

export interface PlanOption {
  id: string;
  minutes: number;
  reliability: number;
  coverage: number;
  people: number;
  sites: PlanSite[];
  recommended: boolean;
}

export interface Plan {
  demand: { sector: string; name: string; people: number; lon: number; lat: number }[];
  options: PlanOption[];
  baseline: { minutes: number; reliability: number; coverage: number } | null;
}

export interface Sector {
  id: string;
  name: string;
  bounds: [number, number, number, number] | null;
  km2?: Triple;
  people?: Triple;
  mask?: string;
  evidence?: string[];
}

export interface Stream {
  stream: string;
  state: "ok" | "degraded" | "missing";
  records: number;
  detail: string;
  observed_at: string | null;
}

export interface Gauge {
  id: string;
  river: string;
  place: string;
  latest: number;
  peak: number;
  peak_day: string;
  trend: string;
  levels: Record<string, number>;
  exceeded: number;
  evidence: string[];
  series: [string, number][];
}

export interface NeedCount {
  category: string;
  label: string;
  value: number;
  lower: number;
  upper: number;
}

export type DamageClass = "no_damage" | "minor" | "major" | "destroyed";

export interface TileSummary {
  id: string;
  buildings: number;
  counts: Record<DamageClass, Triple>;
  evidence: string;
}

export interface Layers {
  bounds: [number, number, number, number] | null;
  sectors: Sector[];
  streams?: Stream[];
  gauges?: Gauge[];
  gauge_points?: { id: string; river: string; lat: number; lon: number }[];
  reasons?: string[];
  places?: { name: string; lat: number; lon: number; posts: number; covered: boolean }[];
  needs?: NeedCount[];
  roads?: { k: string; f: boolean; p: [number, number][] }[];
  tiles?: TileSummary[];
  /** False when the damage ranges are too wide for the grades to mean anything. */
  damage_graded?: boolean;
}

export interface Approval {
  decision: string;
  digest: string;
  by: string;
  role: string;
  comment: string;
  at: string;
}

export interface Run extends RunSummary {
  report: Report | null;
  digest: string | null;
  plan: Plan | null;
  layers: Layers | null;
  approvals: Approval[];
}

export interface EvidenceItem {
  id: string;
  kind: string;
  source_id: string;
  title: string;
  observed_at: string;
  ingested_at: string;
  confidence: number;
  trust: string;
  parents: string[];
  digest: string;
  payload?: Record<string, unknown>;
}

export interface EvidenceDetail {
  item: EvidenceItem;
  lineage: EvidenceItem[];
}

export interface Incident {
  id: string;
  title: string;
  country: string;
  hazard: string;
  as_of: string;
  sectors: number;
  attribution: string[];
}

export interface AuditEntry {
  seq: number;
  at: string;
  run_id: string | null;
  actor: string;
  event: string;
  detail: Record<string, unknown>;
  hash: string;
}

export interface Answer {
  question: string;
  tool: string;
  text: string;
  refused: boolean;
  needed: string | null;
  estimate: Estimate | null;
  evidence_ids: string[];
  passages: string[];
  status: string;
}

export interface Basemap {
  /** West, south, east, north. Nothing is known outside, so it must not look like sea. */
  bounds?: [number, number, number, number];
  land: [number, number][][];
  rivers: [number, number][][];
  towns: { name: string; lon: number; lat: number; city: boolean }[];
}
