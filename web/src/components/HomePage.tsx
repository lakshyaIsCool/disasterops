import { useState } from "react";
import { api, message, useApi } from "../api";
import { moment, STATUS } from "../format";
import { navigate } from "../router";
import type { Incident, RunSummary } from "../types";
import { Link, Problem, Skeleton } from "./ui";

const FEEDS: Record<string, [string, string][]> = {
  "hurricane-harvey-2017": [
    ["vhr", "Damage images"],
    ["social", "Social media"],
    ["hydrology", "Rivers and rainfall"],
  ],
  default: [
    ["sar", "Radar"],
    ["optical", "Optical images"],
    ["social", "Social media"],
    ["hydrology", "Rivers and rainfall"],
    ["population", "Population"],
    ["roads", "Roads"],
  ],
};

export function HomePage() {
  const incidents = useApi<Incident[]>("/incidents");
  const runs = useApi<RunSummary[]>("/runs");
  const titles = new Map(incidents.data?.map((i) => [i.id, i.title]));
  return (
    <main className="page">
      <h1>Incidents</h1>
      <p className="lead">Each run reads the data feeds, writes a situation report with evidence, and stops for a commander to decide.</p>
      {incidents.error && <Problem onRetry={() => void incidents.reload()}>{incidents.error}</Problem>}
      {!incidents.data && !incidents.error && <Skeleton lines={6} />}
      {incidents.data?.length === 0 && <Problem>No incident data is installed. The README explains how to build it.</Problem>}
      <div className="incidents">
        {incidents.data?.map((i) => (
          <IncidentCard key={i.id} incident={i} />
        ))}
      </div>
      <h2>Runs</h2>
      {runs.error && <Problem onRetry={() => void runs.reload()}>{runs.error}</Problem>}
      {runs.data?.length === 0 && <p className="empty">No runs yet. Start one above.</p>}
      {runs.data && runs.data.length > 0 && (
        <div className="scroll">
          <table className="wide">
            <thead>
              <tr>
                <th>Incident</th>
                <th>Status</th>
                <th>Alert</th>
                <th>Started</th>
                <th>By</th>
                <th>Run</th>
              </tr>
            </thead>
            <tbody>
              {runs.data.map((r) => (
                <tr key={r.id}>
                  <td>
                    <Link to={`/runs/${r.id}`}>{titles.get(r.incident_id) ?? r.incident_id}</Link>
                  </td>
                  <td>
                    <span className={`status ${r.status}`}>{STATUS[r.status]}</span>
                  </td>
                  <td>{r.alert_level ?? "None"}</td>
                  <td>{moment(r.created_at)}</td>
                  <td>{r.created_by}</td>
                  <td className="mono">{r.id}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </main>
  );
}

function IncidentCard({ incident }: { incident: Incident }) {
  const feeds = FEEDS[incident.id] ?? FEEDS.default!;
  const [off, setOff] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const start = async () => {
    setBusy(true);
    setError(null);
    try {
      const { id } = await api<{ id: string }>("/runs", "POST", { incident_id: incident.id, without: off });
      navigate(`/runs/${id}`);
    } catch (e) {
      setError(message(e));
      setBusy(false);
    }
  };
  return (
    <article className="incident">
      <h2>{incident.title}</h2>
      <p>{incident.hazard}</p>
      <dl>
        <dt>Report time</dt>
        <dd>{moment(incident.as_of)}</dd>
        <dt>Area</dt>
        <dd>
          {incident.sectors} {incident.id.includes("harvey") ? "image tiles" : "radar sectors"}, {incident.country}
        </dd>
      </dl>
      <fieldset>
        <legend>Data feeds for this drill</legend>
        {feeds.map(([key, label]) => (
          <label key={key}>
            <input type="checkbox" checked={!off.includes(key)} onChange={(e) => setOff(e.target.checked ? off.filter((k) => k !== key) : [...off, key])} />
            {label}
          </label>
        ))}
        <p className="hint">Turn one off to see how the report changes when a feed fails.</p>
      </fieldset>
      {error && <p className="error">{error}</p>}
      <button type="button" className="button" onClick={() => void start()} disabled={busy}>
        {busy ? "Starting" : "Start run"}
      </button>
      <details>
        <summary>Data sources</summary>
        <ul>
          {incident.attribution.map((a) => (
            <li key={a}>{a}</li>
          ))}
        </ul>
      </details>
    </article>
  );
}
