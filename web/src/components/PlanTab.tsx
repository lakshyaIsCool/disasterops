import { useState } from "react";
import { api, message } from "../api";
import { percent } from "../format";
import type { Action, Plan, PlanOption, Report } from "../types";
import type { Edited } from "./ReportTab";
import { Refs } from "./ui";

interface Props {
  run: string;
  plan: Plan | null;
  report: Report;
  editable: boolean;
  onEdited: (e: Edited) => void;
  onEvidence: (id: string) => void;
}

const W = 392;
const H = 214;
const PAD = { left: 40, right: 14, top: 12, bottom: 34 };

export function PlanTab({ run, plan, report, editable, onEdited, onEvidence }: Props) {
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const change = async (key: string, path: string, method: string, body: unknown) => {
    setBusy(key);
    setError(null);
    try {
      onEdited(await api<Edited>(`/runs/${run}${path}`, method, body));
    } catch (e) {
      setError(message(e));
    } finally {
      setBusy(null);
    }
  };
  return (
    <div className="report">
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      {plan && (
        <section>
          <h3>Shelter plans</h3>
          <p className="hint">
            Each plan is the best possible for some balance of speed, coverage and open roads. None is better on all three. The system
            suggests one; you can pick another.
          </p>
          <Front plan={plan} chosen={report.plan_id} disabled={!editable || busy !== null} onPick={(id) => void change(id, "/plan", "PUT", { plan_id: id })} />
          <table className="mini plans">
            <thead>
              <tr>
                <th>Plan</th>
                <th>People</th>
                <th>Trip</th>
                <th>Road open</th>
                <th>Sites</th>
                <th>
                  <span className="hidden">Choose</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {plan.options.map((o) => (
                <tr key={o.id} className={o.id === report.plan_id ? "chosen" : ""}>
                  <td>
                    {o.id}
                    {o.recommended && <em> suggested</em>}
                  </td>
                  <td>{percent(o.coverage)}</td>
                  <td>{Math.round(o.minutes)} min</td>
                  <td>{percent(o.reliability)}</td>
                  <td>{o.sites.length}</td>
                  <td>
                    {o.id === report.plan_id ? (
                      <span className="picked">In report</span>
                    ) : (
                      <button type="button" className="text" disabled={!editable || busy !== null} onClick={() => void change(o.id, "/plan", "PUT", { plan_id: o.id })}>
                        {busy === o.id ? "Switching" : "Use"}
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
      <section>
        <h3>Actions to approve</h3>
        {report.actions.length === 0 && <p className="empty">This report proposes no actions.</p>}
        <ul className="actions">
          {report.actions.map((a) => (
            <ActionRow
              key={a.id}
              action={a}
              editable={editable && busy === null}
              onEvidence={onEvidence}
              onChange={(body) => void change(a.id, `/actions/${encodeURIComponent(a.id)}`, "PATCH", body)}
            />
          ))}
        </ul>
      </section>
    </div>
  );
}

function ActionRow({ action, editable, onChange, onEvidence }: { action: Action; editable: boolean; onChange: (b: unknown) => void; onEvidence: (id: string) => void }) {
  const [quantity, setQuantity] = useState(String(action.quantity ?? ""));
  const [seen, setSeen] = useState(action.quantity);
  if (seen !== action.quantity) {
    setSeen(action.quantity);
    setQuantity(String(action.quantity ?? ""));
  }
  const commit = () => {
    const value = Number(quantity);
    if (quantity !== "" && Number.isInteger(value) && value >= 0) {
      if (value !== action.quantity) onChange({ quantity: value });
    } else setQuantity(String(action.quantity ?? ""));
  };
  return (
    <li className={action.included ? "" : "excluded"}>
      <input
        type="checkbox"
        id={`inc-${action.id}`}
        checked={action.included}
        disabled={!editable}
        onChange={(e) => onChange({ included: e.target.checked })}
      />
      <div>
        <label htmlFor={`inc-${action.id}`}>{action.title}</label>
        <p>{action.detail}</p>
        <Refs ids={[...action.policy_refs, ...action.evidence_ids]} onOpen={onEvidence} />
      </div>
      {action.quantity !== null && (
        <span className="quantity">
          <input
            inputMode="numeric"
            aria-label={`${action.title}, ${action.unit}`}
            value={quantity}
            disabled={!editable || !action.included}
            onChange={(e) => setQuantity(e.target.value.replace(/[^\d]/g, ""))}
            onBlur={commit}
            onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()}
          />
          {action.unit}
        </span>
      )}
    </li>
  );
}

/** Trip time against people sheltered. The colour shows how likely the roads are to be open. */
function Front({ plan, chosen, disabled, onPick }: { plan: Plan; chosen: string | null; disabled: boolean; onPick: (id: string) => void }) {
  const [hover, setHover] = useState<PlanOption | null>(null);
  const times = plan.options.map((o) => o.minutes).concat(plan.baseline ? [plan.baseline.minutes] : []);
  const maxX = Math.max(10, Math.ceil(Math.max(...times) / 10) * 10);
  const x = (v: number) => PAD.left + (v / maxX) * (W - PAD.left - PAD.right);
  const y = (v: number) => H - PAD.bottom - v * (H - PAD.top - PAD.bottom);
  // Most plans lie above 50%. On a scale from 0% they would all look alike.
  const shade = (r: number) => `color-mix(in oklab, var(--seq-high) ${Math.round(Math.max(0, r - 0.5) * 200)}%, var(--seq-low))`;
  const shown = hover ?? plan.options.find((o) => o.id === chosen) ?? null;
  const step = maxX > 60 ? 20 : 10;
  return (
    <figure className="front">
      <svg viewBox={`0 0 ${W} ${H}`} role="group" aria-label="Shelter plans by trip time and people sheltered. The table below has the same data.">
        {[0, 0.25, 0.5, 0.75, 1].map((v) => (
          <g key={v}>
            <line className="grid" x1={PAD.left} x2={W - PAD.right} y1={y(v)} y2={y(v)} />
            <text x={PAD.left - 6} y={y(v) + 4} textAnchor="end">
              {percent(v)}
            </text>
          </g>
        ))}
        {Array.from({ length: Math.floor(maxX / step) + 1 }, (_, i) => i * step).map((v) => (
          <text key={v} x={x(v)} y={H - PAD.bottom + 16} textAnchor="middle">
            {v}
          </text>
        ))}
        <text x={W - PAD.right} y={H - 4} textAnchor="end" className="axis">
          Average trip, minutes
        </text>
        {plan.baseline && (
          <g className="baseline" transform={`translate(${x(plan.baseline.minutes)} ${y(plan.baseline.coverage)}) rotate(45)`}>
            <title>{`Sending everyone to the nearest shelter: ${percent(plan.baseline.coverage)} sheltered, ${Math.round(plan.baseline.minutes)} minutes, ${percent(plan.baseline.reliability)} road open`}</title>
            <rect x={-5} y={-5} width={10} height={10} />
          </g>
        )}
        {plan.options.map((o) => (
          <g
            key={o.id}
            className={`dot${o.id === chosen ? " chosen" : ""}`}
            role="button"
            tabIndex={disabled ? -1 : 0}
            aria-disabled={disabled}
            aria-label={`Plan ${o.id}: ${percent(o.coverage)} sheltered, ${Math.round(o.minutes)} minutes, ${percent(o.reliability)} road open`}
            onMouseEnter={() => setHover(o)}
            onMouseLeave={() => setHover(null)}
            onFocus={() => setHover(o)}
            onBlur={() => setHover(null)}
            onClick={() => !disabled && o.id !== chosen && onPick(o.id)}
            onKeyDown={(e) => {
              if ((e.key === "Enter" || e.key === " ") && !disabled && o.id !== chosen) {
                e.preventDefault();
                onPick(o.id);
              }
            }}
          >
            <circle cx={x(o.minutes)} cy={y(o.coverage)} r={14} fill="transparent" />
            <circle className="mark" cx={x(o.minutes)} cy={y(o.coverage)} r={o.id === chosen ? 7.5 : 6} style={{ fill: shade(o.reliability) }} />
          </g>
        ))}
      </svg>
      <figcaption>
        <span>Road open: 50% or less</span>
        <span className="ramp" aria-hidden="true" />
        <span>100%</span>
        <span className="diamond" aria-hidden="true" />
        <span>Nearest shelter only</span>
      </figcaption>
      {shown && (
        <p className="readout" aria-live="polite">
          <strong>{shown.id}</strong> shelters {percent(shown.coverage)} ({shown.people.toLocaleString("en-GB")} people), {Math.round(shown.minutes)} min average,{" "}
          {percent(shown.reliability)} chance the road is open
        </p>
      )}
    </figure>
  );
}
