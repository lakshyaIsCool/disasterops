import { Check, CircleDashed, LoaderCircle, X } from "lucide-react";
import { day } from "../format";
import type { Gauge, Layers, NeedCount, Run, Step, Stream } from "../types";
import { AlertLevel } from "./ui";

const ICON = { waiting: CircleDashed, running: LoaderCircle, done: Check, failed: X };

export function Steps({ steps }: { steps: Step[] }) {
  return (
    <ol className="steps">
      {steps.map((s) => {
        const Icon = ICON[s.state];
        return (
          <li key={s.id} className={s.state}>
            <Icon size={15} aria-hidden="true" />
            <span>
              {s.label}
              <span className="hidden">, {s.state}</span>
            </span>
            {s.seconds !== null && <time>{s.seconds < 1 ? "under 1 s" : `${Math.round(s.seconds)} s`}</time>}
          </li>
        );
      })}
    </ol>
  );
}

export function Rail({ run, onEvidence }: { run: Run; onEvidence: (id: string) => void }) {
  const layers: Layers | null = run.layers;
  return (
    <aside className="rail" aria-label="Situation">
      {run.alert_level && (
        <section>
          <h2>Alert level</h2>
          <AlertLevel level={run.alert_level} />
          <ul className="reasons">
            {layers?.reasons?.map((r) => (
              <li key={r}>{r}</li>
            ))}
          </ul>
        </section>
      )}
      <section>
        <h2>Data feeds</h2>
        <ul className="feeds">
          {layers?.streams?.map((s) => (
            <Feed key={s.stream} stream={s} />
          ))}
        </ul>
      </section>
      {layers?.gauges && layers.gauges.length > 0 && (
        <section>
          <h2>Rivers</h2>
          {layers.gauges.map((g) => (
            <River key={g.id} gauge={g} onOpen={() => g.evidence[0] && onEvidence(g.evidence[0])} />
          ))}
        </section>
      )}
      {layers?.needs && layers.needs.length > 0 && (
        <section>
          <h2>Public posts by topic</h2>
          <Needs needs={layers.needs} />
        </section>
      )}
      <section>
        <h2>Workflow</h2>
        <Steps steps={run.steps} />
      </section>
    </aside>
  );
}

const FEED_STATE = { ok: "Ready", degraded: "Degraded", missing: "Missing" };

function Feed({ stream }: { stream: Stream }) {
  return (
    <li className={stream.state}>
      <span className="dot" aria-hidden="true" />
      <div>
        <strong>{stream.stream}</strong>
        <span className="state">{FEED_STATE[stream.state]}</span>
        <p>
          {stream.detail}
          {stream.observed_at && `, ${day(stream.observed_at)}`}
        </p>
      </div>
    </li>
  );
}

/** Flow over the last weeks against the 2-year flood level. */
function River({ gauge, onOpen }: { gauge: Gauge; onOpen: () => void }) {
  const W = 220;
  const H = 46;
  const level = gauge.levels["2"] ?? 0;
  const top = Math.max(gauge.peak, level) * 1.08;
  const x = (i: number) => (i / Math.max(1, gauge.series.length - 1)) * W;
  const y = (v: number) => H - 3 - (v / top) * (H - 8);
  const path = gauge.series.map(([, v], i) => `${i ? "L" : "M"}${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join("");
  const note = gauge.exceeded ? `passed its ${gauge.exceeded}-year flood level` : "below its 2-year flood level";
  return (
    <button type="button" className="river" onClick={onOpen} title="Open the river evidence">
      <span className="river-head">
        <strong>{gauge.river}</strong>
        <span className={gauge.exceeded ? "over" : ""}>
          {Math.round(gauge.peak)} m³/s peak, {note}
        </span>
      </span>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${gauge.river} near ${gauge.place}: peak ${Math.round(gauge.peak)}, 2-year level ${Math.round(level)} cubic metres per second`}>
        <line className="level" x1={0} x2={W} y1={y(level)} y2={y(level)} />
        <path d={path} className={gauge.exceeded ? "flow over" : "flow"} />
        <circle cx={W - 2.5} cy={y(gauge.latest)} r={2.5} className={gauge.exceeded ? "end over" : "end"} />
      </svg>
    </button>
  );
}

function Needs({ needs }: { needs: NeedCount[] }) {
  const rows = needs.filter((n) => n.category !== "not_humanitarian").sort((a, b) => b.value - a.value);
  const max = Math.max(...rows.map((r) => r.upper), 1);
  return (
    <ul className="needs">
      {rows.map((n) => (
        <li key={n.category} title={`${n.label}: ${n.value} posts, range ${n.lower} to ${n.upper}`}>
          <span>{n.label}</span>
          <span className="value">{n.value}</span>
          <span className="track" aria-hidden="true">
            <i className="spread" style={{ left: `${(n.lower / max) * 100}%`, width: `${((n.upper - n.lower) / max) * 100}%` }} />
            <i className="bar" style={{ width: `${(n.value / max) * 100}%` }} />
          </span>
        </li>
      ))}
    </ul>
  );
}
