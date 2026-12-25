import { Fragment, useCallback, useEffect, useMemo, useState } from "react";
import { api, useApi } from "../api";
import { clock, day, moment, STATUS, words } from "../format";
import type { AuditEntry, Run, RunSummary, Session } from "../types";
import { ApprovalBar } from "./ApprovalBar";
import { AskTab } from "./AskTab";
import { EvidenceDrawer } from "./EvidenceDrawer";
import type { Selection } from "./FloodMap";
import { MapStage } from "./MapStage";
import { PlanTab } from "./PlanTab";
import { Rail, Steps } from "./Rail";
import { ConflictsTab, type Edited, ReportTab } from "./ReportTab";
import { TileStage } from "./TileStage";
import { Link, Problem, Skeleton } from "./ui";

const ACTIVE = new Set(["queued", "running"]);
type Tab = "report" | "conflicts" | "plan" | "ask" | "log";

export function RunPage({ id, session, theme }: { id: string; session: Session; theme: string }) {
  const { data: run, error, reload, set } = useApi<Run>(`/runs/${id}`);
  const [tab, setTab] = useState<Tab>("report");
  const [evidence, setEvidence] = useState<string | null>(null);
  const [selection, setSelection] = useState<Selection | null>(null);
  const active = run ? ACTIVE.has(run.status) : false;

  useEffect(() => {
    if (!active) return;
    let stopped = false;
    const timer = setInterval(async () => {
      try {
        const status = await api<RunSummary>(`/runs/${id}/status`);
        if (stopped) return;
        if (ACTIVE.has(status.status)) set({ ...run!, ...status });
        else await reload();
      } catch {
        // The next tick tries again; a lasting failure shows when the full run is loaded.
      }
    }, 900);
    return () => {
      stopped = true;
      clearInterval(timer);
    };
  }, [active, id, reload, run, set]);

  const option = useMemo(() => run?.plan?.options.find((o) => o.id === run.report?.plan_id) ?? null, [run?.plan, run?.report?.plan_id]);
  // Map layers never change once a run has finished, so a reload must not rebuild the map.
  const layers = useMemo(() => run?.layers ?? null, [run?.id, !run?.layers]);
  const edited = useCallback((e: Edited) => {
    if (run) set({ ...run, ...e, status: "awaiting_approval" });
  }, [run, set]);

  if (!run) {
    return (
      <main className="page">
        {error ? <Problem onRetry={() => void reload()}>{error}</Problem> : <Skeleton lines={8} />}
      </main>
    );
  }
  const { report } = run;
  if (active || run.status === "failed" || !layers) {
    return (
      <main className="page narrow">
        <h1>{active ? "Preparing the report" : "This run did not finish"}</h1>
        <p className="lead">
          {active ? "The agents are working through a fixed set of steps. They stop at the approval gate." : run.error}
        </p>
        <Steps steps={run.steps} />
        {!active && (
          <Link to="/" className="button">
            Start another run
          </Link>
        )}
      </main>
    );
  }
  const decided = run.status === "approved" || run.status === "disseminated";
  const editable = ["awaiting_approval", "changes_requested", "approved"].includes(run.status);
  const tabs: [Tab, string, number?][] = [
    ["report", "Report"],
    ["conflicts", "Conflicts", report?.conflicts.length],
    ["plan", "Plan"],
    ["ask", "Ask"],
    ["log", "Log"],
  ];
  return (
    <main className="run">
      <Rail run={run} onEvidence={setEvidence} />
      {layers.tiles ? (
        <TileStage incident={run.incident_id} run={id} tiles={layers.tiles} graded={layers.damage_graded !== false} onEvidence={setEvidence} />
      ) : (
        <MapStage {...{ layers, option, decided, selection, theme }} incident={run.incident_id} onSelect={setSelection} onEvidence={setEvidence} />
      )}
      <section className="panel" aria-label="Situation report">
        <header className="panel-head">
          <h1>{report?.title ?? "Monitoring"}</h1>
          <p>
            As of {moment(run.as_of)}. {STATUS[run.status]}.
          </p>
        </header>
        {report ? (
          <>
            <div className="tabs" role="tablist" aria-label="Report sections">
              {tabs.map(([key, label, n]) => (
                <button key={key} type="button" role="tab" id={`tab-${key}`} aria-selected={tab === key} aria-controls="tabpanel" onClick={() => setTab(key)}>
                  {label}
                  {n ? <span className="n">{n}</span> : null}
                </button>
              ))}
            </div>
            <div className="tabpanel" role="tabpanel" id="tabpanel" aria-labelledby={`tab-${tab}`} tabIndex={0} key={tab}>
              {tab === "report" && <ReportTab {...{ report, session, editable }} run={id} onEdited={edited} onEvidence={setEvidence} />}
              {tab === "conflicts" && <ConflictsTab report={report} onEvidence={setEvidence} onSector={(s) => setSelection({ kind: "sector", id: s })} />}
              {tab === "plan" && <PlanTab {...{ report, editable }} run={id} plan={run.plan} onEdited={edited} onEvidence={setEvidence} />}
              {tab === "ask" && <AskTab run={id} layers={layers} onEvidence={setEvidence} />}
              {tab === "log" && <RunLog id={id} version={`${run.digest}${run.status}`} />}
            </div>
          </>
        ) : (
          <p className="empty">No threshold was passed, so no response was started and there is nothing to approve. The feeds and rivers on the left show why.</p>
        )}
      </section>
      <ApprovalBar run={run} session={session} onChanged={reload} />
      {evidence && <EvidenceDrawer key={evidence} run={id} id={evidence} onClose={() => setEvidence(null)} />}
    </main>
  );
}

function RunLog({ id, version }: { id: string; version: string }) {
  const { data, error, reload } = useApi<AuditEntry[]>(`/runs/${id}/audit`);
  useEffect(() => void reload(), [version, reload]);
  if (error) return <Problem onRetry={() => void reload()}>{error}</Problem>;
  if (!data) return <Skeleton lines={8} />;
  return <LogList entries={[...data].reverse()} />;
}

export function LogList({ entries }: { entries: AuditEntry[] }) {
  return (
    <ol className="log">
      {entries.map((e, i) => (
        <Fragment key={e.seq}>
          {(i === 0 || day(entries[i - 1]!.at) !== day(e.at)) && <li className="date">{day(e.at)}, times in UTC</li>}
          <li>
            <time dateTime={e.at}>{clock(e.at)}</time>
            <div>
              <strong>{words(e.event)}</strong>
              <span>{words(e.actor)}</span>
              <p>{summarise(e.detail)}</p>
            </div>
            <span className="mono" title={`Entry ${e.seq}, hash ${e.hash}`}>
              {e.hash.slice(0, 6)}
            </span>
          </li>
        </Fragment>
      ))}
    </ol>
  );
}

const summarise = (detail: Record<string, unknown>): string =>
  Object.entries(detail)
    .filter(([, v]) => v !== "" && v !== null && !(Array.isArray(v) && v.length === 0))
    .map(([k, v]) => {
      const text = typeof v === "object" ? JSON.stringify(v) : String(v);
      return `${k.replaceAll("_", " ")} ${k === "digest" ? text.slice(0, 8) : text.length > 140 ? `${text.slice(0, 140)}...` : text}`;
    })
    .join(", ");
