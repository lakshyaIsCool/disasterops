import { AlertTriangle, Check, Pencil, UserCheck } from "lucide-react";
import { useState } from "react";
import { api, message } from "../api";
import { citations } from "../format";
import type { Claim, Report, Session } from "../types";
import { Range, Refs } from "./ui";

export type Edited = { report: Report; digest: string };

interface Props {
  run: string;
  report: Report;
  session: Session;
  editable: boolean;
  onEdited: (e: Edited) => void;
  onEvidence: (id: string) => void;
}

const jump = (id: string) => {
  const element = document.getElementById(`claim-${id}`);
  element?.scrollIntoView({ block: "center", behavior: "smooth" });
  element?.classList.remove("flash");
  requestAnimationFrame(() => element?.classList.add("flash"));
};

export function ReportTab({ run, report, session, editable, onEdited, onEvidence }: Props) {
  const sections = [...new Set(report.claims.map((c) => c.section))];
  return (
    <div className="report">
      <section className="summary">
        <h3>Summary</h3>
        <p>
          {citations(report.summary).map((part, i) => (
            <span key={i}>
              {part.text}
              {part.ids.map((id) => (
                <button key={id} type="button" className="cite" onClick={() => jump(id)} aria-label={`Go to claim ${id}`}>
                  {id}
                </button>
              ))}
            </span>
          ))}
        </p>
        <small>
          {report.narrative_source === "template"
            ? "Built from the verified claims below, without a language model."
            : `Worded by a language model (${report.narrative_source}) and checked against the claims below.`}
        </small>
      </section>
      {sections.map((section) => {
        const claims = report.claims.filter((c) => c.section === section);
        const max = Math.max(...claims.map((c) => c.estimate?.upper ?? 0));
        return (
          <section key={section}>
            <h3>{section}</h3>
            <ol className="claims">
              {claims.map((c) => (
                <ClaimRow key={c.id} {...{ run, session, editable, onEdited, onEvidence }} claim={c} max={max} />
              ))}
            </ol>
          </section>
        );
      })}
      {report.refusals.length > 0 && (
        <section>
          <h3>What this report does not say</h3>
          <ul className="refusals">
            {report.refusals.map((r) => (
              <li key={r.topic}>
                <strong>{r.topic}</strong>
                <p>{r.reason}</p>
                <p className="hint">Needed: {r.needed}</p>
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}

const STATE = {
  verified: { icon: Check, label: "Checked against evidence" },
  unsupported: { icon: AlertTriangle, label: "Not supported by evidence" },
  override: { icon: UserCheck, label: "Accepted by a commander" },
};

function ClaimRow({ run, claim, max, session, editable, onEdited, onEvidence }: Omit<Props, "report"> & { claim: Claim; max: number }) {
  const [editing, setEditing] = useState(false);
  const [text, setText] = useState(claim.text);
  const [reason, setReason] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const { icon: Icon, label } = STATE[claim.status];
  const save = async () => {
    setBusy(true);
    setError(null);
    try {
      onEdited(await api<Edited>(`/runs/${run}/claims/${claim.id}`, "PATCH", { text, reason: reason.trim() || null }));
      setEditing(false);
    } catch (e) {
      setError(message(e));
    } finally {
      setBusy(false);
    }
  };
  return (
    <li id={`claim-${claim.id}`} className={`claim ${claim.status}`}>
      <span className="claim-id">{claim.id}</span>
      <div>
        {editing ? (
          <form
            onSubmit={(e) => {
              e.preventDefault();
              void save();
            }}
          >
            <label className="hidden" htmlFor={`text-${claim.id}`}>
              Claim text
            </label>
            <textarea id={`text-${claim.id}`} value={text} rows={3} maxLength={600} onChange={(e) => setText(e.target.value)} autoFocus />
            {session.role === "commander" && (
              <label className="field">
                Reason, if the new figure is not in the evidence
                <input value={reason} maxLength={400} onChange={(e) => setReason(e.target.value)} />
              </label>
            )}
            {error && <p className="error">{error}</p>}
            <div className="row">
              <button className="button" disabled={busy || text.trim().length < 3}>
                {busy ? "Checking" : "Save and check"}
              </button>
              <button type="button" className="button quiet" onClick={() => setEditing(false)}>
                Cancel
              </button>
            </div>
          </form>
        ) : (
          <p>{claim.text}</p>
        )}
        {claim.estimate && !editing && <Range estimate={claim.estimate} max={max} />}
        {claim.issues.length > 0 && claim.status !== "verified" && (
          <ul className="issues">
            {claim.issues.map((i) => (
              <li key={i}>{i}</li>
            ))}
          </ul>
        )}
        {claim.override_reason && <p className="hint">Reason given: {claim.override_reason}</p>}
        <div className="claim-foot">
          <span className="claim-state" title={label}>
            <Icon size={13} aria-hidden="true" />
            <span className={claim.status === "verified" ? "hidden" : ""}>{label}</span>
          </span>
          <Refs ids={claim.evidence_ids} onOpen={onEvidence} />
          {editable && !editing && (
            <button
              type="button"
              className="icon small"
              aria-label={`Edit claim ${claim.id}`}
              onClick={() => {
                setText(claim.text);
                setReason("");
                setError(null);
                setEditing(true);
              }}
            >
              <Pencil size={13} />
            </button>
          )}
        </div>
      </div>
    </li>
  );
}

export function ConflictsTab({ report, onEvidence, onSector }: { report: Report; onEvidence: (id: string) => void; onSector: (id: string) => void }) {
  if (!report.conflicts.length) return <p className="empty">The sources agree. No conflicts were found.</p>;
  return (
    <div className="report">
      <p className="hint">The system points out disagreements and leaves them open. Deciding which source to trust is your call.</p>
      <ul className="conflicts">
        {report.conflicts.map((c) => (
          <li key={c.id} className={c.severity}>
            <header>
              <span className="severity">{{ critical: "Critical", warning: "Warning", info: "Note" }[c.severity]}</span>
              <h3>{c.summary}</h3>
            </header>
            <p>{c.detail}</p>
            <footer>
              <Refs ids={c.evidence_ids} onOpen={onEvidence} />
              {c.sector && (
                <button type="button" className="text" onClick={() => onSector(c.sector!)}>
                  Show on map
                </button>
              )}
            </footer>
          </li>
        ))}
      </ul>
    </div>
  );
}
