import { FileCheck2, FileX2, Send, ShieldAlert } from "lucide-react";
import { useState } from "react";
import { api, message } from "../api";
import { moment, plural } from "../format";
import type { Run, Session } from "../types";
import { Dialog } from "./ui";

type Ask = "approve" | "request_changes" | "reject" | "release";

const COPY: Record<Ask, { title: string; confirm: string; busy: string }> = {
  approve: { title: "Approve this report", confirm: "Approve", busy: "Approving" },
  request_changes: { title: "Ask for changes", confirm: "Ask for changes", busy: "Sending" },
  reject: { title: "Reject this report", confirm: "Reject", busy: "Rejecting" },
  release: { title: "Release this report", confirm: "Release", busy: "Releasing" },
};

/** The gate. Nothing leaves the system except through these buttons. */
export function ApprovalBar({ run, session, onChanged }: { run: Run; session: Session; onChanged: () => Promise<void> }) {
  const [ask, setAsk] = useState<Ask | null>(null);
  const report = run.report;
  if (!report || !run.digest) return null;
  const commander = session.role === "commander";
  const last = run.approvals.at(-1);
  const open = run.status === "awaiting_approval" || run.status === "changes_requested";
  const unsupported = report.claims.filter((c) => c.status === "unsupported");
  const included = report.actions.filter((a) => a.included).length;
  const states: Partial<Record<Run["status"], string>> = {
    awaiting_approval: commander ? "This report needs your decision" : "Waiting for a commander to decide",
    changes_requested: "A commander asked for changes",
    approved: "Approved, not yet released",
    rejected: "Rejected",
    disseminated: "Released",
  };
  const Icon = open ? ShieldAlert : run.status === "rejected" ? FileX2 : FileCheck2;
  return (
    <div className={`gate ${run.status}`} role="region" aria-label="Approval">
      <Icon size={20} aria-hidden="true" />
      <div className="gate-text">
        <strong>{states[run.status]}</strong>
        <span>
          {unsupported.length > 0 && open
            ? `${unsupported.length} claim${unsupported.length > 1 ? "s are" : " is"} not supported by evidence (${unsupported.map((c) => c.id).join(", ")}). Fix before approval.`
            : last && !open
              ? `By ${last.by}, ${moment(last.at)}${last.comment ? `. "${last.comment}"` : ""}`
              : run.status === "changes_requested" && last
                ? `"${last.comment}"`
                : `${included} of ${plural(report.actions.length, "action")} included. Nothing is sent without approval.`}
        </span>
      </div>
      <span className="version" title="Approval covers this exact version. Any edit creates a new one.">
        Version <span className="mono">{run.digest.slice(0, 8)}</span>
      </span>
      {commander && open && (
        <div className="row">
          <button type="button" className="button quiet" onClick={() => setAsk("reject")}>
            Reject
          </button>
          <button type="button" className="button quiet" onClick={() => setAsk("request_changes")}>
            Ask for changes
          </button>
          <button type="button" className="button decide" disabled={unsupported.length > 0} onClick={() => setAsk("approve")}>
            Review and approve
          </button>
        </div>
      )}
      {commander && run.status === "approved" && (
        <button type="button" className="button decide" onClick={() => setAsk("release")}>
          <Send size={15} aria-hidden="true" /> Release
        </button>
      )}
      {ask && <Decide {...{ ask, run, onChanged }} onClose={() => setAsk(null)} />}
    </div>
  );
}

function Decide({ ask, run, onClose, onChanged }: { ask: Ask; run: Run; onClose: () => void; onChanged: () => Promise<void> }) {
  const [comment, setComment] = useState("");
  const [read, setRead] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const report = run.report!;
  const critical = ask === "approve" ? report.conflicts.filter((c) => c.severity === "critical") : [];
  const needsReason = ask === "reject" || ask === "request_changes";
  const blocked = busy || (needsReason && !comment.trim()) || read.length < critical.length;
  const submit = async () => {
    setBusy(true);
    setError(null);
    try {
      if (ask === "release") await api(`/runs/${run.id}/release`, "POST");
      else await api(`/runs/${run.id}/decision`, "POST", { decision: ask, digest: run.digest, comment });
      await onChanged();
      onClose();
    } catch (e) {
      setError(message(e));
      setBusy(false);
      void onChanged();
    }
  };
  return (
    <Dialog title={COPY[ask].title} onClose={onClose}>
      <form
        className="decide-form"
        onSubmit={(e) => {
          e.preventDefault();
          void submit();
        }}
      >
        {ask === "approve" && (
          <p>
            You are approving version <span className="mono">{run.digest!.slice(0, 8)}</span> with {report.claims.length} claims and{" "}
            {plural(report.actions.filter((a) => a.included).length, "action")}. If anyone edits it later, this approval no longer counts.
          </p>
        )}
        {ask === "release" && <p>This marks the approved version as released and records it in the audit log. This installation is for drills, so no message is sent to anyone.</p>}
        {critical.map((c) => (
          <label key={c.id} className="must-read">
            <input type="checkbox" checked={read.includes(c.id)} onChange={(e) => setRead(e.target.checked ? [...read, c.id] : read.filter((r) => r !== c.id))} />
            <span>
              <strong>I have considered: {c.summary}</strong>
              {c.detail}
            </span>
          </label>
        ))}
        {ask !== "release" && (
          <label className="field">
            {ask === "reject" ? "Why you are rejecting it" : needsReason ? "What needs to change" : "Note for the record (optional)"}
            <textarea rows={3} value={comment} maxLength={1000} onChange={(e) => setComment(e.target.value)} />
          </label>
        )}
        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
        <div className="row end">
          <button type="button" className="button quiet" onClick={onClose}>
            Cancel
          </button>
          <button className="button decide" disabled={blocked}>
            {busy ? COPY[ask].busy : COPY[ask].confirm}
          </button>
        </div>
      </form>
    </Dialog>
  );
}
