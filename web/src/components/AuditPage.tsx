import { useState } from "react";
import { api, message, useApi } from "../api";
import type { AuditEntry } from "../types";
import { LogList } from "./RunPage";
import { Problem, Skeleton } from "./ui";

interface Check {
  intact: boolean;
  entries: number;
  broken_at: number | null;
  head: string | null;
}

export function AuditPage() {
  const { data, error, reload } = useApi<AuditEntry[]>("/audit?limit=300");
  const [check, setCheck] = useState<Check | string | null>(null);
  const [busy, setBusy] = useState(false);
  const verify = async () => {
    setBusy(true);
    try {
      setCheck(await api<Check>("/audit/verify"));
    } catch (e) {
      setCheck(message(e));
    } finally {
      setBusy(false);
    }
  };
  return (
    <main className="page">
      <h1>Audit log</h1>
      <p className="lead">Every tool call, edit and decision. Each entry carries the fingerprint of the one before it, so a changed or missing entry can be found.</p>
      <div className="row">
        <button type="button" className="button" onClick={() => void verify()} disabled={busy}>
          {busy ? "Checking" : "Check the whole log"}
        </button>
        {check !== null && (
          <p role="status" className={typeof check === "object" && check.intact ? "ok" : "error"}>
            {typeof check === "string"
              ? check
              : check.intact
                ? `All ${check.entries} entries are intact. Latest fingerprint ${check.head?.slice(0, 12)}.`
                : `The log was changed at entry ${check.broken_at}.`}
          </p>
        )}
      </div>
      {error && <Problem onRetry={() => void reload()}>{error}</Problem>}
      {!data && !error && <Skeleton lines={10} />}
      {data?.length === 0 && <p className="empty">Nothing has been recorded yet.</p>}
      {data && <LogList entries={[...data].reverse()} />}
    </main>
  );
}
