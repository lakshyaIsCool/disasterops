import { useState } from "react";
import { useApi } from "../api";
import { moment, percent, words } from "../format";
import type { EvidenceDetail } from "../types";
import { Dialog, Problem, Refs, Skeleton } from "./ui";

const TRUST: Record<string, string> = {
  instrument: "Measured or modelled by an instrument or public model",
  reference: "Published reference",
  derived: "Calculated by this system",
  untrusted: "Public posts, not verified",
  operator: "Planning assumption, not observed",
};

const show = (value: unknown): string => {
  if (typeof value === "number") return Number.isInteger(value) ? value.toLocaleString("en-GB") : String(Number(value.toPrecision(4)));
  return typeof value === "string" ? value : JSON.stringify(value);
};

/** One piece of evidence and everything it was derived from. */
export function EvidenceDrawer({ run, id, onClose }: { run: string; id: string; onClose: () => void }) {
  const [trail, setTrail] = useState([id]);
  const current = trail.at(-1)!;
  const { data, error, reload } = useApi<EvidenceDetail>(`/runs/${run}/evidence/${current}`);
  const open = (next: string) => next !== current && setTrail([...trail, next]);
  const payload = data?.item.payload ?? {};
  const facts = Object.entries((payload.facts ?? {}) as Record<string, unknown>);
  const text = typeof payload.text === "string" ? payload.text : null;
  const note = [payload.note, payload.method].filter((v): v is string => typeof v === "string");
  const examples = Object.entries((payload.examples ?? {}) as Record<string, { at: string; text: string }[]>).filter(([, v]) => v.length);
  return (
    <Dialog title={`Evidence ${current}`} onClose={onClose} side>
      {trail.length > 1 && (
        <button type="button" className="text" onClick={() => setTrail(trail.slice(0, -1))}>
          Back to {trail.at(-2)}
        </button>
      )}
      {error && <Problem onRetry={() => void reload()}>{error}</Problem>}
      {!data && !error && <Skeleton lines={7} />}
      {data && (
        <div className="evidence">
          <h3>{data.item.title}</h3>
          <dl>
            <dt>Observed</dt>
            <dd>{moment(data.item.observed_at)}</dd>
            <dt>Trust</dt>
            <dd>{TRUST[data.item.trust] ?? data.item.trust}</dd>
            <dt>Confidence</dt>
            <dd>{percent(data.item.confidence)}</dd>
            {typeof payload.model === "string" && (
              <>
                <dt>Model</dt>
                <dd>{payload.model}</dd>
              </>
            )}
            {typeof payload.source === "string" && (
              <>
                <dt>Publisher</dt>
                <dd>
                  {typeof payload.url === "string" && payload.url.startsWith("https://") ? (
                    <a href={payload.url} target="_blank" rel="noreferrer">
                      {payload.source}
                    </a>
                  ) : (
                    payload.source
                  )}
                </dd>
              </>
            )}
            <dt>Source ID</dt>
            <dd className="mono">{data.item.source_id}</dd>
          </dl>
          {note.map((n) => (
            <p key={n} className="hint">
              {n}
            </p>
          ))}
          {text && <blockquote>{text}</blockquote>}
          {facts.length > 0 && (
            <>
              <h4>Figures</h4>
              <table className="mini facts">
                <tbody>
                  {facts.map(([k, v]) => (
                    <tr key={k}>
                      <th scope="row">{words(k).replace("km2", "km²")}</th>
                      <td>{show(v)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          )}
          {examples.length > 0 && (
            <>
              <h4>Example posts</h4>
              <p className="hint">Personal details were removed. These are claims by the public, not facts.</p>
              {examples.map(([k, posts]) => (
                <div key={k} className="posts">
                  <h5>{words(k)}</h5>
                  {posts.map((p) => (
                    <p key={p.at + p.text}>{p.text}</p>
                  ))}
                </div>
              ))}
            </>
          )}
          {data.lineage.length > 0 && (
            <>
              <h4>Where it comes from</h4>
              <ul className="lineage">
                {data.lineage.slice(0, 40).map((e) => (
                  <li key={e.id}>
                    <Refs ids={[e.id]} onOpen={open} />
                    <span>{e.title}</span>
                  </li>
                ))}
              </ul>
              {data.lineage.length > 40 && <p className="hint">And {data.lineage.length - 40} more.</p>}
            </>
          )}
          <p className="fingerprint">
            Fingerprint <span className="mono">{data.item.digest.slice(0, 16)}</span>
          </p>
        </div>
      )}
    </Dialog>
  );
}
