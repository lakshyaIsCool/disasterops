import { useApi } from "../api";
import { day, percent } from "../format";
import { Problem, Skeleton } from "./ui";

interface Metric {
  key: string;
  label: string;
  value: number;
  low: number;
  high: number;
  n: number;
  good: "high" | "low";
  note: string;
}

interface Benchmark {
  created_at: string;
  tasks: number;
  passed: number;
  first_run?: { passed: number; note: string } | null;
  dimensions: { id: string; label: string; tasks: number; passed: number }[];
  metrics: Metric[];
  judge: { status: string; detail: string };
  failures: { id: string; dimension: string; question: string; expected: string; got: string }[];
}

/** Metric files differ per model, so every read goes through `num` or `pct`. */
type Json = Record<string, any>;

interface Evaluation {
  models: Record<string, Json>;
  benchmark: Benchmark | null;
}

const whole = (value: unknown): string => (typeof value === "number" ? value.toLocaleString("en-GB") : "Not available");
const num = (value: unknown, digits = 2): string => (typeof value === "number" ? value.toFixed(digits) : "Not available");
const pct = (value: unknown): string => (typeof value === "number" ? percent(value) : "Not available");

export function EvaluationPage() {
  const { data, error, reload } = useApi<Evaluation>("/evaluation");
  if (!data) return <main className="page">{error ? <Problem onRetry={() => void reload()}>{error}</Problem> : <Skeleton lines={10} />}</main>;
  const { models, benchmark } = data;
  const { flood, damage, social } = models;
  return (
    <main className="page">
      <h1>Evaluation</h1>
      <p className="lead">Measured on disasters the models never saw during training. Weak results are shown as they are.</p>
      {benchmark ? (
        <>
          <h2>
            Benchmark: {benchmark.passed} of {benchmark.tasks} tasks passed
          </h2>
          <p className="hint">Run on {day(benchmark.created_at)}. Bars show 95% intervals for the sample size.</p>
          {benchmark.first_run && (
            <p className="notice">
              <strong>
                First run: {benchmark.first_run.passed} of {benchmark.tasks}.
              </strong>{" "}
              {benchmark.first_run.note}
            </p>
          )}
          <div className="scroll">
            <table className="wide metrics">
              <thead>
                <tr>
                  <th>Measure</th>
                  <th>Result</th>
                  <th>
                    <span className="hidden">Interval</span>
                  </th>
                  <th>Cases</th>
                </tr>
              </thead>
              <tbody>
                {benchmark.metrics.map((m) => (
                  <tr key={m.key}>
                    <td>
                      <strong>{m.label}</strong>
                      <span>{m.note}</span>
                    </td>
                    <td className="big">{percent(m.value, m.value > 0 && m.value < 0.1 ? 1 : 0)}</td>
                    <td>
                      <span className="interval" title={`${percent(m.low)} to ${percent(m.high)}`}>
                        <i style={{ left: `${m.low * 100}%`, width: `${(m.high - m.low) * 100}%` }} />
                        <b style={{ left: `${m.value * 100}%` }} />
                      </span>
                    </td>
                    <td>{m.n}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <h2>By skill</h2>
          <ul className="skills">
            {benchmark.dimensions.map((d) => (
              <li key={d.id}>
                <span>{d.label}</span>
                <span className="track" aria-hidden="true">
                  <i className="bar" style={{ width: `${(d.passed / d.tasks) * 100}%` }} />
                </span>
                <strong>
                  {d.passed} of {d.tasks}
                </strong>
              </li>
            ))}
          </ul>
          <p className="notice">
            <strong>Language model judge: {benchmark.judge.status.replace("_", " ")}.</strong> {benchmark.judge.detail}
          </p>
          {benchmark.failures.length > 0 && (
            <details className="failures">
              <summary>{benchmark.failures.length} failed tasks</summary>
              <ul>
                {benchmark.failures.map((f) => (
                  <li key={f.id}>
                    <strong>
                      {f.id}: {f.question}
                    </strong>
                    <p>Expected: {f.expected}</p>
                    <p>Got: {f.got}</p>
                  </li>
                ))}
              </ul>
            </details>
          )}
        </>
      ) : (
        <p className="empty">The benchmark has not been run. Use the command: disasterops benchmark</p>
      )}
      <h2>Models</h2>
      <div className="models">
        {flood?.test_event && (
          <article>
            <h3>Flood map</h3>
            <p>Tested on Sri Lanka 2017, {whole(flood.test_event.chips)} radar images</p>
            <dl>
              <dt>Overlap with hand-drawn water (IoU)</dt>
              <dd>{num(flood.test_event.iou_water)}</dd>
              <dt>Simple threshold, for comparison</dt>
              <dd>{num(flood.test_event.baseline_otsu_iou)}</dd>
              <dt>90% area ranges that held the truth</dt>
              <dd>{pct(flood.test_event.area_interval?.achieved)}</dd>
            </dl>
          </article>
        )}
        {damage?.test_event && (
          <article>
            <h3>Building damage</h3>
            <p>Tested on Hurricane Harvey, {whole(damage.test_event.buildings)} buildings</p>
            <dl>
              <dt>Macro F1 over four grades</dt>
              <dd>{num(damage.test_event.macro_f1)}</dd>
              <dt>Always guessing the largest class</dt>
              <dd>{num(damage.test_event.majority_macro_f1)}</dd>
              <dt>90% count ranges that held the truth</dt>
              <dd>{pct(damage.test_event.count_interval?.achieved)}</dd>
              <dt>Average width of those ranges, as a share of the buildings</dt>
              <dd>{pct(damage.test_event.count_interval_width_share)}</dd>
            </dl>
            <p className="hint">No better than guessing on this flood, so reports withhold the grades and ask for a field survey.</p>
          </article>
        )}
        {social &&
          (social.test_events as Json[]).map((e) => (
            <article key={String(e.event)}>
              <h3>Public posts</h3>
              <p>
                Tested on {String(e.event).startsWith("sri") ? "Sri Lanka 2017" : "Hurricane Harvey"}, {whole(e.posts)} posts
              </p>
              <dl>
                <dt>Macro F1 over ten topics</dt>
                <dd>{num(e.macro_f1)}</dd>
                <dt>Word-count model, for comparison</dt>
                <dd>{num(e.baseline_macro_f1)}</dd>
                <dt>90% label sets that held the truth</dt>
                <dd>{pct(e.set_coverage)}</dd>
              </dl>
            </article>
          ))}
      </div>
    </main>
  );
}
