import { useEffect, useRef, useState } from "react";
import { api, message } from "../api";
import type { Answer, Layers } from "../types";
import { Refs } from "./ui";

export function AskTab({ run, layers, onEvidence }: { run: string; layers: Layers; onEvidence: (id: string) => void }) {
  const [question, setQuestion] = useState("");
  const [answers, setAnswers] = useState<(Answer & { key: number })[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const end = useRef<HTMLDivElement>(null);
  const place = layers.sectors[0]?.name ?? "this area";
  const examples = layers.tiles
    ? ["How many buildings were destroyed?", "Which tile has the worst damage?", "Did Buffalo Bayou pass its 20-year flood level?", "How many people live in the flooded area?"]
    : [`How many people are exposed in ${layers.sectors[2]?.name ?? place}?`, "Which sector is flooded the most?", `Which shelters are near ${layers.sectors[2]?.name ?? place}?`, "How many litres of water does each person need?", "How deep is the water?"];
  useEffect(() => {
    // Braces matter: newer browsers return a promise here, and React would treat it as a cleanup function.
    end.current?.scrollIntoView({ block: "nearest" });
  }, [answers]);
  const ask = async (text: string) => {
    if (busy || text.trim().length < 3) return;
    setBusy(true);
    setError(null);
    try {
      const answer = await api<Answer>(`/runs/${run}/ask`, "POST", { question: text });
      setAnswers((a) => [...a, { ...answer, key: Date.now() }]);
      setQuestion("");
    } catch (e) {
      setError(message(e));
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="ask">
      <div className="answers" aria-live="polite">
        {answers.length === 0 && (
          <div className="starter">
            <p>Ask about this incident. Answers come only from the stored evidence. If the evidence cannot answer, the system says so.</p>
            {examples.map((e) => (
              <button key={e} type="button" className="example" onClick={() => void ask(e)} disabled={busy}>
                {e}
              </button>
            ))}
          </div>
        )}
        {answers.map((a) => (
          <article key={a.key} className={a.refused ? "answer refused" : "answer"}>
            <h3>{a.question}</h3>
            {a.refused && <span className="tag">Not answered</span>}
            <p>{a.text}</p>
            {a.refused && a.needed && <p className="hint">Needed: {a.needed}</p>}
            {a.passages.length > 0 && <p className="hint">From {a.passages[0]}</p>}
            <Refs ids={a.evidence_ids} onOpen={onEvidence} />
          </article>
        ))}
        <div ref={end} />
      </div>
      {error && <p className="error">{error}</p>}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          void ask(question);
        }}
      >
        <label className="hidden" htmlFor="question">
          Your question
        </label>
        <input id="question" value={question} maxLength={300} onChange={(e) => setQuestion(e.target.value)} placeholder="Ask about this incident" autoComplete="off" />
        <button className="button" disabled={busy || question.trim().length < 3}>
          {busy ? "Looking" : "Ask"}
        </button>
      </form>
    </div>
  );
}
