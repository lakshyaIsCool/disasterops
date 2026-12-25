import { useState } from "react";
import { api, message, token } from "../api";
import type { Session } from "../types";

export function SignIn({ onSignedIn }: { onSignedIn: (s: Session) => void }) {
  const [value, setValue] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const submit = async () => {
    setBusy(true);
    setError(null);
    token.set(value.trim());
    try {
      onSignedIn(await api<Session>("/session"));
    } catch (e) {
      token.clear();
      setError(message(e));
      setBusy(false);
    }
  };
  return (
    <main className="signin">
      <form
        onSubmit={(e) => {
          e.preventDefault();
          void submit();
        }}
      >
        <img src="/icon.svg" width={44} height={44} alt="" />
        <h1>DisasterOps</h1>
        <p>Flood reports with evidence for every figure. A person approves every action.</p>
        <label className="field">
          Access token
          <input type="password" value={value} onChange={(e) => setValue(e.target.value)} autoComplete="current-password" autoFocus required />
        </label>
        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
        <button className="button" disabled={busy || !value.trim()}>
          {busy ? "Signing in" : "Sign in"}
        </button>
        <p className="hint">Tokens are in the .env file on the server. The commander token can approve; the analyst token can only review and edit.</p>
      </form>
    </main>
  );
}
