import { LogOut, Moon, Sun } from "lucide-react";
import { useEffect, useState } from "react";
import { api, SIGNED_OUT, token } from "./api";
import { AuditPage } from "./components/AuditPage";
import { EvaluationPage } from "./components/EvaluationPage";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { HomePage } from "./components/HomePage";
import { RunPage } from "./components/RunPage";
import { SignIn } from "./components/SignIn";
import { Link } from "./components/ui";
import { usePath } from "./router";
import type { Session } from "./types";

const THEME = "disasterops.theme";

export function App() {
  const path = usePath();
  const [session, setSession] = useState<Session | null>(null);
  const [checking, setChecking] = useState(Boolean(token.get()));
  const [theme, setTheme] = useState(() => localStorage.getItem(THEME) ?? "light");

  // Set before paint so the map reads the right colours.
  document.documentElement.dataset.theme = theme;
  useEffect(() => {
    localStorage.setItem(THEME, theme);
  }, [theme]);

  useEffect(() => {
    const out = () => setSession(null);
    window.addEventListener(SIGNED_OUT, out);
    if (token.get()) {
      api<Session>("/session")
        .then(setSession)
        .catch(() => undefined)
        .finally(() => setChecking(false));
    }
    return () => window.removeEventListener(SIGNED_OUT, out);
  }, []);

  if (checking) return null;
  if (!session) return <SignIn onSignedIn={setSession} />;
  const run = /^\/runs\/([\w-]+)$/.exec(path)?.[1];
  return (
    <>
      <a className="skip" href="#content">
        Skip to content
      </a>
      <header className="top">
        <Link to="/" className="brand">
          <img src="/icon.svg" width={24} height={24} alt="" />
          DisasterOps
        </Link>
        <nav aria-label="Main">
          <Link to="/" current={path === "/" || Boolean(run)}>
            Incidents
          </Link>
          <Link to="/evaluation" current={path === "/evaluation"}>
            Evaluation
          </Link>
          <Link to="/audit" current={path === "/audit"}>
            Audit log
          </Link>
        </nav>
        <span className="who">{session.name}</span>
        <button type="button" className="icon" onClick={() => setTheme(theme === "dark" ? "light" : "dark")} aria-label={theme === "dark" ? "Use light theme" : "Use dark theme"}>
          {theme === "dark" ? <Sun size={17} /> : <Moon size={17} />}
        </button>
        <button
          type="button"
          className="icon"
          aria-label="Sign out"
          onClick={() => {
            token.clear();
            setSession(null);
          }}
        >
          <LogOut size={17} />
        </button>
      </header>
      <div id="content" className="content" tabIndex={-1}>
        <ErrorBoundary key={path}>
          {run ? (
            <RunPage key={run} id={run} session={session} theme={theme} />
          ) : path === "/evaluation" ? (
            <EvaluationPage />
          ) : path === "/audit" ? (
            <AuditPage />
          ) : (
            <HomePage />
          )}
        </ErrorBoundary>
      </div>
    </>
  );
}
