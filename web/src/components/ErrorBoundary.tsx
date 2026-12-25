import { Component, type ReactNode } from "react";

/** Keeps one broken view from blanking the whole application. */
export class ErrorBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  render() {
    if (!this.state.failed) return this.props.children;
    return (
      <main className="page narrow" role="alert">
        <h1>This page stopped working</h1>
        <p className="lead">Your report and the audit log are safe on the server. Reload to continue.</p>
        <button type="button" className="button" onClick={() => window.location.reload()}>
          Reload
        </button>
      </main>
    );
  }
}
