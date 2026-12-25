import { X } from "lucide-react";
import { type ReactNode, useEffect, useRef } from "react";
import { amount, span } from "../format";
import { navigate } from "../router";
import type { Estimate } from "../types";

export function Link({ to, className, children, current }: { to: string; className?: string; children: ReactNode; current?: boolean }) {
  return (
    <a
      href={to}
      className={className}
      aria-current={current ? "page" : undefined}
      onClick={(e) => {
        if (e.metaKey || e.ctrlKey || e.shiftKey || e.button) return;
        e.preventDefault();
        navigate(to);
      }}
    >
      {children}
    </a>
  );
}

/** The range first, the best estimate as a tick inside it. */
export function Range({ estimate, max }: { estimate: Estimate; max: number }) {
  const s = span(estimate, max);
  const label = `Best estimate ${amount(estimate.value, estimate.unit)}, ${Math.round(estimate.level * 100)}% range ${amount(estimate.lower, estimate.unit)} to ${amount(estimate.upper, estimate.unit)}`;
  return (
    <div className="range" role="img" aria-label={label} title={`${label}. Square-root scale.`}>
      <span className="range-bar" style={{ left: `${s.left}%`, width: `${s.width}%` }} />
      <span className="range-tick" style={{ left: `${s.at}%` }} />
    </div>
  );
}

export function EvidenceRef({ id, onOpen }: { id: string; onOpen: (id: string) => void }) {
  return (
    <button type="button" className="ref" onClick={() => onOpen(id)} title={`Open evidence ${id}`}>
      {id}
    </button>
  );
}

export function Refs({ ids, onOpen }: { ids: string[]; onOpen: (id: string) => void }) {
  if (!ids.length) return null;
  return (
    <span className="refs">
      {ids.map((id) => (
        <EvidenceRef key={id} id={id} onOpen={onOpen} />
      ))}
    </span>
  );
}

export function Skeleton({ lines = 4 }: { lines?: number }) {
  return (
    <div className="skeleton" role="status" aria-label="Loading">
      {Array.from({ length: lines }, (_, i) => (
        <span key={i} style={{ width: `${92 - ((i * 17) % 40)}%` }} />
      ))}
    </div>
  );
}

export function Problem({ children, onRetry }: { children: ReactNode; onRetry?: () => void }) {
  return (
    <div className="problem" role="alert">
      <span>{children}</span>
      {onRetry && (
        <button type="button" className="button quiet" onClick={onRetry}>
          Try again
        </button>
      )}
    </div>
  );
}

/** A native dialog: focus is kept inside and Escape closes it. */
export function Dialog({ title, onClose, children, side = false }: { title: string; onClose: () => void; children: ReactNode; side?: boolean }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = ref.current;
    dialog?.showModal();
    return () => dialog?.close();
  }, []);
  return (
    <dialog
      ref={ref}
      className={side ? "dialog side" : "dialog"}
      aria-label={title}
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
      onMouseDown={(e) => e.target === ref.current && onClose()}
    >
      <div className="dialog-body">
        <header>
          <h2>{title}</h2>
          <button type="button" className="icon" onClick={onClose} aria-label="Close">
            <X size={18} />
          </button>
        </header>
        {children}
      </div>
    </dialog>
  );
}

const LEVEL_NOTE: Record<string, string> = {
  Green: "No threshold passed",
  Yellow: "Keep monitoring",
  Orange: "Response activated",
  Red: "Widespread flooding",
};

export function AlertLevel({ level }: { level: string }) {
  return (
    <span className={`alert-level ${level.toLowerCase()}`}>
      <strong>{level}</strong>
      <span>{LEVEL_NOTE[level]}</span>
    </span>
  );
}
