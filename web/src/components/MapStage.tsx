import { X } from "lucide-react";
import { lazy, Suspense, useState } from "react";
import { useApi } from "../api";
import { percent } from "../format";
import type { Basemap, Estimate, Layers, PlanOption, Triple } from "../types";
import type { Selection, Shown } from "./FloodMap";
import { Problem, Range, Refs, Skeleton } from "./ui";

const FloodMap = lazy(() => import("./FloodMap"));

const TOGGLES: { key: keyof Shown; label: string }[] = [
  { key: "water", label: "Water" },
  { key: "roads", label: "Roads" },
  { key: "plan", label: "Shelter plan" },
  { key: "reports", label: "Public reports" },
];

const estimate = ([lower, value, upper]: Triple, unit: string): Estimate => ({ lower, value, upper, unit, level: 0.9, method: "" });

interface Props {
  incident: string;
  layers: Layers;
  option: PlanOption | null;
  decided: boolean;
  selection: Selection | null;
  onSelect: (s: Selection | null) => void;
  onEvidence: (id: string) => void;
  theme: string;
}

export function MapStage(props: Props) {
  const { incident, layers, option, decided, selection, onSelect, onEvidence, theme } = props;
  const base = useApi<Basemap>(`/incidents/${incident}/basemap`);
  const [shown, setShown] = useState<Shown>({ water: true, roads: true, plan: true, reports: false });
  if (base.error) return <Problem onRetry={() => void base.reload()}>{base.error}</Problem>;
  const loading = (
    <div className="map-loading">
      <Skeleton lines={3} />
    </div>
  );
  return (
    <section className="stage" aria-label="Map">
      {base.data ? (
        <Suspense fallback={loading}>
          <FloodMap {...{ layers, option, decided, shown, selection, onSelect, theme }} base={base.data} />
        </Suspense>
      ) : (
        loading
      )}
      <fieldset className="toggles">
        <legend className="hidden">Map layers</legend>
        {TOGGLES.map((t) => (
          <label key={t.key}>
            <input type="checkbox" checked={shown[t.key]} onChange={(e) => setShown({ ...shown, [t.key]: e.target.checked })} />
            {t.label}
          </label>
        ))}
      </fieldset>
      {selection ? (
        <Card {...{ layers, option, selection, onEvidence }} onClose={() => onSelect(null)} />
      ) : (
        <Legend hasPlan={Boolean(option)} decided={decided} />
      )}
      <p className="credit">
        ©{" "}
        <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noreferrer">
          OpenStreetMap
        </a>{" "}
        contributors. Contains modified Copernicus Sentinel data 2017.
      </p>
    </section>
  );
}

function Legend({ hasPlan, decided }: { hasPlan: boolean; decided: boolean }) {
  return (
    // On a small screen the open legend would cover half the map, so it starts closed there.
    <details className="map-card legend" open={window.matchMedia("(min-width: 1181px)").matches}>
      <summary>Floodwater on the radar image</summary>
      <ul>
        <li>
          <i className="swatch inner" /> Almost certain
        </li>
        <li>
          <i className="swatch best" /> Best estimate
        </li>
        <li>
          <i className="swatch outer" /> Possible
        </li>
        <li>
          <i className="swatch permanent" /> Permanent water
        </li>
        <li>
          <i className="swatch flooded" /> Road under water
        </li>
        {hasPlan && (
          <li>
            <i className="swatch route" /> {decided ? "Approved route" : "Proposed route"}
          </li>
        )}
      </ul>
      <p className="hint">Select a sector or marker for details.</p>
    </details>
  );
}

function Card({ layers, option, selection, onEvidence, onClose }: Pick<Props, "layers" | "option" | "onEvidence"> & { selection: Selection; onClose: () => void }) {
  let title = "";
  let body = null;
  if (selection.kind === "sector") {
    const s = layers.sectors.find((x) => x.id === selection.id);
    if (!s) return null;
    title = s.name;
    const biggest = (key: "km2" | "people") => Math.max(...layers.sectors.map((x) => x[key]?.[2] ?? 0));
    body = (
      <>
        {s.km2 && <Figure label="Floodwater" e={estimate(s.km2, "km2")} max={biggest("km2")} unit="km²" />}
        {s.people && <Figure label="People in the water area" e={estimate(s.people, "people")} max={biggest("people")} />}
        <Refs ids={s.evidence ?? []} onOpen={onEvidence} />
      </>
    );
  } else if (selection.kind === "site") {
    const s = option?.sites.find((x) => x.id === selection.id);
    if (!s) return null;
    title = s.name;
    body = (
      <>
        <p>
          {s.people} of {s.capacity} places used. Capacity is a planning figure until a team confirms it.
        </p>
        <table className="mini">
          <thead>
            <tr>
              <th>From</th>
              <th>People</th>
              <th>Trip</th>
              <th>Open</th>
            </tr>
          </thead>
          <tbody>
            {s.routes.map((r) => (
              <tr key={r.sector + r.choice}>
                <td>{r.name}</td>
                <td>{r.people}</td>
                <td>{Math.round(r.minutes)} min</td>
                <td>{percent(r.reliability)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </>
    );
  } else if (selection.kind === "gauge") {
    const g = layers.gauges?.find((x) => x.id === selection.id);
    if (!g) return null;
    title = `${g.river} near ${g.place}`;
    body = (
      <>
        <p>
          Latest modelled flow {Math.round(g.latest)} m³/s and {g.trend}. Its 2-year flood level is {Math.round(g.levels["2"] ?? 0)} m³/s.
        </p>
        <Refs ids={g.evidence} onOpen={onEvidence} />
      </>
    );
  } else {
    const p = layers.places?.find((x) => x.name === selection.id);
    if (!p) return null;
    title = p.name;
    body = (
      <p>
        Named in {p.posts} public posts that report needs. {p.covered ? "A radar sector covers it." : "No radar sector covers it."}
      </p>
    );
  }
  return (
    <div className="map-card" role="region" aria-label={title}>
      <header>
        <h3>{title}</h3>
        <button type="button" className="icon" onClick={onClose} aria-label="Close details">
          <X size={16} />
        </button>
      </header>
      {body}
    </div>
  );
}

function Figure({ label, e, max, unit = "" }: { label: string; e: Estimate; max: number; unit?: string }) {
  const show = (v: number) => (e.unit === "km2" ? v.toFixed(1) : Math.round(v).toLocaleString("en-GB"));
  return (
    <div className="figure">
      <div>
        <span>{label}</span>
        <strong>
          {show(e.lower)} to {show(e.upper)} {unit}
        </strong>
      </div>
      <Range estimate={e} max={max} />
      <small>
        Best estimate {show(e.value)} {unit}
      </small>
    </div>
  );
}
