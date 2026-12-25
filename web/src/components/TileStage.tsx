import { useEffect, useMemo, useState } from "react";
import { image, message, useApi } from "../api";
import { count } from "../format";
import type { DamageClass, EvidenceDetail, TileSummary } from "../types";
import { Problem, Refs, Skeleton } from "./ui";

export const DAMAGE: { key: DamageClass; label: string }[] = [
  { key: "no_damage", label: "No visible damage" },
  { key: "minor", label: "Minor" },
  { key: "major", label: "Major" },
  { key: "destroyed", label: "Destroyed" },
];

function usePair(incident: string, tile: string) {
  const [state, setState] = useState<{ tile: string; urls?: [string, string]; error?: string }>({ tile });
  useEffect(() => {
    let live = true;
    const urls: string[] = [];
    Promise.all(["pre", "post"].map((when) => image(`/incidents/${incident}/tiles/${tile}/${when}`)))
      .then((pair) => {
        urls.push(...pair);
        if (live) setState({ tile, urls: [pair[0]!, pair[1]!] });
        else urls.forEach(URL.revokeObjectURL);
      })
      .catch((e: unknown) => live && setState({ tile, error: message(e) }));
    return () => {
      live = false;
      urls.forEach(URL.revokeObjectURL);
    };
  }, [incident, tile]);
  return state.tile === tile ? state : { tile };
}

/** Before and after images with every graded building, for incidents that have sub-metre imagery. */
interface Props {
  incident: string;
  run: string;
  tiles: TileSummary[];
  graded: boolean;
  onEvidence: (id: string) => void;
}

export function TileStage({ incident, run, tiles, graded, onEvidence }: Props) {
  const ordered = useMemo(
    () => (graded ? [...tiles].sort((a, b) => b.counts.major[0] + b.counts.destroyed[0] - a.counts.major[0] - a.counts.destroyed[0]) : tiles),
    [tiles, graded],
  );
  const [id, setId] = useState(ordered[0]!.id);
  const [cut, setCut] = useState(50);
  const [marks, setMarks] = useState(true);
  const tile = tiles.find((t) => t.id === id)!;
  const pair = usePair(incident, id);
  const evidence = useApi<EvidenceDetail>(`/runs/${run}/evidence/${tile.evidence}`);
  const buildings = (evidence.data?.item.payload?.buildings ?? []) as [number, number, number, number][];
  return (
    <section className="stage tiles" aria-label="Damage images">
      <nav className="tile-list" aria-label={graded ? "Image tiles, most severe first" : "Image tiles"}>
        {ordered.map((t) => (
          <button key={t.id} type="button" aria-pressed={t.id === id} onClick={() => setId(t.id)}>
            <strong>Tile {t.id.slice(1)}</strong>
            <span>{graded ? `${count(t.counts.major[0] + t.counts.destroyed[0])} severe` : `${t.buildings} buildings`}</span>
            {graded && (
              <span className="stack" aria-hidden="true">
                {DAMAGE.map((d) => (
                  <i key={d.key} className={`dmg ${d.key}`} style={{ flexGrow: t.counts[d.key][0] }} />
                ))}
              </span>
            )}
          </button>
        ))}
      </nav>
      <div className="viewer">
        <div className="frame">
          {pair.error && <Problem>{pair.error}</Problem>}
          {!pair.urls && !pair.error && <Skeleton lines={6} />}
          {pair.urls && (
            <>
              <img src={pair.urls[1]} alt={`Tile ${id.slice(1)} after the flood`} />
              <img src={pair.urls[0]} alt={`Tile ${id.slice(1)} before the flood`} style={{ clipPath: `inset(0 ${100 - cut}% 0 0)` }} />
              <svg viewBox="0 0 1024 1024" aria-hidden="true">
                {marks &&
                  buildings.map(([row, col, cls, p]) => (
                    <circle key={`${row}-${col}`} cx={col} cy={row} r={13} className={`dmg-ring ${graded ? DAMAGE[cls]!.key : "ungraded"}`}>
                      <title>{graded ? `${DAMAGE[cls]!.label}, ${Math.round(p * 100)}% confidence` : "Mapped building, not graded"}</title>
                    </circle>
                  ))}
                <line x1={cut * 10.24} x2={cut * 10.24} y1={0} y2={1024} className="cut" />
              </svg>
              <span className="when before">Before</span>
              <span className="when after">After</span>
            </>
          )}
        </div>
        <div className="viewer-controls">
          <label className="slider">
            Before and after
            <input type="range" min={0} max={100} value={cut} onChange={(e) => setCut(Number(e.target.value))} />
          </label>
          <label>
            <input type="checkbox" checked={marks} onChange={(e) => setMarks(e.target.checked)} /> {graded ? "Show grades" : "Show buildings"}
          </label>
          <Refs ids={[tile.evidence]} onOpen={onEvidence} />
        </div>
        <p className="credit">Images: Maxar Open Data, from xBD, CC BY-NC-SA 4.0.</p>
        {graded ? (
          <table className="mini counts">
            <caption>
              {tile.buildings} buildings graded in tile {id.slice(1)}
            </caption>
            <thead>
              <tr>
                <th>Grade</th>
                <th>Best estimate</th>
                <th>90% range</th>
              </tr>
            </thead>
            <tbody>
              {DAMAGE.map((d) => {
                const [best, low, high] = tile.counts[d.key];
                return (
                  <tr key={d.key}>
                    <td>
                      <i className={`dmg ${d.key}`} /> {d.label}
                    </td>
                    <td>{count(best)}</td>
                    <td>
                      {count(low)} to {count(high)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        ) : (
          <p className="notice">
            <strong>Damage is not graded here.</strong> The model has not been shown to work on a flood like this one, and its ranges for severe
            damage cover more than half of the buildings. Compare the images yourself and send a survey team.
          </p>
        )}
      </div>
    </section>
  );
}
