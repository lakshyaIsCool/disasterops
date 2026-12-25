import maplibregl, { type GeoJSONSource, type ImageSource, type Map as MapLibre } from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";
import type * as GeoJSON from "geojson";
import { useEffect, useMemo, useRef, useState } from "react";
import type { Basemap, Layers, PlanOption } from "../types";

export interface Selection {
  kind: "sector" | "site" | "gauge" | "place";
  id: string;
}

export interface Shown {
  water: boolean;
  roads: boolean;
  plan: boolean;
  reports: boolean;
}

type Feature = GeoJSON.Feature<GeoJSON.Geometry, Record<string, unknown>>;
const collection = (features: Feature[]): GeoJSON.FeatureCollection => ({ type: "FeatureCollection", features });
const line = (coordinates: [number, number][], properties: Record<string, unknown> = {}): Feature => ({
  type: "Feature",
  properties,
  geometry: { type: "LineString", coordinates },
});

const css = (name: string) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

/** Paint values come from the stylesheet, so the map follows the light and dark themes. */
function paint(map: MapLibre): void {
  map.setPaintProperty("sea", "background-color", css("--map-sea"));
  map.setPaintProperty("land", "fill-color", css("--map-land"));
  map.setPaintProperty("coast", "line-color", css("--map-coast"));
  map.setPaintProperty("beyond", "fill-color", css("--map-beyond"));
  map.setPaintProperty("beyond", "fill-outline-color", css("--map-coast"));
  map.setPaintProperty("rivers", "line-color", css("--map-river"));
  map.setPaintProperty("roads", "line-color", css("--map-road"));
  map.setPaintProperty("roads-flooded", "line-color", css("--flooded-road"));
  map.setPaintProperty("sectors", "line-color", css("--map-sector"));
  map.setPaintProperty("sector-selected", "line-color", css("--ink"));
  map.setPaintProperty("routes-casing", "line-color", css("--map-land"));
  map.setPaintProperty("routes", "line-color", css("--plan"));
}

/** The server marks each kind of water with its own opacity. Its colour comes from the theme. */
const WATER: Record<number, [variable: string, opacity: number]> = {
  120: ["--water-outer", 0.6],
  180: ["--water-best", 0.8],
  215: ["--water-inner", 0.92],
  150: ["--water-permanent", 0.6],
};

async function tint(url: string): Promise<string> {
  const image = new Image();
  image.src = url;
  await image.decode();
  const canvas = document.createElement("canvas");
  canvas.width = image.width;
  canvas.height = image.height;
  const context = canvas.getContext("2d")!;
  context.drawImage(image, 0, 0);
  const pixels = context.getImageData(0, 0, canvas.width, canvas.height);
  const colours = Object.fromEntries(
    Object.entries(WATER).map(([key, [variable, opacity]]) => {
      const hex = css(variable).slice(1);
      return [key, [0, 2, 4].map((i) => parseInt(hex.slice(i, i + 2), 16)).concat(Math.round(opacity * 255))];
    }),
  );
  for (let i = 0; i < pixels.data.length; i += 4) {
    const colour = colours[pixels.data[i + 3]!];
    if (colour) pixels.data.set(colour, i);
  }
  context.putImageData(pixels, 0, 0);
  return canvas.toDataURL();
}

function build(map: MapLibre, base: Basemap, layers: Layers): void {
  const empty = collection([]);
  map.addSource("land", {
    type: "geojson",
    data: collection(
      base.land.map((ring) => ({ type: "Feature", properties: {}, geometry: { type: "Polygon", coordinates: [ring] } })),
    ),
  });
  map.addSource("rivers", { type: "geojson", data: collection(base.rivers.map((r) => line(r))) });
  map.addSource("roads", { type: "geojson", data: collection((layers.roads ?? []).map((r) => line(r.p, { k: r.k, f: r.f }))) });
  map.addSource("routes", { type: "geojson", data: empty });
  map.addSource("sectors", {
    type: "geojson",
    data: collection(
      layers.sectors.flatMap((s): Feature[] => {
        if (!s.bounds) return [];
        const [w, south, e, n] = s.bounds;
        const ring = [[w, south], [e, south], [e, n], [w, n], [w, south]];
        return [{ type: "Feature", properties: { id: s.id }, geometry: { type: "Polygon", coordinates: [ring] } }];
      }),
    ),
  });
  // Land that touches an edge was cut off there. Where none does, the sea goes on past the edge.
  const world = [-180, -85, 180, 85];
  const cut = (edge: number, axis: 0 | 1) => base.land.some((ring) => ring.some((p) => Math.abs(p[axis] - edge) < 0.002));
  const [west, bottom, east, top] = world.map((far, i) => (base.bounds && cut(base.bounds[i]!, (i % 2) as 0 | 1) ? base.bounds[i]! : far)) as [number, number, number, number];
  const outside = [[-180, -85], [180, -85], [180, 85], [-180, 85], [-180, -85]];
  const frame = [[west, bottom], [west, top], [east, top], [east, bottom], [west, bottom]];
  map.addSource("beyond", {
    type: "geojson",
    data: collection([{ type: "Feature", properties: {}, geometry: { type: "Polygon", coordinates: [outside, frame] } }]),
  });
  map.addLayer({ id: "sea", type: "background" });
  map.addLayer({ id: "land", type: "fill", source: "land" });
  map.addLayer({ id: "coast", type: "line", source: "land", paint: { "line-width": 1 } });
  map.addLayer({ id: "rivers", type: "line", source: "rivers", paint: { "line-width": ["interpolate", ["linear"], ["zoom"], 8, 0.7, 13, 2.4] } });
  map.addLayer({ id: "beyond", type: "fill", source: "beyond" });
  map.addLayer({ id: "sector-hit", type: "fill", source: "sectors", paint: { "fill-opacity": 0 } });
  map.addLayer({
    id: "roads",
    type: "line",
    source: "roads",
    filter: ["!", ["get", "f"]],
    layout: { "line-cap": "round" },
    paint: {
      "line-width": ["interpolate", ["linear"], ["zoom"], 8, ["case", ["==", ["get", "k"], "secondary"], 0.4, 0.8], 13, ["case", ["==", ["get", "k"], "secondary"], 1.6, 3]],
    },
  });
  for (const s of layers.sectors) {
    if (!s.mask || !s.bounds) continue;
    const [w, south, e, n] = s.bounds;
    map.addSource(`mask-${s.id}`, { type: "image", url: s.mask, coordinates: [[w, n], [e, n], [e, south], [w, south]] });
    // MapLibre 5 draws power-of-two images as solid black with "nearest" resampling, so keep the default.
    map.addLayer({ id: `mask-${s.id}`, type: "raster", source: `mask-${s.id}` });
  }
  map.addLayer({
    id: "roads-flooded",
    type: "line",
    source: "roads",
    filter: ["get", "f"],
    paint: { "line-width": ["interpolate", ["linear"], ["zoom"], 8, 1.4, 13, 4], "line-dasharray": [1.4, 0.9] },
  });
  map.addLayer({ id: "sectors", type: "line", source: "sectors", paint: { "line-width": 1 } });
  map.addLayer({ id: "sector-selected", type: "line", source: "sectors", filter: ["==", ["get", "id"], ""], paint: { "line-width": 2.5 } });
  map.addLayer({ id: "routes-casing", type: "line", source: "routes", layout: { "line-cap": "round", "line-join": "round" }, paint: { "line-width": 5 } });
  map.addLayer({
    id: "routes",
    type: "line",
    source: "routes",
    layout: { "line-cap": "round", "line-join": "round" },
    paint: { "line-width": ["interpolate", ["linear"], ["get", "people"], 0, 1.8, 300, 4] },
  });
  paint(map);
}

function marker(className: string, label: string, text: string, onClick?: () => void): HTMLElement {
  const element = document.createElement(onClick ? "button" : "span");
  element.className = `marker ${className}`;
  element.title = label;
  if (onClick) {
    element.setAttribute("aria-label", label);
    element.addEventListener("click", (e) => {
      e.stopPropagation();
      onClick();
    });
  }
  const inner = document.createElement("span");
  inner.textContent = text;
  element.append(inner);
  return element;
}

interface Props {
  base: Basemap;
  layers: Layers;
  option: PlanOption | null;
  decided: boolean;
  shown: Shown;
  selection: Selection | null;
  onSelect: (selection: Selection | null) => void;
  theme: string;
}

export default function FloodMap({ base, layers, option, decided, shown, selection, onSelect, theme }: Props) {
  const holder = useRef<HTMLDivElement>(null);
  const map = useRef<MapLibre | null>(null);
  // The map whose layers exist. After a rebuild it is the old map until the new one has loaded.
  const [loaded, setLoaded] = useState<MapLibre | null>(null);
  const usable = () => (loaded && loaded === map.current ? loaded : null);
  const select = useRef(onSelect);
  select.current = onSelect;

  useEffect(() => {
    if (!holder.current || !layers.bounds) return;
    const [w, s, e, n] = layers.bounds;
    // The layer switches cover the top and the legend the lower left, so the area must fit between them.
    const height = (part: string) => holder.current!.closest(".stage")?.querySelector<HTMLElement>(part)?.offsetHeight ?? 0;
    const most = holder.current.clientHeight * 0.36;
    const room = Math.max(e - w, n - s) * 0.8;
    const instance = new maplibregl.Map({
      container: holder.current,
      style: { version: 8, sources: {}, layers: [] },
      bounds: [w, s, e, n],
      fitBoundsOptions: { padding: { top: Math.min(height(".toggles") + 32, most), left: 36, right: 36, bottom: Math.min(height(".legend") + 48, most) } },
      maxBounds: [w - room, s - room, e + room, n + room],
      attributionControl: false,
      dragRotate: false,
      pitchWithRotate: false,
      maxZoom: 16,
    });
    instance.touchZoomRotate.disableRotation();
    instance.addControl(new maplibregl.NavigationControl({ showCompass: false }), "top-right");
    instance.addControl(new maplibregl.ScaleControl({ maxWidth: 110 }), "bottom-right");
    const zoomed = () => holder.current?.classList.toggle("near", instance.getZoom() > 9.6);
    instance.on("zoom", zoomed);
    instance.on("load", () => {
      build(instance, base, layers);
      for (const t of base.towns) {
        new maplibregl.Marker({ element: marker(t.city ? "town city" : "town", t.name, t.name), anchor: "top", offset: [0, 9] })
          .setLngLat([t.lon, t.lat])
          .addTo(instance);
      }
      zoomed();
      setLoaded(instance);
    });
    instance.on("click", (event) => {
      const [hit] = instance.queryRenderedFeatures(event.point, { layers: ["sector-hit"] });
      select.current(hit ? { kind: "sector", id: String(hit.properties.id) } : null);
    });
    instance.on("mousemove", "sector-hit", () => (instance.getCanvas().style.cursor = "pointer"));
    instance.on("mouseleave", "sector-hit", () => (instance.getCanvas().style.cursor = ""));
    map.current = instance;
    return () => {
      map.current = null;
      instance.remove();
    };
  }, [base, layers]);

  useEffect(() => {
    const target = usable();
    if (target) paint(target);
  }, [loaded, theme, decided]);

  useEffect(() => {
    if (!usable()) return;
    let current = true;
    for (const s of layers.sectors) {
      if (!s.mask || !s.bounds) continue;
      void tint(s.mask).then((url) => {
        if (current) map.current?.getSource<ImageSource>(`mask-${s.id}`)?.updateImage({ url });
      });
    }
    return () => {
      current = false;
    };
  }, [loaded, theme, layers]);

  useEffect(() => {
    const target = usable();
    if (!target) return;
    const set = (id: string, on: boolean) => target.setLayoutProperty(id, "visibility", on ? "visible" : "none");
    layers.sectors.forEach((s) => s.mask && s.bounds && set(`mask-${s.id}`, shown.water));
    ["roads", "roads-flooded"].forEach((id) => set(id, shown.roads));
    ["routes", "routes-casing"].forEach((id) => set(id, shown.plan));
  }, [loaded, shown, layers]);

  const routes = useMemo(
    () => collection((option?.sites ?? []).flatMap((s) => s.routes.map((r) => line(r.path, { people: r.people })))),
    [option],
  );
  useEffect(() => {
    usable()?.getSource<GeoJSONSource>("routes")?.setData(routes);
  }, [loaded, routes]);

  useEffect(() => {
    const target = usable();
    if (!target) return;
    const added: maplibregl.Marker[] = [];
    const place = (element: HTMLElement, lon: number, lat: number) =>
      added.push(new maplibregl.Marker({ element }).setLngLat([lon, lat]).addTo(target));
    if (shown.plan) {
      for (const s of option?.sites ?? []) {
        const label = `Shelter ${s.name}, ${s.people} of ${s.capacity} places used`;
        place(marker("site", label, String(s.people), () => select.current({ kind: "site", id: s.id })), s.lon, s.lat);
      }
    }
    for (const g of layers.gauge_points ?? []) {
      place(marker("gauge", `River reading, ${g.river}`, "", () => select.current({ kind: "gauge", id: g.id })), g.lon, g.lat);
    }
    if (shown.reports) {
      for (const p of layers.places ?? []) {
        const label = `${p.posts} public posts report needs near ${p.name}`;
        place(marker("report", label, String(p.posts), () => select.current({ kind: "place", id: p.name })), p.lon, p.lat);
      }
    }
    return () => added.forEach((m) => m.remove());
  }, [loaded, option, shown.plan, shown.reports, layers]);

  useEffect(() => {
    const target = usable();
    if (!target) return;
    const id = selection?.kind === "sector" ? selection.id : "";
    target.setFilter("sector-selected", ["==", ["get", "id"], id]);
    const sector = layers.sectors.find((s) => s.id === id);
    if (sector?.bounds && !target.getBounds().contains([(sector.bounds[0] + sector.bounds[2]) / 2, (sector.bounds[1] + sector.bounds[3]) / 2])) {
      target.fitBounds(sector.bounds, { padding: 80, maxZoom: 12 });
    }
  }, [loaded, selection, layers]);

  return <div ref={holder} className={`map${decided ? " decided" : ""}`} aria-label="Flood map" />;
}
