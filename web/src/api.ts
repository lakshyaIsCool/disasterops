import { useCallback, useEffect, useRef, useState } from "react";

const KEY = "disasterops.token";
export const SIGNED_OUT = "disasterops:signed-out";

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

export const token = {
  get: () => sessionStorage.getItem(KEY),
  set: (value: string) => sessionStorage.setItem(KEY, value),
  clear: () => sessionStorage.removeItem(KEY),
};

async function request(path: string, method: string, body?: unknown): Promise<Response> {
  const headers: Record<string, string> = { Authorization: `Bearer ${token.get() ?? ""}` };
  if (body !== undefined) headers["Content-Type"] = "application/json";
  let response: Response;
  try {
    response = await fetch(`/api${path}`, { method, headers, body: body === undefined ? undefined : JSON.stringify(body) });
  } catch {
    throw new ApiError("The server cannot be reached. Check that it is running.", 0);
  }
  if (!response.ok) {
    if (response.status === 401) {
      token.clear();
      window.dispatchEvent(new Event(SIGNED_OUT));
    }
    const detail = await response.json().then(
      (d: { detail?: string }) => d.detail,
      () => undefined,
    );
    throw new ApiError(detail ?? `The server answered with an error (${response.status}).`, response.status);
  }
  return response;
}

export async function api<T>(path: string, method = "GET", body?: unknown): Promise<T> {
  return (await request(path, method, body)).json() as Promise<T>;
}

/** Images need the access token too, so they are fetched and shown from memory. */
export async function image(path: string): Promise<string> {
  return URL.createObjectURL(await (await request(path, "GET")).blob());
}

export const message = (error: unknown): string => (error instanceof Error ? error.message : "Something went wrong.");

export interface Loaded<T> {
  data: T | null;
  error: string | null;
  reload: () => Promise<void>;
  set: (value: T) => void;
}

/** Load a path and reload it when the path changes. Late answers for an old path are dropped. */
export function useApi<T>(path: string | null): Loaded<T> {
  const [state, setState] = useState<{ path: string | null; data: T | null; error: string | null }>({
    path: null,
    data: null,
    error: null,
  });
  const latest = useRef(path);
  latest.current = path;
  const reload = useCallback(async () => {
    if (!path) return;
    try {
      const data = await api<T>(path);
      if (latest.current === path) setState({ path, data, error: null });
    } catch (error) {
      if (latest.current === path) setState((s) => ({ path, data: s.path === path ? s.data : null, error: message(error) }));
    }
  }, [path]);
  useEffect(() => void reload(), [reload]);
  const set = useCallback((data: T) => setState({ path: latest.current, data, error: null }), []);
  const current = state.path === path;
  return { data: current ? state.data : null, error: current ? state.error : null, reload, set };
}
