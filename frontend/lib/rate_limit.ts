// Per-visitor request limits, kept in memory (one frontend process).

import { json } from "./backend.ts";

const WINDOW_MS = 60_000;

const windows = new Map<string, { start: number; count: number }>();

/**
 * Behind the Cloudflare Tunnel every connection comes from cloudflared, so the
 * visitor's address is in a header that Cloudflare sets itself. Someone
 * connecting directly could fake it, but only to dodge their own limit.
 */
function visitor(req: Request, remoteAddr: Deno.Addr): string {
  return req.headers.get("cf-connecting-ip") ??
    ("hostname" in remoteAddr ? remoteAddr.hostname : "local");
}

/** Count this request; returns a 429 response once over `max` per minute. */
export function rateLimited(
  req: Request,
  remoteAddr: Deno.Addr,
  action: string,
  max: number,
  now = Date.now(),
): Response | null {
  for (const [key, w] of windows) {
    if (now - w.start >= WINDOW_MS) windows.delete(key);
  }
  const key = `${action}:${visitor(req, remoteAddr)}`;
  const current = windows.get(key) ?? { start: now, count: 0 };
  windows.set(key, current);
  if (++current.count <= max) return null;

  const wait = Math.ceil((current.start + WINDOW_MS - now) / 1000);
  const res = json(
    { error: `Too many requests — try again in ${wait} seconds.` },
    429,
  );
  res.headers.set("Retry-After", String(wait));
  return res;
}
