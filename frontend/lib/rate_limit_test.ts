import { assertEquals } from "$std/assert/mod.ts";
import { rateLimited } from "./rate_limit.ts";

const addr: Deno.NetAddr = { transport: "tcp", hostname: "10.0.0.1", port: 1 };

function request(ip?: string) {
  return new Request("http://localhost/api/swap", {
    method: "POST",
    headers: ip ? { "cf-connecting-ip": ip } : {},
  });
}

Deno.test("limits each visitor and action separately, then resets", () => {
  const hit = (ip: string | undefined, action: string, now: number) =>
    rateLimited(request(ip), addr, action, 2, now)?.status ?? 200;

  assertEquals([1, 2, 3].map(() => hit("1.1.1.1", "swap", 0)), [200, 200, 429]);
  assertEquals(hit("2.2.2.2", "swap", 0), 200);
  assertEquals(hit("1.1.1.1", "detect", 0), 200);
  assertEquals(hit(undefined, "swap", 0), 200);
  assertEquals(hit("1.1.1.1", "swap", 60_000), 200);
});
