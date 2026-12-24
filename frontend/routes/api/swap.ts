import { Handlers } from "$fresh/server.ts";
import { proxy } from "../../lib/backend.ts";
import { rateLimited } from "../../lib/rate_limit.ts";

export const handler: Handlers = {
  POST: (req, ctx) =>
    rateLimited(req, ctx.remoteAddr, "swap", 10) ?? proxy(req, "/swap"),
};
