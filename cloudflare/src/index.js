/**
 * BBB Game Boy Live Feed — Cloudflare Worker Edge Proxy
 *
 * Gives Nick a permanent HTTPS PWA URL (https://bbb-gameboy.nicolasdonatelli.workers.dev/live)
 * backed by a local cloudflared tunnel to 127.0.0.1:8766 on his laptop.
 *
 * Security:
 * - POST /_tunnel/register requires Bearer REGISTER_SECRET and strictly validates *.trycloudflare.com.
 * - All live routes (/, /live, /events, /api/*) require an HMAC-signed 30-day HttpOnly cookie
 *   unlocked via ACCESS_PIN (retro Game Boy keypad or one-tap ?pin=<PIN> magic link).
 * - Public PWA shell assets (/manifest.webmanifest, /sw.js, /icon-192.png, /icon-512.png) pass through
 *   so Android Chrome Add-to-Home-Screen works cleanly.
 */

const COOKIE_NAME = "bbb_gb_auth";
const COOKIE_MAX_AGE_S = 60 * 60 * 24 * 30; // 30 days
const ORIGIN_RE = /^https:\/\/[a-z0-9-]+\.trycloudflare\.com$/;
const PUBLIC_SHELL_PATHS = new Set([
  "/manifest.webmanifest",
  "/sw.js",
  "/icon-192.png",
  "/icon-512.png",
]);

function hex(buf) {
  return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

function timingSafeEqual(a, b) {
  if (typeof a !== "string" || typeof b !== "string" || a.length !== b.length) return false;
  let diff = 0;
  for (let i = 0; i < a.length; i++) {
    diff |= a.charCodeAt(i) ^ b.charCodeAt(i);
  }
  return diff === 0;
}

async function computeAuthToken(pin, secret) {
  const key = await crypto.subtle.importKey(
    "raw",
    new TextEncoder().encode(secret),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"],
  );
  const sig = await crypto.subtle.sign("HMAC", key, new TextEncoder().encode(`bbb-gb:${pin}`));
  return hex(sig);
}

function parseCookie(header, name) {
  if (!header) return null;
  for (const part of header.split(";")) {
    const idx = part.indexOf("=");
    if (idx === -1) continue;
    if (part.slice(0, idx).trim() === name) {
      return decodeURIComponent(part.slice(idx + 1).trim());
    }
  }
  return null;
}

function makeAuthCookie(token) {
  return `${COOKIE_NAME}=${token}; Path=/; Max-Age=${COOKIE_MAX_AGE_S}; HttpOnly; Secure; SameSite=Lax`;
}

function dmgPage(title, subtitle, bodyHtml, status = 200) {
  const html = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="theme-color" content="#306230">
<link rel="manifest" href="/manifest.webmanifest">
<link rel="icon" type="image/png" sizes="192x192" href="/icon-192.png">
<title>${title}</title>
<style>
  *{box-sizing:border-box}
  body{margin:0;min-height:100dvh;display:flex;align-items:center;justify-content:center;
    background:#141814;color:#9BBC0F;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;padding:16px}
  .shell{width:100%;max-width:380px;background:#1d221d;border:3px solid #545863;border-radius:16px 16px 36px 16px;padding:18px;box-shadow:0 12px 36px rgba(0,0,0,.6)}
  .lcd{background:#0F380F;border:3px solid #306230;border-radius:8px;padding:18px;text-align:center}
  h1{margin:0 0 6px;font-size:16px;letter-spacing:.1em;color:#9BBC0F}
  p{margin:0 0 14px;font-size:12px;color:#8BAC0F;line-height:1.45}
  input{width:100%;padding:12px;font-size:22px;letter-spacing:.35em;text-align:center;
    background:#142d14;color:#9BBC0F;border:2px solid #8BAC0F;border-radius:6px;font-family:inherit;outline:none}
  button{margin-top:12px;width:100%;padding:12px;font-size:13px;font-weight:700;letter-spacing:.12em;
    background:#9A2257;color:#fff;border:0;border-radius:8px;cursor:pointer;font-family:inherit}
  .err{margin-top:10px;font-size:12px;color:#ff8a80}
  .meta{margin-top:12px;font-size:11px;color:#5f7f5f}
</style>
</head>
<body>
  <div class="shell">
    <div class="lcd">
      <h1>${title}</h1>
      <p>${subtitle}</p>
      ${bodyHtml}
    </div>
  </div>
</body>
</html>`;
  return new Response(html, {
    status,
    headers: {
      "Content-Type": "text/html; charset=utf-8",
      "Cache-Control": "no-store",
    },
  });
}

async function isAuthorized(request, env) {
  if (!env.ACCESS_PIN || !env.REGISTER_SECRET) return false;
  const cookie = parseCookie(request.headers.get("Cookie"), COOKIE_NAME);
  if (!cookie) return false;
  const expected = await computeAuthToken(env.ACCESS_PIN, env.REGISTER_SECRET);
  return timingSafeEqual(cookie, expected);
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const path = url.pathname;

    // 1. Health endpoint (non-sensitive status only)
    if (path === "/_tunnel/health") {
      const raw = await env.BBB_TUNNEL_KV.get("origin");
      const meta = raw ? JSON.parse(raw) : null;
      return Response.json(
        {
          ok: true,
          connected: Boolean(meta && meta.origin),
          updated_at: meta ? meta.updated_at : null,
        },
        { headers: { "Cache-Control": "no-store" } },
      );
    }

    // 2. Laptop tunnel registration endpoint
    if (path === "/_tunnel/register") {
      if (request.method !== "POST") {
        return Response.json({ error: "method_not_allowed" }, { status: 405 });
      }
      const auth = request.headers.get("Authorization") || "";
      const token = auth.startsWith("Bearer ") ? auth.slice(7).trim() : "";
      if (!env.REGISTER_SECRET || !timingSafeEqual(token, env.REGISTER_SECRET)) {
        return Response.json({ error: "unauthorized" }, { status: 401 });
      }
      let body;
      try {
        body = await request.json();
      } catch {
        return Response.json({ error: "invalid_json" }, { status: 400 });
      }
      const origin = String(body.origin || "").replace(/\/+$/, "");
      if (!ORIGIN_RE.test(origin)) {
        return Response.json({ error: "invalid_origin" }, { status: 400 });
      }
      const record = { origin, updated_at: new Date().toISOString() };
      await env.BBB_TUNNEL_KV.put("origin", JSON.stringify(record));
      return Response.json({ ok: true, updated_at: record.updated_at });
    }

    // 3. One-tap magic link unlock (?pin=...) or POST /_unlock
    if (path === "/_unlock" && request.method === "POST") {
      const form = await request.formData();
      const pin = String(form.get("pin") || "").trim();
      if (env.ACCESS_PIN && timingSafeEqual(pin, env.ACCESS_PIN)) {
        const tok = await computeAuthToken(env.ACCESS_PIN, env.REGISTER_SECRET);
        return new Response(null, {
          status: 302,
          headers: {
            Location: "/live",
            "Set-Cookie": makeAuthCookie(tok),
            "Cache-Control": "no-store",
          },
        });
      }
      return dmgPage(
        "BBB-01 LOCKED",
        "Enter PIN to access live feed & emulator screen.",
        `<form method="POST" action="/_unlock">
          <input name="pin" type="password" inputmode="numeric" autocomplete="one-time-code" autofocus required placeholder="PIN">
          <button type="submit">UNLOCK</button>
          <div class="err">WRONG PIN — TRY AGAIN</div>
        </form>`,
        401,
      );
    }

    const queryPin = url.searchParams.get("pin");
    if (queryPin !== null && env.ACCESS_PIN && timingSafeEqual(queryPin.trim(), env.ACCESS_PIN)) {
      const tok = await computeAuthToken(env.ACCESS_PIN, env.REGISTER_SECRET);
      url.searchParams.delete("pin");
      const cleanPath = url.pathname === "/" ? "/live" : url.pathname + url.search;
      return new Response(null, {
        status: 302,
        headers: {
          Location: cleanPath,
          "Set-Cookie": makeAuthCookie(tok),
          "Cache-Control": "no-store",
        },
      });
    }

    // 4. Require auth cookie for everything except public PWA shell assets
    if (!PUBLIC_SHELL_PATHS.has(path)) {
      const authed = await isAuthorized(request, env);
      if (!authed) {
        if (path.startsWith("/api/") || path === "/events") {
          return Response.json({ error: "unauthorized" }, { status: 401 });
        }
        return dmgPage(
          "BBB-01 LOCKED",
          "Enter PIN to access live feed & emulator screen.",
          `<form method="POST" action="/_unlock">
            <input name="pin" type="password" inputmode="numeric" autocomplete="one-time-code" autofocus required placeholder="PIN">
            <button type="submit">UNLOCK</button>
          </form>`,
          401,
        );
      }
    }

    // 5. Resolve current laptop tunnel origin from KV
    const raw = await env.BBB_TUNNEL_KV.get("origin");
    const meta = raw ? JSON.parse(raw) : null;
    if (!meta || !meta.origin || !ORIGIN_RE.test(meta.origin)) {
      if (path.startsWith("/api/") || path === "/events") {
        return Response.json({ error: "tunnel_offline" }, { status: 503 });
      }
      return dmgPage(
        "BBB-01 OFFLINE",
        "Tunnel not registered yet. Start 'BBB Cloudflare Tunnel' on laptop.",
        `<button onclick="location.reload()">RETRY</button>`,
        503,
      );
    }

    // 6. Proxy transparently to local BBB Live Feed (including SSE /events and /api/screen.jpg)
    const upstreamUrl = `${meta.origin}${url.pathname}${url.search}`;
    const fwdHeaders = new Headers();
    for (const key of ["accept", "content-type", "last-event-id", "user-agent"]) {
      const val = request.headers.get(key);
      if (val) fwdHeaders.set(key, val);
    }

    let upstreamResp;
    try {
      upstreamResp = await fetch(upstreamUrl, {
        method: request.method,
        headers: fwdHeaders,
        body: request.method === "GET" || request.method === "HEAD" ? undefined : request.body,
        redirect: "manual",
      });
    } catch {
      if (path.startsWith("/api/") || path === "/events") {
        return Response.json({ error: "origin_unreachable" }, { status: 503 });
      }
      return dmgPage(
        "BBB-01 SLEEPING",
        "Laptop tunnel is unreachable right now.",
        `<button onclick="location.reload()">RETRY</button>
         <div class="meta">Last online: ${meta.updated_at}</div>`,
        503,
      );
    }

    // Handle dead/stale trycloudflare tunnel cleanly on HTML navigations
    if (
      (upstreamResp.status === 502 || upstreamResp.status === 530) &&
      !path.startsWith("/api/") &&
      path !== "/events" &&
      !PUBLIC_SHELL_PATHS.has(path)
    ) {
      return dmgPage(
        "BBB-01 RECONNECTING",
        "Origin tunnel restarted or laptop is sleeping. Tap retry in a few seconds.",
        `<button onclick="location.reload()">RETRY</button>
         <div class="meta">Last registered: ${meta.updated_at}</div>`,
        503,
      );
    }

    const outHeaders = new Headers(upstreamResp.headers);
    outHeaders.delete("set-cookie");
    if (path === "/events") {
      outHeaders.set("Cache-Control", "no-cache, no-transform");
      outHeaders.set("X-Accel-Buffering", "no");
    }
    return new Response(upstreamResp.body, {
      status: upstreamResp.status,
      statusText: upstreamResp.statusText,
      headers: outHeaders,
    });
  },
};
