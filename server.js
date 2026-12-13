const http = require("node:http");
const { initializeApp } = require("firebase-admin/app");
const { getAuth } = require("firebase-admin/auth");

const port = Number(process.env.PORT || 8080);
const geminiApiKey = process.env.GEMINI_API_KEY;
const geminiModel = process.env.GEMINI_MODEL || "gemini-2.5-flash";
const firebaseProjectId = process.env.FIREBASE_PROJECT_ID || "tomato-farm-web";
const allowedOrigins = new Set(
  (process.env.ALLOWED_ORIGINS || "")
    .split(",")
    .map((origin) => origin.trim())
    .filter(Boolean)
);
const maxRequestsPerWindow = Number(process.env.MAX_REQUESTS_PER_WINDOW || 30);
const rateLimitWindowMs = Number(process.env.RATE_LIMIT_WINDOW_MS || 600000);
const requestLimitBytes = 64 * 1024;
const promptLimitChars = 4000;
const requestTimeoutMs = 55000;

if (!geminiApiKey) {
  throw new Error("GEMINI_API_KEY is required");
}
if (!allowedOrigins.size) {
  throw new Error("ALLOWED_ORIGINS is required");
}
if (!/^[A-Za-z0-9._-]+$/.test(geminiModel)) {
  throw new Error("GEMINI_MODEL contains invalid characters");
}
if (!Number.isInteger(port) || port < 1 || port > 65535) {
  throw new Error("PORT must be a valid TCP port");
}
if (!Number.isInteger(maxRequestsPerWindow) || maxRequestsPerWindow < 1) {
  throw new Error("MAX_REQUESTS_PER_WINDOW must be a positive integer");
}
if (!Number.isInteger(rateLimitWindowMs) || rateLimitWindowMs < 1000) {
  throw new Error("RATE_LIMIT_WINDOW_MS must be at least 1000");
}

initializeApp({ projectId: firebaseProjectId });
const auth = getAuth();
const requestCounts = new Map();

function jsonResponse(response, status, payload, origin) {
  response.writeHead(status, {
    "Content-Type": "application/json; charset=utf-8",
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    ...(origin ? { "Access-Control-Allow-Origin": origin } : {}),
    "Vary": "Origin",
  });
  response.end(JSON.stringify(payload));
}

function isAllowedOrigin(origin) {
  return Boolean(origin && allowedOrigins.has(origin));
}

function readJson(request) {
  return new Promise((resolve, reject) => {
    let body = "";
    let bytes = 0;
    request.setEncoding("utf8");
    request.on("data", (chunk) => {
      bytes += Buffer.byteLength(chunk);
      if (bytes > requestLimitBytes) {
        reject(Object.assign(new Error("Request body is too large"), { status: 413 }));
        request.destroy();
        return;
      }
      body += chunk;
    });
    request.on("end", () => {
      try {
        resolve(JSON.parse(body || "{}"));
      } catch {
        reject(Object.assign(new Error("Invalid JSON body"), { status: 400 }));
      }
    });
    request.on("error", reject);
  });
}

function bearerToken(request) {
  const header = request.headers.authorization;
  if (typeof header !== "string" || !header.startsWith("Bearer ")) {
    return null;
  }
  return header.slice(7).trim() || null;
}

function rateLimit(uid) {
  const now = Date.now();
  const entry = requestCounts.get(uid);
  if (!entry || now >= entry.resetAt) {
    requestCounts.set(uid, { count: 1, resetAt: now + rateLimitWindowMs });
    return true;
  }
  if (entry.count >= maxRequestsPerWindow) {
    return false;
  }
  entry.count += 1;
  return true;
}

function cleanRateLimits() {
  const now = Date.now();
  for (const [uid, entry] of requestCounts) {
    if (now >= entry.resetAt) requestCounts.delete(uid);
  }
}

function extractText(payload) {
  const parts = payload?.candidates?.[0]?.content?.parts;
  if (!Array.isArray(parts)) return "";
  return parts.map((part) => (typeof part?.text === "string" ? part.text : "")).join("");
}

async function callGemini(prompt) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), requestTimeoutMs);
  try {
    const response = await fetch(
      `https://generativelanguage.googleapis.com/v1beta/models/${geminiModel}:generateContent`,
      {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "x-goog-api-key": geminiApiKey,
        },
        body: JSON.stringify({
          contents: [{ role: "user", parts: [{ text: prompt }] }],
          generationConfig: {
            temperature: 0.2,
            maxOutputTokens: 4096,
          },
        }),
        signal: controller.signal,
      }
    );

    const payload = await response.json().catch(() => null);
    if (!response.ok) {
      const providerStatus = payload?.error?.status;
      const error = new Error("Gemini request failed");
      error.providerStatus = providerStatus;
      error.status = response.status;
      throw error;
    }

    const text = extractText(payload);
    if (!text.trim()) {
      throw new Error("Gemini returned an empty response");
    }
    return text;
  } finally {
    clearTimeout(timeout);
  }
}

const server = http.createServer(async (request, response) => {
  const origin = typeof request.headers.origin === "string" ? request.headers.origin : "";
  const allowedOrigin = isAllowedOrigin(origin) ? origin : "";
  const url = new URL(request.url, "http://localhost");

  if (request.method === "OPTIONS") {
    if (!allowedOrigin) {
      jsonResponse(response, 403, { code: "forbidden", error: "Origin is not allowed" });
      return;
    }
    response.writeHead(204, {
      "Access-Control-Allow-Origin": allowedOrigin,
      "Access-Control-Allow-Headers": "Authorization, Content-Type",
      "Access-Control-Allow-Methods": "POST, OPTIONS",
      "Access-Control-Max-Age": "86400",
      "Vary": "Origin",
    });
    response.end();
    return;
  }

  if (request.method === "GET" && url.pathname === "/healthz") {
    jsonResponse(response, 200, { ok: true });
    return;
  }

  if (request.method !== "POST" || url.pathname !== "/api/ask-ai") {
    jsonResponse(response, 404, { code: "not-found", error: "Not found" }, allowedOrigin);
    return;
  }

  if (!allowedOrigin) {
    jsonResponse(response, 403, { code: "forbidden", error: "Origin is not allowed" });
    return;
  }

  try {
    const token = bearerToken(request);
    if (!token) {
      jsonResponse(response, 401, { code: "unauthenticated", error: "Authentication required" }, allowedOrigin);
      return;
    }

    let decodedToken;
    try {
      decodedToken = await auth.verifyIdToken(token, true);
    } catch {
      jsonResponse(response, 401, { code: "unauthenticated", error: "Invalid authentication token" }, allowedOrigin);
      return;
    }

    if (!rateLimit(decodedToken.uid)) {
      jsonResponse(response, 429, { code: "resource-exhausted", error: "Too many requests" }, allowedOrigin);
      return;
    }

    const data = await readJson(request);
    const prompt = typeof data?.prompt === "string" ? data.prompt.trim() : "";
    if (!prompt || prompt.length > promptLimitChars) {
      jsonResponse(response, 400, {
        code: "invalid-argument",
        error: `Prompt must contain 1-${promptLimitChars} characters`,
      }, allowedOrigin);
      return;
    }

    const text = await callGemini(prompt);
    jsonResponse(response, 200, { text }, allowedOrigin);
  } catch (error) {
    const status = error?.status;
    if (status === 413) {
      jsonResponse(response, 413, { code: "invalid-argument", error: "Request body is too large" }, allowedOrigin);
      return;
    }
    if (status === 400) {
      jsonResponse(response, 400, { code: "invalid-argument", error: "Invalid request" }, allowedOrigin);
      return;
    }
    if (error?.name === "AbortError") {
      jsonResponse(response, 504, { code: "deadline-exceeded", error: "AI request timed out" }, allowedOrigin);
      return;
    }

    console.error("AI proxy request failed", {
      status,
      providerStatus: error?.providerStatus,
      name: error?.name,
    });
    const providerStatus = error?.providerStatus;
    if (status === 429 || providerStatus === "RESOURCE_EXHAUSTED") {
      jsonResponse(response, 429, { code: "resource-exhausted", error: "AI quota is exhausted" }, allowedOrigin);
      return;
    }
    if (status === 401 || status === 403) {
      jsonResponse(response, 502, { code: "failed-precondition", error: "AI provider rejected the server credentials" }, allowedOrigin);
      return;
    }
    jsonResponse(response, 502, { code: "unavailable", error: "AI service is unavailable" }, allowedOrigin);
  }
});

setInterval(cleanRateLimits, rateLimitWindowMs).unref();

server.listen(port, "0.0.0.0", () => {
  console.log(`Tomato AI proxy listening on port ${port}`);
});
