import { spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import process from "node:process";

function quoteConfigValue(value) {
  return `"${String(value)
    .replaceAll("\\", "\\\\")
    .replaceAll('"', '\\"')
    .replaceAll("\r", "\\r")
    .replaceAll("\n", "\\n")}"`;
}

function requestBody(init) {
  const body = init?.body;
  if (body == null) return "";
  if (typeof body === "string") return body;
  if (body instanceof Uint8Array) return Buffer.from(body).toString("utf8");
  throw new TypeError("curl fetch only supports string or byte request bodies");
}

export function buildCurlConfig(url, init, marker) {
  const headers = new Headers(init?.headers);
  headers.delete("content-length");
  const lines = [
    `url = ${quoteConfigValue(url)}`,
    `request = ${quoteConfigValue(init?.method ?? "GET")}`,
    "silent",
    "show-error",
    "location",
    "compressed",
    "ssl-no-revoke",
    "max-time = 300",
    "retry = 4",
    "retry-all-errors",
    "retry-delay = 2",
    "retry-max-time = 90",
    'proxy = ""',
  ];
  for (const [name, value] of headers.entries()) {
    if (/[\r\n]/.test(name) || /[\r\n]/.test(value)) {
      throw new TypeError("curl fetch headers must not contain newlines");
    }
    lines.push(`header = ${quoteConfigValue(`${name}: ${value}`)}`);
  }
  const body = requestBody(init);
  if (body) lines.push(`data = ${quoteConfigValue(body)}`);
  lines.push(
    `write-out = ${quoteConfigValue(
      `\n${marker}%{http_code}\n%{content_type}`,
    )}`,
  );
  return `${lines.join("\n")}\n`;
}

export function parseCurlOutput(output, marker) {
  const delimiter = Buffer.from(`\n${marker}`, "utf8");
  const offset = output.lastIndexOf(delimiter);
  if (offset < 0) throw new TypeError("curl response metadata is missing");
  const body = output.subarray(0, offset);
  const metadata = output
    .subarray(offset + delimiter.length)
    .toString("utf8")
    .split("\n");
  const status = Number(metadata[0]);
  if (!Number.isInteger(status) || status < 100 || status > 599) {
    throw new TypeError(`curl returned an invalid HTTP status: ${metadata[0]}`);
  }
  return {
    body,
    status,
    contentType: metadata[1] || "application/octet-stream",
  };
}

export async function curlFetch(url, init = {}) {
  const marker = `__TRANSFER_HUB_CURL_META_${randomUUID()}__`;
  const config = buildCurlConfig(String(url), init, marker);
  return await new Promise((resolve, reject) => {
    const child = spawn("curl.exe", ["--config", "-"], {
      windowsHide: true,
      stdio: ["pipe", "pipe", "pipe"],
    });
    const stdout = [];
    const stderr = [];
    let settled = false;
    const finish = (operation) => {
      if (settled) return;
      settled = true;
      init.signal?.removeEventListener("abort", abort);
      operation();
    };
    const abort = () => {
      child.kill();
      finish(() =>
        reject(new DOMException("The operation was aborted", "AbortError")),
      );
    };
    init.signal?.addEventListener("abort", abort, { once: true });
    child.stdout.on("data", (chunk) => stdout.push(Buffer.from(chunk)));
    child.stderr.on("data", (chunk) => stderr.push(Buffer.from(chunk)));
    child.on("error", (error) => finish(() => reject(error)));
    child.on("close", (code) => {
      finish(() => {
        if (code !== 0) {
          const detail = Buffer.concat(stderr)
            .toString("utf8")
            .replace(/\s+/g, " ")
            .trim()
            .slice(-1000);
          reject(
            new TypeError(
              `curl/Schannel transport failed with exit code ${code}: ${detail}`,
            ),
          );
          return;
        }
        try {
          const parsed = parseCurlOutput(Buffer.concat(stdout), marker);
          resolve(
            new Response(parsed.body, {
              status: parsed.status,
              headers: { "content-type": parsed.contentType },
            }),
          );
        } catch (error) {
          reject(error);
        }
      });
    });
    if (init.signal?.aborted) {
      abort();
      return;
    }
    child.stdin.end(config, "utf8");
  });
}

export function installCurlFetch() {
  globalThis.fetch = curlFetch;
}

if (process.argv.includes("--self-test")) {
  const marker = "__MARKER__";
  const config = buildCurlConfig(
    "https://example.test/v1/messages",
    {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-api-key": "not-a-real-secret",
      },
      body: '{"message":"hello"}',
    },
    marker,
  );
  if (
    !config.includes('request = "POST"') ||
    !config.includes("data = ") ||
    !config.includes("retry-all-errors")
  ) {
    throw new Error("curl config self-test failed");
  }
  const parsed = parseCurlOutput(
    Buffer.from(`event: done\n\n${marker}200\ntext/event-stream`, "utf8"),
    marker,
  );
  if (
    parsed.status !== 200 ||
    parsed.contentType !== "text/event-stream" ||
    parsed.body.toString("utf8") !== "event: done\n"
  ) {
    throw new Error("curl response parser self-test failed");
  }
  process.stdout.write(JSON.stringify({ ok: true }));
}
