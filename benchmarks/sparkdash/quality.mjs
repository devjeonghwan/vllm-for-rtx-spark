import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdir, open } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { parseArgs } from "node:util";

const revision = "e8df8638ec00a2e003211947ef7148763a381396";
const categories = ["qa", "mmlu", "follow", "gsm8k"];
const perCategory = 8;
const { values } = parseArgs({ options: {
  checkout: { type: "string" }, "base-url": { type: "string" }, model: { type: "string" },
  output: { type: "string" }, execute: { type: "boolean" }, "draft-off": { type: "boolean" },
  items: { type: "string" }, "cache-salt": { type: "string" },
} });

async function run() {
  if (!values.checkout) throw new Error("--checkout must point to the pinned sparkDash repository");
  const checkout = resolve(values.checkout);
  const git = (...args) => execFileSync("git", ["-C", checkout, ...args], { encoding: "utf8" }).trim();
  if (git("rev-parse", "HEAD") !== revision || git("status", "--porcelain", "--untracked-files=no")) {
    throw new Error(`Use a clean sparkDash checkout at ${revision}`);
  }
  const load = (path) => import(pathToFileURL(join(checkout, path)).href);
  const { generateSuite, scoreItem, SCORING_VERSION, SUITE_VERSION, REQUEST_SEED } =
      await load("server/collectors/qualitySuite.js");
  const { qualityRowUnscored } = await load("src/shared/qualityBench.js");
  const manifest = categories.flatMap((category) => {
    const bank = generateSuite({ categories: [category] });
    // One midpoint from each equal-sized band, fixed before examining engine outputs.
    return Array.from({ length: perCategory }, (_, index) =>
      bank[Math.floor((index + 0.5) * bank.length / perCategory)]);
  });
  const ids = values.items?.split(",");
  const items = ids ? manifest.filter((item) => ids.includes(item.id)) : manifest;
  if (ids && (!ids.length || items.length !== ids.length)) throw new Error("--items must name distinct IDs from the compact suite");
  const sha = (value) => createHash("sha256").update(value).digest("hex");
  const report = {
    revision, suiteVersion: SUITE_VERSION, scoringVersion: SCORING_VERSION,
    requestSeed: REQUEST_SEED, categories, perCategory, itemIds: items.map((item) => item.id),
    manifestSha256: sha(JSON.stringify(manifest)), concurrency: 1, temperature: 0, topP: 1,
    draftOff: Boolean(values["draft-off"]),
  };
  if (ids) report.scope = "selected-item-retest";
  if (!values.execute) {
    console.log(JSON.stringify(report, null, 2));
    return;
  }
  if (!values.model || !values.output || !values["base-url"]) {
    throw new Error("--execute requires --base-url, --model and --output");
  }
  const url = new URL(values["base-url"]);
  if (!["http:", "https:"].includes(url.protocol) || url.username || url.password ||
      url.search || url.hash || !["/", "/v1", "/v1/"].includes(url.pathname)) {
    throw new Error("Provide an HTTP(S) endpoint origin, optionally ending in /v1");
  }
  const apiKey = process.env.SPARKDASH_API_KEY;
  const endpoint = url.origin;
  const response = await fetch(endpoint + "/v1/models", { signal: AbortSignal.timeout(10000),
    headers: apiKey ? { Authorization: `Bearer ${apiKey}` } : {} });
  if (!response.ok || !(await response.json()).data?.some((entry) => entry.id === values.model)) {
    throw new Error(`Model ${values.model} was not advertised at ${endpoint}`);
  }
  const { applyThinkingFlags, runStreamingRequest, closeLlmStreamAgent } =
      await load("server/collectors/LlmStreaming.js");
  const path = resolve(values.output);
  await mkdir(dirname(path), { recursive: true });
  const file = await open(path, "wx");
  Object.assign(report, { endpoint, model: values.model, startedAt: new Date().toISOString(), rows: [] });
  try {
    for (const item of items) {
      const body = { model: values.model, messages: [{ role: "user", content: item.prompt }],
        max_tokens: item.maxTokens, temperature: 0, top_p: 1, seed: REQUEST_SEED,
        stream: true, stream_options: { include_usage: true } };
      if (values["cache-salt"] !== undefined) body.cache_salt = values["cache-salt"];
      applyThinkingFlags(body, values.model, item.thinking);
      if (values["draft-off"]) body.draft = false;
      const result = await runStreamingRequest(endpoint + "/v1/chat/completions", body,
        AbortSignal.timeout(120000 + item.maxTokens * 150),
        { collectContent: true, debug: true, thinking: item.thinking, apiKey });
      const score = scoreItem(item, result.answer);
      const row = { id: item.id, category: item.category, thinking: item.thinking, request: body,
        expected: item.expected ?? item.accept ?? item.rules, answer: result.answer,
        reasoning: result.reasoning, answerSha256: sha(result.answer), score,
        completionId: result.completionId, finishReason: result.finishReason, usage: result.usage, elapsedMs: result.totalMs,
        ttftMs: result.ttftMs, decodeTps: result.decodeTps, error: result.error };
      row.excluded = qualityRowUnscored({ ...row, ok: score.ok, disputed: item.disputed });
      report.rows.push(row);
      if (row.error || !["stop", "length"].includes(row.finishReason) || !(row.usage?.completionTokens > 0)) {
        throw new Error(`${item.id}: ${row.error || "Incomplete stream or token usage"}`);
      }
      console.log(`${item.id} ${row.excluded || (score.ok ? "pass" : "fail")} ${row.usage.completionTokens} tokens`);
    }
    report.passed = report.rows.filter((r) => !r.excluded && r.score.ok).length;
    report.scored = report.rows.filter((r) => !r.excluded).length;
    report.status = "completed";
    console.log(`${report.passed}/${report.scored} scored, ${report.rows.length} attempted`);
  } catch (error) {
    report.status = "failed";
    report.error = error.message;
    throw error;
  } finally {
    report.finishedAt = new Date().toISOString();
    try {
      await file.writeFile(JSON.stringify(report, null, 2) + "\n");
    } finally {
      await file.close();
      await closeLlmStreamAgent();
    }
  }
}

run().catch((error) => { console.error(error.message); process.exitCode = 1; });
