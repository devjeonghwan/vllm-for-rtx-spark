import { execFileSync } from "node:child_process";
import { mkdir, mkdtemp, open, rm, rmdir } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { parseArgs } from "node:util";

// Last upstream revision on the date of the published Qwen measurement.
const revision = "e8df8638ec00a2e003211947ef7148763a381396";
const workloads = ["prose", "code"];
const { values } = parseArgs({
  options: {
    checkout: { type: "string" },
    "base-url": { type: "string", default: "http://127.0.0.1:8000" },
    model: { type: "string" },
    repeat: { type: "string", default: "1" },
    concurrency: { type: "string", default: "1,2,3,4,5" },
    output: { type: "string" },
    execute: { type: "boolean" },
  },
});

function verifyCheckout(checkout) {
  const git = (...args) => execFileSync("git", ["-C", checkout, ...args], { encoding: "utf8" }).trim();
  if (git("rev-parse", "HEAD") !== revision || git("status", "--porcelain", "--untracked-files=no")) {
    throw new Error(`Use a clean sparkDash checkout at ${revision}.`);
  }
}

function verifyJob(job) {
  if (job.status !== "completed" || job.results.length !== job.config.concurrencies.length) {
    throw new Error(job.error || `Incomplete sparkDash job: ${job.status}`);
  }
  for (const wave of job.results) {
    if (wave.error || wave.streamsOk !== wave.concurrency) {
      throw new Error(wave.streams.find((s) => s.error)?.error || wave.error || "Incomplete wave");
    }
    for (const s of wave.streams) {
      const label = `${job.config.promptType} ×${wave.concurrency}, stream ${s.index + 1}`;
      if (!(s.usage?.completionTokens > 0) || s.usage.completionTokens !== s.completionTokens) {
        throw new Error(`${label}: missing reliable server completion token count`);
      }
      if (s.completionTokens !== job.config.maxTokens) {
        throw new Error(`${label}: expected ${job.config.maxTokens} output tokens, got ${s.completionTokens}`);
      }
      if (!(s.decodeTps > 0) || !["length", "stop"].includes(s.http.finishReason)) {
        throw new Error(`${label}: incomplete stream or no measurable decode window`);
      }
      if (s.reasoningChunks || s.usage.reasoningTokens > 0) {
        throw new Error(`${label}: reasoning output observed with thinking disabled`);
      }
    }
  }
}

async function run() {
  const url = new URL(values["base-url"]);
  if (!["http:", "https:"].includes(url.protocol) || url.username || url.password ||
      url.search || url.hash || !["/", "/v1", "/v1/"].includes(url.pathname)) {
    throw new Error("Provide an HTTP(S) endpoint origin, optionally ending in /v1.");
  }
  const repeat = Number(values.repeat);
  if (!Number.isSafeInteger(repeat) || repeat < 1) throw new Error("--repeat must be a positive integer");
  const levels = values.concurrency.split(",").map(Number);
  if (!levels.every((n) => Number.isInteger(n) && n >= 1 && n <= 5)) {
    throw new Error("--concurrency must select levels from 1,2,3,4,5");
  }
  const concurrencies = [...new Set(levels)].sort((a, b) => a - b);
  const report = {
    revision, endpoint: url.origin, model: values.model ?? null,
    workloads, concurrencies, repeat, warmupMaxTokens: 32, maxTokens: 400,
    temperature: 0, topP: 1, topK: 20, thinking: false,
  };
  if (!values.execute) {
    console.log(JSON.stringify({ mode: "plan", ...report }, null, 2));
    return;
  }
  if (!values.checkout || !values.model) throw new Error("--execute requires --checkout and --model");
  const checkout = resolve(values.checkout);
  verifyCheckout(checkout);
  const apiKey = process.env.SPARKDASH_API_KEY;
  const headers = apiKey ? { Authorization: `Bearer ${apiKey}` } : {};
  const models = await fetch(`${url.origin}/v1/models`, { headers, signal: AbortSignal.timeout(10000) });
  if (!models.ok) throw new Error(`GET /v1/models returned HTTP ${models.status}`);
  if (!(await models.json()).data?.some((entry) => entry.id === values.model)) {
    throw new Error(`Model ${values.model} is not advertised by ${url.origin}/v1/models`);
  }

  const output = resolve(values.output ?? `benchmarks/results/sparkdash-${Date.now()}.json`);
  await mkdir(dirname(output), { recursive: true });
  const file = await open(output, "wx"); // Preserve existing measurements.
  const temp = await mkdtemp(join(tmpdir(), "sparkdash-bench-"));
  // The imported singleton loads and recovers its own history on construction.
  process.env.BENCH_ACTIVE_PATH = join(temp, "active.json");
  process.env.BENCH_HISTORY_PATH = join(temp, "history.json");
  report.startedAt = new Date().toISOString();
  report.jobs = [];
  let closeClient;
  try {
    const moduleUrl = (name) => pathToFileURL(join(checkout, "server", "collectors", name)).href;
    const { decodeBenchManager } = await import(moduleUrl("DecodeBench.js"));
    ({ closeLlmStreamAgent: closeClient } = await import(moduleUrl("LlmStreaming.js")));
    for (let iteration = 1; iteration <= repeat; iteration++) {
      for (const promptType of workloads) {
        console.log(`Running ${promptType}, iteration ${iteration}/${repeat} on ${url.origin}`);
        const finished = new Promise((done) => decodeBenchManager.setEventSink((_, job) => done(job)));
        const tls = url.protocol === "https:";
        decodeBenchManager.start({
          sparkId: "benchmark", lanIp: url.hostname, host: url.hostname,
          port: Number(url.port || (tls ? 443 : 80)), tls, modelId: values.model, apiKey,
          // At this revision this option selects top_k=20 on the wire.
          backend: "tensorfold", promptType, concurrencies, maxTokens: report.maxTokens,
          temperature: report.temperature, thinking: report.thinking, debug: true,
        });
        const { benchId } = await finished;
        const job = decodeBenchManager.getJob(benchId);
        report.jobs.push({ iteration, ...job });
        verifyJob(job);
      }
    }
    report.status = "completed";
  } catch (error) {
    report.status = "failed";
    report.error = error.message;
    throw error;
  } finally {
    report.finishedAt = new Date().toISOString();
    try {
      await file.writeFile(JSON.stringify(report, null, 2) + "\n");
      console.log(`Results: ${output}`);
    } finally {
      await file.close();
      await closeClient?.();
      await Promise.all([process.env.BENCH_ACTIVE_PATH, process.env.BENCH_HISTORY_PATH]
        .map((path) => rm(path, { force: true })));
      await rmdir(temp);
    }
  }
}

run().catch((error) => {
  console.error(error.cause?.message ? `${error.message}: ${error.cause.message}` : error.message);
  process.exitCode = 1;
});
