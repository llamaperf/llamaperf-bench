#!/usr/bin/env node
// llamaperf-bench: measure how fast a local model server answers, and (only if you ask) send the result to llamaperf.
//
//   node llamaperf-bench.mjs --endpoint http://localhost:8080/v1 --model my-model
//
// Works with any server that speaks the OpenAI chat API and streams usage:
// llama-server, Ollama (/v1), vLLM, LM Studio, SGLang, mlx_lm.server.
// No dependencies, Node 18 or newer. Nothing leaves your machine unless you send it.
//
// What a run measures and what the report means is written down in SPEC.md.

import { execFile, spawn } from "node:child_process";
import http from "node:http";
import https from "node:https";
import { readdirSync, readFileSync, realpathSync } from "node:fs";
import { cpus } from "node:os";
import readline from "node:readline/promises";
import { fileURLToPath } from "node:url";
import { deflateRawSync } from "node:zlib";

const VERSION = "1.5.0";
const FORMAT = "llamaperf-bench/1";
const SITE = "https://llamaperf.com";

// The standard workload. A report names it only when every one of these is unchanged, so two reports that both say
// "standard-1" timed the same request the same number of times. Changing what it means takes a new name.
const STANDARD = { name: "standard-1", promptWords: 450, maxTokens: 256, warmup: 1, runs: 5 };
const CONTINUE_WORDS = 300;

// A deep prompt can take many minutes to read on a slow machine, and that wait is the measurement. Only a server
// that sends nothing at all for this long is given up on.
const SILENCE_MS = 30 * 60 * 1000;
// A depth counts only if the server read at least this share of the tokens asked for. Below it the server cut the
// prompt to fit a smaller window, and the speed would be filed under a depth that was never reached.
const DEPTH_REACHED = 0.8;

const HELP = `llamaperf-bench ${VERSION}

Usage: node llamaperf-bench.mjs --model NAME [options]

Measuring
  --endpoint URL      OpenAI-compatible base URL (default http://localhost:8080/v1)
  --model NAME        model name the server knows (default: the only model the server lists)
  --prompt-words N    approximate prompt length, in words (default ${STANDARD.promptWords}, about 600 tokens)
  --max-tokens N      tokens to generate per run (default ${STANDARD.maxTokens})
  --warmup N          runs thrown away first (default ${STANDARD.warmup})
  --runs N            runs measured (default ${STANDARD.runs})
  --api-key KEY       sent as a Bearer token to the model server, if it needs one
  --json              print the result as JSON instead of the report
  --version           print the version

The defaults are the workload "${STANDARD.name}". A report says so only when none of the four numbers above was
changed, so two "${STANDARD.name}" reports can be compared. Anything else is reported as "custom" with what differs.

Speed at context depth (off unless --depths is given)
  --depths LIST       after the runs above, time the model again with the prompt filled to each depth, in tokens.
                      For example --depths 4k,16k,32k. The server's context window must be larger than the deepest.
  --depth-runs N      runs measured at each depth (default 3)

Sending to llamaperf
  When the runs are done the tool prints a link that opens your result on llamaperf, filled in. You check it there and
  press Send. No key is needed. The run is in the part of the link after the #, which a browser never sends to a
  server, so nothing is shared until you press Send.
  --hardware TEXT     what the model ran on, e.g. "NVIDIA RTX 4090 24GB" or "M4 Max 128GB". Without it the link carries
                      what this machine says it is, and you can change it on the page. With several cards the page
                      asks which ones ran the model.
  --speculative ANS   yes, no or unsure: was speculative decoding on (a draft model, MTP, n-gram)? Only needed when the
                      server doesn't say. llama-server does.
  --offload ANS       yes, no or unsure: was part of the model in system RAM or on the CPU? Only needed when the server
                      doesn't say. Ollama does.
  --submit            send straight from the terminal instead, for scripts and agents. It stops before measuring when
                      it can't tell the hardware or either answer above, and names the option to add.
                      No account is needed. With LLAMAPERF_KEY set (your agent key from ${SITE}/submit/agent)
                      the report is filed under your account, so you can edit it later.
  --engine TEXT       e.g. "llama.cpp b6000", "Ollama 0.12". Defaults to what the server reports about itself, if it does.
  --notes TEXT        anything else worth knowing, such as a power limit or the draft model's name
  --site URL          llamaperf address (default ${SITE})
A depth table is sent with the report. llamaperf shows it on the report's page and never counts it in a median.

What is measured, per run, over one streamed request:
  time to first token   from sending the request to the first streamed token
  prompt speed          prompt tokens divided by that time (the first token's own decode time is inside it)
  generation speed      (generated tokens - 1) divided by the time from first to last token
Token counts come from the server's own usage report. A server that sends none is refused, never guessed.
Each prompt starts with a unique line so a prompt cache cannot serve it. A failed run is listed and never counted.
`;

const VALUE_OPTIONS = new Set([
  "--endpoint", "--model", "--prompt-words", "--max-tokens", "--warmup", "--runs", "--api-key",
  "--depths", "--depth-runs", "--hardware", "--speculative", "--offload", "--engine", "--notes", "--site",
]);
const FLAG_OPTIONS = new Set(["--json", "--submit", "--help", "-h", "--version"]);

const camel = (option) => option.slice(2).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
const dashed = (key) => "--" + key.replace(/[A-Z]/g, (c) => "-" + c.toLowerCase());

function parseArgs(argv) {
  const out = {
    endpoint: "http://localhost:8080/v1",
    promptWords: STANDARD.promptWords,
    maxTokens: STANDARD.maxTokens,
    warmup: STANDARD.warmup,
    runs: STANDARD.runs,
    depthRuns: 3,
    site: SITE,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (FLAG_OPTIONS.has(a)) {
      out[a === "-h" ? "help" : a.slice(2)] = true;
      continue;
    }
    // A mistyped option must stop the run. Ignoring it would measure something other than what was asked for.
    if (!VALUE_OPTIONS.has(a)) fail(`Unknown option '${a}'. Use --help.`);
    const v = argv[++i];
    if (v === undefined) fail(`${a} needs a value.`);
    out[camel(a)] = v;
  }
  for (const k of ["promptWords", "maxTokens", "warmup", "runs", "depthRuns"]) {
    out[k] = Number(out[k]);
    if (!Number.isInteger(out[k]) || out[k] < (k === "warmup" ? 0 : 1)) fail(`${dashed(k)} must be a whole number.`);
  }
  for (const k of ["speculative", "offload"]) {
    if (out[k] !== undefined && !["yes", "no", "unsure"].includes(out[k])) fail(`${dashed(k)} must be yes, no or unsure.`);
  }
  out.depths = out.depths === undefined ? [] : parseDepths(out.depths);
  return out;
}

function parseDepths(text) {
  const depths = text.split(",").map((part) => {
    const m = /^(\d+(?:\.\d+)?)(k?)$/i.exec(part.trim());
    const n = m ? Math.round(Number(m[1]) * (m[2] ? 1000 : 1)) : NaN;
    if (!Number.isInteger(n) || n < 1000) fail(`--depths takes token counts of 1000 or more, such as 4k,16k,32k. '${part}' is not one.`);
    return n;
  });
  if (new Set(depths).size !== depths.length) fail("--depths lists the same depth twice.");
  return depths.sort((a, b) => a - b);
}

function fail(message) {
  console.error(`llamaperf-bench: ${message}`);
  process.exit(1);
}

const median = (xs) => {
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
const round = (n, d = 1) => Math.round(n * 10 ** d) / 10 ** d;
const depthLabel = (n) => (n % 1000 === 0 ? `${n / 1000}k` : String(n));

// Plain prose that tokenizes to roughly 1.3 tokens a word, so a prompt of 450 words is above the ~200 tokens
// that llamaperf needs before it records a prompt speed.
const PASSAGE =
  "The harbour town woke slowly. Fishing boats rocked against their moorings while gulls argued over the morning's first scraps, and the baker propped her door open to let the smell of warm bread drift down the cobbled street. Across the square an old clockmaker wound the tower clock by hand, as his father had, counting each turn under his breath. Children crossed on the way to school, kicking a worn ball between them, and a delivery cart rattled past with crates of lemons from the south. By noon the market would fill with voices, haggling over cheese and rope and secondhand books, and the light on the water would turn from grey to a hard bright silver. Nobody hurried. The town had learned long ago that the tide kept its own time and that most things worth having arrived with it, a little late and entirely worth the wait. ";
const PASSAGE_WORDS = PASSAGE.trim().split(/\s+/);

function buildPrompt(words, nonce) {
  const text = Array.from({ length: words }, (_, i) => PASSAGE_WORDS[i % PASSAGE_WORDS.length]).join(" ");
  return `Reference id ${nonce}.\n\n${text}\n\nContinue this story in the same style, with at least ${CONTINUE_WORDS} more words.`;
}

/** One HTTP request over node's own client, which (unlike fetch) puts no five minute limit on a slow answer. */
function request(url, { method = "GET", headers = {}, body, silenceMs = SILENCE_MS } = {}) {
  return new Promise((resolve, reject) => {
    let target;
    try {
      target = new URL(url);
    } catch {
      return void reject(new Error(`'${url}' is not a URL`));
    }
    const client = target.protocol === "https:" ? https : target.protocol === "http:" ? http : null;
    if (!client) return void reject(new Error(`'${url}' must start with http:// or https://`));
    // A new connection for every request. A pooled one may already have been closed by the server, which ends the
    // run with "socket hang up", and every run should start the same way.
    const req = client.request(target, { method, headers, agent: false }, (res) => resolve(res));
    req.setTimeout(silenceMs, () => req.destroy(new Error(`the server sent nothing for ${Math.round(silenceMs / 1000)} seconds`)));
    req.on("error", reject);
    if (body !== undefined) req.write(body);
    req.end();
  });
}

async function readText(res) {
  let text = "";
  for await (const chunk of res) text += chunk;
  return text;
}

async function getJson(url, headers, silenceMs) {
  const res = await request(url, { headers, silenceMs });
  const text = await readText(res);
  if (res.statusCode !== 200) throw new Error(`GET ${url} answered ${res.statusCode}`);
  return JSON.parse(text);
}

async function listModels(base, headers) {
  const body = await getJson(`${base}/models`, headers);
  return (body.data ?? []).map((m) => m.id);
}

/**
 * What the server says about itself, from the two engines that publish it: llama-server's /props and Ollama's
 * /api/version. Null when neither answers. Nothing is inferred from the port, the model name or the speed.
 */
async function describeServer(base, headers) {
  const root = base.replace(/\/v1$/, "");
  const ask = async (path) => {
    try {
      return await getJson(`${root}${path}`, headers, 5000);
    } catch {
      return null; // this engine does not have that page
    }
  };
  const props = await ask("/props");
  if (props && typeof props.build_info === "string" && props.build_info) {
    const ctx = props.default_generation_settings?.n_ctx;
    return { engine: "llama.cpp", build: props.build_info, contextTokens: Number.isInteger(ctx) && ctx > 0 ? ctx : null };
  }
  const version = await ask("/api/version");
  if (version && typeof version.version === "string" && version.version) {
    return { engine: "Ollama", build: version.version, contextTokens: null };
  }
  return null;
}

/**
 * What the server says about the model it has loaded and how it runs it. Every part is null when the server does not
 * say, which is never the same as "no".
 *
 * llama-server's /props is not read for speculation: its "speculative.types" is the default of a request and says
 * "none" on a server started with a draft model (seen on b13368). /slots says what the server can really do.
 */
async function describeLoaded(base, headers, server, model) {
  const root = base.replace(/\/v1$/, "");
  const get = (path) => getJson(`${root}${path}`, headers, 5000).catch(() => null); // switched off, or not in this version
  const out = { parameters: null, bytes: null, quant: null, speculative: null, method: null, offload: null, contextTokens: null };
  if (server?.engine === "llama.cpp") {
    const [models, slots] = await Promise.all([get("/v1/models"), get("/slots")]);
    const meta = (models?.data?.find((m) => m.id === model) ?? (models?.data?.length === 1 ? models.data[0] : null))?.meta;
    if (meta) Object.assign(out, { parameters: positive(meta.n_params), bytes: positive(meta.size), quant: meta.ftype || null });
    const says = Array.isArray(slots) ? slots.map((s) => s.speculative) : [];
    if (says.length && says.every((v) => typeof v === "boolean")) out.speculative = says.some(Boolean);
    if (out.speculative) {
      const types = slots.map((s) => s.params?.["speculative.types"]).find((v) => typeof v === "string") ?? "";
      out.method = types.split(",").filter((t) => t && t !== "none").join(", ") || null;
    }
  }
  if (server?.engine === "Ollama") {
    const names = [model, `${model}:latest`];
    const loaded = (await get("/api/ps"))?.models?.find((m) => names.includes(m.name) || names.includes(m.model));
    if (loaded) {
      out.quant = loaded.details?.quantization_level || null;
      out.contextTokens = positive(loaded.context_length);
      // Bytes of the loaded model, and how many of them are in the card's memory.
      if (positive(loaded.size) && Number.isInteger(loaded.size_vram)) {
        out.bytes = loaded.size;
        out.offload = loaded.size_vram < loaded.size;
        out.offBytes = loaded.size - loaded.size_vram;
      }
    }
  }
  return out;
}

const positive = (n) => (Number.isFinite(n) && n > 0 ? n : null);

function serverError(status, text) {
  let message = text.slice(0, 300);
  try {
    const parsed = JSON.parse(text);
    if (typeof parsed.error?.message === "string") message = parsed.error.message;
    else if (typeof parsed.error === "string") message = parsed.error;
  } catch {
    // not JSON: the raw text is the message
  }
  return new Error(`server answered ${status}: ${message}`);
}

/** One streamed chat request: when the first and last token arrived, and the server's own token counts. */
async function streamChat({ base, headers, model, prompt, maxTokens }) {
  const body = JSON.stringify({
    model,
    messages: [{ role: "user", content: prompt }],
    max_tokens: maxTokens,
    temperature: 0,
    stream: true,
    stream_options: { include_usage: true },
  });
  const started = performance.now();
  const res = await request(`${base}/chat/completions`, {
    method: "POST",
    headers: { ...headers, "Content-Type": "application/json", "Content-Length": Buffer.byteLength(body) },
    body,
  });
  if (res.statusCode !== 200) throw serverError(res.statusCode, await readText(res));

  let firstAt = null;
  let lastAt = null;
  let usage = null;
  let timings = null;
  let buffer = "";
  const decoder = new TextDecoder();
  for await (const chunk of res) {
    buffer += decoder.decode(chunk, { stream: true });
    let nl;
    while ((nl = buffer.indexOf("\n")) >= 0) {
      const line = buffer.slice(0, nl).trim();
      buffer = buffer.slice(nl + 1);
      if (!line.startsWith("data:")) continue;
      const data = line.slice(5).trim();
      if (data === "[DONE]") continue;
      let obj;
      try {
        obj = JSON.parse(data);
      } catch {
        continue;
      }
      if (obj.error) throw new Error(`server error: ${JSON.stringify(obj.error).slice(0, 200)}`);
      if (obj.usage) usage = obj.usage;
      if (obj.timings) timings = obj.timings;
      const delta = obj.choices?.[0]?.delta;
      if (delta && (delta.content || delta.reasoning_content || delta.reasoning)) {
        const now = performance.now();
        firstAt ??= now;
        lastAt = now;
      }
    }
  }
  if (!usage || !Number.isFinite(usage.prompt_tokens) || !Number.isFinite(usage.completion_tokens)) {
    throw new Error("the server sent no token usage; refusing to guess token counts (llama-server, Ollama, vLLM and LM Studio send it)");
  }
  return { started, firstAt, lastAt, usage, timings };
}

async function oneRun(run) {
  const { started, firstAt, lastAt, usage, timings } = await streamChat(run);
  if (firstAt === null) throw new Error("no tokens streamed back");
  if (usage.completion_tokens < 16) throw new Error(`only ${usage.completion_tokens} tokens generated, too few to time`);
  const ttftMs = firstAt - started;
  const decodeMs = lastAt - firstAt;
  if (decodeMs <= 0) throw new Error("tokens arrived in one burst; the server does not stream tokens as it generates them");
  return {
    promptTokens: usage.prompt_tokens,
    genTokens: usage.completion_tokens,
    ttftMs,
    promptTps: usage.prompt_tokens / (ttftMs / 1000),
    genTps: (usage.completion_tokens - 1) / (decodeMs / 1000),
    // llama-server counts the tokens a draft proposed, and leaves both out when there were none.
    ...(timings?.draft_n > 0 ? { draftedTokens: timings.draft_n, acceptedTokens: timings.draft_n_accepted ?? null } : {}),
  };
}

const medians = (runs) => ({
  ttftMs: median(runs.map((r) => r.ttftMs)),
  promptTps: median(runs.map((r) => r.promptTps)),
  genTps: median(runs.map((r) => r.genTps)),
});

function describeWorkload(args) {
  const changed = ["promptWords", "maxTokens", "warmup", "runs"].filter((k) => args[k] !== STANDARD[k]);
  return changed.length === 0
    ? { name: STANDARD.name, line: STANDARD.name }
    : { name: "custom", line: `custom (differs from ${STANDARD.name}: ${changed.map((k) => `${dashed(k)} ${args[k]}`).join(", ")})` };
}

/** The lines about the loaded model, each one only when the server said it. */
function loadedLines(loaded, results) {
  const lines = [];
  const facts = [
    loaded.quant,
    loaded.parameters && `${round(loaded.parameters / 1e9, 2)}B parameters`,
    loaded.bytes && `${round(loaded.bytes / 1e9, 2)} GB loaded`,
  ].filter(Boolean);
  if (facts.length) lines.push(`server's model details: ${facts.join(", ")}`);
  const drafted = results.reduce((n, r) => n + (r.draftedTokens ?? 0), 0);
  const accepted = results.reduce((n, r) => n + (r.acceptedTokens ?? 0), 0);
  if (loaded.speculative !== null) {
    const how = loaded.speculative ? `on${loaded.method ? ` (${loaded.method})` : ""}, ${drafted} tokens drafted and ${accepted} accepted in the measured runs` : "off";
    lines.push(`speculative decoding, from the server: ${how}`);
  }
  if (loaded.offload !== null) {
    lines.push(`outside the GPU's memory, from the server: ${loaded.offload ? `${round(loaded.offBytes / 1e9, 2)} GB of the model` : "none of the model"}`);
  }
  return lines;
}

function serverLine(server) {
  if (!server) return "server: did not say what it is";
  return `server: ${server.engine} ${server.build}${server.contextTokens ? `, context window ${server.contextTokens} tokens` : ""}`;
}

/** The report of the measured runs. This is the text that is sent, so it describes one kind of run only. */
function formatReport(ctx, results, failures) {
  const ok = results;
  const lines = [
    `llamaperf-bench ${VERSION}`,
    `endpoint: ${ctx.endpoint}`,
    `model: ${ctx.model}`,
    serverLine(ctx.server),
    ...loadedLines(ctx.loaded, results),
    `workload: ${ctx.workload.line}`,
    `prompt tokens: ${ok.length ? ok[0].promptTokens : "n/a"}, max new tokens: ${ctx.maxTokens}, warmup runs: ${ctx.warmup}, measured runs: ${ctx.runs} (${ok.length} ok, ${failures.length} failed), concurrent requests: 1`,
    "",
    "run  prompt_tokens  gen_tokens  ttft_ms  prompt_tps  gen_tps",
    ...ok.map((r) => `${String(r.index).padEnd(4)} ${String(r.promptTokens).padEnd(14)} ${String(r.genTokens).padEnd(11)} ${String(Math.round(r.ttftMs)).padEnd(8)} ${String(round(r.promptTps)).padEnd(11)} ${round(r.genTps)}`),
    ...failures.map((f) => `${String(f.index).padEnd(4)} FAILED: ${f.error}`),
  ];
  if (ok.length) {
    const m = medians(ok);
    lines.push(
      "",
      `median: ttft_ms ${Math.round(m.ttftMs)}, prompt_tps ${round(m.promptTps)}, gen_tps ${round(m.genTps)}`,
      `range: gen_tps ${round(Math.min(...ok.map((r) => r.genTps)))} to ${round(Math.max(...ok.map((r) => r.genTps)))}`,
    );
  }
  return lines.join("\n");
}

/** The depth table: one line per depth with the median of its runs, and each failed run on its own line. */
function formatDepths(depths, depthRuns) {
  const lines = [
    `speed at context depth: the same model and settings, the prompt filled to each depth, ${depthRuns} measured run${depthRuns === 1 ? "" : "s"} each`,
    "depth  runs_ok  prompt_tokens  ttft_ms   prompt_tps  gen_tps  gen_tps_range",
  ];
  for (const d of depths) {
    const label = depthLabel(d.targetTokens).padEnd(6);
    if (d.runs.length) {
      const g = d.runs.map((r) => r.genTps);
      lines.push(
        `${label} ${String(d.runs.length).padEnd(8)} ${String(Math.round(median(d.runs.map((r) => r.promptTokens)))).padEnd(14)} ${String(Math.round(d.median.ttftMs)).padEnd(9)} ${String(round(d.median.promptTps)).padEnd(11)} ${String(round(d.median.genTps)).padEnd(8)} ${round(Math.min(...g))} to ${round(Math.max(...g))}`,
      );
    }
    for (const f of d.failures) lines.push(`${label} FAILED: ${f.error}`);
  }
  return lines.join("\n");
}

/**
 * How many words of the passage make a prompt of a given size on this server. A prompt costs a fixed number of
 * tokens (the chat template, the reference line, the closing instruction) plus a steady number per word, so two
 * prompts of different lengths, each counted by the server, give both. One is the measured runs; the other is a
 * short request made here only for its count.
 */
async function wordsForTokens({ args, base, headers, model, longTokens }) {
  const shortWords = PASSAGE_WORDS.length;
  if (args.promptWords <= shortWords) fail(`--depths needs --prompt-words above ${shortWords} to work out how many tokens a word costs on this server.`);
  const { usage } = await streamChat({ base, headers, model, prompt: buildPrompt(shortWords, `${Date.now().toString(36)}-c`), maxTokens: 1 });
  const perWord = (longTokens - usage.prompt_tokens) / (args.promptWords - shortWords);
  const fixed = usage.prompt_tokens - perWord * shortWords;
  if (!(perWord > 0)) fail(`the server counted ${usage.prompt_tokens} tokens for ${shortWords} words and ${longTokens} for ${args.promptWords}, which gives no usable tokens per word.`);
  return (tokens) => Math.max(1, Math.round((tokens - fixed) / perWord));
}

async function measureDepths({ args, base, headers, model, longTokens, log }) {
  const wordsFor = await wordsForTokens({ args, base, headers, model, longTokens });
  const out = [];
  for (const targetTokens of args.depths) {
    const words = wordsFor(targetTokens);
    const entry = { targetTokens, runs: [], failures: [], median: null };
    for (let i = 1; i <= args.depthRuns; i++) {
      log(`depth ${depthLabel(targetTokens)} run ${i}/${args.depthRuns}`);
      try {
        const nonce = `${Date.now().toString(36)}-d${targetTokens}-${i}`;
        const r = await oneRun({ base, headers, model, prompt: buildPrompt(words, nonce), maxTokens: args.maxTokens });
        if (r.promptTokens < targetTokens * DEPTH_REACHED) {
          throw new Error(
            `the server read only ${r.promptTokens} of about ${targetTokens} prompt tokens, so this depth was not reached. Its context window is smaller than the prompt (on Ollama, raise num_ctx).`,
          );
        }
        entry.runs.push({ index: i, ...r });
      } catch (e) {
        entry.failures.push({ index: i, error: e.message });
        // A depth the server cannot take fails the same way every time. Do not spend the remaining runs on it.
        if (/answered 4|was not reached/.test(e.message)) break;
      }
    }
    if (entry.runs.length) entry.median = medians(entry.runs);
    out.push(entry);
  }
  return out;
}

/**
 * The model's name for a report. llama-server lists a model by the path it was started with, and a path names the
 * person's home folder. Only a path on disk is cut to its file name: "Qwen/Qwen3-8B" is a repository, not a path.
 */
const reportName = (model) => (/^(\/|~\/|[A-Za-z]:[\\/]|\\\\)/.test(model) ? model.split(/[\\/]/).filter(Boolean).pop() : model);

/** What is sent, whichever way it is sent. `report` is the text printed, with the depth table when there is one. */
function reportFields(args, model, report, server) {
  const engine = args.engine ?? (server ? `${server.engine} ${server.build}` : undefined);
  return {
    output: report,
    model,
    ...(engine ? { engine } : {}),
    command: `llamaperf-bench ${VERSION} --prompt-words ${args.promptWords} --max-tokens ${args.maxTokens} --warmup ${args.warmup} --runs ${args.runs}`,
    ...(args.notes ? { notes: args.notes } : {}),
  };
}

const ask = (command, commandArgs) =>
  new Promise((resolve) => {
    execFile(command, commandArgs, { timeout: 15_000, windowsHide: true }, (error, stdout) => resolve(error ? null : stdout.trim()));
  });
const readFile = (path) => {
  try {
    return readFileSync(path, "utf8").trim();
  } catch {
    return null; // this machine has no such file
  }
};
const listDir = (path) => {
  try {
    return readdirSync(path);
  } catch {
    return [];
  }
};

const VENDORS = { "0x10de": "NVIDIA", "0x1002": "AMD", "0x8086": "Intel" };
const cleanName = (name) => name.replace(/\((R|TM|C)\)/gi, "").replace(/\s+/g, " ").trim();
/** Graphics inside a processor, by the names Windows gives them. It has no memory of its own. */
const INTEGRATED = /Radeon (Vega \d+ )?Graphics|Radeon \d{3}M\b|Radeon 80\d0S\b|\bU?HD Graphics|\bIris\b|Arc (Graphics|1\d\d[TUV])/i;

/** NVIDIA cards, on any system. Memory is null where the driver gives none, as on boards that share the system's. */
async function nvidiaCards(run) {
  const out = await run("nvidia-smi", ["--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"]);
  return (out ?? "").split(/\r?\n/).flatMap((line) => {
    const m = /^(.+), ([^,]+), ([^,]+)$/.exec(line.trim());
    if (!m) return [];
    const gb = (text) => (/^\d+$/.test(text) ? Number(text) / 1024 : null);
    return [{ name: /^nvidia/i.test(m[1]) ? m[1] : `NVIDIA ${m[1]}`, memoryGb: gb(m[2]), usedGb: gb(m[3]), integrated: false }];
  });
}

/** Linux: the kernel lists every card and AMD's memory. Names come from vulkaninfo, matched by the card's own ids. */
async function linuxCards(run, read, list, haveNvidia) {
  const names = new Map();
  for (const block of ((await run("vulkaninfo", ["--summary"])) ?? "").split(/^GPU\d+:\s*$/m).slice(1)) {
    const field = (key) => new RegExp(`^\\s*${key}\\s*=\\s*(.+?)\\s*$`, "m").exec(block)?.[1];
    names.set(`${field("vendorID")}:${field("deviceID")}`, { name: field("deviceName"), integrated: field("deviceType") === "PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU" });
  }
  const cards = [];
  const unnamed = [];
  for (const entry of list("/sys/class/drm").filter((n) => /^card\d+$/.test(n)).sort()) {
    const device = `/sys/class/drm/${entry}/device`;
    const [vendor, id] = [read(`${device}/vendor`), read(`${device}/device`)];
    const maker = VENDORS[vendor];
    if (!maker || (maker === "NVIDIA" && haveNvidia)) continue;
    const known = maker === "NVIDIA" ? null : names.get(`${vendor}:${id}`);
    if (!known?.name) {
      unnamed.push(`${maker} graphics (device ${id})`);
      continue;
    }
    const gb = (file) => positive(Number(read(`${device}/${file}`) ?? NaN) / 2 ** 30);
    const plain = cleanName(known.name.replace(/\s*\([A-Z][^()]*\)$/, (tail) => (/^\s*\((R|TM|C)\)$/.test(tail) ? tail : "")));
    cards.push({ name: new RegExp(`^${maker}`, "i").test(plain) ? plain : `${maker} ${plain}`, memoryGb: gb("mem_info_vram_total"), usedGb: gb("mem_info_vram_used"), integrated: known.integrated });
  }
  return { cards, unnamed };
}

/** Windows: the driver's own registry entry holds the full memory size (the usual field stops at 4 GB). */
const WINDOWS_CARDS = `$k = Get-ItemProperty 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}\\0*' -ErrorAction SilentlyContinue
$c = Get-CimInstance Win32_VideoController | Where-Object { $_.PNPDeviceID -match 'VEN_(1002|8086)' } | ForEach-Object {
  $n = $_.Name; $m = @($k | Where-Object { $_.DriverDesc -eq $n } | ForEach-Object { $_.'HardwareInformation.qwMemorySize' } | Where-Object { $_ } | Select-Object -Unique)
  @{ name = $n; bytes = $(if ($m.Count -eq 1) { [string]$m[0] } else { $null }) } }
$r = (Get-CimInstance Win32_PhysicalMemory | Measure-Object Capacity -Sum).Sum
@{ cards = @($c); ram = [string]$r } | ConvertTo-Json -Compress -Depth 4`;

/**
 * What this machine is made of. `cards` holds the ones with a name, `unnamed` the ones that are there without one, and
 * `ramGb` the memory installed, or null. Nothing here says which card ran the model.
 */
export async function readMachine({ platform = process.platform, run = ask, read = readFile, list = listDir, cpu = cpus()[0]?.model ?? "" } = {}) {
  if (platform === "darwin") {
    const [chip, bytes] = await Promise.all([run("sysctl", ["-n", "machdep.cpu.brand_string"]), run("sysctl", ["-n", "hw.memsize"])]);
    const name = /^Apple (M\d.*)$/.exec(chip ?? "")?.[1];
    // One memory for everything, so it is the Mac's own size and not a second figure.
    return { cards: name && Number(bytes) > 0 ? [{ name, memoryGb: Number(bytes) / 2 ** 30, usedGb: null }] : [], unnamed: [], ramGb: null };
  }
  let ramGb = null;
  let cards = await nvidiaCards(run);
  let unnamed = [];
  if (platform === "linux") {
    // The kernel's memory blocks add up to what is installed. The usual total is short by what the kernel keeps.
    const block = parseInt(read("/sys/devices/system/memory/block_size_bytes") ?? "", 16);
    const online = list("/sys/devices/system/memory").filter((n) => /^memory\d+$/.test(n) && read(`/sys/devices/system/memory/${n}/state`) === "online");
    ramGb = positive((block * online.length) / 2 ** 30);
    const found = await linuxCards(run, read, list, cards.length > 0);
    cards = [...cards, ...found.cards];
    unnamed = found.unnamed;
  }
  if (platform === "win32") {
    const text = await run("powershell", ["-NoProfile", "-NonInteractive", "-Command", WINDOWS_CARDS]);
    const found = text ? JSON.parse(text) : { cards: [], ram: null };
    ramGb = positive(Number(found.ram) / 2 ** 30);
    cards.push(...found.cards.map((c) => ({ name: cleanName(c.name), memoryGb: positive(Number(c.bytes) / 2 ** 30), usedGb: null, integrated: INTEGRATED.test(cleanName(c.name)) })));
  }
  const separate = cards.filter((c) => !c.integrated);
  if (separate.length || !cards.length) return { cards: separate, unnamed, ramGb };
  // Graphics inside the processor runs from the system's memory, so the processor's name and that memory say what it is.
  const chip = cleanName(cpu).replace(/ (w\/|with) .*$/i, "").replace(/ \d+-Core Processor$/i, "").trim();
  return { cards: chip ? [{ name: chip, memoryGb: ramGb, usedGb: null }] : [], unnamed, ramGb };
}

const cardText = (card) => `${card.name}${card.memoryGb ? ` ${Math.round(card.memoryGb)}GB` : ""}`;

/** The one thing the model can have run on, or null: with several cards, or one that has no name, only the person knows. */
export const onlyHardware = (machine) => (machine.cards.length === 1 && machine.unnamed.length === 0 ? cardText(machine.cards[0]) : null);

const describeCards = (machine) => [
  ...machine.cards.map((c) => `${cardText(c)}${c.usedGb ? ` (${round(c.usedGb)} GB in use)` : ""}`),
  ...machine.unnamed,
];

/** A server on another machine does not run on this hardware. */
const isLocal = (base) => ["localhost", "127.0.0.1", "[::1]"].includes(new URL(base).hostname);
const NO_MACHINE = { cards: [], unnamed: [], ramGb: null };

/**
 * One answer to "was it on", from the server and the person. The server's word stands, and a person who says the
 * opposite is told instead of overruled. Undefined means nobody has said.
 */
export function settle(option, fromServer, answer) {
  if (fromServer === null || fromServer === undefined) return answer;
  const said = fromServer ? "yes" : "no";
  if (answer !== undefined && answer !== "unsure" && answer !== said) fail(`you said ${option} ${answer}, but the server reports ${said}. Nothing was sent. Leave ${option} out to use the server's answer.`);
  return said;
}

/** The setup that goes with a run: what the server said, then what the person said. */
function setupFields(args, machine, loaded, results) {
  const drafted = results.some((r) => r.draftedTokens > 0) ? true : loaded.speculative;
  const speculative = settle("--speculative", drafted, args.speculative);
  const offload = settle("--offload", loaded.offload, args.offload);
  return {
    ...(speculative ? { speculative } : {}),
    ...(offload ? { offload } : {}),
    // Given hardware may be another machine's, and then this one's memory is not its.
    ...(machine.ramGb && !args.hardware ? { system_ram: `${Math.round(machine.ramGb)} GB` } : {}),
  };
}

const NEEDS = {
  speculative: "--speculative yes|no|unsure (was a draft model, MTP or other speculative decoding on?)",
  offload: "--offload yes|no|unsure (was part of the model in system RAM or on the CPU? On a Mac, no unless layers were kept on the CPU)",
};
const missingAnswers = (setup) => Object.keys(NEEDS).filter((k) => !setup[k]);

/** The page that sends this run. Everything is after the #, so opening it tells the site nothing. */
function sendUrl(site, fields) {
  return `${site.replace(/\/+$/, "")}/submit/bench#r=${deflateRawSync(JSON.stringify(fields), { level: 9 }).toString("base64url")}`;
}

function openInBrowser(url) {
  const [command, commandArgs] =
    process.platform === "darwin" ? ["open", [url]]
    : process.platform === "win32" ? ["rundll32", ["url.dll,FileProtocolHandler", url]]
    : ["xdg-open", [url]];
  const child = spawn(command, commandArgs, { stdio: "ignore", detached: true });
  child.on("error", () => console.error("Could not open a browser here. Open the link above yourself."));
  child.unref();
}

async function offerToSend(args, fields, machine) {
  const hardware = args.hardware ?? onlyHardware(machine);
  // More than one thing it could have run on: the page lists them and the person picks.
  const cards = hardware ? [] : machine.cards.map((c) => ({ name: cardText(c), ...(c.usedGb ? { used_gb: round(c.usedGb) } : {}) }));
  const url = sendUrl(args.site, { ...fields, ...(hardware ? { hardware } : {}), ...(cards.length ? { cards } : {}) });
  console.log(`\nNothing was sent. To add this run to llamaperf, open this link, check it and press Send:\n\n${url}\n`);
  if (!process.stdin.isTTY || !process.stdout.isTTY) return;
  const rl = readline.createInterface({ input: process.stdin, output: process.stdout });
  const answer = await rl.question("Open it in your browser now? [y/N] ");
  rl.close();
  if (/^y(es)?$/i.test(answer.trim())) openInBrowser(url);
}

/** With a key the report belongs to its account. Without one it goes to the address that takes reports from anyone. */
async function submit(args, fields) {
  const key = process.env.LLAMAPERF_KEY;
  const res = await request(`${args.site.replace(/\/+$/, "")}${key ? "/api/mcp" : "/api/mcp/benchmark"}`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json, text/event-stream",
      ...(key ? { Authorization: `Bearer ${key}` } : {}),
    },
    body: JSON.stringify({
      jsonrpc: "2.0",
      id: 1,
      method: "tools/call",
      params: {
        name: "submit_benchmark",
        arguments: fields,
      },
    }),
    silenceMs: 5 * 60 * 1000,
  });
  const text = await readText(res);
  if (res.statusCode !== 200) fail(`llamaperf answered ${res.statusCode}: ${text.slice(0, 300)}`);
  // The MCP endpoint may answer as plain JSON or as one server-sent event carrying the same JSON.
  const payload = text.trimStart().startsWith("{") ? text : (text.split("\n").find((l) => l.startsWith("data:")) ?? "").slice(5);
  let reply;
  try {
    reply = JSON.parse(payload);
  } catch {
    fail(`llamaperf sent a reply this tool cannot read: ${text.slice(0, 300)}`);
  }
  const content = reply.result?.content?.map((c) => c.text).join("\n") ?? JSON.stringify(reply.error ?? reply);
  if (reply.result?.isError || reply.error) fail(content);
  return content;
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (args.help) return void console.log(HELP);
  if (args.version) return void console.log(VERSION);
  if (args.submit) {
    // Check what a submission needs before spending minutes measuring.
    const key = process.env.LLAMAPERF_KEY;
    // Set but blank is a key that went missing (an empty CI secret), not a choice to send without an account.
    if (key !== undefined && !key.trim()) fail("LLAMAPERF_KEY is set but empty. Give it your agent key, or unset it to send without an account.");
    if (!key) console.error("LLAMAPERF_KEY is not set: this run will be sent without an account, so you can't edit the report afterwards.");
  }
  const base = args.endpoint.replace(/\/+$/, "");
  const headers = args.apiKey ? { Authorization: `Bearer ${args.apiKey}` } : {};

  let model = args.model;
  if (!model) {
    let ids;
    try {
      ids = await listModels(base, headers);
    } catch (e) {
      fail(`could not list models at ${base} (${e.message}). Pass --model, and check --endpoint.`);
    }
    if (ids.length !== 1) fail(`the server lists ${ids.length} models (${ids.slice(0, 5).join(", ") || "none"}). Pass --model.`);
    model = ids[0];
  }
  const server = await describeServer(base, headers);
  const machine = isLocal(base) ? await readMachine() : NO_MACHINE;
  if (args.submit) {
    const hardware = args.hardware ?? onlyHardware(machine);
    const missing = missingAnswers(setupFields(args, machine, await describeLoaded(base, headers, server, model), []))
      .filter((k) => !(k === "offload" && server?.engine === "Ollama")); // Ollama says once the model is loaded
    const needs = missing.map((k) => NEEDS[k]);
    if (!hardware) {
      const seen = describeCards(machine);
      needs.unshift(`--hardware, for example --hardware "NVIDIA RTX 4090 24GB"${seen.length ? `. This machine has: ${seen.join("; ")}. Name the ones that ran the model` : ""}`);
    }
    if (needs.length) fail(`--submit needs to know how the model ran. Add:\n  ${needs.join("\n  ")}`);
    if (!args.hardware) console.error(`Hardware read from this machine: ${hardware}. If the model runs on something else, stop and pass --hardware.`);
    args.sendHardware = hardware;
  }

  const log = (m) => (args.json ? null : console.error(m));
  const results = [];
  const failures = [];
  const total = args.warmup + args.runs;
  for (let i = 1; i <= total; i++) {
    const warm = i <= args.warmup;
    const index = warm ? 0 : i - args.warmup;
    log(warm ? `warmup ${i}/${args.warmup}` : `run ${index}/${args.runs}`);
    try {
      const nonce = `${Date.now().toString(36)}-${i}`;
      const r = await oneRun({ base, headers, model, prompt: buildPrompt(args.promptWords, nonce), maxTokens: args.maxTokens });
      if (!warm) results.push({ index, ...r });
    } catch (e) {
      if (!warm) failures.push({ index, error: e.message });
      else log(`  warmup failed: ${e.message}`);
      // A server that cannot answer a run at all will not answer the next one.
      if (i === 1 && /refusing to guess|no tokens streamed|answered 4/.test(e.message)) fail(e.message);
    }
  }
  if (results.length === 0) fail(`every measured run failed. First error: ${failures[0]?.error ?? "unknown"}`);
  if (results[0].promptTokens < 200) {
    log(`warning: the prompt is only ${results[0].promptTokens} tokens; llamaperf records a prompt speed only from about 200. Raise --prompt-words.`);
  }

  const workload = describeWorkload(args);
  const name = reportName(model);
  // Asked after the runs, because some servers load a model on its first request.
  const loaded = await describeLoaded(base, headers, server, model);
  if (server && !server.contextTokens) server.contextTokens = loaded.contextTokens;
  const ctx = { endpoint: base, model: name, server, loaded, workload, maxTokens: args.maxTokens, warmup: args.warmup, runs: args.runs };
  const report = formatReport(ctx, results, failures);

  const longTokens = median(results.map((r) => r.promptTokens));
  const depths = args.depths.length ? await measureDepths({ args, base, headers, model, longTokens, log }) : [];
  const depthReport = depths.length ? formatDepths(depths, args.depthRuns) : null;

  if (args.json) {
    console.log(
      JSON.stringify(
        {
          format: FORMAT,
          version: VERSION,
          endpoint: base,
          model: name,
          server,
          loaded: { quant: loaded.quant, parameters: loaded.parameters, bytes: loaded.bytes, speculative: loaded.speculative, speculativeMethod: loaded.method, offload: loaded.offload },
          workload: workload.name,
          promptWords: args.promptWords,
          maxTokens: args.maxTokens,
          warmup: args.warmup,
          runs: args.runs,
          results,
          failures,
          median: medians(results),
          depthRuns: depths.length ? args.depthRuns : null,
          depths,
        },
        null,
        2,
      ),
    );
  } else {
    console.log(report);
    if (depthReport) console.log(`\n${depthReport}`);
  }
  if (args.json && !args.submit) {
    if (failures.length || depths.some((d) => d.failures.length)) process.exitCode = 2;
    return;
  }
  const setup = setupFields(args, machine, loaded, results);
  const fields = { ...reportFields(args, name, depthReport ? `${report}\n\n${depthReport}` : report, server), ...setup };
  if (args.submit) {
    const missing = missingAnswers(setup);
    if (missing.length) fail(`not sent: the server didn't say either. Run it again with ${missing.map((k) => NEEDS[k]).join(" and ")}.`);
    log("\nsending to llamaperf...");
    console.log(`\n${await submit(args, { ...fields, hardware: args.sendHardware })}`);
  } else {
    await offerToSend(args, fields, isLocal(base) ? await readMachine() : NO_MACHINE); // again, for the memory in use now
  }
  if (failures.length || depths.some((d) => d.failures.length)) process.exitCode = 2;
}

// Run as a command (npm starts it through a link), not when a test imports it.
if (process.argv[1] && realpathSync(process.argv[1]) === fileURLToPath(import.meta.url)) main().catch((e) => fail(e.message));
