/**
 * llamaperf-bench against fake model servers that stream at a known speed.
 *
 *   node --test test/bench.test.mjs
 *
 * Each fake counts prompt tokens as 1.25 a word plus 20, the way a real tokenizer charges a fixed cost for the
 * chat template and a steady cost per word, so the depth sweep has something true to aim at.
 */
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { readFileSync } from "node:fs";
import http from "node:http";
import { after, test } from "node:test";
import { fileURLToPath } from "node:url";
import { inflateRawSync } from "node:zlib";

const CLI = fileURLToPath(new URL("../llamaperf-bench.mjs", import.meta.url));
const PACKAGE = JSON.parse(readFileSync(new URL("../package.json", import.meta.url), "utf8"));

const TOKEN_MS = 4; // the pause asked for between tokens. Timers are never exact (Windows rounds this up to about 15 ms),
// so each fake records the speed it really streamed at and the tests compare against that.
const PREFILL_MS = 120;
const servers = [];

const countTokens = (prompt) => Math.round(prompt.trim().split(/\s+/).length * 1.25) + 20;

/**
 * usage: send token counts. failEvery: every Nth chat call answers 500. context: refuse a longer prompt with 400,
 * as llama-server does. truncateAt: read at most this many prompt tokens and say nothing, as Ollama does.
 * props / ollamaVersion: what the server says about itself.
 */
function fake({ usage = true, failEvery = 0, context = 0, truncateAt = 0, props = null, ollamaVersion = null, modelId = "fake-7b" } = {}) {
  const state = { chats: [] };
  const server = http.createServer(async (req, res) => {
    if (req.url === "/v1/models") return void res.end(JSON.stringify({ data: [{ id: modelId }] }));
    if (req.url === "/props" && props) return void res.end(JSON.stringify(props));
    if (req.url === "/api/version" && ollamaVersion) return void res.end(JSON.stringify({ version: ollamaVersion }));
    if (req.url !== "/v1/chat/completions") {
      res.writeHead(404);
      return void res.end("not found");
    }
    let body = "";
    for await (const c of req) body += c;
    const j = JSON.parse(body);
    let promptTokens = countTokens(j.messages[0].content);
    const chat = { promptTokens, maxTokens: j.max_tokens, genTps: null };
    state.chats.push(chat);
    if (failEvery && state.chats.length % failEvery === 0) {
      res.writeHead(500);
      return void res.end("boom");
    }
    if (context && promptTokens > context) {
      res.writeHead(400, { "Content-Type": "application/json" });
      return void res.end(JSON.stringify({ error: { code: 400, message: `request (${promptTokens} tokens) exceeds the available context size (${context} tokens)` } }));
    }
    if (truncateAt) promptTokens = Math.min(promptTokens, truncateAt);
    res.writeHead(200, { "Content-Type": "text/event-stream" });
    await new Promise((r) => setTimeout(r, PREFILL_MS));
    const firstAt = performance.now();
    let lastAt = firstAt;
    for (let i = 0; i < j.max_tokens; i++) {
      lastAt = performance.now();
      res.write(`data: ${JSON.stringify({ choices: [{ delta: { content: "w " } }] })}\n\n`);
      await new Promise((r) => setTimeout(r, TOKEN_MS));
    }
    chat.genTps = ((j.max_tokens - 1) * 1000) / (lastAt - firstAt);
    if (usage) res.write(`data: ${JSON.stringify({ choices: [], usage: { prompt_tokens: promptTokens, completion_tokens: j.max_tokens } })}\n\n`);
    res.end("data: [DONE]\n\n");
  });
  servers.push(server);
  return new Promise((resolve) => server.listen(0, "127.0.0.1", () => resolve({ url: `http://127.0.0.1:${server.address().port}/v1`, state })));
}

/** A stand-in for llamaperf's MCP endpoint that keeps what it was sent. */
function fakeSite({ sse = false } = {}) {
  const state = { calls: [] };
  const server = http.createServer(async (req, res) => {
    let body = "";
    for await (const c of req) body += c;
    state.calls.push({ url: req.url, authorization: req.headers.authorization, body: JSON.parse(body) });
    const reply = JSON.stringify({ jsonrpc: "2.0", id: 1, result: { content: [{ type: "text", text: '{"status":"published"}' }] } });
    if (sse) {
      res.writeHead(200, { "Content-Type": "text/event-stream" });
      return void res.end(`event: message\ndata: ${reply}\n\n`);
    }
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(reply);
  });
  servers.push(server);
  return new Promise((resolve) => server.listen(0, "127.0.0.1", () => resolve({ url: `http://127.0.0.1:${server.address().port}`, state })));
}

function run(args, env = {}) {
  return new Promise((resolve) => {
    const { LLAMAPERF_KEY: _mine, ...clean } = process.env; // never a real key from the machine running the tests
    const p = spawn(process.execPath, [CLI, ...args], { env: { ...clean, ...env } });
    let out = "";
    let err = "";
    p.stdout.on("data", (d) => (out += d));
    p.stderr.on("data", (d) => (err += d));
    p.on("close", (code) => resolve({ code, out, err }));
  });
}

const QUICK = ["--runs", "2", "--warmup", "0", "--max-tokens", "40"];

after(() => {
  for (const s of servers) s.close();
});

test("--version matches package.json", async () => {
  const r = await run(["--version"]);
  assert.equal(r.code, 0);
  assert.equal(r.out.trim(), PACKAGE.version);
});

test("measures speed from the server's own token counts", async () => {
  const s = await fake();
  const r = await run(["--endpoint", s.url, ...QUICK, "--json"]);
  assert.equal(r.code, 0, r.err);
  const j = JSON.parse(r.out);
  assert.equal(j.format, "llamaperf-bench/1");
  assert.equal(j.model, "fake-7b", "the only listed model is used");
  assert.equal(j.results.length, 2);
  assert.equal(j.results[0].promptTokens, s.state.chats[0].promptTokens, "token counts are the server's own");
  const streamed = s.state.chats.slice(-j.results.length).map((c) => c.genTps);
  j.results.forEach((result, i) => {
    const off = Math.abs(result.genTps - streamed[i]) / streamed[i];
    assert.ok(off < 0.15, `run ${i + 1}: the server streamed at ${streamed[i]} tokens a second, measured ${result.genTps}`);
  });
  assert.ok(j.median.ttftMs >= PREFILL_MS && j.median.ttftMs < PREFILL_MS * 4, `time to first token near ${PREFILL_MS}, got ${j.median.ttftMs}`);
  assert.deepEqual(j.depths, [], "no depth sweep unless asked");
  assert.equal(j.server, null, "a server that does not say what it is stays unnamed");
});

test("a server without usage is refused, never guessed", async () => {
  const s = await fake({ usage: false });
  const r = await run(["--endpoint", s.url, "--runs", "1", "--warmup", "0", "--max-tokens", "20"]);
  assert.notEqual(r.code, 0);
  assert.match(r.err, /refusing to guess/);
});

test("a failed run is listed and never counted", async () => {
  const s = await fake({ failEvery: 2 });
  const r = await run(["--endpoint", s.url, "--runs", "2", "--warmup", "0", "--max-tokens", "20", "--json"]);
  const j = JSON.parse(r.out);
  assert.equal(j.results.length, 1);
  assert.equal(j.failures.length, 1);
  assert.equal(r.code, 2, "a failed run changes the exit code");
});

test("an unknown option stops the run", async () => {
  const s = await fake();
  const r = await run(["--endpoint", s.url, "--run", "3"]);
  assert.equal(r.code, 1);
  assert.match(r.err, /Unknown option '--run'/);
  assert.equal(s.state.chats.length, 0, "nothing was measured");
});

test("the report names the standard workload only when nothing was changed", async () => {
  const s = await fake();
  const standard = await run(["--endpoint", s.url, "--max-tokens", "256", "--runs", "5", "--json"]);
  assert.equal(JSON.parse(standard.out).workload, "standard-1");
  assert.equal(s.state.chats.length, 6, "one warmup and five measured runs");

  const custom = await run(["--endpoint", s.url, ...QUICK]);
  assert.match(custom.out, /^workload: custom \(differs from standard-1: --max-tokens 40, --warmup 0, --runs 2\)$/m);
  const text = await run(["--endpoint", s.url, "--warmup", "1", "--runs", "5"]);
  assert.match(text.out, /^workload: standard-1$/m);
});

test("the server's own description is reported: llama.cpp", async () => {
  const s = await fake({ props: { build_info: "b6000-abc", default_generation_settings: { n_ctx: 8192 } } });
  const r = await run(["--endpoint", s.url, ...QUICK]);
  assert.match(r.out, /^server: llama\.cpp b6000-abc, context window 8192 tokens$/m);
});

test("the server's own description is reported: Ollama", async () => {
  const s = await fake({ ollamaVersion: "0.12.3" });
  const r = await run(["--endpoint", s.url, ...QUICK, "--json"]);
  assert.deepEqual(JSON.parse(r.out).server, { engine: "Ollama", build: "0.12.3", contextTokens: null });
  const text = await run(["--endpoint", s.url, ...QUICK]);
  assert.match(text.out, /^server: Ollama 0\.12\.3$/m);
});

test("a depth sweep fills the prompt to each depth and reports each one", async () => {
  const s = await fake();
  const r = await run(["--endpoint", s.url, ...QUICK, "--depths", "8k,2k", "--depth-runs", "2", "--json"]);
  assert.equal(r.code, 0, r.err);
  const j = JSON.parse(r.out);
  assert.deepEqual(j.depths.map((d) => d.targetTokens), [2000, 8000], "depths run shallowest first");
  for (const d of j.depths) {
    assert.equal(d.runs.length, 2);
    assert.equal(d.failures.length, 0);
    for (const run of d.runs) {
      assert.ok(Math.abs(run.promptTokens - d.targetTokens) <= d.targetTokens * 0.01, `asked for ${d.targetTokens}, the server read ${run.promptTokens}`);
    }
    assert.ok(d.median.genTps > 0);
  }
  assert.equal(j.depthRuns, 2);
  assert.equal(s.state.chats.filter((c) => c.maxTokens === 1).length, 1, "one short request to count tokens per word");
});

test("the depth table is printed after the report", async () => {
  const s = await fake();
  const r = await run(["--endpoint", s.url, ...QUICK, "--depths", "2k", "--depth-runs", "1"]);
  assert.match(r.out, /speed at context depth: .* 1 measured run each/);
  assert.match(r.out, /^2k\s+1\s+\d+\s+\d+\s+[\d.]+\s+[\d.]+\s+[\d.]+ to [\d.]+$/m);
});

test("a depth beyond the server's context window is a listed failure", async () => {
  const s = await fake({ context: 4096 });
  const r = await run(["--endpoint", s.url, ...QUICK, "--depths", "2k,16k", "--json"]);
  assert.equal(r.code, 2);
  const [shallow, deep] = JSON.parse(r.out).depths;
  assert.equal(shallow.runs.length, 3);
  assert.equal(deep.runs.length, 0);
  assert.equal(deep.median, null, "a depth with no run has no figure");
  assert.equal(deep.failures.length, 1, "the remaining runs are not spent on a depth the server refused");
  assert.match(deep.failures[0].error, /exceeds the available context size/);
});

test("a server that silently cuts the prompt does not get a figure for that depth", async () => {
  const s = await fake({ truncateAt: 4096 });
  const r = await run(["--endpoint", s.url, ...QUICK, "--depths", "16k"]);
  assert.equal(r.code, 2);
  assert.match(r.out, /^16k\s+FAILED: the server read only 4096 of about 16000 prompt tokens/m);
  assert.doesNotMatch(r.out, /^16k\s+\d/m);
});

test("--depths refuses what is not a list of token counts", async () => {
  for (const bad of ["deep", "500", "4k,4000"]) {
    const r = await run(["--depths", bad]);
    assert.equal(r.code, 1, bad);
    assert.match(r.err, /--depths/);
  }
});

test("--submit is checked before any time is spent measuring", async () => {
  const s = await fake();
  let r = await run(["--submit", "--endpoint", s.url]);
  assert.notEqual(r.code, 0);
  assert.match(r.err, /--hardware/);
  for (const blank of ["", "  "]) {
    r = await run(["--submit", "--endpoint", s.url, "--hardware", "M4 Max 128GB"], { LLAMAPERF_KEY: blank });
    assert.notEqual(r.code, 0);
    assert.match(r.err, /LLAMAPERF_KEY is set but empty/);
  }
  assert.equal(s.state.chats.length, 0);
});

test("--submit without a key sends to the address that needs no account, and says so", async () => {
  const s = await fake();
  const site = await fakeSite();
  const r = await run(["--endpoint", s.url, ...QUICK, "--submit", "--hardware", "M4 Max 128GB", "--site", site.url]);
  assert.equal(r.code, 0, r.err);
  assert.match(r.err, /without an account/);
  assert.match(r.out, /"status":"published"/);
  assert.equal(site.state.calls.length, 1);
  const call = site.state.calls[0];
  assert.equal(call.url, "/api/mcp/benchmark");
  assert.equal(call.authorization, undefined);
  assert.equal(call.body.params.name, "submit_benchmark");
  assert.equal(call.body.params.arguments.hardware, "M4 Max 128GB");
});

test("--submit sends the measured runs, the detected engine and the depth table", async () => {
  const s = await fake({ props: { build_info: "b6000-abc", default_generation_settings: { n_ctx: 32768 } } });
  for (const sse of [false, true]) {
    const site = await fakeSite({ sse });
    const r = await run(
      ["--endpoint", s.url, ...QUICK, "--depths", "2k", "--depth-runs", "1", "--submit", "--hardware", "NVIDIA RTX 4090 24GB", "--site", site.url],
      { LLAMAPERF_KEY: "lpk_test" },
    );
    assert.equal(r.code, 0, r.err);
    assert.match(r.out, /"status":"published"/);
    assert.equal(site.state.calls.length, 1);
    const call = site.state.calls[0];
    assert.equal(call.url, "/api/mcp");
    assert.equal(call.authorization, "Bearer lpk_test");
    assert.equal(call.body.params.name, "submit_benchmark");
    const sent = call.body.params.arguments;
    assert.equal(sent.hardware, "NVIDIA RTX 4090 24GB");
    assert.equal(sent.model, "fake-7b");
    assert.equal(sent.engine, "llama.cpp b6000-abc", "the engine is what the server reported");
    assert.match(sent.command, /^llamaperf-bench \S+ --prompt-words 450 --max-tokens 40 --warmup 0 --runs 2$/);
    assert.match(sent.output, /^workload: custom/m);
    assert.match(sent.output, /^median: /m);
    assert.match(sent.output, /^range: .*\n\nspeed at context depth: .* 1 measured run each\ndepth  runs_ok .*\n2k +1 +\d+ /m, "the depth table follows the report");
  }
});

test("--engine given by the person wins over the detected one", async () => {
  const s = await fake({ ollamaVersion: "0.12.3" });
  const site = await fakeSite();
  await run(["--endpoint", s.url, ...QUICK, "--submit", "--hardware", "M4 Max 128GB", "--engine", "Ollama 0.12.3 (Metal)", "--site", site.url], { LLAMAPERF_KEY: "lpk_test" });
  assert.equal(site.state.calls[0].body.params.arguments.engine, "Ollama 0.12.3 (Metal)");
});

/** What the printed link carries, and the link itself. */
function sentByLink(out) {
  const url = /^(\S+\/submit\/bench#r=\S+)$/m.exec(out)?.[1];
  assert.ok(url, `no link in: ${out}`);
  return { url, run: JSON.parse(inflateRawSync(Buffer.from(new URL(url).hash.slice(3), "base64url")).toString("utf8")) };
}

test("a finished run prints a link that carries the report, and sends nothing", async () => {
  const s = await fake({ props: { build_info: "b6000-abc", default_generation_settings: { n_ctx: 32768 } } });
  const site = await fakeSite();
  const r = await run(["--endpoint", s.url, ...QUICK, "--depths", "2k", "--depth-runs", "1", "--hardware", "NVIDIA RTX 4090 24GB", "--notes", "flash attention on", "--site", site.url]);
  assert.equal(r.code, 0, r.err);
  assert.equal(site.state.calls.length, 0, "printing the link makes no request");
  const { url, run: sent } = sentByLink(r.out);
  assert.equal(new URL(url).search, "", "nothing before the # says anything about the run");
  assert.equal(sent.hardware, "NVIDIA RTX 4090 24GB");
  assert.equal(sent.model, "fake-7b");
  assert.equal(sent.engine, "llama.cpp b6000-abc");
  assert.equal(sent.notes, "flash attention on");
  assert.match(sent.command, /^llamaperf-bench \S+ --prompt-words 450 --max-tokens 40 --warmup 0 --runs 2$/);
  assert.ok(r.out.startsWith(sent.output), "the link carries the report as printed");
  assert.match(sent.output, /^speed at context depth: /m);
  assert.match(sent.output, /^2k +1 +\d+ /m);
});

test("a model listed by its path is reported by its file name", async () => {
  for (const [id, name] of [
    ["/Users/someone/models/Qwen3.5-9B-Q4_K_M.gguf", "Qwen3.5-9B-Q4_K_M.gguf"],
    ["C:\\Users\\someone\\m\\a-7b.gguf", "a-7b.gguf"],
    ["Qwen/Qwen3-8B", "Qwen/Qwen3-8B"],
  ]) {
    const s = await fake({ modelId: id });
    const r = await run(["--endpoint", s.url, ...QUICK]);
    assert.equal(r.code, 0, r.err);
    const { run: sent } = sentByLink(r.out);
    assert.equal(sent.model, name);
    assert.doesNotMatch(r.out + JSON.stringify(sent), /someone/);
  }
});

test("--json prints JSON and no link", async () => {
  const s = await fake();
  const r = await run(["--endpoint", s.url, ...QUICK, "--json"]);
  assert.equal(JSON.parse(r.out).model, "fake-7b");
});
