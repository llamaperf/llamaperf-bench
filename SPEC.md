# llamaperf-bench specification

This is what a llamaperf-bench run measures, what the workload `standard-1` is, and what the report and the JSON output contain.
Another tool that follows it produces figures that can be compared with these.

Report format: `llamaperf-bench/1`.

## The request

Every run is one request to `POST {endpoint}/chat/completions`, the OpenAI chat API, with this body.

| Field | Value |
|---|---|
| `model` | The model named with `--model`, or the only model `GET {endpoint}/models` lists. |
| `messages` | One `user` message holding the prompt below. No system message. |
| `max_tokens` | 256 unless changed. |
| `temperature` | 0 |
| `stream` | `true` |
| `stream_options` | `{"include_usage": true}` |

One request runs at a time.
Each request opens its own connection.

## The prompt

The prompt has three parts, separated by blank lines.

1. `Reference id <nonce>.` where the nonce is different for every request. It comes first so that no two prompts share a prefix and a prompt cache can't serve one.
2. The passage: a fixed paragraph of plain English prose, repeated word by word until the prompt holds the number of words asked for. The paragraph is the constant `PASSAGE` in `llamaperf-bench.mjs`.
3. `Continue this story in the same style, with at least 300 more words.`

## What is measured

Three moments are read from the client's monotonic clock: when the request is sent, when the first token arrives and when the last token arrives.
A token has arrived when a stream chunk carries a non-empty `content`, `reasoning_content` or `reasoning` delta, so a model that thinks before it answers is timed from its first thinking token.

The two token counts are `usage.prompt_tokens` and `usage.completion_tokens` from the server's own usage report.

| Figure | Definition |
|---|---|
| `ttftMs`, time to first token | First token minus request sent, in milliseconds. |
| `promptTps`, prompt speed | `prompt_tokens` divided by the time to first token, in tokens per second. |
| `genTps`, generation speed | `completion_tokens` minus one, divided by the time from first to last token, in tokens per second. |

Time to first token contains the connection, the server's queue, prompt processing and the decode of the first token.
Prompt speed is therefore a little lower than the engine's own prompt-eval rate, and the gap is larger on a short prompt.

## When a run does not count

A run is listed as failed, with the reason, and is left out of every figure when any of these is true.

- The server answers with a status other than 200, or sends an error inside the stream.
- No token is streamed back.
- The server sends no usage report. Token counts are never estimated from text.
- Fewer than 16 tokens were generated.
- All tokens arrive at the same instant, which means the server did not stream them as it made them.

Warmup runs are sent first and are never counted, whether they work or fail.

## The workload standard-1

| Setting | Value |
|---|---|
| Prompt length | 450 words of the passage, about 600 tokens |
| Generated tokens | 256 |
| Warmup runs | 1 |
| Measured runs | 5 |
| Concurrent requests | 1 |

A report names `standard-1` only when all four numbers are unchanged.
Otherwise it says `custom` and lists the options that differ.
If the meaning of the standard workload ever changes, it gets a new name.

The reported figure for each quantity is the median of the measured runs that counted.
The report also gives the lowest and highest generation speed.

## Speed at context depth

`--depths` adds a second set of runs after the workload.
For each depth, the same request is sent with the passage repeated until the prompt is that many tokens long.
The model, `max_tokens` and every other field stay the same.

The tool works out the number of words to send from the server's own counts.
A prompt costs a fixed number of tokens plus a steady number per word, so two prompts of different lengths give both: the measured runs, and one short request made only for its token count.

A depth counts only when the server reports reading at least 80% of the tokens asked for.
Below that, the server cut the prompt to fit a smaller context window, and the run is listed as failed.
When the server refuses a depth outright, or cuts it, the remaining runs at that depth are not sent.

Each depth reports the number of runs that counted, the median prompt tokens the server read, the median of each of the three figures, and the lowest and highest generation speed.

## What the server says about itself

Before measuring, the tool asks the server what it is.

| Engine | Source | Reported |
|---|---|---|
| llama.cpp | `GET /props` | `build_info`, and `default_generation_settings.n_ctx` as the context window |
| Ollama | `GET /api/version` | `version` |

After the runs it asks what is loaded. Each part is left out when the server doesn't say, and a missing part never means "no".

| Engine | Source | Reported |
|---|---|---|
| llama.cpp | `GET /v1/models`, `meta` | The quantization, the number of parameters and the size of the weights |
| llama.cpp | `GET /slots`, `speculative` | Whether speculative decoding can run, and its type |
| llama.cpp | `timings.draft_n` in each answer | The tokens drafted and accepted in the measured runs |
| Ollama | `GET /api/ps` | The quantization, the context window, and how much of the model is outside the GPU's memory |

`speculative.types` in llama-server's `/props` is not used. It is the default of a request, and says `none` on a server that was started with a draft model.

A server that answers neither is reported as `server: did not say what it is`.
Nothing is inferred from the port, the model name or the speed.

## The text report

```
llamaperf-bench <version>
endpoint: <endpoint>
model: <model>
server: <engine> <build>[, context window <n> tokens]
[server's model details: <quantization>, <n>B parameters, <n> GB loaded]
[speculative decoding, from the server: off | on (<type>), <n> tokens drafted and <n> accepted in the measured runs]
[outside the GPU's memory, from the server: none of the model | <n> GB of the model]
workload: standard-1 | custom (differs from standard-1: <options>)
prompt tokens: <n>, max new tokens: <n>, warmup runs: <n>, measured runs: <n> (<n> ok, <n> failed), concurrent requests: 1

run  prompt_tokens  gen_tokens  ttft_ms  prompt_tps  gen_tps
<one line per run that counted>
<one line per failed run: its number, FAILED: and the reason>

median: ttft_ms <n>, prompt_tps <n>, gen_tps <n>
range: gen_tps <low> to <high>
```

With `--depths`, a second block follows.

```
speed at context depth: the same model and settings, the prompt filled to each depth, <n> measured runs each
depth  runs_ok  prompt_tokens  ttft_ms   prompt_tps  gen_tps  gen_tps_range
<one line per depth with at least one run that counted>
<one line per failed run: the depth, FAILED: and the reason>
```

## The JSON output

`--json` prints one object.

| Field | Type | Meaning |
|---|---|---|
| `format` | string | `llamaperf-bench/1` |
| `version` | string | Version of the tool. |
| `endpoint` | string | The endpoint measured. |
| `model` | string | The model measured. |
| `server` | object or null | `engine`, `build` and `contextTokens` (number or null), or null when the server did not say. |
| `loaded` | object | `quant`, `parameters`, `bytes`, `speculative`, `speculativeMethod` and `offload`, each null when the server did not say. |
| `workload` | string | `standard-1` or `custom`. |
| `promptWords`, `maxTokens`, `warmup`, `runs` | number | The settings used. |
| `results` | array | One entry per run that counted: `index`, `promptTokens`, `genTokens`, `ttftMs`, `promptTps`, `genTps`. |
| `failures` | array | One entry per failed run: `index` and `error`. |
| `median` | object | `ttftMs`, `promptTps` and `genTps` over `results`. |
| `depthRuns` | number or null | Runs asked for at each depth, or null without `--depths`. |
| `depths` | array | One entry per depth: `targetTokens`, `runs` and `failures` shaped like the ones above, and `median` (null when no run counted). Empty without `--depths`. |

A run in which a draft proposed tokens also has `draftedTokens` and `acceptedTokens`.

Figures in the JSON are not rounded.
The text report rounds speeds to one decimal place and times to a whole millisecond.

A field may be added to this format without a new format name.
Removing a field or changing what one means takes `llamaperf-bench/2`.

## Sending a report

A run is sent only when the person sends it, in one of two ways.

**The link.** After a run the tool prints `https://llamaperf.com/submit/bench#r=<data>`.
The data is a JSON object, compressed with raw DEFLATE and written in base64url, with `output` (the text report, followed by the depth block when `--depths` was used), `model`, `command` and, when known, `engine`, `hardware`, `notes`, `system_ram`, `speculative` and `offload` (each `yes`, `no` or `unsure`).
With several cards it has `cards` instead of `hardware`, a list of `name` and `used_gb`.
It sits after the `#`, which browsers do not send to a server, so opening the link shares nothing.
The page shows the run, the person checks the hardware, answers what the server did not say and presses Send.
In a terminal the tool offers to open the link.
Without `--hardware` the link carries what the machine says it is, and only when the endpoint is on the same machine.

| System | Read from |
|---|---|
| Mac | `sysctl`: the Apple chip and its memory |
| Linux | `nvidia-smi`, the kernel's list of cards in `/sys/class/drm` with AMD's memory size, and `vulkaninfo` for the names of AMD and Intel cards |
| Windows | `nvidia-smi`, and the driver's name and memory size for AMD and Intel cards |

The hardware is filled in only when there is one thing it can be.
With several cards the page lists them and the person picks the ones that ran the model.
A card whose name can't be read is never named, and then nothing is filled in.
Graphics inside a processor counts only when there is no separate card, and is given as the processor and the system's memory.
The memory installed goes with the run on Linux and Windows. No serial number, host name or user name is read.

**`--submit`.** For scripts and agents. It calls the `submit_benchmark` tool of llamaperf's MCP server at `https://llamaperf.com/api/mcp` with the same fields.
It needs the hardware, and an answer to whether speculative decoding was on and whether part of the model was outside the GPU.
What the machine or the server says is used, and `--hardware`, `--speculative` and `--offload` give the rest.
When one is missing it stops before measuring and names the option. When an answer contradicts the server, nothing is sent.
Without a key it calls the same tool at `https://llamaperf.com/api/mcp/benchmark`, and the report can't be edited afterwards.
With an agent key in `LLAMAPERF_KEY` the report belongs to that account.

The depth block goes with the report either way, since 1.4.0.
llamaperf reads it apart from the report and shows it on the report's page, and it never enters a median.
A depth block sent without the report above it is not a report.
Without `--submit` the tool makes no request to anything except the model server.

A model that the server lists by its path on disk is reported by its file name, because a path names the person's home folder.
