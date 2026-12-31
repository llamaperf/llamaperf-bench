# llamaperf-bench

Measure how fast a local model server answers.
One file, no dependencies, Node 18 or newer.

It times a model the way you use it: one streamed chat request at a time, through the server you already run.
It works with llama-server, Ollama, vLLM, LM Studio, SGLang, mlx_lm.server and any other server that speaks the OpenAI chat API and reports token usage.

Nothing leaves your machine unless you send it.

## Run it

```
curl -O https://llamaperf.com/llamaperf-bench.mjs
node llamaperf-bench.mjs --endpoint http://localhost:8080/v1
```

Or run it from npm with no download step:

```
npx llamaperf-bench --endpoint http://localhost:8080/v1
```

Pass `--model NAME` when the server lists more than one model.
Ollama's endpoint is `http://localhost:11434/v1`.

The tool throws away a warmup run, measures five more and prints each one with the median.

```
llamaperf-bench 1.1.0
endpoint: http://localhost:8080/v1
model: my-model
server: llama.cpp b8680-15f786e65, context window 16384 tokens
workload: standard-1
prompt tokens: 588, max new tokens: 256, warmup runs: 1, measured runs: 5 (5 ok, 0 failed), concurrent requests: 1

run  prompt_tokens  gen_tokens  ttft_ms  prompt_tps  gen_tps
1    588            256         221      2662.9      124.6
2    589            256         202      2920.8      123.9
3    590            256         204      2887.1      126
4    589            256         210      2809.1      123.9
5    589            256         201      2923.3      125

median: ttft_ms 204, prompt_tps 2887.1, gen_tps 124.6
range: gen_tps 123.9 to 126
```

That run is a 0.5B model on an Apple M1 Pro, used here to test the tool.

## What it measures

Each run is one streamed request, and three figures come out of it.

| Figure | How it is taken |
|---|---|
| Time to first token | From sending the request to the first streamed token. |
| Prompt speed | Prompt tokens divided by that time. The first token's own decode time is inside it. |
| Generation speed | Generated tokens minus one, divided by the time from the first token to the last. |

Token counts are the server's own, from its usage report.
A server that sends none is refused.
A failed run is listed in the report and left out of the median.
Every prompt starts with a unique line, so a prompt cache can't answer it.

[SPEC.md](SPEC.md) has the full definition, the exact request and the JSON format.

## The standard workload

Two speeds can only be compared when the request behind them was the same.
The defaults are a fixed workload called `standard-1`: a prompt of about 600 tokens, 256 generated tokens, one warmup and five measured runs, one request at a time.

A report says `workload: standard-1` only when none of those was changed.
Change one and the report says `custom` and lists what differs.

## Speed at context depth

A model slows down as its context fills, and a short prompt hides that.
`--depths` times the model again with the prompt filled to each depth you name, in tokens.

```
node llamaperf-bench.mjs --endpoint http://localhost:8080/v1 --depths 2k,8k
```

```
speed at context depth: the same model and settings, the prompt filled to each depth, 2 measured runs each
depth  runs_ok  prompt_tokens  ttft_ms   prompt_tps  gen_tps  gen_tps_range
2k     2        1995           734       2719.7      116.6    113.5 to 119.7
8k     2        7958           4128      1927.8      102.2    101 to 103.4
```

The server's context window has to be larger than the deepest depth.
A depth the server refuses is listed as failed with the server's own message.
A server that quietly cuts the prompt to fit (Ollama does this when `num_ctx` is too small) gets no figure for that depth, because the speed would belong to a shallower one.

Each depth is measured three times unless you pass `--depth-runs`.
A deep prompt on a slow machine takes minutes per run.

## Send a result to llamaperf

[llamaperf](https://llamaperf.com) collects what people measure on their own hardware, so you can look up a GPU or a Mac and see what runs on it.
When the runs are done the tool prints a link and offers to open it.
The page shows your result filled in. Check the hardware, answer what the tool couldn't find out and press Send.
You don't need an account or a key.

The run is in the part of the link after the `#`, which browsers don't send to a server, so nothing is shared until you press Send.
The hardware is filled in when there is only one thing it can be: a Mac, or a PC with one NVIDIA, AMD or Intel card. On Linux, AMD and Intel cards need `vulkaninfo` to be named.
With several cards the page lists them and you pick the ones that ran the model. You can always pass `--hardware "NVIDIA RTX 4090 24GB"` yourself.

Scripts and agents can send without a browser. Pass `--submit`, with your hardware if the tool can't read it and how the model ran if the server doesn't say:

```
npx llamaperf-bench --endpoint http://localhost:8080/v1 \
  --submit --hardware "NVIDIA RTX 4090 24GB" --speculative no --offload no
```

That needs no account either.
To file the report under your account, so you can edit it later, put your agent key from https://llamaperf.com/submit/agent in `LLAMAPERF_KEY`.

The engine is taken from what the server reports about itself (llama-server and Ollama do), or from `--engine`.

Two things change what a speed means: speculative decoding, and part of the model sitting in system RAM.
llama-server says whether speculative decoding is on, and Ollama says how much of the model is outside the card. For the rest, `--speculative` and `--offload` take `yes`, `no` or `unsure`.
The tool never assumes a plain run. With `--submit` it stops before measuring and tells you which answer is missing.

The report that is sent is the text printed on your screen, including the endpoint address.
If you measured speed at context depth, that table goes with the run and shows on your report. It never counts in the site's medians.

## Options

`node llamaperf-bench.mjs --help` lists every option.
`--json` prints the result as JSON in the format described in [SPEC.md](SPEC.md).

The exit code is 0 when every run worked, 2 when a run or a depth failed but a result was still printed, and 1 when nothing could be measured.

## Tests

```
node --test test/bench.test.mjs
```

The tests run the tool against fake servers that stream at a known speed.

## License

MIT
