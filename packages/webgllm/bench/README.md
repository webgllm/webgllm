# Bench

Raw run artifacts are no longer tracked. Keep only [the latest compact summary](latest.json);
regenerate raw files locally as needed. Fixed regression fixtures remain separate.


Pages for checking and timing the engine (WebGL 2 only), served cross-origin isolated by `server.mjs`, which also bundles the package's TypeScript on request (`/bundle/<path>.js` is `packages/webgllm/<path>.ts`, bundled with esbuild).

Benchmarks against other runtimes (Transformers.js, wllama: `compare.html`, `tools.html`, the go/no-go page) and the TanStack AI adapter's checks live in tanstack-ai-browser, not here.

```sh
MODELS_DIR=… REF_DIR=… REF_ONNX_DIR=… ONNX_COMMUNITY_DIR=… HF_DIR=… node packages/webgllm/bench/server.mjs   # :8787
adb reverse tcp:8787 tcp:8787        # a phone over USB: localhost is a secure context
```

- `MODELS_DIR`: GGUFs such as `LFM3-1.7B-QAD-Q4_0.gguf`; also where `driver.html` reads its `job.json`
- `ONNX_COMMUNITY_DIR` (served at `/onnx-community/`): a copy of `onnx-community/LFM3-1.7B-ONNX` (config, tokenizer, `onnx/model_q4f16.onnx*`), `check.html`'s ONNX build by default; `ONNX_DIR` (served at `/onnx/`, `&onnx=onnx`) for another ONNX build
- `HF_DIR`: `LiquidAI/LFM3-1.7B`'s `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`
- `REF_DIR`, `REF_ONNX_DIR`: reference tensors from llama.cpp and onnxruntime (`manifest.json`, `tokens.json`, `logits.bin`, `gen_logits.bin`, `l_out-N.bin`, …)
  - `make-onnx-ref.py` writes a `REF_ONNX_DIR` from an ONNX build with onnxruntime on the CPU: `python -I bench/make-onnx-ref.py <onnx-community/LFM3-1.7B-ONNX dir> <out dir>` (a 345-token chat prompt, longer than the sliding window, and 32 greedy steps). MatMulNBits' `accuracy_level` is 0 by default: the export's 4 quantizes activations to int8 on the CPU, which puts onnxruntime itself further from full precision than the engine.
  - `check.html` reorders a reference's q/k heads only in the layers the loader reordered (`headsReordered` on a layer piece): every full-attention layer of a GGUF (llama.cpp's HF layout), and an ONNX graph's only where it uses HF's layout.
- `RESULTS_FILE`: where pages' `POST /result` lines go (default `bench/results.jsonl`)

Results print in the server's terminal: each line a page logs is `[page] …`.

Pages:

- `check.html`: correctness against llama.cpp/onnxruntime references, and smoke runs (below).
- `mem.html`: memory and speed over a chat, also the iPhone page (below).
- `webgl-perf.html`: load, prompt and writing throughput with painted-frame cadence (below).
- `gl-info.html`: what this browser's WebGL 2 offers against what the engine needs.
- `predict-speed.html`: `predictSpeed` measured afresh for each model (`?models=a,b`, LFM3 1.7B's GGUF and ONNX by default; `&rounds=3`), with its timings, time taken and GPU memory, then the public API's remembered answer; compare with a real run of `webgl-perf.html?rounds=1&model=<id>&tokens=64&render=css`.
- `chat.html`: one model through the public API as an app uses it (`?model=<name or URL>&webgpu=0&ctx=8192&turns=3&max=96&len=1800&think=1&log=info&tag=<name>`): the load (its download first), then streamed chats, each turn's prompt tokens, first-token time, tokens/s and reply. `webgpu=0` keeps it on WebGL 2; `len` pads the first message; `tag` starts every line with `[name]`, to tell devices apart in the server's output.
- `raon-check.html`: KRAFTON's Raon-1 nano through the engine against a CPU reference. `node scripts/raon-reference.mjs <model.gguf> <tokenizer dir> --out ref.json --layers ref.layers.bin --logits ref.logits.bin` (the script bundled with esbuild, as the tests are) writes a prompt's ids, each layer's tensors for its last token, the first logits and the tokens written greedily, into `MODELS_DIR`; the page (`?model=<file>&ref=<name>&webgpu=1&single=0&tokens=40&batch=512&selfcheck=1&profile=1&tune=knob:v`) reads the prompt as a batch (or a token at a time, `single=1`), prints each layer's relative error, the logits' KL, and whether it writes the reference's tokens; `profile=1` adds a written token's passes and, on WebGPU, its GPU time by kind of pass.
- `api.html`: the public API end to end, each check a `PASS` or `FAIL` line (`?model=<id>`, LFM2.5 350M GGUF by default; `&second=<id>` also loads a second model at once).
- `bandwidth.html`, `mm2.html`, `q4-matmul.html`, `tf.html`: kernel and texture-layout experiments (below).
- `lfm2-gguf.html`: LFM2.5 GGUF logits against llama.cpp's CPU ([LFM2-GGUF.md](LFM2-GGUF.md)).
- `short-prefix.html`: short shared-prefix caching, a frozen baseline against this checkout ([FINDINGS](short-prefix-results/FINDINGS.md)).
- `vision.html`: image input through `chat.completions.create` (synthetic images, a follow-up, two images, text after them), or `?prompts=/models/<dir>/prompts.json` for given PNGs and prompts ([docs/vision.md](../docs/vision.md)).
- `vision-check.html`: the vision encoder against onnxruntime's features for the same patches (`?encoder=<an ONNX encoder graph or a GGUF projector under /models>&image=<name>&grid=HxW`: `<name>.pixels`, patches in merge order, and `<name>.features` under `/models`; `?dir=<folder>` is its `vision_encoder_q4f16.onnx`). It ends with the same view as a request encodes it, the encoder's weights a piece at a time (`encodeStream`): its rows must be the loaded encoder's bit for bit, and its time is printed beside loading and then encoding.
- `vl.html`: an image-reading build's speed and memory through `chat.completions.create` (`?model=LiquidAI/LFM2.5-VL-450M-GGUF&ctx=8192&len=512&reply=64&rounds=2&hold=0`): load, text prompts, an image that is one view, another, and a larger one, with the engine's texture claim once loaded and at its most while an image is read. Every line also goes to `RESULTS_FILE` (`POST /result`), ending with `"checkpoint":"done"` or `"error"`: what a phone run is read from.
- `driver.html`: one phone tab that loads each job written to `$MODELS_DIR/job.json` (`{"id":"<unique>","url":"/mem.html?…"}`) in a frame; `idle.html` or `about:blank` parks it.

## check.html

- `?format=gguf|onnx&batch=128&precision=highp|mediump&layers=1`: runs the reference prompt and compares every layer and the logits with the reference, then the reference's greedy continuation one token at a time (the decode path, and the GPU's candidate pick against the full logits), then times the prompt.
- `?smoke=1&len=512&format=…&q=…`: a chat prompt padded to about `len` tokens, read and answered as the worker does it (no reference needed); prints the reply and the speed.
- `&skip=matmul,norm,…`: times the prompt and single-token steps with each kind of pass left out, to see where the time goes.
- `&linstate=16,32` (smoke): each Gated DeltaNet layer's recurrent state after a prompt batch and after the whole prompt, the recurrence in chunks of each size against a token at a time (max abs and relative error, by layer). `&small=1`: short batches after a 64-token prefix both ways, where chunks start to pay. `&compare=linChunk:0,32` compares the logits; `&abwrite=1` times writing after a prompt read each way, rounds alternating.
- `&anchor=1` (smoke, Qwen3.5): a snapshot saved from inside a prompt batch, 7 tokens before its end (a follow-up's anchor: see prompt.ts), against reading the prompt plainly: the batch's own logits, then the rest read again from the snapshot (KL and top token for each).
- `&compare=knob:a,b` (smoke): the prompt, 16 writing steps and batches of 3 and 8 tokens (a draft batch's size: writing's attention path) with each value, logits compared row by row (worst KL, same top token). `&abDecode=knob:a,b`: writing timed both ways, rounds alternating (wall time with each token read back, then GPU time of 16 queued steps).
- `&attnab=knob:a,b&decodeAt=7900` (smoke): attention alone. Reads `decodeAt` tokens, then times one writing token's attention passes in every attention layer (scores, chunks, combine; nothing else of the step), 32 queued, at 64, 512, 1,024, 2,048 and `decodeAt` cached tokens (`&attnAt=512,7900` for others), values alternating over `&rounds=12`; prints the median and best ms. Several knobs at once: `attnab=default|flashDecode:1,flashChunkTexels:64|…`; `skip:attend` leaves out passes of a name. On an M3 a pass costs tens of µs whatever it does, so whole writing steps there are mostly passes; this shows what attention's work costs.
- Every smoke run ends with `LOGITS HASH`: the bits of the prompt's logits and of 8 writing steps', hashed. Two builds or settings with the same hash computed the same numbers. Fix the weight layout (`&tune=layerRgba4:1`) when comparing: an M3's timing probe picks RGBA4 or bytes from load to load, and they round differently.

## mem.html: memory and speed over a chat (and the iPhone page)

Runs a chat in a worker the way `handler.ts` does (cache reuse, `readPrompt`'s batches and snapshots, the one-token guess), on one of the four builds, and at each checkpoint (after the load, the warm-up and self-check, and each turn) logs the live textures by category (weights, scratch, KV cache, recurrent and conv state, snapshots) and the most there were since the last checkpoint. The header shows the live and peak textures and the last turn's speed. The model's files download to the page's storage the first time (as the app's worker does); where there's no Origin Private File System (a page that isn't a secure context) they stream from Hugging Face on every load.

- `model=qwen-onnx|qwen-gguf|lfm-onnx|lfm-gguf` (or a model's full name, a Hugging Face repository such as `onnx-community/Qwen3.5-0.8B-ONNX`).
- `len=512`: the first message's length in tokens; `follow=0`: what each follow-up adds (0: a short question); `reply=128`: tokens per reply; `turns=3`, or `target=8192`: turns until the cache holds that many tokens; `ctx`: the context length (the model's own when left out); `think=1`: thinking on.
- `batch`: the prompt batch (left out: the worker's, 512); `tune=knob:v,…`: TUNING knobs; `detail=1`: every texture group at each checkpoint, not just the categories.
- `mode=ab&variants=default|f16Matmul:2|packZeros:0|batch:256|batch:128&rounds=2`: each variant in a load of its own (TUNING knobs as `knob:v,…`, `batch:N` for the prompt batch), timed on a `len`-token first message and its reply, rounds in alternating order; prints each run, then the medians: prompt reading, first token, writing, textures at load and at the peak.
- `mode=draft` checks draft batches cut back to every prefix against the same tokens read one at a time. It checks the kept rows, then six tokens read after `accept`, which only match if the state went back correctly. It also checks that the batched output head picks the same token for every row as reading that hidden state alone, including rejected rows. On WebGPU it prepares a Gated DeltaNet model's draft passes in the background between tokens. It ends in `ERROR` on a pick mismatch, a logit or KL that isn't a number, a KL above 0.01, or a shader compiled in a draft batch after that preparation.
- `mode=draftcost`: a warm draft batch of 1 to 8 rows and its greedy picks, timed by size with the sizes alternating, then (WebGPU) the GPU's time by kind of pass.
- `webgpu=1`: runs on WebGPU (WebGL 2 otherwise).
- `cdp=1` waits at each checkpoint for a driver to measure the JS heaps and the GPU process over the DevTools protocol.

On an iPhone: start the server on the Mac (`node packages/webgllm/bench/server.mjs 8787`; the page needs none of the model directories), then either

- tunnel it over HTTPS (`cloudflared tunnel --url http://localhost:8787`, or `ngrok http 8787`) and open `https://<tunnel>/mem.html?…` in Safari: a secure context, so the model downloads once (about 1.1 GB) and loads from the page's storage after that, and the log also prints in the server's terminal; or
- serve the network (`HOST=0.0.0.0 node packages/webgllm/bench/server.mjs 8787`) and open `http://<the Mac's address>:8787/mem.html?…` on the same Wi-Fi: no storage there, so each load streams the model from Hugging Face again.

For example, an 8k chat on Qwen3.5's GGUF, with live memory and speed: `mem.html?model=qwen-gguf&len=2048&follow=1024&reply=128&target=8192&ctx=8192` (`&batch=128` for the smallest batch's memory). The timings a phone's defaults would need: `mem.html?model=qwen-gguf&mode=ab&len=535&reply=64&rounds=3&variants=default|f16Matmul:2|packZeros:0|batch:512|batch:256|batch:128|batch:128,quadMinBatch:128` (`packZeros` only matters for the ONNX builds; run it on each build). A tab that reloads by itself ran out of memory.

## unload-headroom.html: what an unload gives back

Loads a model, unloads it one way or another, then fills the page's memory 16 MB at a time until the tab is killed: the largest `BALLAST` line is the headroom left (an iPhone 16 Pro Max's Safari tab dies at 2,097 MB). Watch for the kill with `idevicesyslog -u <udid> --no-colors | grep -aE "killing_specific_process.*WebContent"`. With `&once=<file in MODELS_DIR>` the page runs only while that file exists, so a driver deletes it once the fill starts and the tab Safari reloads after the kill doesn't run again. Every arm and parameter is on the page.

What it found (iPhone 16 Pro Max, iOS 27.2, LFM3 1.7B GGUF on WebGPU, 8,192-token context, `pace=0`, the largest block before the kill):

- No model: 1,840 to 1,904 MB. The model loaded: 416 to 496 (garbage made in its worker meanwhile frees nothing).
- After `unloadModel()` in a worker that stays (webgllm's parked one before this change, or the page's own): 432 to 480, every time. The engine had destroyed every buffer, texture and its device; Safari keeps their memory until the worker's collector runs, which an idle worker never does. At a slow fill (`pace=100`) it came back in 4 runs of 6, from iOS's memory warnings making the worker collect near the limit, so a slow test hides it.
- Ending the worker: 1,808 to 2,048, every time. webgllm now ends its own worker at an unload.
- Garbage made in the worker after the unload (16 MB buffers, not written, and small objects): frees it by chance. 8 or 16 rounds: 8 of 10. 32 or more: 9 of 10 (64: 5 of 6, in 0.4 to 0.6 s). FinalizationRegistry and WeakRef in a Safari worker never reported anything collected, even a plain object over 256 rounds (`arm=probe`), so there's nothing to wait on.
- Reloading after an unload: about 1.0 s in the same worker, 1.3 to 1.5 s in one started for the reload from a prebuilt script, 1.0 s in one started earlier and left idle (a spare, about 50 MB).

## Tessera: tessera-reference.ts, tessera-check.html, tessera-api.html

Tessera-small (`cfahlgren1/tessera-small-onnx` at `bef21be`) on webgllm's engines, against ONNX Runtime. Put its files (`tessera_w8.onnx`, `clip_text_w8.onnx`, `tokenizer.json`, `palette.json`, `selftest.json`) in `$MODELS_DIR/tessera/`.

- `tessera-reference.ts`, in Node: bundle it with esbuild, then `TESSERA_DIR=<the files> OUT_DIR=$MODELS_DIR/tessera-refs-noopt ORT_NODE=<an onnxruntime-node folder> ORT_OPT=disabled node tessera-reference.mjs`. It writes ONNX Runtime's CLIP states and the denoiser's logits for two cases (a blank canvas, and a third painted with self-conditioning and a row without the prompt), and checks `tessera-cpu.ts` (both models on the CPU, from Tessera's `model.py`) against them. With `ORT_OPT=disabled` the graph runs as written: the CPU reference matches to 2e-5 and both reach 96.5% of `selftest.json`'s argmax. ONNX Runtime's default optimizations fuse the int8 weights into kernels that round the activations too (its logits move by 0.01 on average, max 0.06), which is how `selftest.json` was made (100% there).
- `tessera-check.html?engine=webgpu|webgl`: the GPU (`TesseraGpu`, `src/tessera.ts`) against those tensors, each model alone, then 16 steps of 1 and 4 sprites. On an M3 Ultra in Chrome, both engines: CLIP's states within 1.5e-5, the logits within 2e-5, argmax 100% of ONNX Runtime's and 96.5% of `selftest.json`'s. 16 steps: 1 sprite 231 ms on WebGPU, 493 on WebGL 2; 4 sprites 808 and 827 ms.
- `tessera-api.html`: `webgllm.images.generate` end to end in webgllm's worker (download, load with its self-test, prompts as 1 and 4 sprites, unload); `?webgpu=0` for WebGL 2, `&hold=1` to wait at each stage for a memory reading. Chrome's footprints there (M3 Ultra; a blank tab: GPU process 77 MB, renderer about 45): loaded, GPU process 245 MB and the tab's renderer 339 (the load's file bytes and copies, garbage until the worker collects); after 1 sprite 229 and 339 (WebGL 2: 237 and 178); after 4 sprites 349 and 140 (WebGL 2: 363 and 180); unloaded 106 and 56.
- `tessera-headroom.html?stage=none|loaded|n1|n4|unloaded` (`&webgpu=0` for WebGL 2): Tessera through the API, then the page filled 64 MB at a time until the tab is killed; the largest `BALLAST` line is the room left. iPad Pro (iPad16,4, iPadOS 26.1 Safari, a tab's limit 5 GB), one run a stage, through `driver.html?job=ipad`: no model 4,864 and 4,992 MB; WebGPU: loaded 4,544, after 1 sprite 4,544, after 4 sprites 4,480, after 4 sprites and an unload 4,736; WebGL 2: after 1 sprite 4,352, after 4 sprites 4,160. So Tessera takes about 380 MB of the tab for 1 sprite on WebGPU (450 for 4) and about 580 on WebGL 2 (770 for 4). There 1 sprite takes 1.1 s on either engine, 4 sprites 4.4 s on WebGPU and 4.0 on WebGL 2.

## own-worker.html: webgllm's worker and a worker of the page's own

The public API in both kinds of worker: a chat, an unload and a chat again in the worker webgllm starts, then the same in a worker the page starts (`own-worker.ts`, three lines around `WebGLLMWorkerHandler`) and gives to `new WebGLLM({ worker })`, which must still run after its model is unloaded, and must leave the page's own messages to that worker alone. It ends with a worker whose script doesn't exist: requests to it must reject with `worker-failed`, not wait. `?model=<id>` (LFM2.5 350M GGUF by default); `&second=<id>` also loads a second model in the page's worker, which replaces the first. Ends with `ALL DONE`, or `ERROR` if a check failed.

## logits.html: tokens and logits

The token- and logit-level API on a real model: `logprobs`, `top_logprobs` and `logit_bias` on chat completions, a raw prompt through `completions.create`, then `forwardTokensAndSample`, `resetChat` and a `LogitProcessor` in a worker of the page's own (`logits-worker.ts`). The page tokenizes with the model's own tokenizer, loaded from `src`. `?model=<id>` (LFM2.5 350M GGUF by default). Ends with `ALL DONE`, or `ERROR` if a check failed.

## q4-matmul.html: the first kernel

The first step, before the engine: one Q4_0 matmul kernel (`q4-matmul.js`, run by `gpu-bench-worker.js`) on every LFM3 projection shape at 128 tokens (`?m=128`; `?run=gpu` runs on load), each variant checked against a JavaScript reference first. On a Pixel 10 Pro in Firefox, LFM3's matmuls for 128 tokens took 1.49 s (86 tokens/s) against 24.5 prompt tokens/s for a whole-model llama.cpp CPU build, so the engine was built (that comparison page stays in tanstack-ai-browser).

Pitfalls it found: PowerVR merges and skips full-screen draws whose output is overwritten later, even across framebuffer switches, so a timed draw must read the previous draw's output; `unpackUnorm2x16` returns wrong values on that driver; a readback costs 10 to 35 ms of fixed latency there.

## bandwidth.html

How fast the GPU streams a 64 MiB texture through texelFetch, by texel size (RGBA4, RGBA8, RGBA8UI, RGBA16UI, RGBA32UI) and by how many texels each fragment reads. Each draw reads the previous draw's output, so no driver can skip one. On the Pixel 10 Pro (Chrome) the best layout reads ~23 GB/s, and RGBA4 tops out at ~19 GB/s (~9 G fetches/s); 16-byte texels are slowest. LFM3's writing matmuls already read their weights at ~16–17 GB/s there.

## mm2.html

`?batch=512&only=LFM3`: matmul layouts on the model's shapes (random weights; each timed draw's output gets read, so PowerVR can't skip it). On the Pixel the engine's RGBA4, 4-tokens-per-fragment prompt layout is fastest (~285 GFLOP/s); byte and word texels unpacked in the shader are 10–25% slower.

`&pick=<regex>` runs only the variants whose label matches (from `w=…`, `tile …` or `PURE …`), three passes over the list so a shared GPU slows each alike: e.g. `pick=^(w=rgba4 a=h2 T=4|PURE 4x4 acts (f16|h2) w (f16|h2))$`.

## Prompt matmul experiments on Apple (M3 Ultra, Nov 1)

Where a prompt's time goes (`check.html?smoke=1&len=1024&batch=512&skip=…&alternate=1`, LFM3 GGUF on RGBA4): matmuls 81%, attention (attend, scores) 6%, the adds 4%, conv 4%, norms 6%, heads 3%. Then `mm2.html?batch=512&only=LFM3&pick=…` on the 4-token RGBA4 kernel (gate|up as 2 K-slices 2.6–2.7 ms, down as 4 K-slices 1.7 ms):

- It isn't bound by its arithmetic: no activation sums (wrong results, timing only) is 3% faster, centered weights, mediump and each h2 texel fetched once for both halves are the same speed.
- Nor by weight fetches alone or activation fetches alone: one weight texel used for all 4 rows (a quarter of the weight fetches) or one token's activations for all 4 tokens are no faster; both at once are 1.6× faster. The transposed output (fragment x a token group) is the same speed.
- So bigger tiles would pay, but every kernel with more than 4 rows × 4 tokens' live state falls off a cliff on this compiler: 4 rows × 6 tokens (3 outputs) 7× slower, 4×8 and 8×4 8–10×, the same with their sums added into 2 outputs (so it isn't the 64 bytes of outputs), with the scale folded into each weight as it's read (no per-block sums) 8×, and with the K steps in a loop that can't unroll still 3–4×. 8 rows × 2 tokens: 1.4× slower. The 4×4 tile is the one that fits.
- The block's activation sums read from a texture rather than added up: 2× slower. Byte weights (RGBA8, split in the shader) with fewer values live: still 6× slower.

What does pay is the f16 matmul reading h2 texels (TUNING.f16Pack 3): its dequantized weights written as h2 (8 halves a texel, half the fragments in the dequantization) and its activations read straight from their h2 tensor (no RGBA16F copy, a pass fewer a matmul): half the fetches for the same bytes. `PURE 4x4 acts h2 w h2` against `acts f16 w f16`: gate|up 2.56 vs 3.37 ms, down 1.61 vs 1.84; against the in-place RGBA4 kernel 2.75 and 1.73. In the engine, the same logits (`LOGITS HASH` unchanged on GGUF weights; ONNX KL ≤1.5e-5, rounding of the zero points), and on byte weights (`tune=layerRgba4:0`, 5 rounds alternating, medians):

| | 535-token prompt, f16Pack 0 → 3 | 2,048 | 40 |
|---|---|---|---|
| LFM3 GGUF | 203.8 → 188.9 ms (−7%) | 717 → 693 (−3%) | 73.9 → 61.9 |
| LFM3 ONNX | 181.8 → 165.7 (−9%) | 1,209 → 1,136 (−6%) | 60.9 → 53.1 |
| Qwen3.5 ONNX | 204.6 → 195.7 (−4%) | 1,007 → 900 (−11%) | 66.2 → 59.3 |
| Qwen3.5 GGUF | 260.3 → 249.7 (−4%) | 1,956 → 1,821 (−7%) | 101.1 → 96.1 |

Writing doesn't use it. On an iPhone 16 Pro Max (Safari, LFM3 GGUF, 546 tokens) it pays more: byte weights 3,069 → 2,398 ms (−22%), and RGBA4 weights through the f16 matmul (`f16Matmul:2`) with h2 reads beat the in-place kernel, 3,768 → 3,243 ms (−14%); the M3: 163 vs 179 ms (−9%). So f16Pack 3 is the default, and Engine.tune times 0 against it wherever prompts take the f16 matmul (PowerVR's 16-byte texels stream slowest and its unpackHalf2x16 costs ALU, so the Pixel chooses by timing): on the M3, 0 is 8–16% slower.

RGBA4 weights through the f16 matmul need its scratch, which ae8aceb removed (60 MiB for LFM3, 48 for Qwen3.5). `f16ScratchMiB` (32) bounds it: a matrix bigger than that is dequantized and multiplied a group of its K-slices at a time (rows at a time if one slice doesn't fit: `Engine.f16Plan`), the scratch shaped for the fewest chunks. The logits are bit for bit the same. On the M3 the chunks cost what the f16 matmul saved (each waits on the last; within one page, alternating):

| 535-token prompt (M3) | in place | f16, whole matrix | f16, 32 MiB chunks |
|---|---|---|---|
| LFM3 GGUF | 203 ms | 196 | 216 |
| LFM3 GGUF, 2,048 tokens | 688 | 652 | 724–736 |
| LFM3 ONNX | 176 | 164 | 177–178 |
| Qwen3.5 GGUF | 318 | 308 | 326–333 |
| Qwen3.5 ONNX | 204 | 187 | 200–201 |

Smaller chunks cost more: LFM3 at 16 MiB 210 ms and 24 MiB 213, against 179 at 32 and 165 whole (row chunks rather than K-slices: 242 at 16 MiB); two scratch textures in turn (a chunk's dequantization not waiting on the last chunk's matmul) made no difference. So RGBA4 weights stay in place by default (TUNING.f16Matmul 1) and Engine.tune times the chunked f16 matmul against them, keeping it where it's faster.

It first timed a layer's matmuls back to back, which missed what prompts gain: on an iPhone 16 Pro Max whole prompts read 16% faster through the chunked f16 matmul (3,148 → 2,645 ms, LFM3 GGUF, 546 tokens) while the tuner measured −0.3 to +2.4% (noise 2–4%), and on the M3 it put the chunked f16 matmul 13–19% behind where whole prompts are 0–7% behind. Back to back, each dequantization waits on the matmul before it and adds its whole time; in a prompt it has no inputs from the passes before it, so it fills the gaps the norms, adds, conv and attention leave (dependent passes with few fragments). So the f16 choices are now timed on full prompt batches (512 synthetic tokens, the cache reset) through the first `tuneLayers` (8) layers, every pass included (`check.html?…&tuneab=tuneLayers:8,0` runs the tuner 3 times with each value). On the M3: chunked, f16Matmul gain −3.0 to −4.0% at noise 1.1–2.6% (8 layers and all 24 alike; whole prompts in the same page 177.5 vs 178.6 ms): it keeps in place. With the whole matrix (f16ScratchMiB 0), +3 to +10% (whole prompts 176.4 vs 167.1 ms): it picked f16 once in the six. Bytes: f16Pack 0 timed 11–35% slower, so 3 stays. The tuner then takes ~0.7 s on the M3. A forward needs the cache, so the worker tunes those two choices only while it holds no chat (`keepCache`), else leaves them for the next load (the note keeps no f16 picks). Byte weights, which have no in-place kernel, keep the whole matrix (`f16ScratchBytesMiB` 0; 32 MiB chunks: 180 vs 165 ms on the M3).

Textures (M3, a 535-token prompt; LFM3 GGUF / Qwen3.5 GGUF, at load and the peak):

| | LFM3 | Qwen3.5 |
|---|---|---|
| RGBA4 in place | 1,239 / 1,307 MiB | 1,487 / 1,542 |
| RGBA4, f16 matmul in 32 MiB chunks | 1,271 / 1,339 | 1,519 / 1,574 |
| RGBA4, f16 matmul, whole matrix | 1,299 / 1,367 | 1,535 / 1,590 |
| bytes, f16Pack 0 (before) | 1,316 / 1,384 | 1,549 / 1,604 |
| bytes, f16Pack 3 | 1,299 / 1,367 | 1,535 / 1,590 |

## A prompt's other passes on WebGPU (M3 Ultra, Chrome, Nov 18)

Where a 548-token prompt's time went with the matmuls native (`webgl-perf.html?…&tune=webgpu:1,pskip_<pass>:1`, each kind of pass left out in turn; LFM3 1.7B, 104 ms): matmuls 79%, the dequantization passes 5%, attention 6% (its head passes 2.5%, scores 1%, the weighted values 2.7%), conv 2.6%, SwiGLU 1.7%, the adds 1.4%, the norms 0.9%. LFM2.5 350M (24 ms): matmuls 67%, dequantization 7%, attention's weighted values 7%, conv 3%, SwiGLU 3%. Qwen3.5 2B (117 ms after its 8-bit matrices went through the scratch): matmuls 68%, the recurrence 14%, dequantization 5%, the Gated DeltaNet block's other passes 3%, attention 5%. A small pass costs 20 to 40 µs whatever it does (the recurrence's 34 chunk passes a layer 0.75 ms, the 350M's 64 dequantizations 1.7 ms), so a chain of small dependent passes is paid by the pass.

What paid (medians of rounds 2 to 4, arms alternating load by load; tokens/s):

| | LFM2.5 350M | LFM2.5 1.2B | LFM3 1.7B | Qwen3.5 2B |
|---|---|---|---|---|
| The residual add in one native pass (`fusedAdd` 2 against 1, where y's sums, the add and its sums were three) | 21,570 → 21,950 | 7,350 → 7,410 | 4,920 → 5,060 | 3,426 → 3,433 |
| The buffer dequant a row's block a thread (4 words and the scale fetched once for 4 h2 texels) | 22,060 → 22,320 | 7,470 → 7,640 | 5,090 → 5,180 | 3,420 → 3,470 |
| 8-bit matrices through the f16 scratch and the native matmul (`bufferGemm8`) | none | none | none | 3,504 → 4,285 |
| …the 8-bit beta\|decay matmul too, into the block's output textures | | | | 4,450 → 4,530 |
| The recurrence's chunks in one dispatch (`chunkLoop`) | | | | 4,440 → 4,590 |
| Queries, keys and values in one pass (`promptPrep`) | 21,960 → 21,820 (noise) | 7,610 → 7,680 | 5,155 → 5,300 | 4,765 → 4,880 |
| The short convolution and its state in one pass (`promptConv`) | 21,870 → 22,030 | 7,690 → 7,750 | 5,330 → 5,410 | none |

- The dequant, the chunk loop, the prompt prep and the prompt conv compute the same bits as the passes they replace (`gemm-exact.html` compares the dequant's buffers; for the others, every token's logprob over two 128-token replies agrees to 6 decimals: `webgl-perf.html?…&logprobs=1`). The GLSL passes' `s += v * v` compiles to a fused multiply-add on Metal: a native pass that stores the squares and adds them moves logprobs by up to 0.012, one that sums with `fma` by nothing.
- The fused add and the 8-bit matrices' f16 weights round differently: logprobs move by up to 0.014, as much as regrouping the norms' partial sums does (`rmsParts` 16 against 64: 0.024). A near-tie can flip a token deep in a reply.
- Unsloth's Qwen3.5 2B Q4_0 has 18 Q5_K `ssm_out` and 3 Q4_1 `ffn_down` tensors, kept as 8-bit: the native pair matmul ran them at 2.7 TFLOP/s (2.1 ms a pass) where the dequantized f16 matmul runs 17 to 19, a quarter of the prompt's time for a twelfth of its multiply-adds.
- The chunk loop is bound by its threads' own chains, not by the GPU's throughput: 17 chunks of two 32-step loops take 0.38 ms a layer (each loop 0.16), the same with the decays shared through workgroup memory or constant loop bounds, and 0.43 with a thread 4 key rows (a quarter of the fetches, more work a step).

What lost:

- A matmul straight from the 4-bit weights (no dequantization pass; `gemm-exact.html?v=q1_16x4,q1_8x8,q2_8x8,q1e_16x4`): 0.37 to 0.41× the f16 matmul's speed with one row group a thread, 0.09× with two. Every token tile decodes the weights again; the dequant pass decodes them once.
- The f16 matmul's products in half floats (`shader-f16`; `gemm-exact.html?v=x11_16x4h4,x11_16x4h8`): 3.5% faster, 6e-4 off.
- Row groups a thread pinned (`gemmRowGroups` 1 against 2) on Qwen3.5 2B: 4,785 against 4,748 tokens/s, noise.
- The dequant a block of a row group a thread (16 words): no faster than a row's block.

What's left is mostly the matmuls (17.5 to 18.9 TFLOP/s alone in `gemm-exact.html`), then the dequantization passes, attention's scores and weighted values, and SwiGLU. This Chrome (157) doesn't list WebGPU's subgroup matrix feature among the adapter's.

## Writing experiments that lost (Pixel 10 Pro, Oct 31)

- gate|up and SwiGLU in one pass with no K-split (576 fragments for the 350M, each over all of K): 3× slower on the Pixel and 1.8× on an M3. Writing passes need thousands of fragments; a pass fewer doesn't pay for that.
- Fewer RMS partial sums (rmsParts 16): no change; 4: 14% slower.
- Output head in 1 or 2 K-slices instead of 4: no change.
- Transform feedback for writing's chain (tf.html): a vertex shader per step writing a buffer the next step reads as a uniform block beat fragment passes for 1024-wide matrices on the Pixel (162 vs 267 µs a step), not 2048-wide; copying its buffer back into a texture costs 1–4 ms on the Pixel, and uniform blocks are 16 KB on some GPUs, so it isn't used.
- 8 rows a writing-matmul fragment (two row groups sharing a block's activations): 3× slower on the Pixel and on an M3.

## Weight texels (Oct 31)

4-bit layer weights now live in byte texels (RGBA8, normalized), not RGBA4: half the fetches per block, which a fetch-bound GPU (PowerVR) turns into writing speed (LFM3 12.8 → 16.6 tok/s, 350M +17%). Apple GPUs split RGBA4's nibbles for free in the texture unit and pay for the byte split in ALU; scales and zero points share one texel and the split takes a floor and two dots per texel, leaving the M3 2–4% and an iPhone 16 Pro Max 15–40% behind RGBA4. So the engine times both at load (Engine.chooseLayout: the first layer's gate|up shape, random weights, the writing matmul on each) and keeps the faster: bytes on the Pixel (0.405 vs 0.496 ms), RGBA4 on the iPhone (0.276 vs 0.306) and the M3. TUNING.layerRgba4 forces one.

## Apple writing experiments (350M, M3 Ultra and iPhone 16 Pro Max, Oct 31)

- What a pass costs (`mm2.html?batch=0` on the iPhone): every change of render target costs ~21 µs, even for a 1-pixel draw into a 1×1 texture, and scissor or invalidate hints don't change it; more draws into the same target cost ~1.2 µs each. A step that reads the last step's output needs its own render pass, so this is a floor per dependent step.
- A 350M writing step on the iPhone (`check.html?…&onnx=lfm25-350m&skip=attend`): 148 passes, 6.5 ms of GPU time. About 3 ms of that is the per-pass floor and ~2.3 ms is streaming the ~140 MB of 4-bit layer weights; most single matmuls take the same ~46 µs (iPhone) or ~0.13 ms (M3, Chromium) whatever their shape (`mm2.html?batch=1&only=350M`). Flushing every layer or only at the readback: no difference.
- Slab reads (`bandwidth.html`, each step of all fragments reading one contiguous block, like a blit): no faster on the iPhone (RGBA8 53 vs 49 GB/s, RGBA4 slower) and far slower on the M3. What does matter on Apple is fragments per pass: 4k fragments stream ~35 GB/s on the iPhone, 16k ~44, 64k+ ~49.
- One or two weight rows per fragment (4× or 2× the fragments, each streaming a quarter or half of a row group; `rowKernel` in mm2.ts): slower than four rows on both (each fragment still fetches every activation), e.g. the 350M down 0.067 vs 0.053 ms on the iPhone.
- The 350M's zero points aren't all 8 (73% differ), so the kernels without zero points don't apply to it.

## Review follow-ups that didn't pay (Nov 1)

- Short prompt batches on byte texels (the Pixel's layout) without f16 dequantization: the direct 2-token byte kernel read a 59-token 350M prompt in 390 ms against 174 ms through f16; a 4-token byte kernel (`mm2.html?batch=64`, gate|up 9216×1024 on the Pixel) takes 6.3 ms against RGBA4's 5.3 and plain f16's 3.2 (plus one dequant per matrix). Unpacking bytes in the shader costs more than the fetches it saves.
- Attention's softmax shared across a head's value fragments: at 8,192 prompt tokens on an M3 the value pass is 12% of the prompt (scores 4%, matmuls 70%); sharing would save about a fifth of that pass's fetches.
- Keeping dequantized f16 weights across prompt batches: dequantization is 5% of a 2,048-token LFM3 prompt on an M3, for hundreds of MB more per layer kept.
- Ranking chunks only up to k, or scattering chunk ranks with points: the four pick passes take ~0.2 ms a token on an iPhone (of ~2.3 ms for head, pick and readback); the head and the sync are the rest.
- JS-side pass state caching: issuing a 350M token takes 0.34 ms of JS on an iPhone, under 6.5 ms of GPU work it overlaps.

## Load-time tuning (Nov 1)

`check.html?…&sweep=knob:v1,v2;knob2:…` times each value on the prompt, its first 40 tokens and writing, rounds interleaved. On the 350M and LFM3 the writing knobs (splitFragments, maxSplit, headSplit) and f16Half were flat on an M3, an iPhone 16 Pro Max and the Pixel (within noise; the phones heat up during a sweep, so only values of one knob compare). How prompt matmuls split K wasn't: 4 slices for short batches on the M3 (LFM3 40 tokens 55 vs 62 ms with 2) but 2 on the iPhone (241 vs 276 ms; 350M 52 vs 61); K-slices of 256 values for full batches on the M3's 350M (44.6 vs 51.1 ms for 516 tokens), the same as 512 elsewhere, 1024 never better. Engine.tune times the short-batch choice (2 or 4 slices) on a layer's prompt matmuls when the worker is first idle after a load (not during it), each sample repeated to ~25 ms, the alternative warmed first, and keeps it only where it beats TUNING's by 4% and by twice the spread of its own rounds: 2 on the iPhone (11% faster), 4 elsewhere (2 is 30% slower on the M3). The full-batch slice size isn't tuned: timed alone, a layer's matmuls show no steady difference on the M3 (−2% to +16% from run to run), though a whole 516-token 350M prompt reads 7–13% faster with 256-value slices; timing whole prompts would take seconds on a phone.

## First-load time (Nov 1)

`check.html?…&programs=1` loads with salted shader sources (nothing reused from an earlier compile), then prints each kernel's compile time, grouped. On the iPhone 16 Pro Max (iOS 18.7) a cold load compiles ~60 programs in ~150 ms of compile proper: programs recompiled on an idle GPU take 1–6 ms, and the few that seemed to take 100–450 ms were waiting on warm-up passes still running. The ~4 s cold compile seen earlier is gone; what a load spends is GPU work. So the warm-up reads through the first and last layers and one layer of each other kind only (`TUNING.warmSubset`), not the whole model, and now also runs a 64-token batch (the f16 path full prompts take) and the greedy argmax, which no request then compiles: LFM3 warm-up 2.2 s → 0.65 s on the Pixel, ~0.35 → 0.25 s on the iPhone. The tuner runs when the worker is idle, not during the load (a request stops it). iPhone LFM3 first load after an update: ~2.4 s, of which the weights 1.7 s and the self-check 0.4 s (first load only).

## Greedy tokens chained on the GPU: nothing to gain (Nov 1)

`check.html?…&chain=1` times greedy writing the worker's way (each token read back while the next is read forward from the GPU's own pick) against the same forwards and output heads queued with no readback at all: 350M 7.8–8.3 vs 8.0–9.4 ms a token on the iPhone, 20.0 vs 19.8 on the Pixel, 5.5 vs 5.5 on an M3; LFM3 33–36 vs 31–33 (iPhone, heat-noisy) and 55.1 vs 55.0 (Pixel). The one-token lookahead already keeps the GPU busy, so chaining several tokens between readbacks (the review's item 10) isn't built.

## Qwen3.5's recurrence in chunks (Nov 1)

Where a Qwen3.5 2B prompt's time went (`skip=recurrence`, ONNX, M3 Ultra, Chrome): with the Gated DeltaNet recurrence run a token at a time (two dependent passes a token in each of 18 layers), 627 of 964 ms on a 512-token prompt (65%) and 2,543 of 3,935 ms on 2,048 tokens (65%), at 128-token batches. Prompt batches now run it in chunks (`TUNING.linChunk`; `delta-rule.ts` has the math and a CPU reference the tests check against the token-at-a-time rule): six passes over the whole batch (the chunks' decays summed, the Gram matrices, the triangular solve, U|W and Oi|Q'), then two passes a chunk. The same profile: 382 ms in all, the recurrence ~6 ms.

- Chunk size (`sweep=linChunk:…`, a 529-token prompt): at 512-token batches (the worker's), 0 (a token at a time) 896 ms, 16: 201, 24: 193, 32: 195, 48: 203; on 2,069 tokens 3,635 against 789, 760, 770, 800. At 128-token batches 8 is 2% slower than 16–32 and 64 is 29% slower (545 vs 424 ms): the solve keeps a chunk's column of T in a per-fragment array, 64 vec4s at 64. 32 is kept: within 1.5% of 24 here, and fewer dependent passes where each costs more (phones).
- Short batches (`small=1`, after a 64-token prefix): a token at a time wins at 2 tokens (17.9 vs 20.0 ms), ties at 3, and chunks win from 4 (21.2 vs 21.7; 8: 24.7 vs 28.6; 24: 43.9 vs 58.4), so batches of 4 or more go in chunks (`TUNING.linChunkMin`).
- Accuracy (`linstate=…`): the first Gated DeltaNet layer's state, read both ways from the same inputs, agrees to 2e-6–1.5e-5 of its largest value; deeper layers to 1e-4–1.6e-3, as the layers before them differ slightly too. Logits over 2,069 tokens and 16 writing steps: worst KL 6e-6, the same top token throughout. The reference checks (both builds, 512-, 128- and 48-token batches, without two render targets, with mediump matmuls) match the token-at-a-time numbers.
- The worker's self-check compares the two ways on its 40-token prompt (the first layer's state) and, past 1e-2, reloads plain, which runs the recurrence a token at a time: ~0.2 s more on a first load on the M3.
- The chunk tensors take 22 MiB at 512-token batches (5.4 MiB at 128).


## Memory and follow-ups (Nov 1)

`mem.html` (see above) on an M3 Ultra in Chrome, the four builds at 512-token batches; `compare.html` (now in tanstack-ai-browser) for speed, the weight layout fixed to RGBA4 on both sides of every comparison (`tune=layerRgba4:1`: the M3's layout probe picks RGBA4 or bytes from load to load, and the worker remembers its first pick per code version, which made some comparisons compare layouts).

- Kept, each the same speed within the runs' noise (prompt ±2–4%, writing ±1.5%, 3 runs a side): the self-check frees its scratch (29–36 MiB on a first load); Qwen3.5 makes no conv buffers and logits for one row (it reads no draft batches: 49–63 MiB); the anchor snapshot (follow-ups read 159 tokens in 90 ms rather than 687 in 274 ms, ONNX; GGUF 146 ms against 391; 2 snapshots kept, saved after the oldest is freed: 39 MiB less at the peak); the cache growing 512 positions at a time (an 8,192-token prompt's `LOGITS HASH` the same with `kvStep:0`, Qwen3.5 ONNX); no f16 scratch where no 4-token matmuls run (small batches).
- The anchor first came as a batch of its own for the generation prompt's 7 tokens, as long as a writing step (~12 ms, 6% of a 535-token first message's first token): it's now saved from inside the batch, its recurrence chunks laid out so one ends there (`delta-rule.ts` checks that layout against a token at a time; `check.html?…&anchor=1` the logits both ways: KL 3e-6 and 1e-5).
- The feed-forward in parts along its intermediate dimension (gate|up and SwiGLU a part at a time, each weight still read once; `ffnParts`): the same bits as in one go, but prompts 1.5% (Qwen3.5) to 8% (LFM3) slower at 2 parts, 11% at 4 (each part waits for the last to finish with the f16 copy's scratch). It would have saved 30 MiB (Qwen3.5) and 48 (LFM3). Not kept.
- `scoreRows:64`: −16 MiB of scores (Qwen3.5), prompts 1.7–2.2% slower at 2k. `packZeros:0` (ONNX): −41 MiB; Qwen3.5 the same speed, LFM3 writing 1.4–2.7% slower. Not kept.
- Kept: RGBA4 weights read in place by their own 4-token kernel in prompt matmuls, with no f16 copy (`f16Matmul` 1; byte weights, which have no such kernel, still go through f16). With `f16Matmul:0`, 3 runs a side: 0.3–5.8% faster prompts on the M3 on all four builds, the same quality, and 61–77 MiB less (the scratch is never made). A spot check after the change, M3, Chrome, 512-token batches: Qwen3.5 GGUF 2,121 against 2,067 tokens/s on a 2,069-token prompt, 1,487 against 1,549 MiB at load, prompt KL 2.08e-3 and 31 of 32 against llama.cpp; ONNX on RGBA4 KL 8.94e-6 against onnxruntime, greedy identical, 1,404 MiB. The engine picks RGBA4 where chooseLayout's timing at load favours it (Apple GPUs; the Pixel takes bytes), so no new device check. `f16Matmul:2` brings back f16 for RGBA4, which `mem.html` can time on a phone.
- Prompt batches by model, by device or by measured memory: not kept, the batch is one value for every device and model (512; the engine's `promptBatch` tuning knob for a benchmark to choose). Batches of 256 and 128 read LFM3's prompts 32% and 56% slower than 512 did before, and nothing WebGL reports tells a phone's memory from a desktop's (an M3 and an iPhone both report 16,384-texel textures).

## A warm phone: how the worker waits (Nov 12)

An iPhone 16 Pro Max (Safari, charging) keeps its full speed for about 14 s of GPU work (LFM3 GGUF, 548-token prompt: ~290 prompt tokens/s, ~28 written), then throttles: 65–130 and 8–14 as it stays busy, with prompt reading at ~100 FPS and 50–80 ms gaps. So measure both states: back to back with no rests for the warm one. Writing is at the GPU's limit either way: the worker's way costs what the same passes cost queued with one wait (34.1 against 34.2 ms a token cool, 89 against 90 warm; about 28 ms the layers, 6 the head).

- Kept: reading a prompt, a wait polls on messages for 0.25 ms and then sleeps on 1 ms timers (`promptFenceSpinMs`; -1 polls as writing does). Polling kept a CPU core busy two thirds of the time, heat the throttled GPU paid for. Warm, 512-token prompts with the old and new waits in alternating 9 s blocks of one page: 119.5 → 132 and 104 → 112 tokens/s, missed frames 35 → 11 and 47 → 47. Cool, the same (298 tokens/s). An M3 with the page hidden: 1,050 → 1,200.
- Not kept, writing: timer sleeps cost 4 ms a token cool (34 → 38), though warm they wrote 1–6% faster. Blocking on a one-pixel read issued after each fence (`getBufferSubData`; Safari allows no `clientWaitSync` timeout) cost nothing cool and left the worker asleep 80% of the time, but warm it measured 7.7 against 8.0 tokens/s in the engine, and the worker must still take a turn of its event loop after each read or frame reports and stops never arrive.
- A draft model can't pay there: a warm LFM3 pass over 8 tokens costs 5.2 single tokens (334 against 64 ms), and LFM2.5 350M writes only about 4 times faster than LFM3. Warm, LFM2.5 1.2B writes 20 tokens/s and 350M about 50, where LFM3 writes 13.

## Firefox on Android (Nov 12)

Pixel 10 Pro, LFM3 GGUF, 548-token prompt, each browser in one tab of its own (`driver.html?job=chrome` and `?job=firefox`, a job file each), builds alternated back to back. Chrome 157 (ANGLE on Vulkan, painting this page at 60 Hz): ~95 prompt tokens/s, 10–11.5 written, a steady 60 FPS. Firefox 159 (painting at up to 120 Hz) before: 32 and anything from 10 to 2.1, at about 100 FPS.

- Writing was stuck, not slow. Firefox paints about 100 of 120 frames with the odd 33–58 ms gap; a burst of those backs writing off to a wait a layer with nothing queued ahead. The queue came back only after frames whose mean was within 12% of the display's, which 100 FPS never is: 2.1 tokens/s for the rest of the session, where the same build writes 10. Held in each state (ms a token): 2 chunks ahead and 2 layers a wait 100–119, 2 and 4 91–93, 1 and 1 180–210, 0 and 1 380–480; Chrome 83–91 in every state with a chunk ahead. Waiting with nothing queued missed more frames than a chunk ahead did. Kept: while writing (with recovery), frames slow on average but with none long still earn the queue back; long frames in succession still back it off. Released against fixed, 12 rounds each alternated: 5.0 → 8.8 tokens/s on average (a later session: 10.4), 92–110 FPS either way.
- Firefox answers a zero-timeout `clientWaitSync` from a status it refreshes about every 7 ms: an idle GPU's fence takes 7.1–7.6 ms to report however it's polled (Chrome 0.3). It allows a timeout (`MAX_CLIENT_WAIT_TIMEOUT_WEBGL` is 1 s; Chrome and Safari 0), and with any timeout, even 1 ns, the poll is a round trip that reports an idle fence in 1.4–3 ms (the call returns within a millisecond or two whatever the timeout). Kept: reading a prompt, a wait's polls use a timeout where the browser allows one (`timedFencePolls`): 32 → 51 prompt tokens/s, 60–72 → 71–79 FPS. Not while writing: its polls come back to back, hundreds of round trips a token, and cost Firefox frames (38 long ones a round) and so the queue.
- Not kept: floors on the queue and on layers per wait from an idle fence's time (it measured 1.5–2.7 ms with timed polls, either side of any threshold, and cost frames: 68–87 FPS); a second step to 4 layers a wait (10.2 against 10.4 tokens/s, 85–96 FPS against 100–113); blocking on a one-pixel read (the wait is no shorter).
- Every slice of work costs Firefox frames far faster than Chrome on the same GPU. With the prompt pacing held: Firefox reads 57–67 tokens/s at 80 FPS with small slices drained every 6 frames or more (48–56 every 2), and falls to 37 FPS at Chrome's slice size (68–72 tokens/s; Chrome 103 at 60 FPS). With no waits at all Firefox reads 87 and Chrome 112, and both freeze the page for seconds. Kept: where an idle fence is slow to report (the engine's own test, which finds Firefox), the pacing defends 40 frames a second (`slowFencePromptFps`), not 75 for prompts and the display's rate for writing; the page may go as low as 30 there and no lower. Prompts, 75 against 40 alternated: 51–56 → 58–68 tokens/s, 76–84 → 49–57 FPS. Writing judged against it too, alternated on a day Firefox's frames ran to 42–50 ms at the 99th percentile: 4.4–5.1 → 7.2–8.0 tokens/s, 88–96 → 73–84 FPS. Chrome reports no slow fence and is as it was (10–11 tokens/s, 92–98 for prompts, 60 FPS).
- What's left: Firefox's prompts at about 62 tokens/s against Chrome's 95, and its writing at 7.4–10.4 by how its frames are running, against 10–11.

## WebGL prompts on a Pixel 10 Pro, Firefox and Chrome (Nov 18)

Firefox 160 and Chrome 157, `webgl-perf.html?rounds=…&render=css&speculative=0&tune=webgpu:0,…`, a 547 or 548-token prompt, each browser in one tab of its own (`driver.html?job=…`), arms alternated run by run, every arm named. Each load of another arm tunes again (the notes keep one entry a model), so every run times its own packing probe. Thermal status 0 to 1 throughout. A round's speed follows how long the GPU's clock (`/sys/class/devfreq/34f00000.gpu0/cur_freq`, sampled every 50 ms) holds its top step: LFM3 in Firefox reads 94 to 96 tokens/s at 96% of the prompt there and about 80 at 60 to 70%, the same build and settings.

- Where a prompt's time goes (`pskip_<pass>:1`, LFM3 1.7B, 548 tokens). Firefox: 5.8 to 6.5 s; 1.3 to 1.8 s without the matmuls, 6.0 to 6.4 without the dequantization, 5.7 to 6.0 without the adds. Chrome: 5.4 s, 2.2 s without the matmuls. Unpaced (`submissionReads:0`) Firefox reads no faster (96 tokens/s at best, 45 to 51 in three rounds of six), at 108 to 120 frames a second with one 117 ms frame in two of those rounds.
- Bands of columns (`glColumnBands:1`) against bands of rows, 4 rounds an arm, tokens/s:

  | | Firefox rows | Firefox columns | Chrome rows | Chrome columns |
  |---|---|---|---|---|
  | LFM2.5 350M | 415 (386–444) | 395 (324–438) | 445 (438–455) | 444 (426–461) |
  | LFM2.5 1.2B | 123 (119–134) | 135 (123–147) | 146 (142–150) | 152 (148–155) |
  | LFM3 1.7B | 83 (81–90) | 89 (82–95) | 98 (95–100) | 101 (100–103) |
  | Qwen3.5 2B | 79 (71–82) | 80 (78–84) | 72 (68–76) | 75 (73–78) |

  LFM3 again, 8 rounds an arm: Firefox 85 and 90, Chrome 99 and 102. Firefox paints 120 frames a second with none over 17 ms in either; Chrome 58 to 60, its long frames no more with columns (Qwen3.5: 10 over 34 ms in each, the longest 75 ms where 83). Bands of 16, 32 or 64 columns read alike in Chrome (LFM3: 99, 99 and 101 over 8 rounds each, 98 with rows). The knob is still off: an M3 Ultra and an iPhone haven't been timed with it.
- Kept: a prompt's wait doesn't sleep on timers where its fence polls wait inside the call (Firefox). 8 rounds an arm, the build before against after, columns on in both: LFM2.5 350M 435 → 448 tokens/s, 1.2B 142 → 144, LFM3 92 → 96 (84–98 → 93–98), Qwen3.5 2B 80 → 86 (73–85 → 84–87); no frame over 17 ms in either. It costs CPU: reading Qwen3.5's prompts the page's process takes 72% of a core where 47%, Firefox's GPU process 112% where 96%.
- Tiles of the f16 matmul (`mm2.html?batch=512&only=LFM3&pick=^PURE …`, gate|up as 2 K-slices, ms a draw, best of 3 rounds of 10, each read):

  | | Firefox | Chrome |
  |---|---|---|
  | 4 rows × 4 tokens, f16 weights and activations (the engine's f16Pack 0) | 86–87 | 86–87 |
  | …h2 weights and activations (f16Pack 3) | 99 | 99 |
  | …constant loop bound; 4 K texels a step; mediump | 85; 90; 89 | 85; –; 89 |
  | 8 × 4, dots | 78 | 77 |
  | 8 × 4, each token's sums as the rows' columns scaled and added | 71 | 79 |
  | 4 × 8, dots | 79 | 78 |
  | 4 × 8, scaled columns | 66 | 78 |
  | 4 × 12; 4 × 16, scaled columns | 72; 81 | |
  | 8 × 8, dots; scaled columns | 75; 100 | 75 |
  | 16 × 4, dots | 102 | |

  The same in both browsers until the sums are written as scaled columns, which only Firefox's compiler turns into speed. The down matmul as 4 K-slices follows (Firefox 45 → 36 ms for 4 × 8 scaled columns, Chrome 45 → 42).
- Not kept: that 4 × 8 kernel as f16Pack 0's (commit `experiment(engine): TUNING.octMatmul`, reverted after it: four output textures of half the height, readers picking one of four by the token, bands of columns). In the engine, 8 rounds an arm, tokens/s:

  | Firefox | 4 tokens | 8 tokens |
  |---|---|---|
  | LFM2.5 350M | 424 | 457 |
  | LFM2.5 1.2B | 146 | 157 |
  | LFM3 1.7B | 90 (rows: 85) | 99 (rows: 101, up to 115) |
  | Qwen3.5 2B | 81 | 82 |

  Chrome, LFM3: 102 → 100 with a fragment charged 1.5 times a 4-token one (and frames of 42 to 50 ms), 102 → 96 to 97 charged twice (frames as before), and 99 → 89 in bands of rows, which can't end on tile rows for it. Everything but its matmuls takes Chrome no longer (2.2 s → 2.0 s with them skipped), so it's the matmul itself that loses there, where mm2 has it 10% ahead: not explained. Firefox's replies are the same text with either kernel; Chrome's differ from the fourth word in one round of two. Its packing probe would still take it in Chrome (498 ms against f16Pack 3's 530; the 4-token kernel 481), so one kernel can't serve both browsers, and the engine keeps the 4-token one.
- Not kept: no K-slices (`quadMaxSplit:1`: 72 to 77 tokens/s where 81 to 93) or slices of 256 (the same); a full drain never (`presentationFrames:0`: 85 and 93, inside the spread).
- Writing in Firefox is not the fences: LFM2.5 350M writes 19.3 to 19.9 tokens/s with 2 layers a wait (Chrome 37), and 20 to 21.5 with 4, 8, 16 or no waits at all (`decodePaceLayers`). With its matmuls, heads and pick left out (`skip_…`) it still writes only 26 to 31. Issuing a token's 233 passes takes the worker 2 to 3 ms in Firefox and 1.5 to 2 in Chrome (`cpuRuns:1`); the rest of a token's time is spent waiting for them.

## Fewer render passes per written token (Nov 1)

Each change of render target costs ~21 µs on an iPhone however small the draw (see the Apple experiments above), so a writing step's render passes are worth counting: `check.html?smoke=1&skip=attend&decodeAt=600&len=600` prints them by kind, and `abDecode=knob:0,1` prints each value's count. Three knobs, each bit-identical to off except `foldEach` (Qwen3.5 GGUF only). `fuseLinear` and `qInCache` are on; `foldEach` is off:

- `foldEach`: each of a layer's norms folds into its own split matmuls, and 8-bit split matmuls read the add's prescaled input too. Qwen3.5 GGUF's beta|alpha is Q8_0, so its Gated DeltaNet layers drew both norms in passes of their own: 379 → 345 passes, writing KL against llama.cpp 1.86e-3 → 1.85e-3. Off by default: on an iPhone 16 Pro Max (sweep alternated in one page) it wrote 1.6% slower (32.5 against 32.0 GPU ms a token) and read a 613-token prompt slower, though an M3 wrote 5% faster.
- `fuseLinear`: writing's Gated DeltaNet block in 6 passes, not 10 (beta|alpha beside in_proj in the partial buffer, the conv with its state, and `linDeltaFused` computing the gates and q̂|k̂ itself): Qwen3.5 GGUF 345 → 273, ONNX 342 → 270; writing GPU time −13% and −18% on an M3; on an iPhone 16 Pro Max (alternated in one page), Qwen3.5 GGUF 34.6 → 32.7 GPU ms a token, ONNX 336 → 264 passes and 36.1 → 34.2 ms (43.1 → 41.6 ms a token as the app writes).
- `qInCache`: the queries' f32 bits go in the cache slots just past the tokens being written, drawn with the keys and values (`cache-slots.ts`): one pass fewer per attention layer, LFM3 281 → 271 (11 layers), Qwen3.5 −5 to −7. On the iPhone: LFM3 GGUF 28.8 → 28.6 GPU ms a token from 600 tokens and 43.6 → 43.0 from 4,000; Qwen3.5 GGUF 32.9 → 32.7.

What's left is the chain of passes that each read the last one's output. LFM3 GGUF's step (273 with the output head and its slice sum) is that chain: a conv layer is in_proj, conv, out_proj, rms, add, gate|up, SwiGLU, down, rms, add (10), an attention layer qkvg, q|k|v, scores, attend (and combine past 2,048 keys), o, rms, add, gate|up, SwiGLU, down, rms, add (12–13). Qwen3.5 sits 18 passes above its chain: the recurrent state's update draws into its own texture, beside the gated norm. Going lower means computing something twice, and the ways tried on paper cost more than a pass:

- The sandwich norms' rms passes (48 for LFM3): the add needs y's whole-row RMS before it can normalize y, and y comes from a K-split matmul, so no pass before the add can draw it. Drawing it in the add means every add fragment re-reads all of y's slices (~3.4 M fetches a pass for LFM3, ~100 µs on an iPhone). Deferring the add (keeping h and y·w apart and letting the next matmul combine them, with the sums of h², h·y and y² drawn with the add) removes the rms passes, but gives in_proj, qkvg and gate|up a second activation vector: ~11% more fetches a block on RGBA4 and ~19% on the Pixel's bytes, on two thirds of the weights, against ~1 ms of passes on the iPhone.
- SwiGLU folded into down's reads: gate and up come from RGBA16F partial sums, 32 fetches a block instead of 4 h2 ones, recomputed by each of down's 4,096 fragments.
- The queries computed inside the scores pass: each key texel's fragment would normalize and rotate its heads' queries again, thousands of times at long contexts.

## Writing's attention over a long cache (Nov 1)

Where it went: on an iPhone 16 Pro Max, writing an LFM3 token from a 7,900-token cache spent 5.9 of 46 GPU ms in attention (attend 4.3, scores 1.6). `attnab` on an M3 (one writing token's attention passes, all 11 LFM3 attention layers) split the same way: of 2.6 ms at 7,900 tokens, the chunk pass ~1.5, scores ~0.5, the combine ~0.2, the five sliding layers ~0.3; at 64 tokens 0.83 ms, all of it the passes themselves. The chunk pass read as many texels as scores but took three times as long: 31 chunks of 64 texels, 128 fragments each (3,968 in all, 4–16 tiles of a 128×31 target), each walking its chunk twice (the max, then the weighted sum) with one value texel and two score texels a step. The 6 full-attention layers' cache is ~97 MB at 7,900 tokens; the M3 streams that in ~0.12 ms, so the old pass was waiting on its own reads, not memory.

What's kept: writing (≤ 8 rows) past 512 keys (`flashPast` 128 texels) can read its keys in chunks of 32 texels (`flashChunkTexels`; more where that would make over 128 chunks), the softmax kept online in one loop (each score read once), chunk k in panel k % 2 of row k / 2 (`flashPanels` 2: LFM3 at 7,900 tokens, 62 chunks on a 256×31 target), then a combine that walks 8 chunks a step with their reads issued together (it's a few hundred fragments: each waits out its reads). Scores are unchanged. `Engine.tune` times this against the old chunks on a scratch 4,096-key cache of the first full-attention layer's shape and keeps it where it's 4% faster and twice its noise (`tuned.flashDecode`; `TUNING.flashDecode` 1 forces it, 0 is the old path): the iPhone 16 Pro Max picks it, 14% faster (LFM3 and Qwen3.5, 4 tunes in a row, noise ≤ 1.8%); an M3 shared with other GPU work measured 13–32% faster but often too noisy to switch. The self-check compares each attention layer's panel output with the one-pass kernel's from the same queries and cache (2e-4–3.5e-4), whichever path the GPU writes with; the warm-up compiles the path in use.

The first version put every chunk side by side (a 7,936×1 target at 7,900 tokens): 2× faster on the M3, but on the iPhone 2.4× slower than the old chunks (`attnab`, LFM3, 7,900 tokens: 14.4 against 6.0 ms). The phone, `attnab` alternated in one page, ms per token (best of 8):

| LFM3, 7,900 tokens | old | all across | 16 across | 8 | 4 | 3 | 2 | 1 |
|---|---|---|---|---|---|---|---|---|
| run 1 | 6.00 | 14.43 | | 5.17 | | | | |
| run 2 | 5.97 | | 6.95 | 5.41 | 4.96 | | 4.61 | |
| run 3 | 7.53 | | | | | 4.90 | 5.07 | 5.08 |

Other knobs at 2 across on the phone: 64-texel chunks 3.41 against 3.50 ms at 7,900 tokens (Qwen3.5: 3.50 against 3.90, but slower at 512 and 2,048); the max first and then the sums (`flashOnline` 0) 5.31 against 5.07; 2 texels a step (`flashUnroll` 2) 4.99 against 5.07. At 2 across, iPhone 16 Pro Max (Safari), old → new, best of 8:

| ms per token, attention passes only | 512 | 2,048 | 7,900 |
|---|---|---|---|
| LFM3 (11 attention layers) | 1.06 → 0.82 | 2.11 → 1.79 | 7.53 → 5.07 |
| Qwen3.5 2B (6) | 0.52 → 0.41 | 0.91 → 0.71 | 4.91 → 3.90 |

Whole writing steps from 7,900 tokens on the phone (`abDecode`, GPU ms a token, median of 6 alternated rounds): LFM3 GGUF 50.1 → 48.9 (best 49.2 → 47.6), Qwen3.5 GGUF 46.0 → 45.3 (best 45.0 → 44.2).

M3 Ultra, Chrome, `attnab=flashDecode:0,1`, best of 16–20 alternated rounds (ms per writing token, attention passes only):

| | 512 | 2,048 | 7,900 |
|---|---|---|---|
| LFM3, all across | 1.15 → 0.99 | 1.22 → 1.04 | 2.57 → 1.26 |
| LFM3, 2 across | 1.16 → 1.00 | 1.22 → 0.97 | 2.55 → 1.64 |
| Qwen3.5 2B, all across | 0.81 → 0.67 | 0.83 → 0.68 | 2.18 → 0.86 |

Tried on the M3 and not kept: 16-texel chunks (124 at 7,900 tokens): the combine doubles and Qwen3.5 slows (1.42 against 0.86); 2 or 4 texels per step of the chunk loop flat. The two-loop chunk pass with the combine still a chunk at a time cost as much in the combine as in the chunks at 124 chunks. On Apple GPUs `skip=` of a kind of pass can mislead: passes left drawing into one target back to back get elided (skipping attend left the scores passes at 0.13 ms for all 11 layers on the phone).

## WebGL performance — 2026-11-03

The hardware-neutral `webgl-perf.html` harness measures cached-file loading,
prompt and generation throughput, painted frame cadence, and GPU texture memory.
`baseline=1` uses an untouched worker; `production=1` uses the optimized worker.
Reuse one tab for every run. Wait for `ALL DONE` or an error before navigation.
Use **Animation renderer** and **Run benchmark** to compare CSS motion with
Canvas 2D redraws in that tab. The control preserves the engine and workload
settings and gives each run a new result ID. Automation can pass `render=css`
or `render=canvas` (the default). Every result records the renderer.
`ask=copy` has the reply repeat a passage from the prompt and `ask=edit` rewrite a
file of similar functions with one name changed: the replies draft batches speed up.

```sh
node packages/webgllm/bench/build-workers.mjs /path/to/original/checkout baseline-worker.js
node packages/webgllm/bench/build-workers.mjs /path/to/optimized/checkout current-worker.js
RESULTS_FILE=/tmp/webgl-perf.jsonl node packages/webgllm/bench/server.mjs 8788
# Same tab: /webgl-perf.html?id=before&baseline=1&rounds=3&len=512
# Same tab: /webgl-perf.html?id=after&production=1&rounds=3&len=512
```

`baseline=1` gives its worker no painted-frame reports, which the engine paces
by, so it writes slower than the same code as `production=1` (Qwen3.5 2B on an
M3: 70 against 90 tok/s). To compare two builds of today's engine, run both as
production with `worker=<file in bench/dist>`, alternating, each tuning from
scratch with the layout fixed: `?id=a1&worker=baseline-worker.js&cold=1&tune=layerRgba4:1&model=onnx-community/Qwen3.5-2B-ONNX`
(`model`: LFM3 1.7B GGUF when left out). A page whose tab is hidden (the
desktop app's browser pane not shown) stops at `BEGIN idle` until it's shown.

Use `load-suite-cdp.mjs` and `memory-profile.mjs` for Chrome; `safari-bench.mjs`
reuses an explicitly selected iPhone tab through WebKit Inspector and can record
WebKit page-memory tracking. `summarize-bench.mjs` accepts raw results, an output
path and a device manifest. Device names belong in result metadata.

Fixed tuning values in benchmark query parameters are diagnostic controls;
the production engine uses the same adaptive pacing policy across GPUs.

`collect-results.mjs` keeps the exact captures referenced by manifests, and
`write-report.mjs` renders their summaries. Navigation events after `ALL DONE`
remain in raw evidence but do not invalidate a completed foreground capture.
Startup tables distinguish first ready from completion of the original background
tuner. Memory profiling runs separately and collects both the page and worker.

Calibration belongs to the exact bundled worker fingerprint. Complete the
original background tuner before measuring its throughput. Instrumented workers
can have different fingerprints; do not transfer their notes into primary runs.
`inferenceTune` is a benchmark-only control applied after ready, for isolating
scheduling changes without altering startup calibration. It is recorded in the
raw query metadata and must be omitted from primary comparisons.

For an existing desktop Chrome profile, use its single benchmark tab and the page's
`Release model` button before navigating. `restoreCalibration` and `saveCalibration`
snapshot the tuning notes (`gpu-notes.json`), and `cold=1` removes them: every
model's, since a model starts from the tuning of another with the same weights'
shape (LFM3-VL 2B from LFM3 1.7B's).

Comparing two models or builds, compare their stored tuning first: each run's
load timings give `tunedF16Pack`, `calibrationCached` and `calibrationReused`,
and its `memory` result the prompt quota and window (`pacing.prompt`). A model
read prompts 5 to 40% slower than another of the same shape from that alone.
`tune=` overrides change the notes' key and the pacing, so their speeds don't
compare with plain `production=1` runs.
`uaMemory=1` measures retained page plus worker memory after GC, separately from
natural throughput. It is not a CPU peak measurement. The helpers never create or
close browser tabs.

`build-workers.mjs` takes a checkout of this repo or of tanstack-ai-browser from
before the engine moved (`packages/webgl`). The final comparison is in
[WEBGL-PERFORMANCE.md](WEBGL-PERFORMANCE.md); its commits are tanstack-ai-browser's.

## Short shared-prefix caching

See [native Chrome results and reproduction](short-prefix-results/FINDINGS.md) for
inside-batch state extraction, preserved cold batches and long-prefix behavior,
bounded memory, and explicit remaining matcher failures (the SDK-level checks ran
through the adapter, in tanstack-ai-browser). `prepare-short-prefix.mjs <commit>`
freezes the baseline source that `short-prefix.html` compares against.

[review-followups/qwen-dead-end-findings.md](review-followups/qwen-dead-end-findings.md)
records the Qwen finite-string matcher dead end behind `src/constraint/canonical-mask.ts`;
`qwen-dead-end-replay.mjs` replays it on the CPU with this package's llguidance.
