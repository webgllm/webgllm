import assert from "node:assert/strict"
import { test } from "node:test"
import { planCompletion } from "./chat-completions.js"
import { WEBGL_MODEL_META } from "./model-meta.js"
import { ggufKeysFromGenerationConfig, resolveSampling, samplingFromGenerationConfig, samplingFromGgufKeys } from "./model-sampling.js"
import { LLAMA_SAMPLING } from "./sampler.js"

const hi = [{ role: "user" as const, content: "hi" }]

test("llama.cpp's defaults, as common_params_sampling has them", () => {
  assert.deepEqual(LLAMA_SAMPLING, {
    temperature: 0.8,
    top_k: 40,
    top_p: 0.95,
    min_p: 0.05,
    repetition_penalty: 1,
    presence_penalty: 0,
    frequency_penalty: 0,
    repeat_last_n: 64
  })
  assert.deepEqual(resolveSampling(), LLAMA_SAMPLING)
})

test("a GGUF's general.sampling.* keys, parsed as llama.cpp parses them", () => {
  // LFM3 1.7B's GGUF: float32 values read back through six decimals, as std::to_string writes them.
  const lfm3 = new Map<string, number | string | boolean>([
    ["general.sampling.top_k", 50],
    ["general.sampling.temp", Math.fround(0.1)],
    ["general.sampling.penalty_repeat", Math.fround(1.1)],
    ["general.architecture", "lfm3"]
  ])
  assert.deepEqual(samplingFromGgufKeys(lfm3), { top_k: 50, temperature: 0.1, repetition_penalty: 1.1 })
  // Every key webgllm reads, and how: strtol for integers (a float's integer part), strtof for the rest.
  assert.deepEqual(
    samplingFromGgufKeys(
      new Map<string, number | string | boolean>([
        ["general.sampling.top_k", 20.7],
        ["general.sampling.top_p", Math.fround(0.8)],
        ["general.sampling.min_p", "0.15"],
        ["general.sampling.penalty_last_n", -1],
        ["general.sampling.temp", Math.fround(0.0000001)]
      ])
    ),
    { top_k: 20, top_p: 0.8, min_p: 0.15, repeat_last_n: -1, temperature: 0 }
  )
  // What doesn't parse as a number sets nothing; keys webgllm has no sampler for are left alone.
  assert.deepEqual(
    samplingFromGgufKeys(
      new Map<string, number | string | boolean | Array<number>>([
        ["general.sampling.temp", true],
        ["general.sampling.top_p", "high"],
        ["general.sampling.min_p", [0.1]],
        ["general.sampling.mirostat", 2],
        ["general.sampling.xtc_probability", 0.5],
        ["general.sampling.sequence", "top_k;temperature"]
      ])
    ),
    {}
  )
})

test("generation_config.json, as the GGUF llama.cpp's converter writes from it: do_sample isn't read", () => {
  // onnx-community's Qwen3.5 2B.
  assert.deepEqual(samplingFromGenerationConfig({ do_sample: true, temperature: 0.6, top_k: 20, top_p: 0.95, eos_token_id: [1, 2] }), {
    temperature: 0.6,
    top_k: 20,
    top_p: 0.95
  })
  // No do_sample (Transformers would decode greedily): its fields all the same, not greedy.
  assert.deepEqual(samplingFromGenerationConfig({ temperature: 0.1, top_k: 50, repetition_penalty: 1.1 }), {
    temperature: 0.1,
    top_k: 50,
    repetition_penalty: 1.1
  })
  assert.deepEqual(samplingFromGenerationConfig({ do_sample: false, temperature: 0.3 }), { temperature: 0.3 })
  // No sampling fields: nothing (Transformers' own defaults aren't written), so llama.cpp's defaults.
  assert.deepEqual(samplingFromGenerationConfig({ bos_token_id: 1, eos_token_id: 7 }), {})
  assert.deepEqual(samplingFromGenerationConfig(undefined), {})
  // penalty_repeat before repetition_penalty, min_p and penalty_last_n too; an integer key that isn't an integer isn't written.
  assert.deepEqual(
    Object.fromEntries(ggufKeysFromGenerationConfig({ penalty_repeat: 1.2, repetition_penalty: 1.05, min_p: 0.05, penalty_last_n: 128, top_k: 2.5 })),
    {
      "general.sampling.min_p": Math.fround(0.05),
      "general.sampling.penalty_last_n": 128,
      "general.sampling.penalty_repeat": Math.fround(1.2)
    }
  )
})

test("precedence: the request, then the model's table, then its own config, then llama.cpp's defaults", () => {
  const own = { temperature: 0.3, top_k: 30, top_p: 0.9 }
  const table = { temperature: 0.2, top_k: 25 }
  const request = { temperature: 0.1, top_k: undefined }
  assert.deepEqual(resolveSampling(own, table, request), { ...LLAMA_SAMPLING, temperature: 0.1, top_k: 25, top_p: 0.9 })
  assert.deepEqual(resolveSampling(own), { ...LLAMA_SAMPLING, ...own })
})

test("a catalog model's sampling, from its card, its own config and llama.cpp's defaults", () => {
  const lfm3Gguf = samplingFromGgufKeys(
    new Map([
      ["general.sampling.top_k", 50],
      ["general.sampling.temp", Math.fround(0.1)],
      ["general.sampling.penalty_repeat", Math.fround(1.1)]
    ])
  )
  // LFM3's GGUF: its keys hold the card's values, so no table; top-p and min-p are llama.cpp's.
  const lfm3 = planCompletion({ model: "LiquidAI/LFM3-1.7B-GGUF", messages: hi }).generate.sampling
  assert.deepEqual(resolveSampling(lfm3Gguf, lfm3), { ...LLAMA_SAMPLING, temperature: 0.1, top_k: 50, repetition_penalty: 1.1 })
  // Its ONNX build's generation_config.json has no sampling: the card's values are its table.
  const onnx = samplingFromGenerationConfig({ bos_token_id: 124894, eos_token_id: [124900], pad_token_id: 124893 })
  const lfm3Onnx = planCompletion({ model: "onnx-community/LFM3-1.7B-ONNX", messages: hi }).generate.sampling
  assert.deepEqual(resolveSampling(onnx, lfm3Onnx), { ...LLAMA_SAMPLING, temperature: 0.1, top_k: 50, repetition_penalty: 1.1 })
  // Qwen3.5: the card's thinking values when thinking, over its ONNX build's generation_config.json.
  const qwenOwn = samplingFromGenerationConfig({ do_sample: true, temperature: 0.6, top_k: 20, top_p: 0.95 })
  const thinking = planCompletion({ model: "onnx-community/Qwen3.5-2B-ONNX", messages: hi, reasoning_effort: "high" }).generate.sampling
  assert.deepEqual(resolveSampling(qwenOwn, thinking), {
    ...LLAMA_SAMPLING,
    temperature: 1,
    top_k: 20,
    top_p: 0.95,
    min_p: 0,
    presence_penalty: 1.5,
    repetition_penalty: 1
  })
  // The request goes over the table.
  const asked = planCompletion({ model: "unsloth/Qwen3.5-2B-GGUF", messages: hi, temperature: 0.2 }).generate.sampling
  assert.equal(resolveSampling({}, asked).temperature, 0.2)
  // (It thinks by default, as llama-server's enable_thinking default has it: the card's thinking values.)
  assert.equal(resolveSampling({}, asked).presence_penalty, 1.5)
})

test("catalog tables: only where the card recommends what the model's own config and llama.cpp's defaults don't give", () => {
  const tables = Object.fromEntries(Object.entries(WEBGL_MODEL_META).map(([name, meta]) => [name, "sampling" in meta ? meta.sampling : undefined]))
  // Their own config holds the card's values.
  for (const name of ["LiquidAI/LFM3-1.7B-GGUF", "LiquidAI/LFM3-VL-2B-ONNX", "LiquidAI/LFM2.5-VL-3B-GGUF", "LiquidAI/LFM2.5-VL-3B-ONNX"]) {
    assert.equal(tables[name], undefined, name)
  }
  // Only the values each card names.
  assert.deepEqual(tables["onnx-community/LFM3-1.7B-ONNX"], { temperature: 0.1, top_k: 50, repetition_penalty: 1.1 })
  assert.deepEqual(tables["LiquidAI/LFM3-VL-2B-GGUF"], { temperature: 0.1, top_p: 1, top_k: 50, min_p: 0, repetition_penalty: 1.1 })
  assert.deepEqual(tables["LiquidAI/LFM2.5-1.2B-Thinking-ONNX"], { temperature: 0.05, top_k: 50, repetition_penalty: 1.05 })
  assert.deepEqual(tables["LiquidAI/LFM2.5-VL-450M-GGUF"], { temperature: 0.1, min_p: 0.15, repetition_penalty: 1.05 })
  assert.deepEqual(tables["LiquidAI/LFM2-1.2B-Tool-GGUF"], { temperature: 0 })
  assert.deepEqual(WEBGL_MODEL_META["unsloth/Qwen3.5-2B-GGUF"].thinkingSampling, {
    temperature: 1,
    top_k: 20,
    top_p: 0.95,
    min_p: 0,
    presence_penalty: 1.5,
    repetition_penalty: 1
  })
  // Every catalog ONNX build lists its generation_config.json.
  for (const meta of Object.values(WEBGL_MODEL_META)) {
    if (meta.files.kind === "onnx") assert.deepEqual(meta.files.generation, { repo: meta.files.config.repo, path: "generation_config.json" }, meta.name)
  }
})
