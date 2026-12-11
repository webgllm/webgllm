/**
 * A reply's sampling, as llama.cpp picks it (master 62e9a6c). From first to
 * last, what decides each field:
 *
 * 1. what the request sets;
 * 2. the model's table in the catalog (model-meta.ts): kept only where the
 *    model card recommends values its own config doesn't give;
 * 3. the model's own config: a GGUF's `general.sampling.*` keys, read as
 *    common_init_sampler_from_model reads them (common/common.cpp), or an
 *    ONNX model's generation_config.json, read as the GGUF that llama.cpp's
 *    converter would write from it would be (gguf-py/gguf/metadata.py);
 * 4. llama.cpp's built-in defaults (LLAMA_SAMPLING, common/common.h).
 *
 * llama.cpp also reads `general.sampling.sequence` (the samplers' order),
 * `general.sampling.xtc_probability` and `xtc_threshold` (XTC), and
 * `general.sampling.mirostat`, `mirostat_tau` and `mirostat_eta`. webgllm
 * has none of those samplers and keeps llama.cpp's default order, so it
 * ignores those keys (no catalog GGUF sets them).
 */

import type { GgufValue } from "./gguf.js"
import { LLAMA_SAMPLING, type Sampling, type SamplingSettings } from "./sampler.js"

/** The `general.sampling.*` keys webgllm reads: each one's field, and whether llama.cpp reads it as an integer. */
const GGUF_KEYS: ReadonlyArray<readonly [key: string, field: keyof Sampling, integer: boolean]> = [
  ["general.sampling.top_k", "top_k", true],
  ["general.sampling.top_p", "top_p", false],
  ["general.sampling.min_p", "min_p", false],
  ["general.sampling.temp", "temperature", false],
  ["general.sampling.penalty_last_n", "repeat_last_n", true],
  ["general.sampling.penalty_repeat", "repetition_penalty", false]
]

/**
 * A metadata value as llama_model_meta_val_str gives it (gguf_kv_to_str in
 * src/llama-impl.cpp): a number as std::to_string writes it ("%f", six
 * decimals: a float32 0.1 is "0.100000"), a string as it is; anything else
 * isn't a number.
 */
function metaString(value: GgufValue | undefined): string | undefined {
  if (typeof value === "number") return Number.isInteger(value) ? String(value) : value.toFixed(6)
  if (typeof value === "string") return value
  return undefined
}

/**
 * The sampling a GGUF's metadata sets, as common_init_sampler_from_model
 * reads it: each key's value parsed with strtol (an integer) or strtof, and
 * left out where it doesn't parse.
 */
export function samplingFromGgufKeys(metadata: ReadonlyMap<string, GgufValue>): SamplingSettings {
  const sampling: SamplingSettings = {}
  for (const [key, field, integer] of GGUF_KEYS) {
    const text = metaString(metadata.get(key))
    if (text === undefined) continue
    const value = integer ? Number.parseInt(text, 10) : Number.parseFloat(text)
    if (!Number.isNaN(value)) sampling[field] = value
  }
  return sampling
}

/**
 * The `general.sampling.*` keys llama.cpp's converter writes from a
 * generation_config.json (Metadata.load in gguf-py/gguf/metadata.py, with
 * GGUFWriter's types: integers as int32, the rest as float32). It reads
 * the fields alone: do_sample isn't read (a config without it isn't
 * greedy), and Transformers' own defaults aren't written.
 */
export function ggufKeysFromGenerationConfig(config: Record<string, unknown> | undefined): Map<string, GgufValue> {
  const keys = new Map<string, GgufValue>()
  if (!config) return keys
  const fields: ReadonlyArray<readonly [key: string, value: unknown, integer: boolean]> = [
    ["general.sampling.top_k", config.top_k, true],
    ["general.sampling.top_p", config.top_p, false],
    ["general.sampling.min_p", config.min_p, false],
    ["general.sampling.temp", config.temperature, false],
    ["general.sampling.penalty_last_n", config.penalty_last_n, true],
    ["general.sampling.penalty_repeat", config.penalty_repeat ?? config.repetition_penalty, false]
  ]
  for (const [key, value, integer] of fields) {
    if (typeof value !== "number" || !Number.isFinite(value)) continue
    if (integer) {
      if (Number.isInteger(value)) keys.set(key, value)
    } else keys.set(key, Math.fround(value))
  }
  return keys
}

/** An ONNX model's sampling from its generation_config.json, as from the GGUF converted from it. */
export const samplingFromGenerationConfig = (config: Record<string, unknown> | undefined): SamplingSettings =>
  samplingFromGgufKeys(ggufKeysFromGenerationConfig(config))

/**
 * A reply's sampling: each layer's fields over the ones before it, from
 * llama.cpp's defaults up (layers listed lowest first: the model's own
 * config, its table, the request). A field set to undefined sets nothing.
 */
export function resolveSampling(...layers: ReadonlyArray<SamplingSettings | undefined>): Sampling {
  const sampling: Sampling = { ...LLAMA_SAMPLING }
  for (const layer of layers) {
    if (!layer) continue
    for (const field of Object.keys(LLAMA_SAMPLING) as Array<keyof Sampling>) {
      const value = layer[field]
      if (value !== undefined) sampling[field] = value
    }
  }
  return sampling
}
