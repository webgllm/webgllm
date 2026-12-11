/** Picking the next token from logits, as the package's other runtimes do. */

import { DEFAULT_REPEAT_LAST_N, PenaltyWindow } from "./penalty-window.js"

/** The sampling a reply is drawn with, every field resolved (see resolveSampling in model-sampling.ts). */
export type Sampling = {
  temperature: number
  top_k: number
  repetition_penalty: number
  /** Nucleus sampling: the likeliest tokens up to this probability; 1 disables it. */
  top_p: number
  /** Minimum probability relative to the most likely token; zero disables it. */
  min_p: number
  /** Subtracted once from each token in the window (see repeat_last_n). */
  presence_penalty: number
  /** Subtracted from each token in the window once for each time it's there, as llama.cpp's penalty_freq. */
  frequency_penalty: number
  /**
   * How many of the last tokens the penalties look at, prompt included
   * (llama.cpp's repeat_last_n): 0 for none, -1 for all.
   */
  repeat_last_n: number
}

/**
 * Some of a Sampling's fields: what a request sets, or a model's table
 * (model-meta.ts), or a model's own config (model-sampling.ts). What none
 * of them set is llama.cpp's default (LLAMA_SAMPLING).
 */
export type SamplingSettings = Partial<Sampling>

/**
 * llama.cpp's built-in defaults: common_params_sampling in common/common.h
 * (llama.cpp master 62e9a6c), for the samplers webgllm has.
 */
export const LLAMA_SAMPLING: Readonly<Sampling> = {
  temperature: 0.8,
  top_k: 40,
  top_p: 0.95,
  min_p: 0.05,
  repetition_penalty: 1,
  presence_penalty: 0,
  frequency_penalty: 0,
  repeat_last_n: DEFAULT_REPEAT_LAST_N
}

/**
 * A sampler for one reply. It applies the repetition penalty to the last
 * tokens it's told it has seen (the prompt's, then the reply's: see
 * penalty-window.ts), keeps the top_k likeliest tokens, cuts them with
 * top_p and min_p, and draws one at the temperature (greedy at 0).
 */
export function createSampler({
  temperature,
  top_k,
  repetition_penalty,
  top_p,
  min_p,
  presence_penalty,
  frequency_penalty,
  repeat_last_n
}: Sampling) {
  const window = new PenaltyWindow(repeat_last_n)
  return {
    /** Tokens read or written, in order: the prompt, then each one drawn. */
    see(tokens: Iterable<number>, output = false) {
      window.push(tokens, output)
    },
    /**
     * The distribution the next token is drawn from: the kept tokens
     * (indices into `logits`) and their probabilities, after the penalties,
     * top-k, top-p, min-p and the temperature, in llama.cpp's order (one
     * token at probability 1 when greedy). Changes `logits`. `penalize` false leaves out the repetition
     * and presence penalties (for logits a GPU already penalized).
     */
    distribution(logits: Float32Array, penalize = true): { ids: Int32Array; p: Float32Array } {
      if (penalize && (repetition_penalty !== 1 || presence_penalty !== 0 || frequency_penalty !== 0)) {
        for (const [token, count] of window.counted()) {
          if (token < 0 || token >= logits.length) continue
          const x = logits[token]
          if (repetition_penalty !== 1) logits[token] = x < 0 ? x * repetition_penalty : x / repetition_penalty
          // (Every token in the window, the prompt's too, as llama.cpp applies them.)
          logits[token] -= count * frequency_penalty + presence_penalty
        }
      }
      const k = Math.max(
        1,
        Math.min(top_k > 0 ? top_k : logits.length, logits.length)
      )
      let keptIds: Int32Array
      let kept: Float32Array
      if (k >= logits.length) {
        // Every token kept (no top-k): no selection to make.
        keptIds = new Int32Array(k)
        for (let i = 0; i < k; i++) keptIds[i] = i
        kept = logits.slice()
      } else {
        // The k largest, in no order: replace the smallest kept when beaten.
        // A min-heap of slots finds it, ties to the lowest slot.
        keptIds = new Int32Array(k)
        kept = new Float32Array(k).fill(-Infinity)
        const heap = new Int32Array(k)
        for (let j = 0; j < k; j++) heap[j] = j
        for (let i = 0; i < logits.length; i++) {
          const x = logits[i]
          const slot = heap[0]
          if (!(x > kept[slot])) continue
          kept[slot] = x
          keptIds[slot] = i
          // Sift the slot down to its place.
          let at = 0
          for (;;) {
            let child = 2 * at + 1
            if (child >= k) break
            const right = child + 1
            if (right < k && below(kept, heap[right], heap[child])) child = right
            if (!below(kept, heap[child], slot)) break
            heap[at] = heap[child]
            at = child
          }
          heap[at] = slot
        }
      }
      let best = 0
      for (let j = 1; j < k; j++) if (kept[j] > kept[best]) best = j
      if (temperature <= 0) {
        return { ids: Int32Array.of(keptIds[best]), p: Float32Array.of(1) }
      }
      const max = kept[best]
      // llama.cpp's order: top-p, then min-p, on the distribution as it is,
      // and the temperature last, on the tokens they leave.
      const weight = new Float32Array(k)
      let total = 0
      for (let j = 0; j < k; j++) {
        weight[j] = Math.exp(kept[j] - max)
        total += weight[j]
      }
      if (top_p < 1) {
        // Zero weights change neither the share nor the total: skipped.
        const order = descending(weight)
        let share = 0
        let cut = false
        for (let o = 0; o < order.length; o++) {
          const j = order[o]
          if (cut) weight[j] = 0
          else {
            share += weight[j] / total
            cut = share >= top_p
          }
        }
      }
      // Softmax weights are relative to the largest logit, whose weight is 1.
      if (min_p > 0) for (let j = 0; j < k; j++) if (weight[j] < min_p) weight[j] = 0
      let left = 0
      for (let j = 0; j < k; j++) {
        kept[j] = weight[j] > 0 ? Math.exp((kept[j] - max) / temperature) : 0
        left += kept[j]
      }
      for (let j = 0; j < k; j++) kept[j] /= left
      return { ids: keptIds, p: kept }
    },
    /** The next token. Changes `logits`. */
    sample(logits: Float32Array, random: () => number = Math.random): number {
      return draw(this.distribution(logits), random)
    }
  }
}

/** Whether slot `a` holds less than slot `b`, ties to the lower slot. */
const below = (kept: Float32Array, a: number, b: number) =>
  kept[a] < kept[b] || (kept[a] === kept[b] && a < b)

/**
 * Indices of `weights`' nonzero entries (the weights are nonnegative), from
 * largest to smallest, ties in index order, as a stable sort gives. A
 * radix sort on the weights' bits: nonnegative floats order as their bits
 * do, and it's much faster than a comparator over a whole vocabulary.
 */
function descending(weights: Float32Array): Int32Array {
  const n = weights.length
  const bits = new Uint32Array(weights.buffer, weights.byteOffset, n)
  let order = new Int32Array(n)
  let keys = new Uint32Array(n)
  let m = 0
  for (let j = 0; j < n; j++) {
    if (!(weights[j] > 0)) continue
    order[m] = j
    keys[m++] = 0x7fffffff - bits[j]
  }
  let nextOrder = new Int32Array(m)
  let nextKeys = new Uint32Array(m)
  const count = new Int32Array(2048)
  for (let shift = 0; shift < 32; shift += 11) {
    count.fill(0)
    for (let i = 0; i < m; i++) count[(keys[i] >>> shift) & 2047]++
    for (let d = 0, sum = 0; d < 2048; d++) {
      const c = count[d]
      count[d] = sum
      sum += c
    }
    for (let i = 0; i < m; i++) {
      const at = count[(keys[i] >>> shift) & 2047]++
      nextOrder[at] = order[i]
      nextKeys[at] = keys[i]
    }
    ;[order, nextOrder] = [nextOrder, order]
    ;[keys, nextKeys] = [nextKeys, keys]
  }
  return order.subarray(0, m)
}

/**
 * The distribution of the token llama.cpp samples under a grammar
 * (common/sampling.cpp, common_sampler_sample with grammar_first false):
 * the sampler's chain draws from `unmasked`; a token the grammar allows is
 * kept, and one it refuses is drawn again from the chain run on the
 * grammar's tokens (`masked`, asked for only then). So each allowed token
 * has its unmasked probability, plus the refused probability times its
 * masked one. Drawing from this, or verifying a draft against it (verify),
 * gives llama.cpp's tokens in distribution.
 */
export function grammarMixture(
  unmasked: { ids: Int32Array; p: Float32Array },
  masked: () => { ids: Int32Array; p: Float32Array },
  allowed: (token: number) => boolean
): { ids: Int32Array; p: Float32Array } {
  let refused = 0
  for (let j = 0; j < unmasked.ids.length; j++) if (unmasked.p[j]! > 0 && !allowed(unmasked.ids[j]!)) refused += unmasked.p[j]!
  if (refused === 0) return unmasked
  const mixed = new Map<number, number>()
  for (let j = 0; j < unmasked.ids.length; j++) {
    const id = unmasked.ids[j]!
    if (unmasked.p[j]! > 0 && allowed(id)) mixed.set(id, unmasked.p[j]!)
  }
  const again = masked()
  for (let j = 0; j < again.ids.length; j++) {
    const id = again.ids[j]!
    if (again.p[j]! > 0 && allowed(id)) mixed.set(id, (mixed.get(id) ?? 0) + refused * again.p[j]!)
  }
  return { ids: Int32Array.from(mixed.keys()), p: Float32Array.from(mixed.values()) }
}

/** A token drawn from a distribution (see `distribution`). */
export function draw(
  d: { ids: Int32Array; p: Float32Array },
  random: () => number = Math.random
): number {
  let left = random()
  let best = 0
  for (let j = 0; j < d.p.length; j++) {
    if (d.p[j] > d.p[best]) best = j
    left -= d.p[j]
    if (left <= 0 && d.p[j] > 0) return d.ids[j]
  }
  return d.ids[best]
}

/**
 * Speculative sampling's step for a drafted token (the draft proposes one
 * token for sure): keep it with the probability `d` gives it; otherwise draw
 * from `d` without it. The tokens kept or drawn are distributed exactly as
 * draws from `d` would be. Returns whether the draft was kept, and if not,
 * the token drawn instead.
 */
export function verify(
  d: { ids: Int32Array; p: Float32Array },
  drafted: number,
  random: () => number = Math.random
): { kept: true } | { kept: false; token: number } {
  let j = -1
  for (let i = 0; i < d.ids.length; i++) if (d.ids[i] === drafted) j = i
  const pd = j < 0 ? 0 : d.p[j]
  if (pd >= 1 || (pd > 0 && random() < pd)) return { kept: true }
  if (j < 0) return { kept: false, token: draw(d, random) }
  const rest = d.p.slice()
  rest[j] = 0
  const total = 1 - pd
  for (let i = 0; i < rest.length; i++) rest[i] /= total
  return { kept: false, token: draw({ ids: d.ids, p: rest }, random) }
}

/**
 * The token at `u` (in [0, 1)) of `d`'s cumulative distribution, with its
 * tokens taken in ascending id order: the same token for the same
 * distribution, whatever order its candidates were read back in (seeded
 * sampling; see seeded-random.ts).
 */
export function drawAt(d: { ids: Int32Array; p: Float32Array }, u: number): number {
  const n = d.ids.length
  let ordered = true
  for (let j = 1; j < n && ordered; j++) ordered = d.ids[j] > d.ids[j - 1]
  const order = ordered ? null : Array.from({ length: n }, (_, j) => j).sort((a, b) => d.ids[a] - d.ids[b])
  let left = u
  let best = order ? order[0] : 0
  for (let k = 0; k < n; k++) {
    const j = order ? order[k] : k
    if (d.p[j] > d.p[best]) best = j
    left -= d.p[j]
    if (left < 0 && d.p[j] > 0) return d.ids[j]
  }
  return d.ids[best]
}

/**
 * verify for seeded sampling: the token at `u` is drawn (drawAt), and the
 * draft is kept exactly when it's that token. Kept with the probability
 * `d` gives it, and replaced by a draw from `d` without it otherwise, as
 * verify does; and a reply's tokens don't depend on which were drafted.
 */
export function verifyAt(
  d: { ids: Int32Array; p: Float32Array },
  drafted: number,
  u: number
): { kept: true } | { kept: false; token: number } {
  const token = drawAt(d, u)
  return token === drafted ? { kept: true } : { kept: false, token }
}

/**
 * The log probabilities of a position's tokens, from its logits (copied:
 * the sampler changes them after): the model's own distribution, before
 * temperature, top-k and the penalties. Returns what a chosen token's
 * entry is, with the `top` likeliest tokens beside it, as OpenAI reports
 * them (fewer when fewer tokens are allowed). `entry` names a token (its
 * text and bytes).
 */
export function logprobsOf<Entry>(
  logits: Float32Array,
  top: number,
  entry: (token: number, logprob: number) => Entry
): (token: number) => Entry & { top_logprobs: Array<Entry> } {
  const kept = logits.slice()
  let max = -Infinity
  for (let i = 0; i < kept.length; i++) if (kept[i] > max) max = kept[i]
  let sum = 0
  for (let i = 0; i < kept.length; i++) sum += Math.exp(kept[i] - max)
  const logZ = max + Math.log(sum)
  // The `top` largest, likeliest first.
  const best: Array<number> = []
  for (let i = 0; i < kept.length && top > 0; i++) {
    const x = kept[i]
    // (A masked token isn't an alternative: it can't be written.)
    if (!(x > -Infinity)) continue
    if (best.length === top && !(x > kept[best[top - 1]])) continue
    let at = best.length
    while (at > 0 && x > kept[best[at - 1]]) at--
    best.splice(at, 0, i)
    if (best.length > top) best.pop()
  }
  const alternatives = best.map((i) => entry(i, kept[i] - logZ))
  return (token) => ({ ...entry(token, kept[token] - logZ), top_logprobs: alternatives })
}
