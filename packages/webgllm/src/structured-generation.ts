import { tokenAllowed } from "./constraint/index.js"
import type { Constraint } from "./constraint/index.js"

/**
 * Keep reasoning separate from the schema-constrained answer. Every
 * end-of-generation token is refused in the reasoning, and taken where the
 * schema takes its end, as llama.cpp's grammar takes any of them once it
 * can end (llama.cpp src/llama-grammar.cpp, llama_vocab_is_eog).
 *
 * `tags`: tokens the reply's grammar names as tokens (the chat format's
 * think tags and call marker), which the answer never draws: llama.cpp
 * matches a token a grammar names only against its token rules, never its
 * characters (llama_grammar_reject_step, `tok.opaque`), so a JSON string in
 * its answer can't hold one, though its text would read as characters.
 */
export class StructuredGeneration {
  private reasoning: boolean
  private readonly thinkingMask: Uint32Array
  private readonly ends: readonly number[]
  private readonly tags: readonly number[]

  constructor(
    private readonly constraint: Constraint,
    endOfGeneration: Iterable<number>,
    private readonly thinkEnd: number | null,
    startsInThinking: boolean,
    vocabSize: number,
    tags: Iterable<number> = []
  ) {
    this.reasoning = startsInThinking
    this.ends = [...endOfGeneration].filter((id) => id >= 0 && id < vocabSize)
    this.tags = [...tags].filter((id) => id >= 0 && id < vocabSize)
    this.thinkingMask = new Uint32Array(Math.ceil(vocabSize / 32)).fill(0xffffffff)
    for (const id of this.ends) this.thinkingMask[id >>> 5] &= ~(1 << (id & 31))
  }

  get answering() { return !this.reasoning }
  get complete() { return !this.reasoning && this.constraint.complete }

  /** The schema's mask with every end-of-generation token where it takes its own end, and no tag. */
  private withEnds(mask: Uint32Array): Uint32Array {
    const ends = tokenAllowed(mask, this.constraint.eosTokenId)
    if (!ends && !this.tags.some((id) => tokenAllowed(mask, id))) return mask
    if (this.ended?.from === mask) return this.ended.mask
    const out = this.withEndsOf(mask, ends)
    this.ended = { from: mask, mask: out }
    return out
  }
  private ended: { from: Uint32Array; mask: Uint32Array } | undefined

  /** In the reasoning, `refused`: tokens that would close it with answer text after (see closesWithText). */
  mask(refused?: readonly number[]): Uint32Array {
    if (!this.reasoning) return this.withEnds(this.constraint.computeMask())
    if (!refused?.length) return this.thinkingMask
    let mask = this.refusing.get(refused)
    if (!mask) {
      mask = this.thinkingMask.slice()
      for (const id of refused) mask[id >>> 5] &= ~(1 << (id & 31))
      this.refusing.set(refused, mask)
    }
    return mask
  }
  private refusing = new Map<readonly number[], Uint32Array>()

  /**
   * `closedAsText`: the token ended the reasoning as the reply reader reads
   * it without being the marker (a `</think>` written in ordinary tokens):
   * the answer, held to its schema, starts with the next token.
   */
  observe(token: number, closedAsText = false) {
    if (this.reasoning) {
      if (token === this.thinkEnd || closedAsText) this.reasoning = false
    } else this.constraint.accept(this.ends.includes(token) ? this.constraint.eosTokenId : token)
  }

  /** Masks for hypothetical answer prefixes; rejected drafts never touch live state. */
  previewAnswerDrafts(proposed: readonly number[]): { drafts: number[]; masks: Uint32Array[] } {
    if (this.reasoning) throw new Error("Answer drafts require the structured-answer phase.")
    const preview = this.constraint.clone()
    const drafts: number[] = []
    const masks: Uint32Array[] = []
    try {
      const next = () => {
        const mask = preview.computeMask()
        return this.withEndsOf(mask, tokenAllowed(mask, preview.eosTokenId))
      }
      masks.push(next())
      for (const token of proposed) {
        // An end is drawn after the last forwarded row rather than drafted into KV.
        if (token === preview.eosTokenId || this.ends.includes(token) || !tokenAllowed(masks[masks.length - 1], token)) break
        preview.accept(token)
        drafts.push(token)
        masks.push(next())
      }
      return { drafts, masks }
    } finally { preview.dispose() }
  }

  /** As withEnds, into a fresh array (a preview's masks outlive its constraint). */
  private withEndsOf(mask: Uint32Array, ends: boolean): Uint32Array {
    const out = mask.slice()
    if (ends) for (const id of this.ends) if (id >>> 5 < out.length) out[id >>> 5] |= 1 << (id & 31)
    for (const id of this.tags) if (id >>> 5 < out.length) out[id >>> 5] &= ~(1 << (id & 31))
    return out
  }

  dispose() { this.constraint.dispose() }
}

/** Apply the same mask to full CPU logits as GPU candidate selection uses. */
export function maskLogits(logits: Float32Array, mask: Uint32Array) {
  for (let id = 0; id < logits.length; id++) {
    if (((mask[id >>> 5] ?? 0) & (1 << (id & 31))) === 0) logits[id] = -Infinity
  }
}
