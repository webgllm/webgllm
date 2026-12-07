import { tokenAllowed } from "./constraint/index.js"
import type { Constraint } from "./constraint/index.js"

/** Keep reasoning separate from the schema-constrained answer. */
export class StructuredGeneration {
  private reasoning: boolean
  private readonly thinkingMask: Uint32Array

  constructor(
    private readonly constraint: Constraint,
    eos: number,
    private readonly thinkEnd: number | null,
    startsInThinking: boolean,
    vocabSize: number
  ) {
    this.reasoning = startsInThinking
    this.thinkingMask = new Uint32Array(Math.ceil(vocabSize / 32)).fill(0xffffffff)
    this.thinkingMask[eos >>> 5] &= ~(1 << (eos & 31))
  }

  get answering() { return !this.reasoning }
  get complete() { return !this.reasoning && this.constraint.complete }

  /** In the reasoning, `refused`: tokens that would close it with answer text after (see closesWithText). */
  mask(refused?: readonly number[]): Uint32Array {
    if (!this.reasoning) return this.constraint.computeMask()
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
    } else this.constraint.accept(token)
  }

  /** Masks for hypothetical answer prefixes; rejected drafts never touch live state. */
  previewAnswerDrafts(proposed: readonly number[]): { drafts: number[]; masks: Uint32Array[] } {
    if (this.reasoning) throw new Error("Answer drafts require the structured-answer phase.")
    const preview = this.constraint.clone()
    const drafts: number[] = []
    const masks: Uint32Array[] = []
    try {
      masks.push(preview.computeMask().slice())
      for (const token of proposed) {
        // EOS is drawn after the last forwarded row rather than drafted into KV.
        if (token === preview.eosTokenId || !tokenAllowed(masks[masks.length - 1], token)) break
        preview.accept(token)
        drafts.push(token)
        masks.push(preview.computeMask().slice())
      }
      return { drafts, masks }
    } finally { preview.dispose() }
  }

  dispose() { this.constraint.dispose() }
}

/** Apply the same mask to full CPU logits as GPU candidate selection uses. */
export function maskLogits(logits: Float32Array, mask: Uint32Array) {
  for (let id = 0; id < logits.length; id++) {
    if (((mask[id >>> 5] ?? 0) & (1 << (id & 31))) === 0) logits[id] = -Infinity
  }
}
