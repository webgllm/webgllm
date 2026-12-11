/**
 * The tokens that end a reply, as llama.cpp builds its end-of-generation
 * set (llama.cpp src/llama-vocab.cpp, `special_eog_ids`): the eos, eot and
 * eom tokens, every token whose text is in its list, and the FIM pad, repo
 * and file-separator tokens, less its two exceptions. The ids llama.cpp
 * reads from a GGUF header, or its converter (gguf-py/gguf/vocab.py)
 * finds in tokenizer_config.json, tokenizer.json and config.json.
 */

/** Token texts that end generation (llama-vocab.cpp's list; its FLINT-only `<|user|>`/`<|observation|>` aside). */
const EOG_TEXTS = [
  "<|eot_id|>",
  "<|eot|>",
  "<|im_end|>",
  "<|end|>",
  "<|return|>",
  "<|call|>",
  "<|flush|>",
  "<|calls|>",
  "<end_of_turn>",
  "<|endoftext|>",
  "</s>",
  "<|eom_id|>",
  "<EOT>",
  "_<EOT>",
  "[EOT]",
  "[EOS]",
  "<|end_of_text|>",
  "<end_of_utterance>",
  "<eos>",
  "<turn|>",
  "<|tool_response>",
  "<｜end▁of▁sentence｜>",
  "[e~[",
  "<|ifm|im_end|>"
]

/** The FIM tokens that end generation, found by text where the header doesn't name them. */
const FIM_PAD = ["<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]"]
const FIM_REP = ["<|fim_repo|>", "<|repo_name|>", "<fim-repo>", "<REPO>", "<reponame>"]
const FIM_SEP = ["<|file_sep|>", "<|plamo:file_separator|>"]

/** Ids a GGUF header names (`tokenizer.ggml.*_token_id`); they take the place of those found otherwise. */
export type VocabIds = {
  eos?: number
  eot?: number
  eom?: number
  fimPad?: number
  fimRep?: number
  fimSep?: number
}

/** The GGUF header's ids, by llama.cpp's keys (src/llama-arch.cpp). */
export function ggufVocabIds(metadata: ReadonlyMap<string, unknown>): VocabIds {
  const id = (key: string) => {
    const value = metadata.get(`tokenizer.ggml.${key}_token_id`)
    return typeof value === "number" ? value : undefined
  }
  const out: VocabIds = {}
  for (const [name, key] of [["eos", "eos"], ["eot", "eot"], ["eom", "eom"], ["fimPad", "fim_pad"], ["fimRep", "fim_rep"], ["fimSep", "fim_sep"]] as const) {
    const value = id(key)
    if (value !== undefined) out[name] = value
  }
  return out
}

type AddedToken = { id: number; content: string }

/**
 * The eos and eot ids as llama.cpp's converter writes them for a Hugging
 * Face model (gguf-py/gguf/vocab.py): tokenizer_config's eos_token (its
 * sep_token where it has none), an added token; a trailing special token of
 * tokenizer.json's TemplateProcessing becomes the eos, the old one the eot;
 * config.json's integer eos_token_id where no added token was found.
 */
export function convertedVocabIds(o: {
  tokenizerJson: object
  tokenizerConfig: Record<string, unknown>
  modelConfig?: Record<string, unknown>
  nameOf: (value: unknown) => string | undefined
}): VocabIds {
  const json = o.tokenizerJson as { added_tokens?: Array<AddedToken>; post_processor?: unknown }
  const added = json.added_tokens ?? []
  let eos = o.nameOf(o.tokenizerConfig.eos_token) ?? o.nameOf(o.tokenizerConfig.sep_token)
  let eot: string | undefined
  const post = json.post_processor as { processors?: unknown[] } | null | undefined
  for (const processor of post ? (post.processors ?? [post]) : []) {
    const p = processor as { type?: unknown; single?: Array<{ SpecialToken?: { id?: unknown } }> }
    if (p.type !== "TemplateProcessing" || !Array.isArray(p.single) || p.single.length <= 1) continue
    const last = p.single[p.single.length - 1]?.SpecialToken?.id
    if (typeof last === "string" && last !== eos) {
      eot ??= eos
      eos = last
    }
  }
  const idOf = (content: string | undefined) => content === undefined ? undefined : added.find((t) => t.content === content)?.id
  const out: VocabIds = {}
  const eosId = idOf(eos)
  const configured = o.modelConfig?.eos_token_id ?? (o.modelConfig?.text_config as { eos_token_id?: unknown } | undefined)?.eos_token_id
  if (eosId !== undefined) out.eos = eosId
  else if (typeof configured === "number" && Number.isInteger(configured) && configured >= 0) out.eos = configured
  const eotId = idOf(eot)
  if (eotId !== undefined) out.eot = eotId
  return out
}

/** llama.cpp's end-of-generation set for a vocabulary. */
export function endOfGenerationIds(ids: VocabIds, vocab: { tokenToId: (text: string) => number | undefined; idToToken: (id: number) => string | undefined }): Set<number> {
  const first = (texts: string[]) => {
    for (const text of texts) {
      const id = vocab.tokenToId(text)
      if (id !== undefined) return id
    }
    return undefined
  }
  const eog = new Set<number>()
  for (const id of [ids.fimPad ?? first(FIM_PAD), ids.fimRep ?? first(FIM_REP), ids.fimSep ?? first(FIM_SEP)]) {
    if (id !== undefined) eog.add(id)
  }
  for (const text of EOG_TEXTS) {
    const id = vocab.tokenToId(text)
    if (id !== undefined) eog.add(id)
  }
  for (const id of [ids.eos, ids.eot, ids.eom]) if (id !== undefined && id >= 0) eog.add(id)
  const textOf = (id: number) => vocab.idToToken(id)
  const texts = new Map([...eog].map((id) => [textOf(id), id] as const))
  // `<|end|>` isn't an end where `<|return|>` and `<|call|>` (or `<|calls|>` and `<|flush|>`) are.
  const call = texts.has("<|call|>") || texts.has("<|calls|>")
  if (texts.has("<|end|>") && ((texts.has("<|return|>") && call) || (call && texts.has("<|flush|>")))) eog.delete(texts.get("<|end|>")!)
  // `</s>` is an ordinary token beside these markers.
  const normalS = vocab.tokenToId('<rfl:parameter name="') !== undefined || texts.has("<|tool_response>") || texts.has("<|plamo:eos|>")
  if (normalS && texts.has("</s>")) eog.delete(texts.get("</s>")!)
  return eog
}
