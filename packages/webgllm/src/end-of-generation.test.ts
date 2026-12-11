import assert from "node:assert/strict"
import { test } from "node:test"
import { convertedVocabIds, endOfGenerationIds, ggufVocabIds } from "./end-of-generation.js"
import { loadTokenizer } from "./tokenizer.js"

const vocabOf = (tokens: Record<string, number>) => {
  const byId = new Map(Object.entries(tokens).map(([text, id]) => [id, text]))
  return { tokenToId: (text: string) => tokens[text], idToToken: (id: number) => byId.get(id) }
}

test("Qwen's vocabulary ends on <|im_end|>, <|endoftext|> and its FIM pad, repo and file-separator tokens", () => {
  const vocab = vocabOf({ "<|endoftext|>": 151643, "<|im_start|>": 151644, "<|im_end|>": 151645, "<|fim_pad|>": 151662, "<|repo_name|>": 151663, "<|file_sep|>": 151664, "<think>": 151667 })
  assert.deepEqual([...endOfGenerationIds({ eos: 151645 }, vocab)].sort(), [151643, 151645, 151662, 151663, 151664])
})

test("the eos, eot and eom ids end generation whatever their text", () => {
  const vocab = vocabOf({ "<custom_end>": 5, "<turn_end>": 6, "<msg_end>": 7 })
  assert.deepEqual([...endOfGenerationIds({ eos: 5, eot: 6, eom: 7 }, vocab)].sort(), [5, 6, 7])
})

test("llama.cpp's exceptions: <|end|> beside <|return|> and <|call|>, </s> beside <|tool_response>", () => {
  const harmony = vocabOf({ "<|end|>": 1, "<|return|>": 2, "<|call|>": 3 })
  assert.deepEqual([...endOfGenerationIds({}, harmony)].sort(), [2, 3])
  const gemma = vocabOf({ "</s>": 1, "<|tool_response>": 2, "<eos>": 3 })
  assert.deepEqual([...endOfGenerationIds({}, gemma)].sort(), [2, 3])
  assert.deepEqual([...endOfGenerationIds({}, vocabOf({ "</s>": 1 }))], [1])
})

test("a GGUF header's ids are read by llama.cpp's keys", () => {
  const metadata = new Map<string, unknown>([["tokenizer.ggml.eos_token_id", 7], ["tokenizer.ggml.eot_token_id", 8], ["tokenizer.ggml.fim_pad_token_id", 9], ["tokenizer.ggml.bos_token_id", 1]])
  assert.deepEqual(ggufVocabIds(metadata), { eos: 7, eot: 8, fimPad: 9 })
})

test("the converter's rules: tokenizer_config's eos, a trailing post-processor token, config.json's eos", () => {
  const nameOf = (v: unknown) => typeof v === "string" ? v : undefined
  const added = [{ id: 3, content: "<|im_end|>" }, { id: 4, content: "<eos>" }]
  assert.deepEqual(convertedVocabIds({ tokenizerJson: { added_tokens: added }, tokenizerConfig: { eos_token: "<|im_end|>" }, nameOf }), { eos: 3 })
  const post = { type: "TemplateProcessing", single: [{ Sequence: { id: "A" } }, { SpecialToken: { id: "<eos>" } }] }
  assert.deepEqual(convertedVocabIds({ tokenizerJson: { added_tokens: added, post_processor: post }, tokenizerConfig: { eos_token: "<|im_end|>" }, nameOf }), { eos: 4, eot: 3 })
  assert.deepEqual(convertedVocabIds({ tokenizerJson: { added_tokens: added }, tokenizerConfig: {}, modelConfig: { eos_token_id: 9 }, nameOf }), { eos: 9 })
  // config.json counts only where tokenizer_config's eos isn't an added token.
  assert.deepEqual(convertedVocabIds({ tokenizerJson: { added_tokens: added }, tokenizerConfig: { eos_token: "<|im_end|>" }, modelConfig: { eos_token_id: 9 }, nameOf }), { eos: 3 })
})

test("the tokenizer's end set has every end token the vocabulary holds", () => {
  const tokenizer = loadTokenizer({
    tokenizerJson: {
      model: { type: "BPE", vocab: { x: 0 }, merges: [], unk_token: "x" },
      normalizer: null, pre_tokenizer: null, post_processor: null, decoder: null,
      added_tokens: [
        { id: 7, content: "<|endoftext|>", special: true, normalized: false },
        { id: 9, content: "<|im_end|>", special: true, normalized: false },
        { id: 17, content: "<|pad|>", special: true, normalized: false }
      ]
    },
    tokenizerConfig: { eos_token: "<|im_end|>", pad_token: "<|pad|>" },
    chatTemplate: "{{ messages[0].content }}"
  })
  assert.deepEqual([...tokenizer.endOfGeneration].sort(), [7, 9])
  assert.equal(tokenizer.isEndOfGeneration(7), true)
  assert.equal(tokenizer.isEndOfGeneration(17), false)
})
