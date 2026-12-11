/**
 * LFM3's tokenizer and chat template, on Tokenizers.js and Hugging Face's
 * Jinja. Serves both builds: the GGUF one (LiquidAI/LFM3-1.7B's
 * tokenizer.json, 128k ids) and the ONNX one (a 49k-token trimmed
 * vocabulary). No Node APIs: it runs in a Web Worker.
 *
 * Matches Python `tokenizers` (ids, decoding) and transformers'
 * apply_chat_template (prompts) byte for byte; scripts/check-tokenizer.ts
 * checks both.
 */

import { Template } from "@huggingface/jinja"
import { chatTemplateOf } from "./chat-template.js"
import { Tokenizer as HfTokenizer } from "@huggingface/tokenizers"
import { convertedVocabIds, endOfGenerationIds, type VocabIds } from "./end-of-generation.js"

/** A tool call in a past assistant turn; arguments as an object. */
export type ChatToolCall = {
  id?: string
  type?: "function"
  function: { name: string; arguments: Record<string, unknown> }
}

/**
 * A part of a message's content as chat templates read it (transformers'
 * shape): text, or an image (its URL; templates that take images write
 * their image tokens for it).
 */
export type ChatContentPart =
  | { type: "text"; text: string }
  | { type: "image"; image: string; detail?: "low" | "high" | "auto" }

/** A chat message as the chat template reads it (transformers' shape). */
export type ChatMessage = {
  role: "system" | "user" | "assistant" | "tool"
  /** Text, or parts (a user message with images). */
  content: string | Array<ChatContentPart>
  /** The reply's thinking; LFM3's template keeps it for the current turn. */
  thinking?: string
  /** Another name for the thinking (LFM3's template reads either). */
  reasoning?: string
  /** The thinking as Qwen3.5's template reads it. */
  reasoning_content?: string
  tool_calls?: Array<ChatToolCall>
  /** A tool result's call, and its tool's name. */
  tool_call_id?: string
  name?: string
}

/** A tool as chat templates take it (OpenAI's function format). */
export type ChatTool = {
  type: "function"
  function: { name: string; description?: string; parameters?: unknown }
}

export type ChatTemplateOptions = {
  tools?: Array<ChatTool>
  /** The template's `enable_thinking`; its default (true) when left out. */
  enableThinking?: boolean
  /** Ends the prompt with the assistant's turn opening; false by default. */
  addGenerationPrompt?: boolean
  /** Keeps the thinking of earlier turns too (`preserve_thinking`). */
  preserveThinking?: boolean
  /**
   * A last assistant message is continued, as llama.cpp's
   * `continue_final_message` does: the chat before it, the assistant's turn
   * opening, then its thinking (an open `<think>` where it has thinking and
   * no text yet) and text, with nothing closing the turn.
   */
  continueFinalMessage?: boolean
  /** More template variables, by their names in the template. */
  [variable: string]: unknown
}

export type SpecialTokenIds = {
  /** `<|startoftext|>`; the chat template writes it itself. Qwen3.5 has none. */
  bos: number | null
  /** `<|im_end|>`, which ends every turn: the model's end token. */
  eos: number
  pad: number
  /** `<|endoftext|>` */
  endOfText: number | null
  /** `<|im_start|>` */
  imStart: number | null
  /** `<think>` and `</think>` */
  think: number | null
  thinkEnd: number | null
  /** `<tool_call>` and `</tool_call>` */
  toolCall: number | null
  toolCallEnd: number | null
}

/** Turns generated ids into text as they come. */
export type StreamDecoder = {
  /**
   * Adds the next id and returns the text it completes, "" while a
   * character is still split across ids (or for a skipped special token).
   */
  push: (id: number) => string
  /**
   * As push, saying also whether the piece ends with a special token's text
   * (`special`: that text), where the decoder renders special tokens: the
   * reply readers can tell a tag's token from the same text written in
   * ordinary tokens.
   */
  pushPiece: (id: number) => { text: string; special?: string }
  /** Returns whatever is held back (an unfinished character as U+FFFD). */
  flush: () => string
  /** Starts over, for the next reply. */
  reset: () => void
}

export type Tokenizer = {
  /**
   * Ids of `text`. Special tokens in it (`<|im_start|>`, `<think>`, ...)
   * become their ids, as transformers does. LFM3's post-processor adds no
   * tokens, so `addSpecialTokens` changes nothing; the chat template writes
   * `<|startoftext|>` itself.
   */
  encode: (
    text: string,
    options?: { addSpecialTokens?: boolean }
  ) => Array<number>
  /** Text of `ids`; ids the vocabulary doesn't have are left out. */
  decode: (
    ids: ArrayLike<number>,
    options?: { skipSpecialTokens?: boolean }
  ) => string
  /**
   * `special: "preserved"`: a special token's text is left out unless it's
   * one of `preservedTokens`, as llama.cpp's server renders a reply
   * (common_token_to_piece with special only for preserved tokens).
   */
  createStreamDecoder: (options?: {
    skipSpecialTokens?: boolean
    special?: "preserved"
  }) => StreamDecoder
  /**
   * The special tokens a reply's text keeps: the chat format's preserved
   * tokens, as llama.cpp's chat handler names them (its think tags and tool
   * call markers), those that are one token.
   */
  preservedTokens: ReadonlySet<number>
  /** The prompt for `messages`, as transformers' apply_chat_template writes it. */
  applyChatTemplate: (
    messages: Array<ChatMessage>,
    options?: ChatTemplateOptions
  ) => string
  /** The prompt's ids (apply_chat_template with tokenize=True). */
  encodeChat: (
    messages: Array<ChatMessage>,
    options?: ChatTemplateOptions
  ) => Array<number>
  tokenToId: (token: string) => number | undefined
  idToToken: (id: number) => string | undefined
  /**
   * The bytes token `id` stands for, from the vocabulary's own form of it:
   * part of a character when a character is split across tokens, which
   * decoding the token alone would lose. Empty for an id without a token.
   */
  tokenBytes: (id: number) => Uint8Array
  /** Ids `isSpecial` is true of: those decode skips when asked to. */
  isSpecial: (id: number) => boolean
  specialTokens: SpecialTokenIds
  /** The tokens that end a reply: llama.cpp's end-of-generation set (see end-of-generation.ts). */
  endOfGeneration: ReadonlySet<number>
  isEndOfGeneration: (id: number) => boolean
  /** Whether the chat template writes past turns' `tool_calls` (found once, by rendering one). */
  writesToolCalls: () => boolean
  /**
   * Whether it writes a turn's second tool call too: llama.cpp's
   * supports_parallel_tool_calls, the default for parallel calls.
   */
  writesParallelToolCalls: () => boolean
  /** One past the highest id the tokenizer knows (the model's may be more). */
  vocabSize: number
  /** Exact tokenizer data for the schema constraint runtime. */
  constraintTokenizer: { tokenizerJSON: object; eos_token_id: number; bos_token_id?: number; special_token_ids: number[] }
}

export type TokenizerFiles = {
  /** tokenizer.json, parsed. */
  tokenizerJson: object
  /** tokenizer_config.json, parsed: the special tokens' names. */
  tokenizerConfig?: Record<string, unknown>
  /** chat_template.jinja; tokenizer_config.json's `chat_template` if left out. */
  chatTemplate?: string
  /** A GGUF model's header ids (eos, eot, eom, FIM): llama.cpp reads them there. */
  vocabIds?: VocabIds
  /** config.json, parsed: its eos_token_id where tokenizer_config.json names none (llama.cpp's converter). */
  modelConfig?: Record<string, unknown>
}

/** LFM3's special tokens, for a tokenizer_config.json that doesn't name them. */
const DEFAULT_SPECIAL_TOKENS: Record<string, string> = {
  bos_token: "<|startoftext|>",
  eos_token: "<|im_end|>",
  pad_token: "<|pad|>"
}

type AddedTokenJson = { id: number; content: string; special?: boolean }

/**
 * Byte-level BPE's characters to the bytes they stand for (GPT-2's
 * bytes_to_unicode, reversed): printable bytes are themselves, the rest
 * are the code points from 256 on, in byte order.
 */
const BYTE_LEVEL: ReadonlyMap<string, number> = (() => {
  const printable = (b: number) => (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)
  const table = new Map<string, number>()
  let next = 256
  for (let b = 0; b < 256; b++) table.set(String.fromCodePoint(printable(b) ? b : next++), b)
  return table
})()

/** tokenizer.json's parts the schema constraint reads (see constraintTokenizer). */
function constraintJson(json: object): object {
  const j = json as { decoder?: unknown; pre_tokenizer?: unknown; added_tokens?: unknown; model?: { type?: unknown; vocab?: unknown } }
  return {
    decoder: j.decoder,
    pre_tokenizer: j.pre_tokenizer,
    added_tokens: j.added_tokens,
    model: { type: j.model?.type, vocab: j.model?.vocab }
  }
}

export function loadTokenizer(files: TokenizerFiles): Tokenizer {
  const config = files.tokenizerConfig ?? {}
  const chatTemplate = chatTemplateOf(config, files.chatTemplate)
  if (chatTemplate === undefined) throw new Error("No chat template.")

  const hf = new HfTokenizer(files.tokenizerJson, {
    ...config,
    // The text as the model wrote it: no "cleaning" of spaces before
    // punctuation (Python `tokenizers` does none either).
    clean_up_tokenization_spaces: false
  })
  const template = new Template(chatTemplate)
  // Whether the template writes thoughts in `<think>` tags (llama.cpp finds the same by reading it).
  const thinks = chatTemplate.includes("<think>")

  const added =
    (files.tokenizerJson as { added_tokens?: Array<AddedTokenJson> })
      .added_tokens ?? []
  const specialIds = new Set(added.filter((t) => t.special).map((t) => t.id))
  // Added tokens have already extended the public id-indexed vocabulary.
  // Avoid building a second large token-to-id Map just to find its limit.
  const vocabSize = hf.model?.vocab.length ?? 0

  // The named special tokens, as the template sees them: transformers
  // passes its special_tokens_map (bos_token, image_token, ...).
  const named: Record<string, string> = { ...DEFAULT_SPECIAL_TOKENS }
  for (const [key, value] of Object.entries(config)) {
    const name = key.endsWith("_token") ? tokenName(value) : undefined
    if (name !== undefined) named[key] = name
  }
  const idOf = (token: string | undefined) =>
    token === undefined ? null : (hf.token_to_id(token) ?? null)
  const required = (key: string) => {
    const id = idOf(named[key])
    if (id === null) throw new Error(`The tokenizer has no ${key}.`)
    return id
  }
  const specialTokens: SpecialTokenIds = {
    bos: idOf(named.bos_token),
    eos: required("eos_token"),
    pad: required("pad_token"),
    endOfText: idOf("<|endoftext|>"),
    imStart: idOf("<|im_start|>"),
    think: idOf("<think>"),
    thinkEnd: idOf("</think>"),
    toolCall: idOf("<tool_call>"),
    toolCallEnd: idOf("</tool_call>")
  }

  const endOfGeneration: ReadonlySet<number> = endOfGenerationIds(
    files.vocabIds ?? convertedVocabIds({ tokenizerJson: files.tokenizerJson, tokenizerConfig: config, modelConfig: files.modelConfig, nameOf: tokenName }),
    { tokenToId: (text) => hf.token_to_id(text), idToToken: (id) => hf.id_to_token(id) }
  )

  // The chat format's preserved tokens, as llama.cpp's chat handler names them: LFM2's
  // (common/parsers/lfm2.cpp, its tool-list markers where the template writes them), else
  // the think tags and tool call markers its template analysis finds (common/chat-diff-analyzer.cpp);
  // those that are one token (common_sampling_add_preserved_tokens).
  const lfm2Tokens = chatTemplate.includes("<|tool_list_start|>") && chatTemplate.includes("<|tool_list_end|>")
  const lfm2 = lfm2Tokens || (chatTemplate.includes("List of tools: ") && !chatTemplate.includes("<|tool_list_start|>"))
  const preservedTexts = lfm2
    ? ["<|tool_call_start|>", "<|tool_call_end|>", "<think>", "</think>", ...(lfm2Tokens ? ["<|tool_list_start|>", "<|tool_list_end|>"] : [])]
    : [...(thinks ? ["<think>", "</think>"] : []), ...(chatTemplate.includes("<tool_call>") ? ["<tool_call>", "</tool_call>"] : [])]
  const preservedTokens = new Set<number>()
  for (const text of preservedTexts) {
    const ids = hf.encode(text, { add_special_tokens: false }).ids
    if (ids.length === 1) preservedTokens.add(ids[0]!)
  }
  // Tokens llama.cpp always renders, whatever their kind (its gpt-oss rule in src/llama-vocab.cpp).
  const alwaysRendered = new Set(["<|channel|>", "<|message|>", "<|start|>", "<|constrain|>"].map((t) => hf.token_to_id(t)).filter((id): id is number => id !== undefined))
  // A control token (a special added token, or an end of generation, which llama.cpp makes one) has no text in a
  // reply unless it's preserved (tools/server/server-context.cpp, accept_special_token; src/llama-vocab.cpp token_to_piece).
  const rendered = (id: number) => !(specialIds.has(id) || endOfGeneration.has(id)) || preservedTokens.has(id) || alwaysRendered.has(id)

  const encode = (text: string, options?: { addSpecialTokens?: boolean }) =>
    text === ""
      ? []
      : hf.encode(text, {
          add_special_tokens: options?.addSpecialTokens ?? true
        }).ids

  const decode = (
    ids: ArrayLike<number>,
    options?: { skipSpecialTokens?: boolean }
  ) => {
    // Like Python `tokenizers`, leave out ids without a token (the GGUF
    // build's padding rows past the vocabulary, for one).
    const known: Array<number> = []
    for (let i = 0; i < ids.length; i++) {
      const id = ids[i] as number
      if (hf.id_to_token(id) !== undefined) known.push(id)
    }
    if (known.length === 0) return ""
    return hf.decode(known, {
      skip_special_tokens: options?.skipSpecialTokens ?? false
    })
  }

  // How the vocabulary writes bytes: byte-level BPE's one character a byte
  // (Qwen3.5, LFM), or a byte-fallback's `<0xNN>` tokens.
  const json = files.tokenizerJson as { decoder?: unknown; pre_tokenizer?: unknown }
  const byteLevel = JSON.stringify([json.decoder ?? null, json.pre_tokenizer ?? null]).includes('"type":"ByteLevel"')
  const addedIds = new Set(added.map((t) => t.id))
  const utf8 = new TextEncoder()
  const tokenBytes = (id: number): Uint8Array => {
    const token = hf.id_to_token(id)
    if (token === undefined) return new Uint8Array(0)
    // An added token is its text, as it's written.
    if (addedIds.has(id)) return utf8.encode(token)
    const fallback = /^<0x([0-9A-Fa-f]{2})>$/.exec(token)
    if (fallback) return Uint8Array.of(parseInt(fallback[1], 16))
    if (!byteLevel) return utf8.encode(decode([id]))
    const bytes: Array<number> = []
    for (const char of token) {
      const byte = BYTE_LEVEL.get(char)
      if (byte !== undefined) bytes.push(byte)
      else bytes.push(...utf8.encode(char))
    }
    return Uint8Array.from(bytes)
  }

  /*
   * Hugging Face's DecodeStream: decode the ids since the last piece, with
   * the id before it as context, and hand out what's new once it doesn't
   * end in U+FFFD (a character split across ids, which byte-fallback and
   * byte-level tokens do).
   */
  const createStreamDecoder = (options?: { skipSpecialTokens?: boolean; special?: "preserved" }) => {
    let ids: Array<number> = []
    let prefix = ""
    let prefixIndex = 0
    const preserving = options?.special === "preserved"
    const run = (all: Array<number>) => preserving ? decode(all.filter(rendered), { skipSpecialTokens: false }) : decode(all, options)
    const push = (id: number) => {
      ids.push(id)
      const text = run(ids)
      if (text.length <= prefix.length || text.endsWith("�")) return ""
      const piece = text.startsWith(prefix)
        ? text.slice(prefix.length)
        : text.slice(commonPrefix(text, prefix))
      const nextIndex = ids.length - prefixIndex
      ids = ids.slice(prefixIndex)
      prefix = run(ids)
      prefixIndex = nextIndex
      return piece
    }
    return {
      push,
      pushPiece(id: number) {
        const text = push(id)
        const special = preserving && specialIds.has(id) && rendered(id) ? hf.id_to_token(id) : undefined
        return special !== undefined && text.endsWith(special) ? { text, special } : { text }
      },
      flush() {
        const text = run(ids)
        const piece =
          text.length > prefix.length && text.startsWith(prefix)
            ? text.slice(prefix.length)
            : ""
        ids = []
        prefix = ""
        prefixIndex = 0
        return piece
      },
      reset() {
        ids = []
        prefix = ""
        prefixIndex = 0
      }
    }
  }

  const applyChatTemplate = (
    messages: Array<ChatMessage>,
    options: ChatTemplateOptions = {}
  ): string => {
    const { continueFinalMessage, ...rest } = options
    const final = messages[messages.length - 1]
    if (continueFinalMessage && final?.role === "assistant") {
      // As llama.cpp builds it: the chat before the message, the generation
      // prompt (what add_generation_prompt adds), cut where it opens a
      // thought, then the thought and the text.
      const before = messages.slice(0, -1)
      const closed = renderChat(before, { ...rest, addGenerationPrompt: false })
      const opened = renderChat(before, { ...rest, addGenerationPrompt: true })
      let n = 0
      while (n < closed.length && n < opened.length && closed[n] === opened[n]) n++
      let generation = opened.slice(n)
      const text = typeof final.content === "string"
        ? final.content
        : final.content.map((part) => (part.type === "text" ? part.text : "")).join("\n")
      const thinking = final.reasoning_content ?? ""
      const inThinking = thinking !== "" && text === ""
      if (thinks) {
        const at = generation.indexOf("<think>")
        if (at >= 0) generation = generation.slice(0, at)
        generation += "<think>" + thinking + (inThinking ? "" : "</think>")
      }
      return closed + generation + (inThinking ? "" : text)
    }
    return renderChat(messages, rest)
  }

  const renderChat = (
    messages: Array<ChatMessage>,
    options: ChatTemplateOptions
  ) => {
    const {
      tools,
      enableThinking,
      addGenerationPrompt,
      preserveThinking,
      ...extra
    } = options
    // Plain JSON, as transformers' templates get from Python: no undefined
    // values (absent keys instead), no class instances.
    const context = toJson({
      ...named,
      ...extra,
      messages,
      add_generation_prompt: addGenerationPrompt ?? false,
      ...(enableThinking !== undefined && { enable_thinking: enableThinking }),
      ...(preserveThinking !== undefined && {
        preserve_thinking: preserveThinking
      })
    }) as Record<string, unknown>
    // transformers passes `tools=None` when there are none.
    context.tools = tools && tools.length > 0 ? toJson(tools) : null
    return template.render(context)
  }

  // A past turn with two calls, rendered once: whether the template writes
  // the first (tool_calls at all) and the second (parallel calls), as
  // llama.cpp's capability checks find them.
  let written: { first: boolean; second: boolean } | undefined
  const probeToolCalls = () => {
    if (!written) {
      const call = (id: string, name: string) => ({ id, type: "function" as const, function: { name, arguments: { arg: "value" } } })
      const probe: Array<ChatMessage> = [
        { role: "user", content: "x" },
        { role: "assistant", content: "", tool_calls: [call("c1", "webgllm_probe_first"), call("c2", "webgllm_probe_second")] },
        { role: "tool", content: "y", tool_call_id: "c1" },
        { role: "tool", content: "z", tool_call_id: "c2" }
      ]
      try {
        const text = renderChat(probe, {})
        written = { first: text.includes("webgllm_probe_first"), second: text.includes("webgllm_probe_second") }
      } catch {
        // A template that can't render the probe: llama.cpp takes it as no tool calls, nor parallel ones.
        written = { first: false, second: false }
      }
    }
    return written
  }

  return {
    writesToolCalls: () => probeToolCalls().first,
    writesParallelToolCalls: () => probeToolCalls().second,
    encode,
    decode,
    createStreamDecoder,
    applyChatTemplate,
    encodeChat: (messages, options) =>
      encode(applyChatTemplate(messages, options), { addSpecialTokens: false }),
    tokenToId: (token) => hf.token_to_id(token),
    idToToken: (id) => hf.id_to_token(id),
    tokenBytes,
    isSpecial: (id) => specialIds.has(id),
    preservedTokens,
    specialTokens,
    endOfGeneration,
    isEndOfGeneration: (id) => endOfGeneration.has(id),
    vocabSize,
    constraintTokenizer: {
      // What the schema constraint reads (src/constraint: the decoder's
      // kind, the vocabulary, the added tokens), not the merges: the whole
      // JSON kept LFM3's tokenizer at 73 MiB of heap where 41.
      tokenizerJSON: constraintJson(files.tokenizerJson),
      eos_token_id: specialTokens.eos,
      ...(specialTokens.bos !== null && { bos_token_id: specialTokens.bos }),
      special_token_ids: [...specialIds]
    }
  }
}

/** A special token's text from tokenizer_config.json (a string or an AddedToken). */
function tokenName(value: unknown) {
  if (typeof value === "string") return value
  if (value && typeof value === "object" && "content" in value) {
    const content = (value as { content: unknown }).content
    if (typeof content === "string") return content
  }
  return undefined
}

function toJson(value: unknown): unknown {
  return value === undefined ? undefined : JSON.parse(JSON.stringify(value))
}

function commonPrefix(a: string, b: string) {
  let i = 0
  while (i < a.length && i < b.length && a[i] === b[i]) i++
  return i
}
