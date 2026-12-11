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

/**
 * A tool call in a past assistant turn. Its arguments as JSON text (as the
 * request gave them) or a value; the template gets them parsed where it
 * reads objects, else as text, as llama.cpp passes them.
 */
export type ChatToolCall = {
  id?: string
  type?: "function"
  function: { name: string; arguments: string | unknown }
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
  /** The template's `enable_thinking`; left out, whether the template supports thinking (llama-server's default). */
  enableThinking?: boolean
  /** Ends the prompt with the assistant's turn opening; false by default. */
  addGenerationPrompt?: boolean
  /** Keeps the thinking of earlier turns too (`preserve_thinking`). */
  preserveThinking?: boolean
  /**
   * The last message is continued, as llama.cpp's `continue_final_message`
   * does: the chat before it, then the generation prompt of the template's
   * handler with the message's thinking and text ("content") or its thinking
   * left open ("reasoning"). `true` picks "reasoning" for a message with
   * thinking and no content, else "content".
   */
  continueFinalMessage?: boolean | "content" | "reasoning"
  /**
   * The request's `reasoning_effort`, as llama-server gives it to the
   * template (oaicompat_chat_params_parse, tools/server/server-common.cpp):
   * "none" or "off" as `reasoning_effort` only where the template renders
   * that level (else any `reasoning_effort` variable is dropped), any other
   * level as `reasoning_effort`, refused where the template raises on it.
   * (Turning thinking off for "none" is `enableThinking`'s.)
   */
  reasoningEffort?: string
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
   * As push, saying also whether the piece ends with a chat format's tag
   * token (one of `preservedTokens`, special or not; `special`: its text):
   * the reply readers can tell a tag's token from the same text written in
   * ordinary tokens, as llama.cpp's p.token does, which matches control and
   * user-defined tokens alike.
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
  const handler = templateHandlerOf(chatTemplate)
  // llama-server's default `enable_thinking`: whether the template's handler
  // supports thinking (common_chat_templates_support_enable_thinking). The
  // LFM2 handler always does; Qwen3-Coder's and the generic one where the
  // template writes `<think>`.
  const supportsThinking = handler === "lfm2" || thinks

  const added =
    (files.tokenizerJson as { added_tokens?: Array<AddedTokenJson> })
      .added_tokens ?? []
  const specialIds = new Set(added.filter((t) => t.special).map((t) => t.id))
  // Added tokens have already extended the public id-indexed vocabulary.
  // Avoid building a second large token-to-id Map just to find its limit.
  const vocabSize = hf.model?.vocab.length ?? 0

  // The named special tokens, from tokenizer_config.json (bos and eos go to the template; see renderChat).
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
        // A chat format's tag, by its token: a preserved token, special or not (LFM3's `<tool_call>`, `</tool_call>`,
        // `<think>` and `</think>` are added tokens that aren't special), as llama.cpp's p.token matches control and
        // user-defined tokens alike (common/peg-parser.cpp common_peg_tokens).
        const special = preserving && preservedTokens.has(id) ? hf.id_to_token(id) : undefined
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

  /*
   * A continued last message, as llama.cpp master's handler for the template
   * writes it: the chat before the message (no generation prompt), then the
   * handler's own generation prompt with the message's thinking and text
   * ("content"), or its thinking alone, left open ("reasoning"; what `true`
   * picks when the message has thinking and no content). Text parts join
   * with "\n\n" (common_chat_msg::render_content).
   * - LFM2/LFM2.5 (common/parsers/lfm2.cpp): `<|im_start|>assistant\n<think>`
   *   + thinking + `</think>` + text, think tags whatever the template.
   * - Qwen3-Coder (common/parsers/qwen3-coder.cpp): `<|im_start|>assistant\n`,
   *   then where the template thinks `<think>\n` + thinking + `\n</think>\n\n`
   *   (Qwen3.5), or `<think>` + thinking + `</think>` where its generation
   *   prompt with thinking off ends in `<think></think>` (LFM3), then text.
   * - Others (common/chat-auto-parser-generator.cpp): the template's
   *   generation prompt cut where it opens a thought, then `<think>` +
   *   thinking + `</think>`, then text.
   */
  const applyChatTemplate = (
    messages: Array<ChatMessage>,
    options: ChatTemplateOptions = {}
  ): string => {
    const { continueFinalMessage, ...rest } = options
    const final = messages[messages.length - 1]
    if (!continueFinalMessage || !final) return renderChat(messages, rest)
    const before = messages.slice(0, -1)
    const closed = renderChat(before, { ...rest, addGenerationPrompt: false })
    const text = typeof final.content === "string"
      ? final.content
      : final.content.flatMap((part) => (part.type === "text" ? [part.text] : [])).join("\n\n")
    const hasContent = typeof final.content === "string" ? final.content !== "" : final.content.length > 0
    const reasoning = final.reasoning_content ?? ""
    const mode = continueFinalMessage === true ? (reasoning !== "" && !hasContent ? "reasoning" : "content") : continueFinalMessage
    const content = mode === "content"
    let generation: string
    if (handler === "lfm2") {
      generation = "<|im_start|>assistant\n<think>" + reasoning + (content ? "</think>" + text : "")
    } else if (handler === "qwen3-coder") {
      generation = "<|im_start|>assistant\n"
      if (thinks) {
        const compact = compactThinking()
        generation += (compact ? "<think>" : "<think>\n") + reasoning + (content ? (compact ? "</think>" : "\n</think>\n\n") : "")
      }
      if (content) generation += text
    } else {
      generation = generationPrompt(before, rest)
      if (thinks) {
        const at = generation.indexOf("<think>")
        if (at >= 0) generation = generation.slice(0, at)
        generation += "<think>" + reasoning + (content ? "</think>" : "")
      }
      if (content) generation += text
    }
    return closed + generation
  }

  /** What add_generation_prompt adds after `messages` (common_chat_template_generation_prompt). */
  const generationPrompt = (messages: Array<ChatMessage>, options: ChatTemplateOptions) => {
    const closed = renderChat(messages, { ...options, addGenerationPrompt: false })
    const opened = renderChat(messages, { ...options, addGenerationPrompt: true })
    let n = 0
    while (n < closed.length && n < opened.length && closed[n] === opened[n]) n++
    return opened.slice(n)
  }

  // Whether the template writes thinking compactly: its generation prompt with thinking off ends in `<think></think>`.
  let compact: boolean | undefined
  const compactThinking = () => {
    if (compact === undefined) {
      try {
        compact = generationPrompt([{ role: "user", content: "x" }], { enableThinking: false }).endsWith("<think></think>")
      } catch {
        // A template that can't render without thinking keeps the default layout.
        compact = false
      }
    }
    return compact
  }

  /*
   * What the template does with its input, found once by rendering probe
   * chats, as llama.cpp's capability checks find it (caps_get,
   * common/jinja/caps.cpp: the same probe chats and context). llama.cpp
   * watches which values the template reads; webgllm sees what the render
   * writes, the closest @huggingface/jinja allows: a value counts as read
   * where it shows up in the output.
   */
  const probe = (messages: Array<Record<string, unknown>>, extra: Record<string, unknown> = {}, tools?: Array<unknown>) => {
    for (let attempt = 0; attempt < 2; attempt++) {
      try {
        return template.render(toJson({ messages, tools: tools ?? [], bos_token: "", eos_token: "", add_generation_prompt: true, ...extra }) as Record<string, unknown>)
      } catch {
        // Like llama.cpp: once more with an empty reasoning_content on the assistant turns that lack one.
        if (attempt > 0 || !messages.some((m) => m.role === "assistant" && !("reasoning_content" in m))) return undefined
        messages = messages.map((m) => (m.role === "assistant" && !("reasoning_content" in m) ? { ...m, reasoning_content: "" } : m))
      }
    }
    return undefined
  }
  let capabilities: {
    systemRole: boolean
    stringContent: boolean
    typedContent: boolean
    objectArguments: boolean
    parallelToolCalls: boolean
  } | undefined
  const caps = () => {
    if (capabilities) return capabilities
    const MARK = "WEBGLLM_PROBE_MARKER"
    // Content: parts count as read where their text is written and not the parts themselves (a template's `| tojson`).
    const asString = probe([{ role: "user", content: MARK }])
    const asParts = probe([{ role: "user", content: [{ type: "text", text: MARK }] }])
    const typedContent = asParts !== undefined && asParts.includes(MARK) && !/["']type["']/.test(asParts)
    const system = probe([{ role: "system", content: "System " + MARK }, { role: "user", content: "User message" }])
    // Tool calls, in llama.cpp's probe chats: a past call with object arguments (read where the value is written),
    // then two calls with arguments as the template takes them (parallel calls: the second call is written).
    const tool = { type: "function", function: { name: "tool1", description: "Tool description", parameters: { type: "object", properties: { arg: { type: "string", description: "Arg description" } }, required: ["arg"] } } }
    const callChat = (calls: Array<{ name: string; arguments: unknown }>) => [
      { role: "user", content: "User message" },
      { role: "assistant", content: "", tool_calls: calls.map((c, i) => ({ id: `call0000${i + 1}`, type: "function", function: c })) },
      { role: "tool", content: "Tool response", tool_call_id: "call00001" },
      { role: "assistant", content: "The tool response was 'tool response'" },
      { role: "user", content: "User message" }
    ]
    const objectArguments = probe(callChat([{ name: "tool1", arguments: { arg: MARK } }]), {}, [tool])?.includes(MARK) ?? false
    const args = objectArguments ? { arg: "value" } : '{"arg": "value"}'
    const parallel = probe(callChat([{ name: "tool1", arguments: args }, { name: "webgllm_probe_second", arguments: args }]), {}, [tool])
    capabilities = {
      objectArguments,
      parallelToolCalls: parallel?.includes("webgllm_probe_second") ?? false,
      // A template that can't render the probe tells nothing: it keeps llama.cpp's default (true).
      systemRole: system === undefined || system.includes(MARK),
      stringContent: asString !== undefined && (asString.includes(MARK) || !typedContent),
      typedContent
    }
    return capabilities
  }

  /*
   * The reasoning effort levels the template renders apart, lowest to
   * highest, and those it raises on (caps_get's reasoning effort checks,
   * common/jinja/caps.cpp): a level that renders as an unknown level does
   * isn't one; levels that render alike are one, under the highest name; a
   * level that raises is rejected ("none" aside, which turns thinking off),
   * unless the template renders no level at all.
   */
  let efforts: { levels: Array<string>; rejected: Array<string> } | undefined
  const effortLevels = () => {
    if (efforts) return efforts
    const render = (effort: string) =>
      probe([{ role: "user", content: "User message" }], { enable_thinking: true, reasoning_effort: effort, reasoning_strength: effort })
    const unknown = render("REASONING_EFFORT_UNKNOWN")
    const levels: Array<string> = []
    const renders: Array<string> = []
    const rejected: Array<string> = []
    for (const level of ["none", "minimal", "low", "medium", "high", "xhigh", "max"]) {
      const rendered = render(level)
      if (rendered === undefined) {
        if (level !== "none") rejected.push(level)
        continue
      }
      if (rendered === unknown) continue
      const at = renders.indexOf(rendered)
      if (at >= 0) levels[at] = level
      else {
        renders.push(rendered)
        levels.push(level)
      }
    }
    efforts = { levels, rejected: levels.length ? rejected : [] }
    return efforts
  }

  /*
   * The messages as llama.cpp hands them to the template
   * (common_chat_templates_apply_jinja, common/chat.cpp): content as the
   * template takes it (messages_inp_normalizer: parts joined with "\n" for a
   * template that takes only strings, a string as one text part for one
   * that takes only parts, as given for one that takes both), and a
   * template without a system role gets the first message, if it's a system
   * one, merged into the next with "\n", or dropped when it's the only one.
   * Past calls' arguments are as the template reads them, and the LFM2
   * handler's templates get the thinking as `thinking` too.
   */
  const prepare = (messages: Array<ChatMessage>): Array<ChatMessage> => {
    const { stringContent, typedContent, objectArguments } = caps()
    let out = messages.map((m): ChatMessage => {
      if (typedContent && !stringContent && typeof m.content === "string") return { ...m, content: [{ type: "text", text: m.content }] }
      // (Images stay parts: the template writes their placeholders.)
      if (stringContent && !typedContent && Array.isArray(m.content) && m.content.every((part) => part.type === "text")) {
        return { ...m, content: m.content.map((part) => (part as { text: string }).text).join("\n") }
      }
      return m
    }).map((m): ChatMessage => {
      // The LFM2/LFM2.5 handler copies the thinking to `thinking`, which LFM2.5's templates read (common/parsers/lfm2.cpp).
      if (handler === "lfm2" && typeof m.reasoning_content === "string" && m.reasoning_content) m = { ...m, thinking: m.reasoning_content }
      if (!m.tool_calls?.length) return m
      // Arguments as the template reads them (func_args_not_string): parsed where it reads objects, else the JSON text.
      return {
        ...m,
        tool_calls: m.tool_calls.map((call) => {
          const args = call.function.arguments
          if (!objectArguments) return typeof args === "string" ? call : { ...call, function: { ...call.function, arguments: JSON.stringify(args) } }
          if (typeof args !== "string") return call
          try {
            return { ...call, function: { ...call.function, arguments: JSON.parse(args) as unknown } }
          } catch (error) {
            throw new TypeError(`Failed to parse tool call arguments as JSON: ${(error as Error).message}`)
          }
        })
      }
    })
    if (!caps().systemRole && out[0]?.role === "system") {
      const [first, second, ...rest] = out
      if (!second) out = []
      else {
        if (typeof first.content !== "string" || typeof second.content !== "string") {
          throw new TypeError("A system message merged into the next message must be text, as must that message.")
        }
        out = [{ ...second, content: first.content + "\n" + second.content }, ...rest]
      }
    }
    return out
  }

  // The model's bos and eos tokens as the template sees them: llama.cpp
  // passes the vocabulary's, "" where it has none (Qwen3.5 has no bos).
  const bosToken = specialTokens.bos === null ? "" : (named.bos_token ?? "")
  const eosToken = named.eos_token ?? ""

  /*
   * The template's variables as llama.cpp master sets them
   * (common_chat_template_direct_apply_impl, common/chat.cpp): the messages,
   * bos/eos, `enable_thinking` always (its default whether the template
   * supports thinking), `tools` only when there are some, `datetime` and
   * `date_string`, then the request's chat_template_kwargs over all of
   * them, and `add_generation_prompt` only when true. `preserve_reasoning`
   * is true unless the kwargs say otherwise, as llama-server's default kwargs
   * have it, and a boolean one also sets the names templates read it by, and a
   * `reasoning_effort` also `reasoning_strength` (common/jinja/caps.cpp),
   * under the kwargs. bos/eos come from the model, not the kwargs.
   */
  const renderChat = (
    messages: Array<ChatMessage>,
    options: ChatTemplateOptions
  ) => {
    const {
      tools,
      enableThinking,
      addGenerationPrompt,
      preserveThinking,
      reasoningEffort,
      ...variables
    } = options
    if (typeof reasoningEffort === "string") {
      const { levels, rejected } = effortLevels()
      if (reasoningEffort === "none" || reasoningEffort === "off") {
        if (levels.includes(reasoningEffort)) variables.reasoning_effort = reasoningEffort
        else delete variables.reasoning_effort
      } else if (reasoningEffort) {
        if (rejected.includes(reasoningEffort)) {
          throw new TypeError(`reasoning_effort "${reasoningEffort}" is not supported by the chat template, supported levels: ${levels.join(", ")}`)
        }
        variables.reasoning_effort = reasoningEffort
      }
    }
    const inp: Record<string, unknown> = {
      messages: prepare(messages),
      bos_token: bosToken,
      eos_token: eosToken,
      enable_thinking: enableThinking ?? supportsThinking,
      ...(tools && tools.length > 0 && { tools }),
      ...dateVariables(new Date()),
      // llama-server's default kwargs hold preserve_reasoning=true unless it's turned off (common/arg.cpp, common_params_parse).
      preserve_reasoning: true,
      ...(preserveThinking !== undefined && { preserve_thinking: preserveThinking }),
      ...variables
    }
    if (addGenerationPrompt) inp.add_generation_prompt = true
    const aliases: Record<string, unknown> = {}
    if (typeof inp.preserve_reasoning === "boolean") {
      const keep = inp.preserve_reasoning
      Object.assign(aliases, { preserve_thinking: keep, clear_thinking: !keep, truncate_history_thinking: !keep, drop_thinking: !keep })
    }
    if (typeof inp.reasoning_effort === "string" && inp.reasoning_effort) {
      Object.assign(aliases, { reasoning_effort: inp.reasoning_effort, reasoning_strength: inp.reasoning_effort })
    }
    // Plain JSON, as the templates get it: no undefined values, no class instances.
    const context = toJson({ ...aliases, ...inp, bos_token: bosToken, eos_token: eosToken }) as Record<string, unknown>
    return template.render(context)
  }

  return {
    writesParallelToolCalls: () => caps().parallelToolCalls,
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

/**
 * The handler llama.cpp master picks for a template, from its source
 * (common_chat_template_detect_params_init, common/chat.cpp), of those that
 * decide how webgllm's templates are written: LFM2's (`<|tool_list_start|>`
 * and `<|tool_list_end|>`, common/parsers/lfm2.cpp), LFM2.5's (the same
 * handler: "List of tools: " without the list tokens), Qwen3-Coder's (XML
 * calls: LFM3, Qwen3.5; common/parsers/qwen3-coder.cpp), else the generic
 * one (the autoparser). The handlers llama.cpp checks before these match
 * templates webgllm doesn't run.
 */
export type TemplateHandler = "lfm2" | "qwen3-coder" | "auto"

export function templateHandlerOf(source: string): TemplateHandler {
  if (source.includes("<|tool_list_start|>") && source.includes("<|tool_list_end|>")) return "lfm2"
  if (source.includes("List of tools: ") && !source.includes("<|tool_list_start|>")) return "lfm2"
  if (
    source.includes("<tool_call>") && source.includes("<function=") && source.includes("<parameter=") &&
    !source.includes("'<tool_call><function=' ~ tool_call.name ~ '>'")
  ) return "qwen3-coder"
  return "auto"
}

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

/** llama.cpp's `datetime` ("%b %d %Y") and `date_string` ("%d %b %Y"), in local time (common_chat_extra_context). */
export function dateVariables(now: Date): { datetime: string; date_string: string } {
  const day = String(now.getDate()).padStart(2, "0")
  const month = MONTHS[now.getMonth()]
  return { datetime: `${month} ${day} ${now.getFullYear()}`, date_string: `${day} ${month} ${now.getFullYear()}` }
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
