/**
 * Tool calls held to their tools while they're written, in the model's own
 * call format, as llama.cpp's grammars hold them. Outside a call nothing is
 * constrained; once the model writes its call's opening marker (`<tool_call>`
 * for LFM3 and Qwen3.5, `<|tool_call_start|>` for LFM2), every token until
 * the closing marker must keep the call one that names an offered tool,
 * with that tool's parameters, each value valid against its schema.
 *
 * The two formats, as llama.cpp builds their grammars:
 *
 * - XML (LFM3, Qwen3.5; llama.cpp's tag-tagged autoparser):
 *   `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n...</function>\n</tool_call>`.
 *   Required parameters first, in the order the schema declares them, then
 *   optional ones in any order (once each here). A value that may be a
 *   string is raw text up to `\n</parameter>`; any other value is JSON held
 *   to the parameter's schema.
 * - Python style (LFM2; llama.cpp's python_style_tool_calls):
 *   `<|tool_call_start|>[name(key="value", n=1), ...]<|tool_call_end|>`.
 *   Arguments in any order (once each here). A string parameter's value is a
 *   quoted string, in single or double quotes; any other value is JSON held
 *   to the parameter's schema (llama.cpp takes any Python or JSON value
 *   there: the schema holds it to what the tool takes).
 *
 * After a call, the reply ends, as llama.cpp's grammar ends it: with
 * parallel calls, XML calls may follow (whitespace between them).
 *
 * A required call (tool_choice "required", or a named tool) is the reply:
 * its thinking first, where it thinks, then the call's opening marker, with
 * no text before it. llama.cpp's grammar lets text come before a required
 * call; OpenAI's API, DeepSeek's and Apple's Foundation Models write none,
 * and an agent loop that must think, call, think and call again read that
 * text as an answer (LFM3 thinking with a budget of 0 wrote its whole answer
 * before each call). So in a thought, a token that would close it as text
 * and go on with answer text (LFM3's `>.` after `</think`) is refused too:
 * the close may come in one token, but nothing but whitespace after it.
 *
 * As in llama.cpp's byte-level grammars, a token may cross between a JSON
 * value and the call's text. One may close a value and start the text after
 * it (LFM3 ends an array with `"}]\n`, LFM2 a call with `"}])`): its head,
 * as one token or several, must end the value, and the rest must fit the
 * text. One may also go from the text into a value (LFM3's tokenizer writes
 * `edits=[` as `edits` `=[`): the rest must start the value, or hold all of
 * it and go on in the text (`=[],`), checked on a fresh constraint readied
 * for each value a token of the vocabulary goes into from where the call is.
 *
 * Built by hand, from the JSON constraint and a byte-level matcher over the
 * vocabulary, because llguidance-js 0.2.1's grammar entry can't embed a JSON
 * Schema (`%json` is refused). When it can
 * (https://github.com/nico-martin/llguidance-js/pull/7), swap this whole file
 * for one Lark grammar per format with `%json` for each value, as llama.cpp
 * writes them: see https://github.com/webgllm/webgllm/issues/17.
 */
import { StructuredOutputError, tokenAllowed } from "./constraint/index.js"
import type { Constraint } from "./constraint/index.js"
import type { ChatTool } from "./tokenizer.js"
import { createThinkingTracker } from "./reply.js"
import { closeObjects } from "./tool-choice.js"
import type { ToolFormat } from "./tool-calls.js"
import { isString, mayBeString, toolSchema, valueSchema } from "./tool-schemas.js"
import type { ToolSchema } from "./tool-schemas.js"

/** The vocabulary as the matcher reads it: each token's bytes, sorted. */
export type CallVocab = {
  /** One past the highest id: the masks' size in bits. */
  size: number
  /** Each id's bytes (empty for special ids). */
  bytes: Array<Uint8Array>
  /** The ids of text tokens (not special, not empty), sorted by their bytes. */
  order: Int32Array
  /** Text tokens made of whitespace only. */
  whitespace: Int32Array
}

const encoder = new TextEncoder()
const decoder = new TextDecoder()
const enc = (text: string) => encoder.encode(text)

/** Lexicographic order of two byte strings, a prefix first. */
function compareBytes(a: Uint8Array, b: Uint8Array) {
  const n = Math.min(a.length, b.length)
  for (let i = 0; i < n; i++) if (a[i] !== b[i]) return a[i] - b[i]
  return a.length - b.length
}

const vocabs = new WeakMap<object, CallVocab>()

const CLOSE = new TextEncoder().encode("</think>")
const blank = (b: number) => b === 0x20 || b === 0x0a || b === 0x09 || b === 0x0d
/** By vocabulary, then by how much of a `</think>` the thought's end holds: the tokens that close it and write more than whitespace after. */
const closingRefused = new WeakMap<CallVocab, Array<Array<number>>>()

function closesWithText(vocab: CallVocab, held: number): Array<number> {
  let known = closingRefused.get(vocab)
  if (!known) closingRefused.set(vocab, (known = []))
  const found = known[held]
  if (found) return found
  const refused: Array<number> = []
  for (let id = 0; id < vocab.size; id++) {
    const b = vocab.bytes[id]
    // (The close ends inside the token, at its `>`: a token without one can't.)
    if (!b?.includes(0x3e)) continue
    // The held start of the close, then the token: where the close ends, if it does.
    const all = new Uint8Array(held + b.length)
    all.set(CLOSE.subarray(0, held))
    all.set(b, held)
    let end = -1
    for (let at = 0; at + CLOSE.length <= all.length && end < 0; at++) {
      let n = 0
      while (n < CLOSE.length && all[at + n] === CLOSE[n]) n++
      if (n === CLOSE.length) end = at + n
    }
    if (end >= 0 && !all.subarray(end).every(blank)) refused.push(id)
  }
  return (known[held] = refused)
}

/** The vocabulary the matcher reads, built once per tokenizer. */
export function callVocab(tokenizer: { vocabSize: number; tokenBytes(id: number): Uint8Array; isSpecial(id: number): boolean }): CallVocab {
  const known = vocabs.get(tokenizer)
  if (known) return known
  const size = tokenizer.vocabSize
  const bytes: Array<Uint8Array> = new Array(size)
  const text: Array<number> = []
  const space: Array<number> = []
  for (let id = 0; id < size; id++) {
    const b = tokenizer.isSpecial(id) ? new Uint8Array(0) : tokenizer.tokenBytes(id)
    bytes[id] = b
    if (!b.length) continue
    text.push(id)
    if (b.every((x) => x === 0x20 || x === 0x0a || x === 0x09 || x === 0x0d)) space.push(id)
  }
  text.sort((a, b) => compareBytes(bytes[a], bytes[b]))
  const vocab = { size, bytes, order: Int32Array.from(text), whitespace: Int32Array.from(space) }
  vocabs.set(tokenizer, vocab)
  return vocab
}

type Next = () => State
/** Where the matcher is in a call. States are never changed: a step makes a new one. */
type State =
  /** One of several texts (no one a prefix of another), `i` bytes in. */
  | { k: "pick"; options: Array<{ s: Uint8Array; next: Next }>; i: number }
  /** Raw text, up to and including `suffix` (`m` of its bytes matched so far). */
  | { k: "until"; suffix: Uint8Array; m: number; next: Next }
  /** A quoted string: `q` its quote once opened, `esc` after a backslash. */
  | { k: "quoted"; q: number; esc: boolean; next: Next }
  /** A JSON value held to `schema`, token by token (see ToolCallGrammar.sub). */
  | { k: "json"; schema: object; next: Next }
  /** A special token. */
  | { k: "special"; id: number; next: Next }
  /** The call is closed. */
  | { k: "end" }

const lit = (text: string, next: Next): State => ({ k: "pick", options: [{ s: enc(text), next }], i: 0 })
const pick = (options: Array<{ text: string; next: Next }>): State => ({ k: "pick", options: options.map((o) => ({ s: enc(o.text), next: o.next })), i: 0 })
const byteLevel = (s: State) => s.k === "pick" || s.k === "until" || s.k === "quoted"

/** The state after byte `b`, or null where `b` can't come next. */
function step(s: State, b: number): State | null {
  switch (s.k) {
    case "pick": {
      let alive: Array<{ s: Uint8Array; next: Next }> | undefined
      for (const o of s.options) {
        if (o.s[s.i] !== b) continue
        if (s.i + 1 === o.s.length) return o.next()
        ;(alive ??= []).push(o)
      }
      return alive ? { k: "pick", options: alive, i: s.i + 1 } : null
    }
    case "until": {
      if (s.suffix[s.m] === b) return s.m + 1 === s.suffix.length ? s.next() : { ...s, m: s.m + 1 }
      // The longest start of the suffix the text now ends with.
      for (let m = s.m; m > 0; m--) {
        let ok = s.suffix[m - 1] === b
        for (let j = 0; ok && j < m - 1; j++) ok = s.suffix[j] === s.suffix[s.m - m + 1 + j]
        if (ok) return { ...s, m }
      }
      return s.m === 0 ? s : { ...s, m: 0 }
    }
    case "quoted":
      if (s.q === 0) return b === 0x22 || b === 0x27 ? { ...s, q: b } : null
      if (s.esc) return { ...s, esc: false }
      if (b === 0x5c) return { ...s, esc: true }
      return b === s.q ? s.next() : s
    default:
      return null
  }
}

/** The state after all of `bytes`, or null; past a JSON value or special token, nothing more. */
function run(s: State, bytes: Uint8Array): State | null {
  let at: State | null = s
  for (let i = 0; i < bytes.length && at; i++) {
    if (!byteLevel(at)) return null
    at = step(at, bytes[i])
  }
  return at
}

/** Where `bytes` run from `s` into a JSON value: that value's state, and the offset of the bytes in it. */
function runInto(s: State, bytes: Uint8Array): { json: JsonState; at: number } | null {
  let at: State | null = s
  for (let i = 0; i < bytes.length && at; i++) {
    if (!byteLevel(at)) return at.k === "json" && i > 0 ? { json: at, at: i } : null
    at = step(at, bytes[i])
  }
  return null
}

const isSpace = (b: number) => b === 0x20 || b === 0x0a || b === 0x09 || b === 0x0d
const setBit = (bits: Uint32Array, id: number) => { bits[id >>> 5] |= 1 << (id & 31) }

type JsonState = Extract<State, { k: "json" }>

/**
 * Sets the bit of every text token whose bytes keep `start` alive, walking
 * the sorted vocabulary as a trie. A token may end where a JSON value or a
 * special token begins; it goes into a JSON value only where `into` takes
 * the rest of its bytes as the value's start.
 */
function allow(vocab: CallVocab, start: State, bits: Uint32Array, order = vocab.order, into?: (s: JsonState, rest: Uint8Array, token: number) => boolean) {
  const { bytes } = vocab
  const visit = (lo: number, hi: number, depth: number, s: State) => {
    let i = lo
    while (i < hi && bytes[order[i]].length === depth) {
      if (depth > 0) setBit(bits, order[i])
      i++
    }
    if (s.k === "json" && into) for (; i < hi; i++) if (into(s, bytes[order[i]].subarray(depth), order[i])) setBit(bits, order[i])
    if (!byteLevel(s)) return
    while (i < hi) {
      const b = bytes[order[i]][depth]
      // The group's end: the first token after it whose byte at `depth` is larger.
      let lo2 = i + 1, hi2 = hi
      while (lo2 < hi2) {
        const mid = (lo2 + hi2) >>> 1
        if (bytes[order[mid]][depth] > b) hi2 = mid
        else lo2 = mid + 1
      }
      const next = step(s, b)
      if (next) visit(i, lo2, depth + 1, next)
      i = lo2
    }
  }
  visit(0, order.length, 0, start)
}

/** Text tokens without any of `triggers` (always fine in raw or quoted text), and the ones with. */
const splits = new WeakMap<CallVocab, Map<string, { safe: Uint32Array; rest: Int32Array }>>()
function split(vocab: CallVocab, triggers: Array<number>) {
  let byKey = splits.get(vocab)
  if (!byKey) splits.set(vocab, (byKey = new Map()))
  const key = triggers.join(",")
  let found = byKey.get(key)
  if (!found) {
    const safe = new Uint32Array(Math.ceil(vocab.size / 32))
    const rest: Array<number> = []
    for (const id of vocab.order) {
      if (vocab.bytes[id].some((b) => triggers.includes(b))) rest.push(id)
      else setBit(safe, id)
    }
    found = { safe, rest: Int32Array.from(rest) }
    byKey.set(key, found)
  }
  return found
}

/**
 * Where a JSON value's bytes so far leave it: bracket depth, and whether
 * they end in a string (and after a backslash in one). A value can only end
 * at depth 0 outside a string, so this rules out most tokens before the
 * constraint is asked whether one ends the value.
 */
type Scan = { depth: number; str: boolean; esc: boolean }
const scanStart: Scan = { depth: 0, str: false, esc: false }
function scan(at: Scan, bytes: Uint8Array): Scan {
  let { depth, str, esc } = at
  for (const b of bytes) {
    if (str) {
      if (esc) esc = false
      else if (b === 0x5c) esc = true
      else if (b === 0x22) str = false
    } else if (b === 0x22) str = true
    else if (b === 0x7b || b === 0x5b) depth++
    else if (b === 0x7d || b === 0x5d) depth--
  }
  return { depth, str, esc }
}

/**
 * Tokens that could close a JSON value and start the text after it: for
 * byte `first`, each text token with `first` past its first byte, as
 * (token, offset) pairs; the bytes before the offset are the head, which
 * must end the value. Built once per vocabulary and byte.
 */
const straddles = new WeakMap<CallVocab, { ids: Map<string, number>; byByte: Map<number, Int32Array> }>()
const bytesKey = (b: Uint8Array) => String.fromCharCode(...b)
function straddleIndex(vocab: CallVocab) {
  let index = straddles.get(vocab)
  if (!index) {
    // Each text token by its bytes, for writing a head as tokens.
    const ids = new Map<string, number>()
    for (const id of vocab.order) {
      const key = bytesKey(vocab.bytes[id])
      if (!ids.has(key)) ids.set(key, id)
    }
    straddles.set(vocab, (index = { ids, byByte: new Map() }))
  }
  return index
}
function straddling(vocab: CallVocab, first: number): Int32Array {
  const index = straddleIndex(vocab)
  let found = index.byByte.get(first)
  if (!found) {
    const pairs: Array<number> = []
    for (const id of vocab.order) {
      const b = vocab.bytes[id]
      for (let k = 1; k < b.length; k++) if (b[k] === first) pairs.push(id, k)
    }
    index.byByte.set(first, (found = Int32Array.from(pairs)))
  }
  return found
}

/** Tokens one search in writeTokens may try before it gives up. */
const HEAD_TRIES = 16

/**
 * Writes `bytes` as tokens the constraint takes after `base` (whose mask is
 * `mask`), and, with `ends`, a copy that took them all is complete; null
 * where it can't. Longer tokens are tried first; another split is tried
 * only where a mask refuses a token, since the same bytes split otherwise
 * are taken or not alike. At most HEAD_TRIES tokens, the same way every
 * time, so mask() and observe() agree. Copies that took tokens are kept in
 * `copies` under `prefix` and the tokens, for searches that share them; a
 * token the schema refuses there (a pattern checked off the mask) fails
 * the search, nothing more.
 */
function writeTokens(ids: Map<string, number>, bytes: Uint8Array, base: Constraint, mask: Uint32Array, copies: Map<string, Constraint | "no">, prefix: string, ends: boolean): Array<number> | null {
  let tries = HEAD_TRIES
  // Writes bytes[from..] after the copy at `path`: the tokens, "no" to stop, null where no split was taken.
  const write = (path: string, mask: Uint32Array, from: number): Array<number> | "no" | null => {
    for (let end = bytes.length; end > from; end--) {
      const id = ids.get(bytesKey(bytes.subarray(from, end)))
      if (id === undefined || !tokenAllowed(mask, id)) continue
      if (tries-- <= 0) return "no"
      const at = `${path}${id},`
      let copy = copies.get(at)
      try {
        if (copy === undefined) {
          copy = (path === prefix ? base : copies.get(path) as Constraint).clone()
          copies.set(at, copy)
          copy.accept(id)
        }
        if (copy === "no") return "no"
        if (end === bytes.length) return !ends || copy.complete ? [id] : "no"
        const rest = write(at, copy.computeMask(), end)
        if (rest) return rest === "no" ? rest : [id, ...rest]
      } catch (error) {
        if (!(error instanceof StructuredOutputError)) throw error
        if (copy && copy !== "no") copy.dispose()
        copies.set(at, "no")
        return "no"
      }
    }
    return null
  }
  const written = write(prefix, mask, 0)
  return Array.isArray(written) ? written : null
}

/** The first bytes of the tokens a mask allows. */
function firstBytes(vocab: CallVocab, mask: Uint32Array) {
  const starts = new Uint8Array(256)
  for (let w = 0; w < mask.length; w++) {
    for (let word = mask[w]; word !== 0; word &= word - 1) {
      const id = w * 32 + (31 - Math.clz32(word & -word))
      if (vocab.bytes[id]?.length) starts[vocab.bytes[id][0]] = 1
    }
  }
  return starts
}

/** A schema's JSON, read once per schema object. */
const schemaKeys = new WeakMap<object, string>()
function schemaKey(schema: object) {
  let key = schemaKeys.get(schema)
  if (key === undefined) schemaKeys.set(schema, (key = JSON.stringify(schema)))
  return key
}

type Tool = ToolSchema

/** A value's JSON Schema for the constraint: the parameter's own, references resolved, objects closed as llama.cpp reads them. */
const jsonSchema = (tool: Tool, schema: unknown) => closeObjects(valueSchema(tool, schema)) as object

/** The XML format's call, after its opening marker. */
function xmlCall(tools: Array<Tool>, end: number): State {
  const args = (tool: Tool, used: Array<string>): State => {
    const value = (name: string, schema: unknown): State => {
      const after = () => args(tool, [...used, name])
      return mayBeString(tool, schema)
        ? { k: "until", suffix: enc("\n</parameter>\n"), m: 0, next: after }
        : { k: "json", schema: jsonSchema(tool, schema), next: () => lit("\n</parameter>\n", after) }
    }
    const open = ([name, schema]: [string, unknown]) => ({ text: `<parameter=${name}>\n`, next: () => value(name, schema) })
    const required = tool.required.find((r) => !used.includes(r))
    if (required !== undefined) return pick([open(tool.properties.find(([name]) => name === required)!)])
    return pick([
      { text: "</function>\n", next: (): State => ({ k: "special", id: end, next: () => ({ k: "end" }) }) },
      ...tool.properties.filter(([name]) => !used.includes(name)).map(open)
    ])
  }
  return pick(tools.map((tool) => ({ text: `\n<function=${tool.name}>\n`, next: () => args(tool, []) })))
}

/** The Python-style list of calls, after its opening marker. */
function pythonCalls(tools: Array<Tool>, end: number, parallel: boolean): State {
  const closed = (): State => ({ k: "special", id: end, next: () => ({ k: "end" }) })
  // After a call: the list ends, or (parallel) a comma, a space or not, and the next call.
  const afterCall = (): State =>
    parallel ? pick([{ text: "]", next: closed }, ...[", ", ","].flatMap((sep) => calls(sep))]) : lit("]", closed)
  const args = (tool: Tool, used: Array<string>): State => {
    const value = (name: string, schema: unknown): State => {
      const after = () => args(tool, [...used, name])
      return isString(tool, schema) ? { k: "quoted", q: 0, esc: false, next: after } : { k: "json", schema: jsonSchema(tool, schema), next: after }
    }
    const unused = tool.properties.filter(([name]) => !used.includes(name))
    const seps = used.length ? [", ", ","] : [""]
    // The call closes once its required arguments are written (llama.cpp's
    // Python-style grammar doesn't check them; its XML one does, and a call
    // without them is no call the tool takes).
    const complete = tool.required.every((name) => used.includes(name))
    return pick([
      ...(complete ? [{ text: ")", next: afterCall }] : []),
      ...seps.flatMap((sep) => unused.map(([name, schema]) => ({ text: `${sep}${name}=`, next: () => value(name, schema) })))
    ])
  }
  const calls = (sep: string) => tools.map((tool) => ({ text: `${sep}${tool.name}(`, next: () => args(tool, []) }))
  return lit("[", () => pick(calls("")))
}

export type ToolCallGrammarOptions = {
  format: ToolFormat
  /** The tools a call may name. */
  tools: Array<ChatTool>
  /** False: one call per reply. */
  parallel: boolean
  vocab: CallVocab
  /** The call's opening and closing markers (special tokens). */
  start: number
  end: number
  eos: number
  think: number | null
  thinkEnd: number | null
  /** Whether the reply starts inside a thought (no call is read there). */
  startsInThinking: boolean
  /** A call is required: outside thinking, the reply opens with it, no text first. */
  required?: boolean
  /** Whether the reply may open a thought itself first (a model that writes its own `<think>`), where it doesn't start in one. */
  opensThinking?: boolean
  /** A JSON constraint for a value's schema (the worker's createConstraint). */
  json: (schema: object) => Promise<Constraint>
}

/** A reply's tool calls, held to their tools as they're written (see the file's comment). */
export class ToolCallGrammar {
  private state: State | null = null
  /** Whether the reply is in a thought (no call is read there), as the reply reader reads it. */
  private readonly thinking: ReturnType<typeof createThinkingTracker>
  /** The JSON value being written, and the state after it. */
  private sub: Constraint | undefined
  private after: State | undefined
  /** The value's bytes so far, scanned (see Scan). */
  private scanned = scanStart
  /** The tokens that write a head and end the value (null: none), by the head's bytes, for the value as it stands. */
  private ends = new Map<string, Array<number> | null>()
  /** The first bytes of the tokens the value takes next, read from its mask when first needed. */
  private starts: Uint8Array | undefined
  /** Copies of the value's constraint that took a few tokens more, by those tokens ("no": refused), shared by the heads. */
  private copies = new Map<string, Constraint | "no">()
  /**
   * A fresh constraint for each schema a value the call reaches has, by the
   * schema's JSON: each value starts as a copy, and a token from the call's
   * text into a value is checked on one before the value starts.
   */
  private fresh = new Map<string, { n: number; constraint?: Constraint; failed?: boolean; starts?: Uint8Array }>()
  /** The state after each value, made once per value. */
  private afters = new WeakMap<JsonState, State>()
  /** The tokens that write a value's first bytes, or all of it (null: none), by schema and bytes, and the copies that took them. */
  private opens = new Map<string, Array<number> | null>()
  private openCopies = new Map<string, Constraint | "no">()
  /** A byte-level state's mask, as ready() walked it. */
  private prepared: { state: State; bits: Uint32Array } | undefined
  private readonly tools: Array<Tool>
  /** Whether a token of the reply was taken in yet (before one, a model that opens its own thought may). */
  private started = false

  constructor(private readonly o: ToolCallGrammarOptions) {
    this.thinking = createThinkingTracker({ startsInThinking: o.startsInThinking })
    this.tools = o.tools.map(toolSchema)
  }

  /** Inside a call. */
  get calling() { return this.state !== null && this.state.k !== "end" }
  /** Inside a call or past one, or held to a required call's opening: each token has its own mask (no drafts). */
  get holding() { return this.state !== null || this.opening || this.closingHeld }

  /** Before a required call, outside thinking: only its opening marker may come (or a thought's, at the reply's start). */
  private get opening() { return !!this.o.required && this.state === null && !this.thinking.thinking }

  /** Before a required call, in a thought whose end begins a `</think>` written as text: its close is checked token by token. */
  private get closingHeld() { return !!this.o.required && this.state === null && this.thinking.closing > 0 }

  /** Before a required call, in a thought: every token but the end and those that would close it with answer text after; null where none would. */
  private closingMask(): Uint32Array | null {
    const held = this.thinking.closing
    const known = this.closingMasks.get(held)
    if (known !== undefined) return known
    const refused = closesWithText(this.o.vocab, held)
    let bits: Uint32Array | null = null
    if (refused.length) {
      bits = new Uint32Array(Math.ceil(this.o.vocab.size / 32)).fill(0xffffffff)
      for (const id of [...refused, this.o.eos]) bits[id >>> 5] &= ~(1 << (id & 31))
    }
    this.closingMasks.set(held, bits)
    return bits
  }
  private closingMasks = new Map<number, Uint32Array | null>()

  private begin(): State {
    return this.o.format === "lfm2" ? pythonCalls(this.tools, this.o.end, this.o.parallel) : xmlCall(this.tools, this.o.end)
  }

  /**
   * Readies the JSON constraint of the value about to be written, and of
   * the values a token of the vocabulary goes into from here, before the
   * next mask.
   */
  async ready() {
    const s = this.state
    if (s?.k === "json" && !this.sub) {
      this.sub = (await this.freshFor(s.schema, false))!.constraint!.clone()
      this.after = this.afterOf(s)
      this.scanned = scanStart
      this.forget()
    } else if (s && byteLevel(s) && this.prepared?.state !== s) {
      // The mask, walked once: the tokens that go into a value are noted, and allowed once its schema is readied.
      const bits = new Uint32Array(Math.ceil(this.o.vocab.size / 32))
      const crossing: Array<{ json: JsonState; rest: Uint8Array; token: number }> = []
      const reached = new Map<string, object>()
      this.walk(s, bits, (json, rest, token) => {
        reached.set(schemaKey(json.schema), json.schema)
        crossing.push({ json, rest, token })
        return false
      })
      for (const schema of reached.values()) await this.freshFor(schema, true)
      for (const { json, rest, token } of crossing) if (this.openWith(json, rest)) setBit(bits, token)
      this.prepared = { state: s, bits }
    }
  }

  /** Sets the bits of the tokens that may come next in a byte-level state (see allow). */
  private walk(s: State, bits: Uint32Array, into?: (s: JsonState, rest: Uint8Array, token: number) => boolean) {
    const open = s.k === "until" ? s.m === 0 : s.k === "quoted" && s.q !== 0 && !s.esc
    if (open) {
      const { safe, rest } = split(this.o.vocab, s.k === "until" ? [s.suffix[0]] : [(s as { q: number }).q, 0x5c])
      bits.set(safe)
      allow(this.o.vocab, s, bits, rest, into)
    } else allow(this.o.vocab, s, bits, undefined, into)
  }

  /**
   * The fresh constraint for `schema`, compiled once. `speculative`: only
   * readied in case a token goes into its value, so a schema that doesn't
   * compile is left out (no token goes into it) and its error is the
   * value's, raised if the value is written.
   */
  private async freshFor(schema: object, speculative: boolean) {
    const key = schemaKey(schema)
    let found = this.fresh.get(key)
    if (found?.constraint) return found
    if (found?.failed && speculative) return undefined
    let constraint: Constraint
    try {
      constraint = await this.o.json(schema)
    } catch (error) {
      if (!speculative) throw error
      if (!this.fresh.has(key)) this.fresh.set(key, { n: this.fresh.size, failed: true })
      return undefined
    }
    found = this.fresh.get(key)
    if (found?.constraint) constraint.dispose()
    else if (found) found.constraint = constraint
    else this.fresh.set(key, (found = { n: this.fresh.size, constraint }))
    return found
  }

  private afterOf(s: JsonState) {
    let after = this.afters.get(s)
    if (!after) this.afters.set(s, (after = s.next()))
    return after
  }

  /**
   * How `rest` goes into the value `s`, or null (its constraint not readied,
   * or no way): the tokens that write the value's first bytes, all of
   * `rest` (`end` its length); or the tokens that write the whole value,
   * its first `end` bytes, where the call's text after it takes the rest.
   */
  private openWith(s: JsonState, rest: Uint8Array): { tokens: Array<number>; end: number } | null {
    const fresh = this.fresh.get(schemaKey(s.schema))
    if (!fresh?.constraint) return null
    const mask = fresh.constraint.computeMask()
    fresh.starts ??= firstBytes(this.o.vocab, mask)
    if (!fresh.starts[rest[0]]) return null
    const start = this.opened(fresh, mask, rest, false)
    if (start) return { tokens: start, end: rest.length }
    const after = this.afterOf(s)
    if (!byteLevel(after)) return null
    for (let end = 1; end < rest.length; end++) {
      if (!run(after, rest.subarray(end))) continue
      const value = rest.subarray(0, end)
      const at = scan(scanStart, value)
      if (isSpace(value[end - 1]) || at.depth !== 0 || at.str) continue
      const whole = this.opened(fresh, mask, value, true)
      if (whole) return { tokens: whole, end }
    }
    return null
  }

  /** writeTokens for a value's first bytes (`ends`: all of it) on its fresh constraint, remembered. */
  private opened(fresh: { n: number; constraint?: Constraint }, mask: Uint32Array, bytes: Uint8Array, ends: boolean) {
    const key = `${fresh.n}${ends ? "!" : ":"}${bytesKey(bytes)}`
    let found = this.opens.get(key)
    if (found === undefined) {
      found = writeTokens(straddleIndex(this.o.vocab).ids, bytes, fresh.constraint!, mask, this.openCopies, `${fresh.n}:`, ends)
      this.opens.set(key, found)
    }
    return found
  }

  /** The tokens that may come next, or null where the call doesn't decide (outside a call). */
  mask(): Uint32Array | null {
    const s = this.state
    if (s === null) {
      if (!this.opening) return this.o.required && this.thinking.thinking ? this.closingMask() : null
      const bits = new Uint32Array(Math.ceil(this.o.vocab.size / 32))
      setBit(bits, this.o.start)
      if (this.o.opensThinking && !this.started && this.o.think !== null) setBit(bits, this.o.think)
      return bits
    }
    const bits = new Uint32Array(Math.ceil(this.o.vocab.size / 32))
    switch (s.k) {
      case "end":
        setBit(bits, this.o.eos)
        if (this.o.parallel && this.o.format !== "lfm2") {
          setBit(bits, this.o.start)
          for (const id of this.o.vocab.whitespace) setBit(bits, id)
        }
        return bits
      case "special":
        setBit(bits, s.id)
        return bits
      case "json": {
        if (!this.sub) throw new Error("ToolCallGrammar.ready() must run before mask().")
        const value = this.sub.computeMask()
        bits.set(value.subarray(0, bits.length))
        bits[this.o.eos >>> 5] &= ~(1 << (this.o.eos & 31))
        if (this.sub.complete) allow(this.o.vocab, this.after!, bits)
        // A token may also run past the value's end: a head that ends it, then the text after it.
        const after = this.after!
        if (!byteLevel(after)) return bits
        const { bytes } = this.o.vocab
        for (let first = 0; first < 256; first++) {
          if (!step(after, first)) continue
          const pairs = straddling(this.o.vocab, first)
          for (let i = 0; i < pairs.length; i += 2) {
            const token = pairs[i], k = pairs[i + 1]
            if ((bits[token >>> 5] & (1 << (token & 31))) !== 0) continue
            if (run(after, bytes[token].subarray(k)) && this.endsValue(value, bytes[token].subarray(0, k))) setBit(bits, token)
          }
        }
        return bits
      }
      default:
        // As ready() walked it for this state (states are never changed), or walked now.
        if (this.prepared?.state === s) return this.prepared.bits.slice()
        this.walk(s, bits, this.into)
        return bits
    }
  }

  /** A token's text without the reader's: its bytes, or a thinking marker's tag (a special token has no bytes). */
  private textOf(token: number) {
    if (token === this.o.think) return "<think>"
    if (token === this.o.thinkEnd) return "</think>"
    return decoder.decode(this.o.vocab.bytes[token] ?? new Uint8Array(0))
  }

  /**
   * Takes in a token of the reply, with its text as the reply reader gets it
   * (a special token's too, like `<|im_start|>`): what's thinking and what's
   * answer is read from that. Without it, the token's bytes (none for a special token).
   */
  observe(token: number, text?: string) {
    this.started = true
    const s = this.state
    if (s === null || s.k === "end") {
      if (!this.thinking.thinking && token === this.o.start && (s === null || this.o.parallel)) this.state = this.begin()
      this.thinking.observe(text ?? this.textOf(token))
      return
    }
    if (s.k === "special") {
      if (token !== s.id) throw new Error("The tool call's grammar didn't allow that token.")
      this.state = s.next()
      return
    }
    const bytes = this.o.vocab.bytes[token] ?? new Uint8Array(0)
    if (s.k === "json") {
      const sub = this.sub!
      // The value ends where the text after it begins.
      let out = sub.complete && bytes.length ? run(this.after!, bytes) : null
      if (!out) {
        if (tokenAllowed(sub.computeMask(), token)) {
          sub.accept(token)
          this.scanned = scan(this.scanned, bytes)
          this.forget()
          return
        }
        // Or within the token: its head ends the value, as mask() allowed it.
        const at = this.straddle(sub.computeMask(), token)
        if (!at) throw new Error("The tool call's grammar didn't allow that token.")
        for (const head of at.heads) sub.accept(head)
        out = at.out
      }
      sub.dispose()
      this.sub = this.after = undefined
      this.forget()
      this.state = out
      return
    }
    const out = bytes.length ? run(s, bytes) : null
    if (out) {
      this.state = out
      return
    }
    // Or into a JSON value, as mask() allowed it: the value starts with the rest, or is all in it.
    const into = bytes.length ? runInto(s, bytes) : null
    const rest = into && bytes.subarray(into.at)
    const opened = into && this.openWith(into.json, rest!)
    if (!into || !opened) throw new Error("The tool call's grammar didn't allow that token.")
    if (opened.end < rest!.length) {
      this.state = run(this.afterOf(into.json), rest!.subarray(opened.end))!
      return
    }
    const sub = this.fresh.get(schemaKey(into.json.schema))!.constraint!.clone()
    for (const t of opened.tokens) sub.accept(t)
    this.sub?.dispose()
    this.sub = sub
    this.after = this.afterOf(into.json)
    this.state = into.json
    this.scanned = scan(scanStart, rest!)
    this.forget()
  }

  private readonly into = (s: JsonState, rest: Uint8Array) => this.openWith(s, rest) !== null

  /**
   * The tokens that write `head` and end the JSON value with it, or null
   * (see writeTokens). The scan rules out most heads without a copy of the
   * constraint, and copies are shared by heads that start with the same
   * tokens, for the value as it stands.
   */
  private endsValue(value: Uint32Array, head: Uint8Array): Array<number> | null {
    // A JSON value never ends in whitespace.
    if (isSpace(head[head.length - 1])) return null
    const at = scan(this.scanned, head)
    if (at.depth !== 0 || at.str) return null
    // Most heads start with a byte no token the value takes starts with: no copy, no lookup.
    this.starts ??= firstBytes(this.o.vocab, value)
    if (!this.starts[head[0]]) return null
    const key = bytesKey(head)
    let found = this.ends.get(key)
    if (found === undefined) {
      found = writeTokens(straddleIndex(this.o.vocab).ids, head, this.sub!, value, this.copies, "", true)
      this.ends.set(key, found)
    }
    return found
  }

  /** Drops what was read from the value as it stood. */
  private forget() {
    this.ends.clear()
    this.starts = undefined
    for (const copy of this.copies.values()) if (copy !== "no") copy.dispose()
    this.copies.clear()
  }

  /** Where `token` runs past the value's end, as mask() allows it: the tokens that write the head, and the state after the rest. */
  private straddle(value: Uint32Array, token: number): { heads: Array<number>; out: State } | null {
    const after = this.after!
    if (!byteLevel(after)) return null
    const bytes = this.o.vocab.bytes[token] ?? new Uint8Array(0)
    for (let k = 1; k < bytes.length; k++) {
      const out = run(after, bytes.subarray(k))
      if (!out) continue
      const heads = this.endsValue(value, bytes.subarray(0, k))
      if (heads) return { heads, out }
    }
    return null
  }

  dispose() {
    this.forget()
    this.sub?.dispose()
    this.sub = undefined
    for (const { constraint } of this.fresh.values()) constraint?.dispose()
    this.fresh.clear()
    for (const copy of this.openCopies.values()) if (copy !== "no") copy.dispose()
    this.openCopies.clear()
    this.opens.clear()
  }
}
