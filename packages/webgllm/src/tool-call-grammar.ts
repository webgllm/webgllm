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
 * - XML (LFM3, Qwen3.5; llama.cpp's qwen3-coder handler):
 *   `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n...</function>\n</tool_call>`.
 *   Required parameters in any order (the schema's past 6), then optional
 *   ones in any order, repeats allowed. A value that may be a string is raw
 *   text up to `\n</parameter>\n`; any other value is a newline and JSON
 *   held to the parameter's schema.
 * - Python style (LFM2; llama.cpp's python_style_tool_calls):
 *   `<|tool_call_start|>[name(key="value", n=1), ...]<|tool_call_end|>`.
 *   Arguments in any order, repeats allowed, none required. A parameter
 *   declared `"type": "string"` takes a quoted string, in single or double
 *   quotes; any other takes any Python or JSON value, not held to its schema,
 *   as llama.cpp's grammar takes it. Tools that weren't offered may be called
 *   too (llama.cpp's undeclared calls), except under a named tool choice.
 *
 * After a call, the reply ends, as llama.cpp's grammar ends it: after an
 * XML call, whitespace first, and with parallel calls more XML calls.
 * The XML format's markers are matched by token id alone, never as text,
 * where they aren't special tokens too (see opaqueVocab).
 *
 * A required call (tool_choice "required", a named tool, allowed_tools
 * "required"): the reply can't end before one (the handler masks its end).
 * Thinking is free. In the XML format at most one line of up to 256
 * characters may come before the call, after the thinking (see preamble);
 * in LFM2's, any text, as llama.cpp master has it.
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

const opaqueViews = new WeakMap<CallVocab, Map<string, CallVocab>>()
/**
 * `vocab` with `ids` opaque: no bytes, so they're matched by id alone and
 * never as text. llama.cpp matches a token its grammar names (`p.token`)
 * only against its token rules, never its characters (src/llama-grammar.cpp,
 * llama_grammar_opaque_tokens, `tok.opaque`), even where it isn't a special
 * token and its text would read as characters (LFM3's and Qwen3.5's
 * `<tool_call>` and `</tool_call>` are added tokens with `"special": false`).
 * Built once per vocabulary and set of ids.
 */
function opaqueVocab(vocab: CallVocab, ids: ReadonlyArray<number>): CallVocab {
  const hidden = [...new Set(ids)].filter((id) => vocab.bytes[id]?.length).sort((a, b) => a - b)
  if (!hidden.length) return vocab
  let byKey = opaqueViews.get(vocab)
  if (!byKey) opaqueViews.set(vocab, (byKey = new Map()))
  const key = hidden.join(",")
  let view = byKey.get(key)
  if (!view) {
    const bytes = vocab.bytes.slice()
    for (const id of hidden) bytes[id] = new Uint8Array(0)
    const shown = (id: number) => !hidden.includes(id)
    view = { size: vocab.size, bytes, order: vocab.order.filter(shown), whitespace: vocab.whitespace.filter(shown) }
    byKey.set(key, view)
  }
  return view
}

type Next = () => State
/** Where the matcher is in a call. States are never changed: a step makes a new one. */
type State =
  /** One of several texts (no one a prefix of another), `i` bytes in. */
  | { k: "pick"; options: Array<{ s: Uint8Array; next: Next }>; i: number }
  /** Raw text, up to and including `suffix` (`m` of its bytes matched so far). */
  | { k: "until"; suffix: Uint8Array; m: number; next: Next }
  /**
   * A quoted string, as llama.cpp's string_content reads it: `q` its quote
   * once opened; `esc` 0 outside an escape, 1 after a backslash, 2 to 5
   * while a `\u`'s hex digits are written (5 - esc + 1 to go).
   */
  | { k: "quoted"; q: number; esc: number; next: Next }
  /** Any one byte `on` takes (null: none). */
  | { k: "fn"; on: (b: number) => State | null }
  /** Any of several states (a grammar's choice, or what may follow optional text). */
  | { k: "alt"; options: Array<State> }
  /** A JSON value held to `schema`, token by token (see ToolCallGrammar.sub). */
  | { k: "json"; schema: object; next: Next }
  /** The text before a required XML call: where in it the text so far may be (see preamble), sorted. */
  | { k: "pre"; nodes: Array<number>; end: Next }
  /** One of some special tokens. */
  | { k: "special"; ids: Array<number>; next: (id: number) => State }
  /** The call is closed. */
  | { k: "end" }

const lit = (text: string, next: Next): State => ({ k: "pick", options: [{ s: enc(text), next }], i: 0 })
const pick = (options: Array<{ text: string; next: Next }>): State => ({ k: "pick", options: options.map((o) => ({ s: enc(o.text), next: o.next })), i: 0 })
const fn = (on: (b: number) => State | null): State => ({ k: "fn", on })
/** Any of `options` (nested choices flattened). */
const alt = (options: Array<State>): State => {
  const flat = options.flatMap((o) => (o.k === "alt" ? o.options : [o]))
  return flat.length === 1 ? flat[0]! : { k: "alt", options: flat }
}
const BYTE_LEVEL = new Set(["pick", "until", "quoted", "fn", "pre"])
const byteLevel = (s: State): boolean => BYTE_LEVEL.has(s.k) || (s.k === "alt" && s.options.some(byteLevel))
/** The special tokens that may come next in `s`. */
const specialsOf = (s: State): Array<number> =>
  s.k === "special" ? s.ids : s.k === "alt" ? s.options.flatMap(specialsOf) : s.k === "pre" && s.nodes.includes(PRE_DONE) ? specialsOf(s.end()) : []
/** The state after special token `id`, or null. */
function stepSpecial(s: State, id: number): State | null {
  if (s.k === "special") return s.ids.includes(id) ? s.next(id) : null
  if (s.k === "pre") return s.nodes.includes(PRE_DONE) ? stepSpecial(s.end(), id) : null
  if (s.k === "alt") for (const o of s.options) {
    const next = stepSpecial(o, id)
    if (next) return next
  }
  return null
}

const HEX = (b: number) => (b >= 0x30 && b <= 0x39) || (b >= 0x41 && b <= 0x46) || (b >= 0x61 && b <= 0x66)
/** After a backslash in a string, as llama.cpp's string_content takes it: the quote, `\\`, `/`, b f n r t, or `u` and four hex digits. */
const ESCAPED = new Set([0x5c, 0x2f, 0x62, 0x66, 0x6e, 0x72, 0x74])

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
      if (s.esc === 1) {
        if (b === s.q || ESCAPED.has(b)) return { ...s, esc: 0 }
        return b === 0x75 ? { ...s, esc: 2 } : null
      }
      if (s.esc > 1) return HEX(b) ? { ...s, esc: s.esc === 5 ? 0 : s.esc + 1 } : null
      if (b === 0x5c) return { ...s, esc: 1 }
      return b === s.q ? s.next() : s
    case "fn":
      return s.on(b)
    case "pre": {
      const nodes: Array<number> = []
      for (const node of s.nodes) stepNode(node, b, nodes)
      if (!nodes.length) return null
      if (nodes.length === 1 && nodes[0] === PRE_DONE) return s.end()
      return { k: "pre", nodes: nodes.sort((x, y) => x - y), end: s.end }
    }
    case "alt": {
      const alive: Array<State> = []
      for (const o of s.options) {
        const next = byteLevel(o) ? step(o, b) : null
        if (next) alive.push(next)
      }
      return alive.length ? alt(alive) : null
    }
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

/** Where the XML format's call ends: its closing marker, then what the reply may do after it. */
type XmlEnd = { end: number; eog: ReadonlyArray<number>; start: number; parallel: boolean }

/**
 * The XML format's call, after its opening marker, as llama.cpp's
 * qwen3-coder grammar (common/parsers/qwen3-coder.cpp) holds it: the
 * required parameters in any order (in the schema's order past 6, as
 * permute does), then optional ones in any order, repeats allowed. After
 * the closing marker, whitespace, then the reply's end or (parallel) the
 * next call.
 */
function xmlCall(tools: Array<Tool>, at: XmlEnd): State {
  const args = (tool: Tool, used: Array<string>): State => {
    const value = (name: string, schema: unknown): State => {
      const after = () => args(tool, [...used, name])
      return mayBeString(tool, schema)
        ? { k: "until", suffix: enc("\n</parameter>\n"), m: 0, next: after }
        : { k: "json", schema: jsonSchema(tool, schema), next: () => lit("\n</parameter>\n", after) }
    }
    // A value that may be a string: raw text from the tag on (its leading newline optional, as llama.cpp's
    // grammar writes it); any other: a newline, then JSON.
    const open = ([name, schema]: [string, unknown]) => ({ text: mayBeString(tool, schema) ? `<parameter=${name}>` : `<parameter=${name}>\n`, next: () => value(name, schema) })
    const required = tool.properties.filter(([name]) => tool.required.includes(name))
    const left = required.filter(([name]) => !used.includes(name))
    if (left.length) return pick((required.length > MAX_PERMUTE ? left.slice(0, 1) : left).map(open))
    return pick([
      { text: "</function>\n", next: (): State => ({ k: "special", ids: [at.end], next: () => afterXmlCall(tools, at) }) },
      ...tool.properties.filter(([name]) => !tool.required.includes(name)).map(open)
    ])
  }
  return pick(tools.map((tool) => ({ text: `\n<function=${tool.name}>\n`, next: () => args(tool, []) })))
}
/** llama.cpp's COMMON_CHAT_MAX_PERMUTE (common/chat-peg-parser.h): past it, required parameters keep the schema's order. */
const MAX_PERMUTE = 6
/** After an XML call's closing marker: whitespace (`p.space()`), then the end of the reply or, with parallel calls, another call. */
const afterXmlCall = (tools: Array<Tool>, at: XmlEnd): State =>
  space(() => ({
    k: "special",
    ids: [...at.eog, ...(at.parallel ? [at.start] : [])],
    next: (id) => (id === at.start ? xmlCall(tools, at) : { k: "end" })
  }))

/** Up to 20 spaces or tabs, then `next`. */
const indent = (n: number, next: Next): State =>
  n >= 20 ? next() : alt([next(), fn((b) => (b === 0x20 || b === 0x09 ? indent(n + 1, next) : null))])
/**
 * Whitespace as llama.cpp's grammars write `space`: nothing, a space, or one
 * or two newlines and up to 20 spaces or tabs (json-schema-to-grammar.cpp's
 * SPACE_RULE), then `next`.
 */
const space = (next: Next): State =>
  alt([next(), lit(" ", next), lit("\n", () => alt([lit("\n", () => indent(0, next)), indent(0, next)]))])

const isDigit = (b: number) => b >= 0x30 && b <= 0x39
/** One or more digits (`plus`) or any number of them, then `next`. */
const digits = (plus: boolean, next: Next): State => {
  const more = (): State => alt([next(), fn((b) => (isDigit(b) ? more() : null))])
  return plus ? fn((b) => (isDigit(b) ? more() : null)) : more()
}
/** A JSON number, as llama.cpp's json_number: `-`? (`0` | [1-9][0-9]*) (`.` digits)? ([eE] [+-]? digits)?. */
const number = (next: Next): State => {
  const exponent = (): State => alt([next(), fn((b) => (b === 0x65 || b === 0x45 ? alt([fn((c) => (c === 0x2b || c === 0x2d ? digits(true, next) : null)), digits(true, next)]) : null))])
  const fraction = (): State => alt([lit(".", () => digits(true, exponent)), exponent()])
  const integer = fn((b) => (b === 0x30 ? fraction() : b >= 0x31 && b <= 0x39 ? digits(false, fraction) : null))
  return alt([lit("-", () => integer), integer])
}
/** A string in double or single quotes. */
const quoted = (next: Next): State => ({ k: "quoted", q: 0, esc: 0, next })
/**
 * Any Python or JSON value, as llama.cpp's python_or_json_value: a dict, a
 * list, a quoted string, a number, True / False / None or true / false / null.
 */
function pythonValue(next: Next): State {
  const closing = (bracket: string) => () => space(() => lit(bracket, () => space(next)))
  const members = (after: Next): State =>
    quoted(() => space(() => lit(":", () => space(() => pythonValue(() => alt([after(), space(() => lit(",", () => space(() => members(after))))]))))))
  const elements = (after: Next): State => pythonValue(() => alt([after(), lit(",", () => space(() => elements(after)))]))
  return alt([
    lit("{", () => space(() => alt([lit("}", () => space(next)), members(closing("}"))]))),
    lit("[", () => space(() => alt([lit("]", () => space(next)), elements(closing("]"))]))),
    quoted(next),
    number(next),
    pick(["True", "False", "None", "true", "false", "null"].map((text) => ({ text, next })))
  ])
}
const IDENT_START = (b: number) => (b >= 0x41 && b <= 0x5a) || (b >= 0x61 && b <= 0x7a) || b === 0x5f
const IDENT = (b: number) => IDENT_START(b) || isDigit(b) || b === 0x2e
/** A name of llama.cpp's undeclared calls, [a-zA-Z_][a-zA-Z0-9_.]*, then `next`. */
const identifier = (next: Next): State => {
  const rest = (): State => alt([next(), fn((b) => (IDENT(b) ? rest() : null))])
  return fn((b) => (IDENT_START(b) ? rest() : null))
}

/**
 * The text before a required call in the XML format, after the thinking:
 * whitespace, at most one line of up to 256 characters with no `<`, and
 * whitespace, then the call's opening marker. This is the rule of
 * https://github.com/ggml-org/llama.cpp/pull/33877 (`reasoning << chars("[^\\n<]", 0, 256) << call`), open
 * upstream and tracked in https://github.com/webgllm/webgllm/issues/37; llama.cpp master lets any text
 * come first, and a model that would rather answer kept writing until its token limit. (Characters
 * are counted, not bytes.)
 *
 * Written out as its own small automaton, not built from `space` and `fn`, so that a step's mask
 * is read from facts about each token worked out once per vocabulary (see preambleBits) instead
 * of a walk of the whole vocabulary at each new position in the line. Its nodes:
 * - the whitespace before the line and the whitespace after it, as `space` writes it: its start,
 *   after its first newline, and `k` spaces or tabs into the indent (PRE_SPACE + 2 + k);
 * - the line, `n` characters in with `cont` bytes of the last one to go (PRE_LINE + n * 4 + cont);
 * - PRE_DONE: the call's opening marker may come next.
 */
function preamble(call: Next): State {
  return { k: "pre", nodes: closeNode(PRE_SPACE1, []).sort((x, y) => x - y), end: call }
}
const PRE_SPACE = 23
const PRE_SPACE1 = 0, PRE_SPACE2 = PRE_SPACE, PRE_LINE = 2 * PRE_SPACE, PRE_DONE = PRE_LINE + 257 * 4
const MAX_LINE = 256
const lineNode = (n: number, cont: number) => PRE_LINE + n * 4 + cont

/** Adds `node` and the nodes it reaches without a byte to `out`. */
function closeNode(node: number, out: Array<number>): Array<number> {
  if (out.includes(node)) return out
  if (node === PRE_DONE) {
    out.push(node)
    return out
  }
  if (node >= PRE_LINE) {
    const n = (node - PRE_LINE) >> 2, cont = (node - PRE_LINE) & 3
    // The line may end where a character does; at 256 characters it does.
    if (cont === 0 && n >= MAX_LINE) return closeNode(PRE_SPACE2, out)
    out.push(node)
    return cont === 0 ? closeNode(PRE_SPACE2, out) : out
  }
  const part = node < PRE_SPACE2 ? PRE_SPACE1 : PRE_SPACE2, j = node - part
  const after = part === PRE_SPACE1 ? lineNode(0, 0) : PRE_DONE
  // Whitespace may be nothing, and may end after any newline or indent; at 20 spaces or tabs it does.
  if (j >= 2 + 20) return closeNode(after, out)
  out.push(node)
  return closeNode(j === 1 ? part + 2 : after, out)
}

/** Adds the nodes `node` goes to on byte `b` to `out`. */
function stepNode(node: number, b: number, out: Array<number>) {
  if (node === PRE_DONE) return
  if (node >= PRE_LINE) {
    const n = (node - PRE_LINE) >> 2, cont = (node - PRE_LINE) & 3
    if (cont > 0) {
      if (b >= 0x80 && b < 0xc0) closeNode(lineNode(n, cont - 1), out)
      return
    }
    // A character, but not a newline or `<`: its first byte, and how many follow.
    if (b === 0x0a || b === 0x3c) return
    const more = b < 0x80 ? 0 : b >= 0xc0 && b < 0xe0 ? 1 : b >= 0xe0 && b < 0xf0 ? 2 : b >= 0xf0 && b < 0xf8 ? 3 : -1
    if (more >= 0) closeNode(lineNode(n + 1, more), out)
    return
  }
  const part = node < PRE_SPACE2 ? PRE_SPACE1 : PRE_SPACE2, j = node - part
  if (j === 0) {
    if (b === 0x20) closeNode(part === PRE_SPACE1 ? lineNode(0, 0) : PRE_DONE, out)
    else if (b === 0x0a) closeNode(part + 1, out)
  } else if (j === 1) {
    if (b === 0x0a) closeNode(part + 2, out)
  } else if (b === 0x20 || b === 0x09) closeNode(node + 1, out)
}

/** The nodes after `bytes` from `nodes` (empty: none). */
function runNodes(nodes: Array<number>, bytes: Uint8Array, from = 0): Array<number> {
  let at = nodes
  for (let i = from; i < bytes.length && at.length; i++) {
    const next: Array<number> = []
    for (const node of at) stepNode(node, bytes[i], next)
    at = next
  }
  return at
}

const NEVER = 0x7fff

/**
 * The fewest characters left in the line that let `bytes` (from `from`) be
 * written from a line node with `cont` bytes of a character to go: the
 * line's characters, then the whitespace after it (a space, or a newline,
 * maybe another, and up to 20 spaces or tabs). NEVER where nothing does.
 */
function lineNeed(bytes: Uint8Array, from: number, cont: number): number {
  const len = bytes.length
  let i = from
  for (; cont > 0; cont--, i++) {
    if (i >= len) return 0
    if (bytes[i] < 0x80 || bytes[i] >= 0xc0) return NEVER
  }
  let chars = 0
  while (i < len) {
    const b = bytes[i]
    if (b === 0x0a) {
      // The line ends here: what's left must be the whitespace after it.
      let j = i + 1
      if (bytes[j] === 0x0a) j++
      const indent = j
      while (j < len && (bytes[j] === 0x20 || bytes[j] === 0x09)) j++
      return j === len && j - indent <= 20 ? chars : NEVER
    }
    const more = b === 0x3c ? -1 : b < 0x80 ? 0 : b >= 0xc0 && b < 0xe0 ? 1 : b >= 0xe0 && b < 0xf0 ? 2 : b >= 0xf0 && b < 0xf8 ? 3 : -1
    if (more < 0) return NEVER
    chars++
    i++
    for (let k = more; k > 0; k--, i++) {
      if (i >= len) return chars
      if (bytes[i] < 0x80 || bytes[i] >= 0xc0) return NEVER
    }
  }
  // All of it in the line; a last space may be the whitespace after it instead.
  return chars > 0 && bytes[len - 1] === 0x20 ? chars - 1 : chars
}

/**
 * What the preamble's masks are read from, per vocabulary, worked out the
 * first time a required call's mask needs it: each token's lineNeed from
 * the line (by `cont`), and the masks of the whitespace nodes.
 */
type PreambleFacts = { need: Array<Int16Array | undefined>; bits: Map<number, Uint32Array> }
const preambleFacts = new WeakMap<CallVocab, PreambleFacts>()
function factsOf(vocab: CallVocab) {
  let facts = preambleFacts.get(vocab)
  if (!facts) preambleFacts.set(vocab, (facts = { need: [], bits: new Map() }))
  return facts
}
function needOf(vocab: CallVocab, cont: number): Int16Array {
  const facts = factsOf(vocab)
  let need = facts.need[cont]
  if (!need) {
    need = new Int16Array(vocab.size).fill(NEVER)
    for (const id of vocab.order) need[id] = Math.min(lineNeed(vocab.bytes[id], 0, cont), NEVER)
    facts.need[cont] = need
  }
  return need
}

/** The text tokens one preamble node takes next. */
function nodeBits(vocab: CallVocab, node: number): Uint32Array {
  const words = Math.ceil(vocab.size / 32)
  if (node >= PRE_LINE && node < PRE_DONE) {
    // A token fits the line if it needs no more characters than are left.
    const n = (node - PRE_LINE) >> 2, need = needOf(vocab, (node - PRE_LINE) & 3), room = MAX_LINE - n
    const bits = new Uint32Array(words)
    for (const id of vocab.order) if (need[id] <= room) setBit(bits, id)
    return bits
  }
  const facts = factsOf(vocab)
  let bits = facts.bits.get(node)
  if (bits) return bits
  bits = new Uint32Array(words)
  if (node >= PRE_SPACE2 && node < PRE_LINE) {
    // The whitespace after the line takes whitespace only.
    for (const id of vocab.whitespace) if (runNodes([node], vocab.bytes[id]).length) setBit(bits, id)
  } else if (node < PRE_SPACE2) {
    // The whitespace before it, then the line from its start (and what comes after it), from each place it may end.
    const need = needOf(vocab, 0)
    const start = lineNode(0, 0)
    for (const id of vocab.order) {
      if (need[id] <= MAX_LINE) {
        setBit(bits, id)
        continue
      }
      const bytes = vocab.bytes[id]
      let at = closeNode(node, []).filter((x) => x < PRE_SPACE2)
      for (let i = 0; i < bytes.length && at.length; i++) {
        const next: Array<number> = []
        for (const x of at) stepNode(x, bytes[i], next)
        if (next.includes(start) && lineNeed(bytes, i + 1, 0) <= MAX_LINE) {
          setBit(bits, id)
          break
        }
        at = next.filter((x) => x < PRE_SPACE2)
      }
    }
  }
  facts.bits.set(node, bits)
  return bits
}

/** Sets the bits of the text tokens a preamble state takes next: those any of its nodes takes. */
function preambleBits(vocab: CallVocab, s: Extract<State, { k: "pre" }>, bits: Uint32Array) {
  for (const node of s.nodes) {
    const add = nodeBits(vocab, node)
    for (let w = 0; w < bits.length; w++) bits[w] |= add[w]
  }
}

/**
 * The Python-style list of calls, after its opening marker, as llama.cpp's
 * python_style_tool_calls (chat-peg-parser.cpp) builds it for LFM2:
 * `[` space call (`,` space call)* space `]` (one call without parallel
 * calls). A call is `name(` space arguments space `)`: a tool with
 * parameters takes one or more `key=value`, in any order, repeats allowed,
 * none required; a string parameter's value (declared `"type": "string"`)
 * is quoted, any other is any Python or JSON value, not held to its schema.
 * With `undeclared`, a call may also name any other tool, with any arguments.
 */
function pythonCalls(tools: Array<Tool>, end: number, parallel: boolean, undeclared: boolean): State {
  const closed = (): State => ({ k: "special", ids: [end], next: () => ({ k: "end" }) })
  const listEnd = () => space(() => lit("]", closed))
  const afterCall = (): State => (parallel ? alt([lit(",", () => space(call)), listEnd()]) : listEnd())
  const callEnd = () => space(() => lit(")", afterCall))
  const call = (): State => {
    const declared = tools.map((tool) => {
      const argument = (): State => pick(tool.properties.map(([name, schema]) => ({
        text: `${name}=`,
        next: () => (isString(tool, schema) ? quoted : pythonValue)(() => alt([callEnd(), lit(",", () => space(argument))]))
      })))
      return { text: `${tool.name}(`, next: () => space(tool.properties.length ? argument : () => lit(")", afterCall)) }
    })
    const options = declared.length ? [pick(declared)] : []
    if (undeclared) {
      const argument = (): State => identifier(() => lit("=", () => pythonValue(() => alt([callEnd(), lit(",", () => space(argument))]))))
      options.push(identifier(() => lit("(", () => space(() => alt([lit(")", afterCall), argument()])))))
    }
    return alt(options)
  }
  return lit("[", () => space(call))
}

export type ToolCallGrammarOptions = {
  format: ToolFormat
  /** The tools a call may name. */
  tools: Array<ChatTool>
  /** The tools are a named choice's: no other may be called (llama.cpp's LFM2 grammar otherwise takes any name). */
  restricted?: boolean
  /** False: one call per reply. */
  parallel: boolean
  vocab: CallVocab
  /** The call's opening and closing markers (special tokens). */
  start: number
  end: number
  /** The tokens that end the reply (end of generation). */
  eog: ReadonlyArray<number>
  think: number | null
  thinkEnd: number | null
  /** Whether the reply starts inside a thought (LFM2 reads no call there; the XML format's marker ends it). */
  startsInThinking: boolean
  /** A call is required (the reply can't end before one; the handler masks its end). In the XML format, only a short line may come before it (see preamble). */
  required?: boolean
  /** Whether the reply may open a thought itself first (a model that writes its own `<think>`), where it doesn't start in one. */
  opensThinking?: boolean
  /**
   * Whether the chat template writes thoughts in `<think>` tags (llama.cpp's
   * supports_reasoning in its qwen3-coder handler): a required call's grammar
   * then holds the reasoning before the call, and names its tags (see opaque).
   */
  thinks?: boolean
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
  /**
   * The tokens the call's grammar names, matched by id alone, never as text,
   * in a JSON value too (see opaqueVocab). In the XML format, as llama.cpp's
   * qwen3-coder grammar names them with `p.token`: its markers; and with a
   * required call, where the template thinks, the reasoning's `<think>` and
   * `</think>` too (that grammar isn't lazy: it holds the whole reply, its
   * reasoning included, common_peg_arena::build_grammar; an automatic call's
   * holds only what follows `<tool_call>`). None in LFM2's, whose grammar
   * writes its markers and tags as text (`p.literal`).
   */
  private readonly opaque: ReadonlyArray<number>
  // A reply with tools available may never call one. Build the sorted
  // vocabulary only when a mask or a token actually needs it.
  private matchedVocab?: CallVocab
  private get vocab() {
    return this.matchedVocab ??= opaqueVocab(this.o.vocab, this.opaque)
  }
  /** The tokens no JSON value takes, though its constraint would: the end of generation, and the opaque tokens (their text read as characters there). */
  private readonly notInValue: ReadonlyArray<number>
  /** Whether a token of the reply was taken in yet (before one, a model that opens its own thought may). */
  private started = false

  constructor(private readonly o: ToolCallGrammarOptions) {
    // In the XML format a call's opening marker ends a thought and starts the call, as llama.cpp master's
    // qwen3-coder handler has it (thinking_end_tags "</think>", "<tool_call>"; its grammar watches for the marker
    // from the first token). LFM2's thinking ends at `</think>` alone (common/parsers/lfm2.cpp).
    // (Its tags are special tokens alone there, matched by id as llama.cpp's p.token matches them; LFM2's are text.)
    this.thinking = createThinkingTracker({ startsInThinking: o.startsInThinking, format: o.format })
    this.tools = o.tools.map(toolSchema)
    const reasoning = o.required && o.thinks ? [o.think, o.thinkEnd].filter((t): t is number => t !== null) : []
    this.opaque = o.format === "lfm2" ? [] : [o.start, o.end, ...reasoning]
    this.notInValue = [...o.eog, ...this.opaque]
    if (!o.startsInThinking) this.pre = this.freshPreamble()
  }

  /** Inside a call (not past it). */
  get calling() { return this.state !== null && this.state.k !== "end" && !this.closed }
  /** Inside a call or past one, or before a required XML call outside thinking: each token has its own mask (no drafts). */
  get holding() { return this.active !== null }

  /** The last call's closing marker was taken in (and no call opened since). */
  private closed = false
  /** Before a required XML call, outside thinking: the text that may come first (see preamble); null where none is held. */
  private pre: State | null = null
  /** The state the next token is held to, or null where nothing is. */
  private get active(): State | null {
    if (this.state !== null) return this.state
    return this.pre !== null && !this.thinking.thinking ? this.pre : null
  }
  /** A fresh preamble where the format holds a required call's: the XML format's (LFM2's text before a call is free, as in llama.cpp). */
  private freshPreamble(): State | null {
    if (!this.o.required || this.o.format === "lfm2") return null
    return preamble(() => ({ k: "special", ids: [this.o.start], next: () => this.begin() }))
  }

  private begin(): State {
    return this.o.format === "lfm2"
      ? pythonCalls(this.tools, this.o.end, this.o.parallel, !this.o.restricted)
      : xmlCall(this.tools, { end: this.o.end, eog: this.o.eog, start: this.o.start, parallel: this.o.parallel })
  }

  /**
   * Readies the JSON constraint of the value about to be written, and of
   * the values a token of the vocabulary goes into from here, before the
   * next mask.
   */
  async ready() {
    const s = this.active
    if (s?.k === "json" && !this.sub) {
      this.sub = (await this.freshFor(s.schema, false))!.constraint!.clone()
      this.after = this.afterOf(s)
      this.scanned = scanStart
      this.forget()
    } else if (s && byteLevel(s) && this.prepared?.state !== s) {
      // The mask, walked once: the tokens that go into a value are noted, and allowed once its schema is readied.
      const bits = new Uint32Array(Math.ceil(this.vocab.size / 32))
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
    if (s.k === "pre") return preambleBits(this.vocab, s, bits)
    if (s.k === "until" || (s.k === "quoted" && s.q !== 0 && !s.esc)) {
      // Even partway through a closing tag, a token without its final
      // byte can only continue the raw string. Walk only possible exits.
      const { safe, rest } = split(this.vocab, s.k === "until" ? [s.suffix[s.suffix.length - 1]] : [s.q, 0x5c])
      bits.set(safe)
      allow(this.vocab, s, bits, rest, into)
    } else allow(this.vocab, s, bits, undefined, into)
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
    fresh.starts ??= firstBytes(this.vocab, mask)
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
      found = writeTokens(straddleIndex(this.vocab).ids, bytes, fresh.constraint!, mask, this.openCopies, `${fresh.n}:`, ends)
      this.opens.set(key, found)
    }
    return found
  }

  /** The tokens that may come next, or null where the call doesn't decide (outside a call). */
  mask(): Uint32Array | null {
    const s = this.active
    if (s === null) return null
    const bits = new Uint32Array(Math.ceil(this.vocab.size / 32))
    switch (s.k) {
      case "end":
        for (const id of this.o.eog) setBit(bits, id)
        return bits
      case "special":
        for (const id of s.ids) setBit(bits, id)
        return bits
      case "json": {
        if (!this.sub) throw new Error("ToolCallGrammar.ready() must run before mask().")
        const value = this.sub.computeMask()
        bits.set(value.subarray(0, bits.length))
        for (const id of this.notInValue) bits[id >>> 5] &= ~(1 << (id & 31))
        if (this.sub.complete) allow(this.vocab, this.after!, bits)
        // A token may also run past the value's end: a head that ends it, then the text after it.
        const after = this.after!
        if (!byteLevel(after)) return bits
        const { bytes } = this.vocab
        for (let first = 0; first < 256; first++) {
          if (!step(after, first)) continue
          const pairs = straddling(this.vocab, first)
          for (let i = 0; i < pairs.length; i += 2) {
            const token = pairs[i], k = pairs[i + 1]
            if ((bits[token >>> 5] & (1 << (token & 31))) !== 0) continue
            if (run(after, bytes[token].subarray(k)) && this.endsValue(value, bytes[token].subarray(0, k))) setBit(bits, token)
          }
        }
        return bits
      }
      default:
        // As ready() walked it for this state (states are never changed), or walked now; and the special tokens it may take.
        if (this.prepared?.state === s) bits.set(this.prepared.bits)
        else this.walk(s, bits, this.into)
        for (const id of specialsOf(s)) setBit(bits, id)
        // (Before a required call, a model that writes its own `<think>` may open a thought first.)
        if (s === this.pre && this.o.opensThinking && !this.started && this.o.think !== null) setBit(bits, this.o.think)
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
    if (s === null) {
      const thinking = this.thinking.thinking
      if ((!thinking || this.o.format !== "lfm2") && token === this.o.start) {
        this.state = this.begin()
        this.pre = null
      } else if (!thinking && this.pre) {
        // Text before a required call (a special token, like a model's own `<think>`, leaves it as it is).
        const bytes = this.vocab.bytes[token] ?? new Uint8Array(0)
        if (bytes.length) this.pre = run(this.pre, bytes)
      }
      const special = token === this.o.think ? "<think>" : token === this.o.thinkEnd ? "</think>" : token === this.o.start && this.o.format !== "lfm2" ? "<tool_call>" : undefined
      const said = text ?? special ?? this.textOf(token)
      this.thinking.observe(said, undefined, special)
      // A thought that closed: the text before the call starts after it.
      if (thinking && !this.thinking.thinking && this.state === null) this.pre = this.freshPreamble()
      return
    }
    if (s.k === "end") return
    if (token === this.o.end) this.closed = true
    else if (token === this.o.start) this.closed = false
    if (s.k === "special") {
      if (!s.ids.includes(token)) throw new Error("The tool call's grammar didn't allow that token.")
      this.state = s.next(token)
      return
    }
    const bytes = this.vocab.bytes[token] ?? new Uint8Array(0)
    if (s.k === "json") {
      const sub = this.sub!
      // The value ends where the text after it begins.
      let out = sub.complete && bytes.length ? run(this.after!, bytes) : null
      if (!out) {
        if (!this.notInValue.includes(token) && tokenAllowed(sub.computeMask(), token)) {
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
    const out = bytes.length ? run(s, bytes) : stepSpecial(s, token)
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
    this.starts ??= firstBytes(this.vocab, value)
    if (!this.starts[head[0]]) return null
    const key = bytesKey(head)
    let found = this.ends.get(key)
    if (found === undefined) {
      found = writeTokens(straddleIndex(this.vocab).ids, head, this.sub!, value, this.copies, "", true)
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
    const bytes = this.vocab.bytes[token] ?? new Uint8Array(0)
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
