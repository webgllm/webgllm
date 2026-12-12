import { THINK_CLOSE, THINK_OPEN, withoutThoughtTags } from "./reply.js"
/**
 * Reading and writing tool calls in Liquid AI's formats (and Qwen3.5's):
 *
 * - LFM2 and LFM2.5: `<|tool_call_start|>[get_weather(city="Tokyo")]<|tool_call_end|>`
 * - LFM3 and Qwen3.5: `<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>`
 */
import type { ChatTool } from "./tokenizer.js"
import { isString, toolSchema, valueTypes } from "./tool-schemas.js"
import type { ToolSchema, ValueType } from "./tool-schemas.js"

/**
 * A call as parsed. `partial`: the call was cut off (the reply ran out of
 * tokens inside it, or a stop string ended it inside a JSON value), and
 * this is its arguments' JSON as far as they were written, as llama.cpp
 * sends a cut-off call: the parameters finished, then the open one's value
 * as an open string or as its JSON so far, `{` for none yet.
 */
export type ParsedToolCall = {
  name: string
  args: Record<string, unknown>
  partial?: string
  /** The arguments' JSON in the order the model wrote them (LFM3's and LFM2's markup), as they streamed. */
  json?: string
}

/**
 * How a model writes tool calls. Qwen3.5 writes LFM3's XML; its template
 * reads past thinking from `reasoning_content` (LFM3's from `thinking`).
 */
export type ToolFormat = "lfm2" | "lfm3" | "qwen3.5"

/** Where a tool call starts, in either format. */
const MARKERS = ["<|tool_call_start|>", "<tool_call>"]

/** A JSON number exactly (so "02134" or "0x1F" stay strings). */
const NUMBER = /^-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?$/

/** A Python string literal's text: its escapes decoded, quotes unescaped. */
function stringText(raw: string) {
  const inner = raw.slice(1, -1)
  let out = ""
  for (let i = 0; i < inner.length; i++) {
    const c = inner[i]
    if (c !== "\\" || i + 1 === inner.length) {
      out += c
      continue
    }
    const next = inner[++i]
    if (next === "n") out += "\n"
    else if (next === "t") out += "\t"
    else if (next === "r") out += "\r"
    else if (next === "u" && /^[0-9a-fA-F]{4}$/.test(inner.slice(i + 1, i + 5))) {
      out += String.fromCharCode(parseInt(inner.slice(i + 1, i + 5), 16))
      i += 4
    } else out += next
  }
  return out
}

/**
 * A Python literal list or dict as JSON: single-quoted strings double-quoted,
 * True / False / None as true / false / null (outside strings).
 */
function pythonToJson(text: string) {
  let out = ""
  for (let i = 0; i < text.length; i++) {
    const c = text[i]
    if (c === '"' || c === "'") {
      const end = stringEnd(text, i, INNER_END)
      if (end < 0) return text
      out += JSON.stringify(stringText(text.slice(i, end + 1)))
      i = end
      continue
    }
    const word = /^(True|False|None)\b/.exec(text.slice(i))
    if (word && !/[\w.]/.test(text[i - 1] ?? "")) {
      out += word[1] === "True" ? "true" : word[1] === "False" ? "false" : "null"
      i += word[1].length - 1
      continue
    }
    out += c
  }
  return out
}

/** A bare Python value: a number, True, None, a list… or else the text. */
export function parseValue(raw: string): unknown {
  const s = raw.trim()
  if (s === "True" || s === "true") return true
  if (s === "False" || s === "false") return false
  if (s === "None" || s === "null") return null
  if (NUMBER.test(s)) return Number(s)
  if (s.startsWith("[") || s.startsWith("{")) {
    try {
      return JSON.parse(pythonToJson(s))
    } catch {
      return s
    }
  }
  return s
}

/**
 * A Python or JSON value's text as JSON, as llama.cpp's
 * normalize_quotes_to_json (common/chat-peg-parser.cpp) writes a call's
 * argument: single-quoted strings double-quoted, raw control characters in
 * strings escaped, True / False / None as true / false / null outside
 * strings (a prefix of one as the same prefix, for text still streaming),
 * an escape kept inside a string and a backslash outside one passed on
 * alone; the rest, spacing included, as written.
 */
export function normalizeQuotesToJson(input: string) {
  let out = ""
  let single = false
  let double = false
  const word = (c: string | undefined) => !!c && /[A-Za-z0-9_]/.test(c)
  for (let i = 0; i < input.length; i++) {
    const c = input[i] as string
    if (c === "\\" && i + 1 < input.length) {
      if (!single && !double) {
        out += c
        continue
      }
      const next = input[i + 1] as string
      if (single && next === "'") out += "'"
      else if (single && next === '"') out += '\\"'
      else out += c + next
      i++
      continue
    }
    if ((single || double) && c.charCodeAt(0) < 0x20) {
      out += JSON.stringify(c).slice(1, -1)
      continue
    }
    if (c === '"') {
      if (single) out += '\\"'
      else {
        double = !double
        out += c
      }
    } else if (c === "'") {
      if (double) out += c
      else {
        single = !single
        out += '"'
      }
    } else if (!single && !double && (c === "T" || c === "F" || c === "N") && !word(input[i - 1])) {
      let n = 0
      while (i + n < input.length && word(input[i + n])) n++
      const token = input.slice(i, i + n)
      const literal = [["True", "true"], ["False", "false"], ["None", "null"]].find(([py]) => py!.slice(0, n) === token)
      if (literal) {
        out += literal[1]!.slice(0, n)
        i += n - 1
      } else out += c
    } else out += c
  }
  return out
}

const LITERALS = [["True", "true"], ["False", "false"], ["None", "null"]] as const
const wordChar = (c: string | undefined) => !!c && /[A-Za-z0-9_]/.test(c)

/**
 * normalizeQuotesToJson of a value's text as it's written, held back as a
 * stream sends it (an escape not yet whole, a surrogate pair's first half,
 * trailing spaces where asked): the same text, read once. Each piece is looked at once,
 * and what can't read otherwise later is normalized for good; only what may
 * (a word that may still become True, an escape's backslash) is read again.
 * `read` gives what the text so far adds to what's for good, and the rest,
 * which may still change: together they're normalizeQuotesToJson of the
 * text held back so. Null where the text held back so is shorter than
 * what's for good (it never is: spaces held back are only ever before more).
 */
export function createPartialJson() {
  let single = false
  let double = false
  /** The character before the text not yet for good (a word starts only after one that isn't a word's). */
  let prev: string | undefined
  /** The text not yet for good, and where in the whole text it starts. */
  let rest = ""
  let restAt = 0
  let length = 0
  let lastNonSpace = -1
  /** Backslashes that end the text, and that end it before its trailing spaces. */
  let slashesAtEnd = 0
  let slashesAtNonSpace = 0

  /** Normalizes `rest` from `from` to `to`; `final`: as if the text ended at `to`, otherwise stopping where what follows may change it. */
  const scan = (from: number, to: number, final: boolean, state: { single: boolean; double: boolean; prev: string | undefined }) => {
    let out = ""
    let i = from
    while (i < to) {
      const c = rest[i] as string
      if (c === "\\" && !state.single && !state.double) {
        out += c
        state.prev = c
        i++
        continue
      }
      if (c === "\\") {
        // A `\u` escape whose four digits aren't all written yet: held back, as llama.cpp master's parser holds it.
        const hex = rest.slice(i + 2, Math.min(i + 6, to))
        if (i + 1 < to && rest[i + 1] === "u" && hex.length < 4 && /^[0-9a-fA-F]*$/.test(hex)) break
        if (i + 1 < to) {
          const next = rest[i + 1] as string
          if (state.single && next === "'") out += "'"
          else if (state.single && next === '"') out += '\\"'
          else out += c + next
          state.prev = next
          i += 2
          continue
        }
        if (!final) break
      }
      if ((state.single || state.double) && c.charCodeAt(0) < 0x20) out += JSON.stringify(c).slice(1, -1)
      else if (c === '"') {
        if (state.single) out += '\\"'
        else {
          state.double = !state.double
          out += c
        }
      } else if (c === "'") {
        if (state.double) out += c
        else {
          state.single = !state.single
          out += '"'
        }
      } else if (!state.single && !state.double && (c === "T" || c === "F" || c === "N") && !wordChar(state.prev)) {
        let n = 0
        while (i + n < to && wordChar(rest[i + n])) n++
        const token = rest.slice(i, i + n)
        const literal = LITERALS.find(([py]) => py.slice(0, n) === token)
        // A word the text may still go on writing: True, or not, once it ends.
        if (!final && literal && i + n === to) break
        if (literal) {
          out += literal[1].slice(0, n)
          state.prev = token[n - 1]
          i += n
          continue
        }
        out += c
      } else out += c
      state.prev = c
      i++
    }
    return { out, at: i }
  }

  return {
    add(piece: string) {
      for (let k = 0; k < piece.length; k++) {
        const c = piece[k] as string
        slashesAtEnd = c === "\\" ? slashesAtEnd + 1 : 0
        if (!/\s/.test(c)) {
          lastNonSpace = length + k
          slashesAtNonSpace = slashesAtEnd
        }
      }
      length += piece.length
      rest += piece
    },
    /** `trim`: trailing spaces are held back (not inside an LFM2 quote, whose spaces are its text). */
    read(trim: boolean): { added: string; rest: string } | null {
      let end = trim ? lastNonSpace + 1 : length
      if ((trim ? slashesAtNonSpace : slashesAtEnd) % 2) end--
      const last = end > restAt ? rest[end - 1 - restAt] : end === restAt ? prev : undefined
      if (end > 0 && /[\uD800-\uDBFF]/.test(last ?? "")) end--
      if (end < restAt) return null
      const state = { single, double, prev }
      const good = scan(0, end - restAt, false, state)
      ;({ single, double, prev } = state)
      rest = rest.slice(good.at)
      restAt += good.at
      return { added: good.out, rest: scan(0, end - restAt, true, { ...state }).out }
    }
  }
}

/** normalizeQuotesToJson of `text` held back as it streams (see createPartialJson). */
export function partialJson(text: string, trim = true) {
  const partial = createPartialJson()
  partial.add(text)
  const read = partial.read(trim) as { added: string; rest: string }
  return read.added + read.rest
}

/** What a JSON value (`JSON.parse`'s) of `types` may be. */
function ofTypes(value: unknown, types: ReadonlySet<ValueType>) {
  if (value === null) return types.has("null")
  if (Array.isArray(value)) return types.has("array")
  if (typeof value === "boolean") return types.has("boolean")
  if (typeof value === "number") return types.has("number") || types.has("integer")
  return typeof value === "object" && types.has("object")
}

/**
 * An XML parameter's value, from its text between `<parameter=KEY>` and
 * `\n</parameter>\n`, as llama.cpp's qwen3-coder parser
 * (common/parsers/qwen3-coder.cpp) reads it by the parameter's types: none
 * a string, a newline and then JSON; only a string, the text with one
 * leading newline left out; a string or others, a newline and JSON of those
 * others (no JSON string) where the text is that, otherwise the string.
 * `json` is the value's JSON as the arguments write it: a JSON value as the
 * model wrote it (quotes normalized), a string escaped.
 */
export function readXmlValue(raw: string, types: ReadonlySet<ValueType>): { value: unknown; json: string } {
  const string = () => {
    const value = raw.startsWith("\n") ? raw.slice(1) : raw
    return { value, json: JSON.stringify(value) }
  }
  const json = raw.startsWith("\n") ? raw.slice(1) : raw
  const others = new Set([...types].filter((t) => t !== "string"))
  // (The JSON alternative is followed by the closing tag at once: no whitespace around it.)
  if (others.size && raw.startsWith("\n") && json.trim() === json && json) {
    try {
      const value = JSON.parse(json)
      if (!types.has("string") || ofTypes(value, others)) return { value, json: normalizeQuotesToJson(json) }
    } catch {
      // Not JSON: text.
    }
  }
  if (!types.has("string")) {
    // Held to its schema by the grammar; text the model wrote otherwise (an unconstrained reply).
    try {
      return { value: JSON.parse(json), json: normalizeQuotesToJson(json) }
    } catch {
      return { value: json, json: JSON.stringify(json) }
    }
  }
  return string()
}

/** The types an XML parameter's value is read by: the declared parameter's, or any for one the tool doesn't declare. */
export function xmlValueTypes(tool: ToolSchema | undefined, key: string): Set<ValueType> {
  const declared = tool?.properties.find(([k]) => k === key)
  return tool && declared ? valueTypes(tool, declared[1]) : valueTypes({ name: "", root: {}, properties: [], required: [] }, {})
}

/** After an argument's value: the next argument (`, name=`), or the call's end. */
const VALUE_END = /^\s*(?:,\s*[A-Za-z_]\w*\s*=|,?\s*\)|$)/
/** LFM2's end marker. */
const PY_END = "<|tool_call_end|>"
/** After a string inside a list or dict: a separator or the bracket's end. */
const INNER_END = /^\s*[,\]}:]/

/**
 * Where the string starting at `body[start]` ends (the index of its closing
 * quote). The model doesn't escape quotes inside its strings ('JWST's
 * findings'), so a quote only closes the string when what follows can come
 * after one (`after`: an argument's end, or a list or dict separator);
 * otherwise it's part of the text.
 */
function stringEnd(body: string, start: number, after = VALUE_END, fallback = true) {
  const quote = body[start]
  // `after` matched where it stands, without copying the rest of the body.
  const at = new RegExp(after.source.replace(/^\^/, ""), "y")
  let last = -1
  for (let i = start + 1; i < body.length; i++) {
    if (body[i] === "\\") i++
    else if (body[i] === quote) {
      at.lastIndex = i + 1
      if (at.test(body)) return i
      last = i
    }
  }
  return fallback ? last : -1
}

/**
 * Where a `[…]` or `{…}` starting at `body[start]` ends (its closing
 * bracket), or -1: strings skipped (a backslash escapes the next
 * character, and the same quote unescaped ends one).
 */
function bracketEnd(body: string, start: number) {
  let quote: string | null = null
  let escape = false
  let depth = 0
  for (let i = start; i < body.length; i++) {
    const c = body[i] as string
    if (escape) escape = false
    else if (quote !== null) {
      if (c === "\\") escape = true
      else if (c === quote) quote = null
    } else if (c === '"' || c === "'") quote = c
    else if (c === "[" || c === "{") depth++
    else if ((c === "]" || c === "}") && --depth === 0) return i
  }
  return -1
}

/** C's isspace: whitespace as llama.cpp's space() takes it. */
const isSpace = (c: string) => c === " " || c === "\n" || c === "\t" || c === "\r" || c === "\v" || c === "\f"
/** llama.cpp's undeclared call and argument names, [a-zA-Z_][a-zA-Z0-9_.]*: a first character, then the rest. */
const IDENT_START = /[A-Za-z_]/
const IDENT_CHAR = /[A-Za-z0-9_.]/
/** What may still go on a JSON number (json_number's lookahead: one can't end before these). */
const NUMBER_CHAR = /[0-9.eE+-]/
const HEX_DIGIT = /[0-9a-fA-F]/
const VALUE_WORDS = ["True", "False", "None", "true", "false", "null"]

/**
 * Where a value of llama.cpp's python_or_json_value stands: a string (its
 * quote, and how far into an escape: 1 after the backslash, 2 to 5 into
 * `\uXXXX`), a number (how far, see valueChar), True and the like (how many
 * letters), a list or a dict (what may come next).
 */
type ValueFrame =
  | { k: "string"; quote: string; escape: number }
  | { k: "number"; at: number }
  | { k: "word"; word: string; n: number }
  | { k: "list"; at: "open" | "after" | "comma"; spaced: boolean; absorbed: boolean }
  | { k: "dict"; at: "open" | "key" | "colon" | "value0" | "value" | "after" | "comma" }

/** An LFM2 call as read so far (see createLfm2Reader). */
export type Lfm2Call = {
  name: string
  /** Its finished arguments: their values, and their JSON as master writes them (`"key":value`). */
  args: Record<string, unknown>
  written: Array<string>
  /** The argument being written: its key (once its `=` is), and its value's text so far. */
  key: string | null
  raw: string
  /** Its `)` was written. */
  closed: boolean
}

/** What a piece adds to the calls: a call opened (its arguments start `{`), its arguments' next text, its `)`. */
export type Lfm2Delta = { call: number; open?: true; text?: string; closed?: true }

/**
 * Reads an LFM2 block, from past its `<|tool_call_start|>`, piece by piece,
 * as llama.cpp master's parser reads it (common/parsers/lfm2.cpp: the
 * block, then the reply's end; python_style_tool_calls with JSON literals
 * and undeclared calls, common/chat-peg-parser.cpp), and writes each call's
 * arguments as its mapper does at that point:
 *
 * - `[` space call (`,` space call)* space `]` `<|tool_call_end|>`, and
 *   nothing after it (one call without parallel calls). A call is
 *   `name(` space `key=value` (`,` space `key=value`)* space `)`.
 * - A call is one of master's two rules: the declared tool's (its
 *   parameters only, a declared string's value quoted, at least one
 *   argument where it has parameters) or the undeclared one (any name and
 *   key of [a-zA-Z_][a-zA-Z0-9_.]*, any value).
 * - A value is python_or_json_value: a string in either quote (escapes:
 *   the quote, `\\`, `/`, b f n r t, `\uXXXX`; nothing else), a JSON number,
 *   True / False / None / true / false / null, or a list or dict of
 *   those; a list or dict takes the spaces after it.
 * - A call goes out once its `(` is written, an argument once its `=` is:
 *   `"key":` and its value's text so far, normalized as
 *   normalize_quotes_to_json writes it (an escape not yet whole held back),
 *   and `}` once the `)` is. Nothing goes out for a name or key not yet
 *   whole.
 *
 * Text master's parser can't read (a quote it doesn't take, a value it
 * doesn't, a second block, text after the block) makes the reply one it
 * rejects: `failed`. Each character is read once, and a value's JSON grows
 * as its text does (see createPartialJson), so the whole reply read at its
 * end and the stream read piece by piece are the same.
 */
export function createLfm2Reader(tools: ReadonlyArray<ChatTool>, parallel = true) {
  const schemas = tools.map(toolSchema)
  const calls: Array<Lfm2Call> = []
  let at: "open" | "space" | "name" | "args" | "key" | "value0" | "value" | "after" | "next" | "called" | "spaced" | "end" | "done" | "failed" = "open"
  /** A name or key so far, and whether it's an undeclared one so far. */
  let word = ""
  let ident = true
  /** The call's declared tool, and which of master's rules may still read it. */
  let tool: ToolSchema | undefined
  let byName = false
  let byTool = false
  const stack: Array<ValueFrame> = []
  /** After a value: a list or dict, which takes the spaces after it; spaces written after any other. */
  let absorb = false
  let spaced = false
  let ended = 0
  // The stream: what the piece adds, the value's JSON as its text grows, and the end of what went out that may still change.
  let deltas: Array<Lfm2Delta> = []
  let pending = ""
  let partial = createPartialJson()
  let sentRest = ""
  const lost: Array<boolean> = []

  const emit = (text: string) => {
    const i = calls.length - 1
    if (text && !lost[i]) deltas.push({ call: i, text })
  }
  /** Sends what the value's text read since adds to its JSON. */
  const flush = () => {
    if (!pending) return
    partial.add(pending)
    pending = ""
    const read = partial.read(false)
    const more = read && read.added + read.rest
    if (more === null || !more.startsWith(sentRest)) {
      // (Text a later character reads otherwise: the end sends the arguments as it reads them, see createReplyReader.)
      lost[calls.length - 1] = true
      return
    }
    emit(more.slice(sentRest.length))
    sentRest = (read as { rest: string }).rest
  }
  const addRaw = (c: string) => {
    const call = calls[calls.length - 1] as Lfm2Call
    call.raw += c
    pending += c
  }
  /** The value is whole: its JSON, normalized from its text as master writes it. */
  const finish = () => {
    flush()
    const call = calls[calls.length - 1] as Lfm2Call
    const json = normalizeQuotesToJson(call.raw)
    let value: unknown = json
    try {
      value = JSON.parse(json)
    } catch {
      // (Master's bytes go out as they are.)
    }
    call.args[call.key as string] = value
    call.written.push(`${JSON.stringify(call.key)}:${json}`)
    call.key = null
    call.raw = ""
  }
  const fail = () => {
    at = "failed"
    stack.length = 0
  }

  /** Starts a value at `c`; false where none starts so. */
  const startValue = (c: string) => {
    if (c === "{") stack.push({ k: "dict", at: "open" })
    else if (c === "[") stack.push({ k: "list", at: "open", spaced: false, absorbed: false })
    else if (c === '"' || c === "'") stack.push({ k: "string", quote: c, escape: 0 })
    else if (c === "-") stack.push({ k: "number", at: 0 })
    else if (c >= "0" && c <= "9") stack.push({ k: "number", at: c === "0" ? 1 : 2 })
    else {
      const w = VALUE_WORDS.find((v) => v[0] === c)
      if (!w) return false
      stack.push({ k: "word", word: w, n: 1 })
    }
    return true
  }

  /**
   * One character of the value: "more" (taken), "taken" (taken, and the
   * value's whole), "before" (the value was whole before it: a number's
   * end), or "no". A number is json_number: `-`? (`0` | [1-9][0-9]*)
   * (`.` [0-9]+)? ([eE] [+-]? [0-9]+)?, and can't end before what may go on one.
   */
  const valueChar = (c: string): "more" | "taken" | "before" | "no" => {
    for (;;) {
      const f = stack[stack.length - 1] as ValueFrame
      let done = false
      let taken = true
      switch (f.k) {
        case "string":
          if (f.escape === 1) {
            if (c === f.quote || "\\/bfnrt".includes(c)) f.escape = 0
            else if (c === "u") f.escape = 2
            else return "no"
          } else if (f.escape > 1) {
            if (!HEX_DIGIT.test(c)) return "no"
            f.escape = f.escape === 5 ? 0 : f.escape + 1
          } else if (c === "\\") f.escape = 1
          else if (c === f.quote) done = true
          break
        case "number": {
          // 0 after `-`, 1 after a leading 0, 2 in the integer, 3 after `.`, 4 in the fraction, 5 after e, 6 after its sign, 7 in the exponent.
          const digit = c >= "0" && c <= "9"
          const e = c === "e" || c === "E"
          const s = f.at
          const next =
            s === 0 ? (c === "0" ? 1 : digit ? 2 : -1)
            : s === 1 ? (c === "." ? 3 : e ? 5 : -1)
            : s === 2 ? (digit ? 2 : c === "." ? 3 : e ? 5 : -1)
            : s === 3 ? (digit ? 4 : -1)
            : s === 4 ? (digit ? 4 : e ? 5 : -1)
            : s === 5 ? (c === "+" || c === "-" ? 6 : digit ? 7 : -1)
            : digit ? 7 : -1
          if (next >= 0) f.at = next
          else if (NUMBER_CHAR.test(c) || !(s === 1 || s === 2 || s === 4 || s === 7)) return "no"
          else {
            done = true
            taken = false
          }
          break
        }
        case "word":
          if (c !== f.word[f.n]) return "no"
          if (++f.n === f.word.length) done = true
          break
        case "list":
          if (f.at === "after") {
            // Elements: value (`,` space value)*, so a comma comes right after a value (or the spaces a list or dict took).
            if (isSpace(c)) f.spaced ||= !f.absorbed
            else if (c === "," && !f.spaced) f.at = "comma"
            else if (c === "]") done = true
            else return "no"
          } else if (isSpace(c)) {
            // (Spaces after `[` or a comma.)
          } else if (f.at === "open" && c === "]") done = true
          else if (!startValue(c)) return "no"
          break
        case "dict":
          if (f.at === "after") {
            if (c === ",") f.at = "comma"
            else if (c === "}") done = true
            else if (!isSpace(c)) return "no"
          } else if (f.at === "colon") {
            if (c === ":") f.at = "value0"
            else if (!isSpace(c)) return "no"
          } else if (isSpace(c)) {
            // (Spaces after `{`, a comma or the colon.)
          } else if (f.at === "open" && c === "}") done = true
          else if (f.at === "value0") {
            if (!startValue(c)) return "no"
            f.at = "value"
          } else if (c === '"' || c === "'") {
            stack.push({ k: "string", quote: c, escape: 0 })
            f.at = "key"
          } else return "no"
          break
      }
      if (!done) return "more"
      stack.pop()
      const container = f.k === "list" || f.k === "dict"
      const parent = stack[stack.length - 1]
      if (!parent) {
        absorb = container
        return taken ? "taken" : "before"
      }
      if (parent.k === "list") {
        parent.at = "after"
        parent.spaced = false
        parent.absorbed = container
      } else if (parent.k === "dict") parent.at = parent.at === "key" ? "colon" : "after"
      if (taken) return "more"
      // (The character that ended a number is its parent's.)
    }
  }

  const closeCall = () => {
    const call = calls[calls.length - 1] as Lfm2Call
    // Master's declared rule takes a tool with parameters only with an argument.
    if (!byName && tool && tool.properties.length > 0 && call.written.length === 0) return fail()
    emit("}")
    call.closed = true
    deltas.push({ call: calls.length - 1, closed: true })
    at = "called"
  }

  const read = (c: string) => {
    for (;;) {
      switch (at) {
        case "open":
          if (c === "[") at = "space"
          else fail()
          return
        case "space":
          if (isSpace(c)) return
          at = "name"
          word = ""
          ident = true
          continue
        case "name": {
          if (c === "(") {
            tool = schemas.find((s) => s.name === word)
            byName = ident && word.length > 0
            byTool = tool !== undefined
            if (!byName && !byTool) return fail()
            calls.push({ name: word, args: {}, written: [], key: null, raw: "", closed: false })
            deltas.push({ call: calls.length - 1, open: true })
            at = "args"
            return
          }
          ident &&= (word ? IDENT_CHAR : IDENT_START).test(c)
          word += c
          if (!ident && !schemas.some((s) => s.name.startsWith(word))) fail()
          return
        }
        case "args":
          if (isSpace(c)) return
          if (c === ")") return closeCall()
          at = "key"
          word = ""
          ident = true
          continue
        case "next":
          if (isSpace(c)) return
          at = "key"
          word = ""
          ident = true
          continue
        case "key": {
          if (c === "=") {
            byName &&= ident && word.length > 0
            byTool &&= tool !== undefined && tool.properties.some(([k]) => k === word)
            if (!byName && !byTool) return fail()
            const call = calls[calls.length - 1] as Lfm2Call
            emit(`${call.written.length ? "," : ""}${JSON.stringify(word)}:`)
            call.key = word
            call.raw = ""
            partial = createPartialJson()
            sentRest = ""
            at = "value0"
            return
          }
          ident &&= (word ? IDENT_CHAR : IDENT_START).test(c)
          word += c
          if (!(byName && ident) && !(byTool && tool?.properties.some(([k]) => k.startsWith(word)))) fail()
          return
        }
        case "value0": {
          const call = calls[calls.length - 1] as Lfm2Call
          const schema = tool?.properties.find(([k]) => k === call.key)?.[1]
          // A declared string's value is quoted in the declared rule.
          if (byTool && tool && isString(tool, schema) && c !== '"' && c !== "'") byTool = false
          if ((!byName && !byTool) || !startValue(c)) return fail()
          addRaw(c)
          at = "value"
          return
        }
        case "value": {
          const r = valueChar(c)
          if (r === "no") return fail()
          if (r !== "before") addRaw(c)
          if (r === "more") return
          at = "after"
          spaced = false
          // A list or dict takes the spaces after it: it's whole at what comes next.
          if (!absorb) finish()
          if (r === "taken") return
          continue
        }
        case "after":
          if (isSpace(c)) {
            if (absorb) addRaw(c)
            else spaced = true
            return
          }
          if (c === "," && !spaced) {
            if (absorb) finish()
            at = "next"
            return
          }
          if (c === ")") {
            if (absorb) finish()
            return closeCall()
          }
          return fail()
        case "called":
          if (c === "," && parallel) at = "space"
          else if (isSpace(c)) at = "spaced"
          else if (c === "]") at = "end"
          else fail()
          return
        case "spaced":
          if (c === "]") at = "end"
          else if (!isSpace(c)) fail()
          return
        case "end":
          if (c !== PY_END[ended]) return fail()
          if (++ended === PY_END.length) at = "done"
          return
        case "done":
          // The block is the reply's end.
          return fail()
        case "failed":
          return
      }
    }
  }

  return {
    /** Reads `piece`: what it adds to the calls. */
    push(piece: string): Array<Lfm2Delta> {
      deltas = []
      for (let i = 0; i < piece.length && at !== "failed"; i++) read(piece[i] as string)
      if (at === "value" || (at === "after" && absorb)) flush()
      return at === "failed" ? [] : deltas
    },
    calls: calls as ReadonlyArray<Lfm2Call>,
    /** Master's parser rejects the reply. */
    get failed() {
      return at === "failed"
    }
  }
}

/** An LFM2 call as master's mapper writes it where the text read ends (see createLfm2Reader). */
function lfm2Call(call: Lfm2Call): ParsedToolCall {
  if (call.closed) return { name: call.name, args: call.args, json: `{${call.written.join(",")}}` }
  const open = call.key === null ? [] : [`${JSON.stringify(call.key)}:${partialJson(call.raw, false)}`]
  return { name: call.name, args: call.args, partial: `{${[...call.written, ...open].join(",")}` }
}

/**
 * A Python-style argument that isn't a quoted string (a number, True, a
 * list…): its JSON as the model wrote it, quotes normalized (see
 * normalizeQuotesToJson); a bare value that isn't JSON so normalized is
 * read as parseValue reads it.
 */
function pythonArgument(raw: string): { value: unknown; json: string } {
  const json = normalizeQuotesToJson(raw.trim())
  try {
    return { value: JSON.parse(json), json }
  } catch {
    const value = parseValue(raw)
    // A list or dict is always written as normalized, even where that isn't JSON (`"it\\'s"`).
    return { value, json: /^\s*[[{]/.test(raw) ? json : JSON.stringify(value) }
  }
}

/**
 * Python-style calls in a `<tool_call>` block, `[name(a="x", b=2), other()]`
 * → calls (LFM2's own blocks are read by createLfm2Reader). A list or dict
 * the body ends in ends the calls there.
 */
function parsePythonic(body: string) {
  const calls: Array<ParsedToolCall> = []
  const callStart = /([A-Za-z_][\w.-]*)\(/g
  let m: RegExpExecArray | null
  while ((m = callStart.exec(body))) {
    const args: Record<string, unknown> = {}
    const written: Array<string> = []
    const set = (key: string, value: unknown, json = JSON.stringify(value)) => {
      args[key] = value
      written.push(`${JSON.stringify(key)}:${json}`)
    }
    // A value that isn't a quoted string: as the model wrote it, quotes normalized (see pythonArgument).
    const setRaw = (key: string, raw: string) => {
      const read = pythonArgument(raw)
      set(key, read.value, read.json)
    }
    let i = m.index + m[0].length
    let stop = false
    for (;;) {
      const key = /^\s*([A-Za-z_]\w*)\s*=\s*/.exec(body.slice(i))
      if (!key) break
      i += key[0].length
      const first = body[i]
      let end: number
      if (first === '"' || first === "'") {
        end = stringEnd(body, i)
        if (end < 0) {
          i = body.length
          stop = true
          break
        }
        set(key[1], stringText(body.slice(i, end + 1)))
      } else if (first === "[" || first === "{") {
        end = bracketEnd(body, i)
        if (end < 0) {
          stop = true
          break
        }
        setRaw(key[1], body.slice(i, end + 1))
      } else {
        const rest = /^[^,)]*/.exec(body.slice(i))?.[0] ?? ""
        end = i + rest.length - 1
        setRaw(key[1], rest)
      }
      i = end + 1
      const comma = /^\s*,/.exec(body.slice(i))
      if (!comma) break
      i += comma[0].length
    }
    calls.push({ name: m[1] as string, args, json: `{${written.join(",")}}` })
    if (stop) break
    // The next call starts after this one's closing parenthesis.
    const close = body.indexOf(")", i)
    if (close < 0) break
    callStart.lastIndex = close + 1
  }
  return calls
}

/** Where a JSON call block's `</tool_call>` starts: the first outside its strings, or -1 where the text ends first. */
function jsonBlockEnd(text: string, from: number, isTag?: IsTag) {
  for (let i = from; i < text.length; i++) {
    const c = text[i]
    if (c === '"') {
      for (i++; i < text.length && text[i] !== '"'; i++) if (text[i] === "\\") i++
      if (i >= text.length) return -1
    } else if (c === "<" && text.startsWith("</tool_call>", i) && (!isTag || isTag(i))) return i
  }
  return -1
}

/**
 * Whether the text at an offset is a special token's (see ReplyPiece.tags).
 * The XML format's `<tool_call>` and `</tool_call>` are tags only there, as
 * llama.cpp master's qwen3-coder parser matches them by token id (p.token);
 * left out, every one written is.
 */
export type IsTag = (at: number) => boolean

const XML_CALL_TAGS = new Set(["<tool_call>", "</tool_call>"])

/** Where in `text`, from `from`, the first of `needles` starts (an XML call tag only where `isTag` says one is). */
export function firstOf(text: string, from: number, needles: ReadonlyArray<string>, isTag?: IsTag) {
  let found: { at: number; needle: string } | null = null
  for (const needle of needles) {
    let at = text.indexOf(needle, from)
    if (isTag && XML_CALL_TAGS.has(needle)) while (at >= 0 && !isTag(at)) at = text.indexOf(needle, at + 1)
    if (at >= 0 && (found === null || at < found.at)) found = { at, needle }
  }
  return found
}

/**
 * The calls of an LFM3 XML block whose text starts at `from` (past
 * `<tool_call>`): `<function=name><parameter=k>v</parameter></function>`
 * → calls, and where the block ends (past `</tool_call>`, or the text's
 * end). Null where it isn't XML (no `<function=` before its end).
 *
 * A parameter's value runs to its `\n</parameter>\n`, as llama.cpp
 * master's parser reads it (until("\n</parameter>\n")), so it may hold any
 * other tag, `</parameter>` without its newlines too. It's read by the
 * parameter's types (see readXmlValue). A reply that ends inside a value:
 * with `cut` (out of tokens), the call is the one it cut off (see
 * ParsedToolCall.partial), and so is one a stop string ended inside a JSON
 * value, as llama.cpp master reads both; a stop inside a string value
 * leaves the value what was written. Either way the arguments start with
 * what tool-call-stream.ts sent as it was written.
 */
const FUNCTION_TAG = /<function=([^>\n]+)>/y
const PARAMETER_TAG = /<parameter=([^>\n]+)>/y
const JSON_BLOCK = /\s*\{/y
export const PARAMETER_CLOSE = "\n</parameter>\n"

/** Where the longest end of `text` (from `from`) that could start one of `needles` begins. */
export function heldText(text: string, from: number, needles: ReadonlyArray<string>) {
  if (!needles.length) return text.length
  const longest = Math.max(...needles.map((n) => n.length))
  for (let n = Math.min(text.length - from, longest - 1); n > 0; n--) {
    const end = text.slice(text.length - n)
    if (needles.some((needle) => needle.startsWith(end))) return text.length - n
  }
  return text.length
}

/** A JSON value the reply ended inside: its text as it streamed (see partialJson), without a closing tag's start. */
function openJsonValue(raw: string) {
  const text = raw.startsWith("\n") ? raw.slice(1) : raw
  return partialJson(text.slice(0, heldText(text, 0, [PARAMETER_CLOSE])), false)
}

function readXmlBlock(text: string, from: number, cut: boolean, tools: ReadonlyArray<ChatTool>, isTag?: IsTag) {
  const calls: Array<ParsedToolCall> = []
  let pos = from
  // A block that opens with `{` is a JSON call, whatever tags its values quote.
  JSON_BLOCK.lastIndex = from
  if (JSON_BLOCK.test(text)) return null
  for (;;) {
    const next = firstOf(text, pos, ["<function=", "</tool_call>"], isTag)
    if (!next) return calls.length ? { calls, end: text.length } : null
    if (next.needle === "</tool_call>") return calls.length ? { calls, end: next.at + next.needle.length } : null
    const tag = FUNCTION_TAG
    tag.lastIndex = next.at
    const tagMatch = tag.exec(text)
    if (!tagMatch) {
      pos = next.at + 1
      continue
    }
    const name = (tagMatch[1] as string).trim()
    const offered = tools.find((t) => t.function.name === name)
    const tool = offered && toolSchema(offered)
    const args: Record<string, unknown> = {}
    const written: Array<string> = []
    let open: { key: string; raw: string } | null = null
    let ended = false
    pos = next.at + tagMatch[0].length
    for (;;) {
      const part = firstOf(text, pos, ["<parameter=", "</function>", "</tool_call>"], isTag)
      if (!part) {
        pos = text.length
        break
      }
      if (part.needle !== "<parameter=") {
        // The block's end ends its function too.
        ended = true
        pos = part.needle === "</function>" ? part.at + part.needle.length : part.at
        break
      }
      PARAMETER_TAG.lastIndex = part.at
      const param = PARAMETER_TAG.exec(text)
      if (!param) {
        pos = part.at + 1
        continue
      }
      const key = param[1].trim()
      const start = part.at + param[0].length
      const close = text.indexOf(PARAMETER_CLOSE, start)
      if (close < 0) {
        open = { key, raw: text.slice(start) }
        pos = text.length
        break
      }
      const read = readXmlValue(text.slice(start, close), xmlValueTypes(tool, key))
      args[key] = read.value
      written.push(`${JSON.stringify(key)}:${read.json}`)
      pos = close + PARAMETER_CLOSE.length
    }
    const call: ParsedToolCall = { name, args }
    const openJson = open !== null && !xmlValueTypes(tool, open.key).has("string")
    if (!ended && (cut || openJson)) {
      // The parameter it was writing, if any: its value so far, an open string, or a value that can't be one
      // as its text streamed, quotes normalized (as llama.cpp's mapper writes a partial one).
      if (open) {
        const raw = open.raw.startsWith("\n") ? open.raw.slice(1) : open.raw
        written.push(`${JSON.stringify(open.key)}:${openJson ? openJsonValue(open.raw) : JSON.stringify(raw).slice(0, -1)}`)
      }
      call.partial = `{${written.join(",")}`
    } else {
      if (open) {
        const read = readXmlValue(open.raw.endsWith("\n") ? open.raw.slice(0, -1) : open.raw, xmlValueTypes(tool, open.key))
        args[open.key] = read.value
        written.push(`${JSON.stringify(open.key)}:${read.json}`)
      }
      call.json = `{${written.join(",")}}`
    }
    calls.push(call)
    if (pos >= text.length) return { calls, end: text.length }
  }
}

/**
 * Every tool call in `text`, in LFM3's or LFM2's format, in the order
 * they're written. With `cut`, the text ends where the reply ran out of
 * tokens: a call it ends inside is marked `partial`, as far as llama.cpp
 * master writes one (LFM3's and LFM2's markup), or left out where its
 * format can't say what of it was written (a JSON block; the calls before
 * it stand). `tools`, the offered ones, decide how XML values read
 * (see readXmlBlock), and which LFM2 calls are declared.
 *
 * An LFM2 block is the reply's end, read as master reads it (see
 * createLfm2Reader; a stop string or the token limit ends it alike, and
 * `parallel` off takes one call): where master's parser rejects the
 * reply, `rejected`, and no calls.
 */
export function parseToolCalls(
  text: string,
  cut = false,
  tools: ReadonlyArray<ChatTool> = [],
  isTag?: IsTag,
  parallel = true
): { calls: Array<ParsedToolCall>; rejected: boolean } {
  const calls: Array<ParsedToolCall> = []
  let pos = 0
  for (;;) {
    const start = firstOf(text, pos, ["<tool_call>", "<|tool_call_start|>"], isTag)
    if (!start) return { calls, rejected: false }
    const from = start.at + start.needle.length
    if (start.needle === "<|tool_call_start|>") {
      const block = createLfm2Reader(tools, parallel)
      block.push(text.slice(from))
      if (block.failed) return { calls: [], rejected: true }
      return { calls: [...calls, ...block.calls.map(lfm2Call)], rejected: false }
    }
    const xml = readXmlBlock(text, from, cut, tools, isTag)
    if (xml) {
      calls.push(...xml.calls)
      pos = xml.end
      continue
    }
    // A JSON call ends at the first `</tool_call>` outside its strings, or with the reply where none
    // is: no tag a string quotes ever ends it. A string the model left open reads the same as one
    // that quotes tool markup, so what follows it is read as that string, and dropped with its block.
    JSON_BLOCK.lastIndex = from
    const json = JSON_BLOCK.test(text)
    const close = json ? jsonBlockEnd(text, from, isTag) : (firstOf(text, from, ["</tool_call>"], isTag)?.at ?? -1)
    const open = close < 0
    pos = open ? text.length : close + "</tool_call>".length
    if (open && cut) continue
    // A `<tool_call>` that isn't LFM3's markup: JSON, or a Python-style call.
    const body = text.slice(from, open ? text.length : close).trim()
    try {
      const call = JSON.parse(body) as {
        name: string
        arguments?: unknown
        parameters?: unknown
      }
      const args =
        typeof call.arguments === "string"
          ? JSON.parse(call.arguments)
          : (call.arguments ?? call.parameters ?? {})
      calls.push({ name: call.name, args: args as Record<string, unknown> })
    } catch {
      // JSON that doesn't parse is no call: its quoted text isn't read for Python-style ones.
      if (!json) calls.push(...parsePythonic(body))
    }
  }
}

/** Length of the longest end of `text` that could start one of `markers`. */
function partialMarker(text: string, markers: Array<string>) {
  const longest = Math.max(...markers.map((m) => m.length))
  for (let n = Math.min(text.length, longest - 1); n > 0; n--) {
    const end = text.slice(-n)
    if (markers.some((m) => m.startsWith(end))) return n
  }
  return 0
}

/**
 * Splits a streaming answer into the text before the first tool call (shown
 * as it comes) and the tool-call markup after it (parsed at the end). In the
 * XML format `<tool_call>` opens a call only as a special token's text
 * (`tags`, see ReplyPiece), as llama.cpp master's qwen3-coder parser matches
 * it (p.token); LFM2's `<|tool_call_start|>` is matched as text, as its
 * parser matches it (p.literal, common/parsers/lfm2.cpp).
 */
export function createToolCallSplitter(o: {
  markers?: Array<string>
  format?: ToolFormat
  /**
   * Where a tag it reads is in the answer's text given (its characters, counted from the first): the call's opening
   * marker, and in the XML format a thought's tag token in the text it shows, which it leaves out (see withoutThoughtTags).
   */
  onTag?: (from: number, to: number) => void
} = {}) {
  const markers = o.markers ?? MARKERS
  const xml = (o.format ?? "lfm3") !== "lfm2"
  // The XML format: one or two newlines right before a call aren't the text's, as llama.cpp
  // master's qwen3-coder parser reads them (content_end, common/parsers/qwen3-coder.cpp).
  const newlines = xml ? 2 : 0
  const trailing = (text: string, end: number) => {
    let n = 0
    while (n < newlines && text[end - 1 - n] === "\n") n++
    return n
  }
  let held = ""
  /** Where special tokens' text starts in `held`, then in `markup`. */
  let tags: Array<number> = []
  let markup: string | null = null
  let added = ""
  let addedTags: Array<number> = []
  /** How much answer text came, and where a marker it waits on may start in it (-1: none). */
  let seen = 0
  let pending = -1
  const isTag = (at: number) => !xml || tags.includes(at)
  /**
   * A thought's tag tokens in markup (`from`: where `text` starts in the answer) are tags too, where a stop can't
   * cut: the markup is read as written, but shown as content if no call parses from it (see withoutThoughtTags).
   */
  const thoughtTags = (text: string, at: ReadonlyArray<number>, from: number) => {
    if (xml) for (const t of at) if (text.startsWith(THINK_CLOSE, t) || text.startsWith(THINK_OPEN, t)) o.onTag?.(from + t, from + t + (text.startsWith(THINK_CLOSE, t) ? THINK_CLOSE : THINK_OPEN).length)
  }
  /** Text to show from `held`'s start (`from`: where `held` starts in the answer), without a thought's tag tokens. */
  const shown = (text: string, from: number) =>
    xml ? withoutThoughtTags(text, tags.filter((t) => t < text.length), (a, b) => o.onTag?.(from + a, from + b)) : text
  return {
    push(text: string, at: ReadonlyArray<number> = []) {
      seen += text.length
      pending = -1
      if (markup !== null) {
        thoughtTags(text, at, seen - text.length)
        tags.push(...at.map((t) => t + (markup as string).length))
        markup += text
        added = text
        addedTags = [...at]
        return ""
      }
      added = ""
      addedTags = []
      tags.push(...at.map((t) => t + held.length))
      held += text
      const start = firstOf(held, 0, markers, isTag)
      if (start) {
        const heldFrom = seen - held.length
        const before = shown(held.slice(0, start.at - trailing(held, start.at)), heldFrom)
        o.onTag?.(heldFrom + start.at, heldFrom + start.at + start.needle.length)
        markup = added = held.slice(start.at)
        tags = tags.filter((t) => t >= start.at).map((t) => t - start.at)
        thoughtTags(markup, tags, heldFrom + start.at)
        addedTags = [...tags]
        held = ""
        return before
      }
      // (A marker's start waits: LFM2's written as text, or an XML special token's text not yet whole.)
      const tagged = markers.filter((m) => xml && XML_CALL_TAGS.has(m))
      const partial = Math.max(
        partialMarker(held, markers.filter((m) => !tagged.includes(m))),
        ...tags.filter((t) => tagged.some((m) => m.length > held.length - t && m.startsWith(held.slice(t)))).map((t) => held.length - t)
      )
      if (partial) pending = seen - partial
      const keep = partial + trailing(held, held.length - partial)
      const out = held.slice(0, held.length - keep)
      const shownOut = shown(out, seen - held.length)
      held = held.slice(out.length)
      tags = tags.filter((t) => t >= out.length).map((t) => t - out.length)
      return shownOut
    },
    /** Where a marker it waits on may start in the answer's text (-1: none). */
    get pending() {
      return pending
    },
    flush() {
      // (Before a call, `tags` are the held text's; after one, the markup's.)
      const rest = markup === null ? shown(held, seen - held.length) : held
      held = ""
      pending = -1
      return { text: rest, markup, isTag: xml ? (at: number) => tags.includes(at) : undefined, tags: xml ? [...tags] : [] }
    },
    /** The tool-call markup the last push added. */
    get added() {
      return added
    },
    /** Where special tokens' text starts in `added`. */
    get addedTags() {
      return addedTags
    }
  }
}

/**
 * The chat for LFM3's template (`toolFormat` "lfm3", the VL builds too) when
 * the reply won't think (thinking off, or a zero thinking budget): an
 * assistant turn that only calls tools gets a space for its text. With no
 * text the template writes it `<think></think><tool_call>…`, the way such a
 * reply opens, and after a tool result LFM3 then called a tool again instead
 * of replying: DeckGen's Gen, after a description change, called again 12 of
 * 12 times, thinking off and at budget 0, as in llama.cpp master. Written
 * `<think></think> <tool_call>…`, it replied 12 of 12, and where a call was
 * the right step (adding a card it had just looked up) it still called 12 of
 * 12 with thinking off and 9 of 12 at budget 0. With thinking on and room to
 * think, LFM3 replied either way, so the chat is left as the template writes
 * it, as llama.cpp does.
 */
export function withSpaceBeforeCalls<M extends { role: string; content: unknown; tool_calls?: ReadonlyArray<unknown> }>(
  chat: Array<M>,
  format: ToolFormat,
  noThinking: boolean
): Array<M> {
  if (format !== "lfm3" || !noThinking) return chat
  return chat.map((m) => (m.role === "assistant" && m.tool_calls?.length && !m.content ? { ...m, content: " " } : m))
}
