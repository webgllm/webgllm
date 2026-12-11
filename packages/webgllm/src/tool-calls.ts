/**
 * Reading and writing tool calls in Liquid AI's formats (and Qwen3.5's):
 *
 * - LFM2 and LFM2.5: `<|tool_call_start|>[get_weather(city="Tokyo")]<|tool_call_end|>`
 * - LFM3 and Qwen3.5: `<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>`
 */
import type { ChatTool } from "./tokenizer.js"
import { toolSchema, valueTypes } from "./tool-schemas.js"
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
/** The same in an LFM2 block, which may also end there (`]<|tool_call_end|>`, the call left open). */
const BLOCK_VALUE_END = /^\s*(?:,\s*[A-Za-z_]\w*\s*=|,?\s*\)|(?:\]\s*)?<\|tool_call_end\|>|$)/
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
 * Where an LFM2 list's or dict's text stands, read as llama.cpp master's
 * python_value reads it (common/peg-parser.cpp): inside a string (its
 * quote: a backslash escapes the next character, and the same quote
 * unescaped ends it), and how deep in brackets.
 */
export type BracketState = { quote: string | null; escape: boolean; depth: number }

/** Reads `text` from `from` on from `state`: the index past the bracket that closes the value, or -1 where the text ends first. */
export function scanBrackets(text: string, from: number, state: BracketState) {
  for (let i = from; i < text.length; i++) {
    const c = text[i] as string
    if (state.escape) state.escape = false
    else if (state.quote !== null) {
      if (c === "\\") state.escape = true
      else if (c === state.quote) state.quote = null
    } else if (c === '"' || c === "'") state.quote = c
    else if (c === "[" || c === "{") state.depth++
    else if ((c === "]" || c === "}") && --state.depth === 0) return i + 1
  }
  return -1
}

/** Where a `[…]` or `{…}` starting at `body[start]` ends (its closing bracket), strings skipped (see scanBrackets). */
function bracketEnd(body: string, start: number) {
  return scanBrackets(body, start, { quote: null, escape: false, depth: 0 }) - 1
}

/**
 * After a Python string's closing quote: the next argument, the call's end,
 * or the block's (BLOCK_VALUE_END, without the text's end, which only the
 * reply's end can tell).
 */
const STRING_END = /\s*(?:,\s*[A-Za-z_]\w*\s*=|,?\s*\)|(?:\]\s*)?<\|tool_call_end\|>)/y
/** What may still become the next argument or the call's end, to the text's end. */
const STRING_END_START = /\s*(?:,\s*(?:[A-Za-z_]\w*\s*)?)?$/y
/** What may come before the block's end marker after a string. */
const BEFORE_MARKER = /\s*(?:\]\s*)?/y

/**
 * An LFM2 block's quoted value as far as `text` tells it, from `from` (past
 * its opening quote): its text, escapes decoded, and where reading stopped
 * (`closed`: at its closing quote, one followed by what can come after a
 * string; otherwise before what may still read otherwise: an escape not yet
 * whole, a surrogate pair's first half, a quote that may yet close it).
 */
export function readPythonString(text: string, from: number, quote: string): { text: string; end: number; closed: boolean } {
  const m = text
  let out = ""
  let i = from
  // Where the last character read starts: a high surrogate waits there for its pair.
  let last = i
  let at = i
  let closed = false
  while (i < m.length) {
    const c = m[i] as string
    at = i
    if (c === "\\") {
      const e = m[i + 1]
      if (e === undefined) break
      const hex = m.slice(i + 2, i + 6)
      if (e === "u" && /^[0-9a-fA-F]{4}$/.test(hex)) {
        out += String.fromCharCode(parseInt(hex, 16))
        last = at
        i += 6
        continue
      }
      // `\u` and the start of four hex digits may still be one character.
      if (e === "u" && i + 2 + hex.length === m.length && /^[0-9a-fA-F]{0,3}$/.test(hex)) break
      out += e === "n" ? "\n" : e === "t" ? "\t" : e === "r" ? "\r" : e
      last = at
      i += 2
      continue
    }
    if (c === quote) {
      // The quote closes the string when what follows can come after one (stringEnd's rule).
      STRING_END.lastIndex = i + 1
      if (STRING_END.test(m)) {
        closed = true
        break
      }
      STRING_END_START.lastIndex = i + 1
      BEFORE_MARKER.lastIndex = i + 1
      BEFORE_MARKER.test(m)
      const tail = m.length - BEFORE_MARKER.lastIndex < PY_END.length ? m.slice(BEFORE_MARKER.lastIndex) : null
      if (STRING_END_START.test(m) || (tail !== null && PY_END.startsWith(tail))) break
    }
    out += c
    last = at
    i++
  }
  if (!closed && /[\uD800-\uDBFF]$/.test(out)) {
    out = out.slice(0, -1)
    i = last
  }
  return { text: out, end: i, closed }
}

/**
 * An LFM2 argument that isn't a quoted string (a number, True, a list…):
 * its JSON as the model wrote it, quotes normalized, as llama.cpp master
 * writes it (common/chat-peg-parser.cpp normalize_quotes_to_json), so it's
 * what went out as it streamed (see tool-call-stream.ts); a bare value
 * that isn't JSON so normalized is read as parseValue reads it.
 */
export function pythonArgument(raw: string): { value: unknown; json: string } {
  const json = normalizeQuotesToJson(raw.trim())
  try {
    return { value: JSON.parse(json), json }
  } catch {
    const value = parseValue(raw)
    // A list or dict is always written as master writes it, even where that isn't JSON (`"it\\'s"`).
    return { value, json: /^\s*[[{]/.test(raw) ? json : JSON.stringify(value) }
  }
}

/**
 * `[name(a="x", b=2), other()]` → calls. `block`: `body` is an LFM2 block's
 * text to the reply's end, and the block ends at the first end marker
 * outside its values (`end`, -1 for none: the reply ended in the block), so
 * a value may hold one, as the grammar lets it; a string the reply ends in
 * is its value as written. `complete`: the call's closing parenthesis was
 * written. A list or dict the body ends in ends the calls there (in a
 * block, the call is `partial`: its text so far, as it streamed). `cut`:
 * the reply ran out of tokens, and the call it ends in is `partial` as
 * llama.cpp master's mapper writes one (common/chat-peg-parser.cpp): its
 * finished arguments, then `"key":` once `key=` is written and the value's
 * text so far (a string as it streamed, open; anything else quotes
 * normalized, as written, an escape not yet whole held back), unclosed.
 */
function parsePythonic(body: string, block = false, cut = false) {
  const calls: Array<ParsedToolCall & { complete: boolean }> = []
  const callStart = /([A-Za-z_][\w.-]*)\(/g
  let m: RegExpExecArray | null
  for (;;) {
    const from = callStart.lastIndex
    m = callStart.exec(body)
    const marker = block ? body.indexOf(PY_END, from) : -1
    if (marker >= 0 && (!m || m.index > marker)) return { calls, end: marker }
    if (!m) return { calls, end: -1 }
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
    /** A list or dict the reply ended inside: its key and JSON so far. */
    let open: string | null = null
    for (;;) {
      const key = /^\s*([A-Za-z_]\w*)\s*=\s*/.exec(body.slice(i))
      if (!key) break
      i += key[0].length
      const first = body[i]
      let end: number
      if (first === '"' || first === "'") {
        end = block ? stringEnd(body, i, BLOCK_VALUE_END, false) : stringEnd(body, i)
        if (end < 0 && block && cut) {
          // Out of tokens in it: open as it went out, or closed at a quote that may still close it (as master
          // ends a string at its first unescaped quote).
          const read = readPythonString(body, i + 1, first)
          if (body[read.end] !== first) {
            open = `${JSON.stringify(key[1])}:"${JSON.stringify(read.text).slice(1, -1)}`
            stop = true
            break
          }
          end = read.end
        } else if (end < 0) {
          // In a block: the reply ended in it.
          if (block) set(key[1], stringText(body.slice(i) + first))
          i = body.length
          stop = true
          break
        }
        set(key[1], stringText(body.slice(i, end + 1)))
      } else if (first === "[" || first === "{") {
        end = bracketEnd(body, i)
        if (end < 0) {
          // In a block: the reply ended in it. Its text so far (see partialJson), as llama.cpp master's mapper
          // writes a partial value.
          if (block) open = `${JSON.stringify(key[1])}:${partialJson(body.slice(i), false)}`
          stop = true
          break
        }
        setRaw(key[1], body.slice(i, end + 1))
      } else {
        let rest = /^[^,)]*/.exec(body.slice(i))?.[0] ?? ""
        // In a block, a bare value ends at the block's end marker.
        if (block && rest.includes(PY_END)) rest = rest.slice(0, rest.indexOf(PY_END))
        end = i + rest.length - 1
        if (block && cut && end + 1 === body.length) {
          // Out of tokens in it (or before it): as far as it was written.
          open = `${JSON.stringify(key[1])}:${normalizeQuotesToJson(rest.trimEnd())}`
          stop = true
          break
        }
        setRaw(key[1], rest)
      }
      i = end + 1
      const comma = /^\s*,/.exec(body.slice(i))
      if (!comma) break
      i += comma[0].length
    }
    const complete = !stop && /^\s*\)/.test(body.slice(i))
    // (One the reply ended inside a list or dict of, or ran out of tokens in, stays as far as it was written,
    // unclosed, as llama.cpp master sends it.)
    if (open !== null) calls.push({ name: m[1], args, partial: `{${[...written, open].join(",")}`, complete })
    else if (block && cut && !complete && body.indexOf(PY_END, i) < 0) calls.push({ name: m[1], args, partial: `{${written.join(",")}`, complete })
    else calls.push({ name: m[1], args, json: `{${written.join(",")}}`, complete })
    if (stop) return { calls, end: -1 }
    // The next call starts after this one's closing parenthesis, unless its block ends first.
    const close = body.indexOf(")", i)
    const blockEnd = block ? body.indexOf(PY_END, i) : -1
    if (blockEnd >= 0 && (close < 0 || blockEnd < close)) return { calls, end: blockEnd }
    if (close < 0) return { calls, end: -1 }
    callStart.lastIndex = close + 1
  }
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
 * (see readXmlBlock).
 */
export function parseToolCalls(text: string, cut = false, tools: ReadonlyArray<ChatTool> = [], isTag?: IsTag): Array<ParsedToolCall> {
  const calls: Array<ParsedToolCall> = []
  let pos = 0
  for (;;) {
    const start = firstOf(text, pos, ["<tool_call>", "<|tool_call_start|>"], isTag)
    if (!start) return calls
    const from = start.at + start.needle.length
    if (start.needle === "<|tool_call_start|>") {
      const block = parsePythonic(text.slice(from), true, cut)
      pos = block.end < 0 ? text.length : from + block.end + PY_END.length
      for (const { complete: _, ...call } of block.calls) calls.push(call)
      continue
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
      if (!json) for (const { complete: _, ...call } of parsePythonic(body).calls) calls.push(call)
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
export function createToolCallSplitter(o: { markers?: Array<string>; format?: ToolFormat } = {}) {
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
  const isTag = (at: number) => !xml || tags.includes(at)
  return {
    push(text: string, at: ReadonlyArray<number> = []) {
      if (markup !== null) {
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
        const before = held.slice(0, start.at - trailing(held, start.at))
        markup = added = held.slice(start.at)
        tags = tags.filter((t) => t >= start.at).map((t) => t - start.at)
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
      const keep = partial + trailing(held, held.length - partial)
      const out = held.slice(0, held.length - keep)
      held = held.slice(out.length)
      tags = tags.filter((t) => t >= out.length).map((t) => t - out.length)
      return out
    },
    flush() {
      const rest = held
      held = ""
      return { text: rest, markup, isTag: xml ? (at: number) => tags.includes(at) : undefined }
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
