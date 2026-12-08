/**
 * Reading and writing tool calls in Liquid AI's formats (and Qwen3.5's):
 *
 * - LFM2 and LFM2.5: `<|tool_call_start|>[get_weather(city="Tokyo")]<|tool_call_end|>`
 * - LFM3 and Qwen3.5: `<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>`
 */
import type { ChatTool } from "./tokenizer.js"
import { mayBeString, toolSchema } from "./tool-schemas.js"

/**
 * A call as parsed. `partial`: the call was cut off (the reply ran out of
 * tokens inside it), and this is its arguments' JSON as far as they were
 * written, as llama.cpp sends a cut-off call: the parameters finished, then
 * the open one's value as an open string, `{` for none yet.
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

/** An LFM3 XML parameter's value: JSON if it parses, else the text as it is. */
export function parseXmlValue(raw: string): unknown {
  try {
    return JSON.parse(raw)
  } catch {
    return raw
  }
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

/** Where a `[…]` or `{…}` starting at `body[start]` ends, strings skipped. */
function bracketEnd(body: string, start: number) {
  let depth = 0
  for (let i = start; i < body.length; i++) {
    const c = body[i]
    if (c === '"' || c === "'") {
      const end = stringEnd(body, i, INNER_END)
      if (end < 0) return -1
      i = end
    } else if (c === "[" || c === "{") depth++
    else if ((c === "]" || c === "}") && --depth === 0) return i
  }
  return -1
}

/**
 * `[name(a="x", b=2), other()]` → calls. `block`: `body` is an LFM2 block's
 * text to the reply's end, and the block ends at the first end marker
 * outside its values (`end`, -1 for none: the reply ended in the block), so
 * a value may hold one, as the grammar lets it; a string the reply ends in
 * is its value as written. `complete`: the call's closing parenthesis was
 * written. A list or dict the body ends in ends the calls there.
 */
function parsePythonic(body: string, block = false) {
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
    const set = (key: string, value: unknown) => {
      args[key] = value
      written.push(`${JSON.stringify(key)}:${JSON.stringify(value)}`)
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
        end = block ? stringEnd(body, i, BLOCK_VALUE_END, false) : stringEnd(body, i)
        if (end < 0) {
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
          stop = true
          break
        }
        set(key[1], parseValue(body.slice(i, end + 1)))
      } else {
        let rest = /^[^,)]*/.exec(body.slice(i))?.[0] ?? ""
        // In a block, a bare value ends at the block's end marker.
        if (block && rest.includes(PY_END)) rest = rest.slice(0, rest.indexOf(PY_END))
        end = i + rest.length - 1
        set(key[1], parseValue(rest))
      }
      i = end + 1
      const comma = /^\s*,/.exec(body.slice(i))
      if (!comma) break
      i += comma[0].length
    }
    calls.push({ name: m[1], args, json: `{${written.join(",")}}`, complete: !stop && /^\s*\)/.test(body.slice(i)) })
    if (stop) return { calls, end: -1 }
    // The next call starts after this one's closing parenthesis, unless its block ends first.
    const close = body.indexOf(")", i)
    const blockEnd = block ? body.indexOf(PY_END, i) : -1
    if (blockEnd >= 0 && (close < 0 || blockEnd < close)) return { calls, end: blockEnd }
    if (close < 0) return { calls, end: -1 }
    callStart.lastIndex = close + 1
  }
}

/**
 * How a JSON call block's text reads, to the first `</tool_call>` outside
 * its strings (or the reply's end): true where it's one JSON value, or the
 * start of one (cut anywhere, a field's comma included), with whitespace
 * around it (and after a whole value, the start of a `</tool_call>`).
 * Otherwise where the block ends:
 *
 * - `inside`: a string was left open (where it starts): it read on through
 *   its block's end, so its text before its first `</tool_call>` ends with
 *   the closers of the brackets open where it starts. The block ends at that
 *   `</tool_call>`. Not for a string the reply ends in: what it quotes may
 *   be anything (a note documenting tool markup), so the block stays open.
 * - `after`: anything else, from where reading went wrong (the start of the
 *   string it went wrong in, a bad escape): the block ends at the first
 *   `</tool_call>` outside strings from there, so no string's quoted tags
 *   end it.
 *
 * Strings are read for their quotes and escapes only: a raw control
 * character doesn't matter here.
 */
function readJsonBlock(text: string): true | { inside: number } | { after: number } {
  const END = Symbol()
  const BAD = Symbol()
  let i = 0
  const open: Array<string> = []
  /** The string read last: where it starts, where it ends (-1 while it's read), and the closers open at its start. */
  let last: { start: number; end: number; closers: string } | null = null
  const space = () => {
    while (i < text.length && /\s/.test(text[i] as string)) i++
    if (i >= text.length) throw END
  }
  const word = (w: string) => {
    for (const c of w) {
      if (i >= text.length) throw END
      if (text[i++] !== c) throw BAD
    }
  }
  const string = () => {
    last = { start: i, end: -1, closers: [...open].reverse().join("") }
    i++
    for (;;) {
      if (i >= text.length) throw END
      const c = text[i++]
      if (c === '"') {
        last.end = i
        return
      }
      if (c !== "\\") continue
      if (i >= text.length) throw END
      const e = text[i++] as string
      if (e === "u") {
        for (let k = 0; k < 4; k++) {
          if (i >= text.length) throw END
          if (!/[0-9a-fA-F]/.test(text[i++] as string)) throw BAD
        }
      } else if (!'"\\/bfnrt'.includes(e)) throw BAD
    }
  }
  const value = (): void => {
    space()
    const c = text[i] as string
    if (c === "{" || c === "[") {
      const close = c === "{" ? "}" : "]"
      open.push(close)
      i++
      space()
      if (text[i] === close) {
        i++
        open.pop()
        return
      }
      for (;;) {
        if (close === "}") {
          space()
          if (text[i] !== '"') throw BAD
          string()
          space()
          if (text[i++] !== ":") throw BAD
        }
        value()
        space()
        const next = text[i++]
        if (next === close) {
          open.pop()
          return
        }
        if (next !== ",") throw BAD
      }
    }
    if (c === '"') return string()
    if (c === "t") return word("true")
    if (c === "f") return word("false")
    if (c === "n") return word("null")
    const number = /-?\d*(?:\.\d*)?(?:[eE][+-]?\d*)?/y
    number.lastIndex = i
    number.exec(text)
    if (number.lastIndex === i || !/\d/.test(text.slice(i, number.lastIndex))) {
      if (number.lastIndex === text.length) throw END
      throw BAD
    }
    i = number.lastIndex
  }
  /** Whether `string` was left open: its text before its first `</tool_call>` ends with the closers open at its start. */
  const leftOpen = (string: { start: number; end: number; closers: string }) => {
    const body = text.slice(string.start + 1, string.end < 0 ? text.length : string.end - 1)
    const marker = body.indexOf("</tool_call>")
    if (marker < 0 || !string.closers) return false
    return body.slice(0, marker).replace(/\s+/g, "").endsWith(string.closers)
  }
  let stop: symbol
  try {
    value()
    // After it: whitespace, and the start of the block's `</tool_call>` the reply was cut in.
    if ("</tool_call>".startsWith(text.slice(i).trimStart())) return true
    stop = BAD
  } catch (thrown) {
    stop = thrown as symbol
  }
  const read = last as { start: number; end: number; closers: string } | null
  // The reply ended in it (a string it ends in may hold anything): the block is open, and nothing it quotes is a call.
  if (stop === END) return true
  if (read && read.end < 0) return { after: read.start }
  if (read && leftOpen(read)) return { inside: read.start }
  return { after: i }
}

/** Where a JSON call block's `</tool_call>` starts: the first outside its strings, or -1 where the text ends first. */
function jsonBlockEnd(text: string, from: number) {
  for (let i = from; i < text.length; i++) {
    const c = text[i]
    if (c === '"') {
      for (i++; i < text.length && text[i] !== '"'; i++) if (text[i] === "\\") i++
      if (i >= text.length) return -1
    } else if (c === "<" && text.startsWith("</tool_call>", i)) return i
  }
  return -1
}

/** Where in `text`, from `from`, the first of `needles` starts. */
export function firstOf(text: string, from: number, needles: ReadonlyArray<string>) {
  let found: { at: number; needle: string } | null = null
  for (const needle of needles) {
    const at = text.indexOf(needle, from)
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
 * A parameter's value runs to its `</parameter>`, so it may hold any other
 * tag, as the grammar lets it (one newline after the opening tag and one
 * before the closing one aren't the value's). A value whose parameter may
 * be a string is the text as written, as llama.cpp reads it (`123` stays
 * "123" for a string); any other is JSON where it parses. A reply that ends
 * inside a value: with `cut` (out of tokens), the call is the one it cut off
 * (see ParsedToolCall.partial); otherwise the value is what was written.
 */
const FUNCTION_TAG = /<function=([^>\n]+)>/y
const PARAMETER_TAG = /<parameter=([^>\n]+)>\n?/y
const JSON_BLOCK = /\s*\{/y

function readXmlBlock(text: string, from: number, cut: boolean, tools: ReadonlyArray<ChatTool>) {
  const calls: Array<ParsedToolCall> = []
  let pos = from
  // A block that opens with `{` is a JSON call, whatever tags its values quote.
  JSON_BLOCK.lastIndex = from
  if (JSON_BLOCK.test(text)) return null
  for (;;) {
    const next = firstOf(text, pos, ["<function=", "</tool_call>"])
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
    const valueOf = (key: string, raw: string) => {
      const declared = tool?.properties.find(([k]) => k === key)
      return tool && declared && mayBeString(tool, declared[1]) ? raw : parseXmlValue(raw)
    }
    const args: Record<string, unknown> = {}
    const written: Array<string> = []
    let open: { key: string; raw: string } | null = null
    let ended = false
    pos = next.at + tagMatch[0].length
    for (;;) {
      const part = firstOf(text, pos, ["<parameter=", "</function>", "</tool_call>"])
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
      const close = text.indexOf("</parameter>", start)
      if (close < 0) {
        open = { key, raw: text.slice(start) }
        pos = text.length
        break
      }
      const raw = text.slice(start, close)
      const value = valueOf(key, raw.endsWith("\n") ? raw.slice(0, -1) : raw)
      args[key] = value
      written.push(`${JSON.stringify(key)}:${JSON.stringify(value)}`)
      pos = close + "</parameter>".length
    }
    const call: ParsedToolCall = { name, args }
    if (!ended && cut) {
      // The parameter it was writing, if any: its value so far, as an open string.
      if (open) written.push(`${JSON.stringify(open.key)}:${JSON.stringify(open.raw).slice(0, -1)}`)
      call.partial = `{${written.join(",")}`
    } else {
      if (open) {
        const value = valueOf(open.key, open.raw)
        args[open.key] = value
        written.push(`${JSON.stringify(open.key)}:${JSON.stringify(value)}`)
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
 * tokens: a call it ends inside is marked `partial` (LFM3's markup), or
 * left out where its format can't say what of it was written (the calls
 * before it stand). `tools`, the offered ones, decide how XML values read
 * (see readXmlBlock).
 */
export function parseToolCalls(text: string, cut = false, tools: ReadonlyArray<ChatTool> = []): Array<ParsedToolCall> {
  const calls: Array<ParsedToolCall> = []
  let pos = 0
  for (;;) {
    const start = firstOf(text, pos, ["<tool_call>", "<|tool_call_start|>"])
    if (!start) return calls
    const from = start.at + start.needle.length
    if (start.needle === "<|tool_call_start|>") {
      const block = parsePythonic(text.slice(from), true)
      const open = block.end < 0
      pos = open ? text.length : from + block.end + PY_END.length
      for (const { complete, ...call } of block.calls) if (complete || !(open && cut)) calls.push(call)
      continue
    }
    const xml = readXmlBlock(text, from, cut, tools)
    if (xml) {
      calls.push(...xml.calls)
      pos = xml.end
      continue
    }
    // A JSON call ends at the first `</tool_call>` outside its strings (or with the reply, where
    // none is), as long as its text up to there can start JSON: a tag its finished strings quote
    // never ends it, wherever the reply was cut.
    JSON_BLOCK.lastIndex = from
    const json = JSON_BLOCK.test(text)
    const plain = text.indexOf("</tool_call>", from)
    let close = plain
    if (json) {
      const quoted = jsonBlockEnd(text, from)
      const read = readJsonBlock(quoted >= 0 ? text.slice(from, quoted) : text.slice(from))
      if (read === true) close = quoted
      else if ("inside" in read) close = text.indexOf("</tool_call>", from + read.inside)
      else close = jsonBlockEnd(text, from + read.after)
    }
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
 * as it comes) and the tool-call markup after it (parsed at the end).
 */
export function createToolCallSplitter(markers: Array<string> = MARKERS) {
  let held = ""
  let markup: string | null = null
  let added = ""
  return {
    push(text: string) {
      if (markup !== null) {
        markup += text
        added = text
        return ""
      }
      added = ""
      held += text
      const at = Math.min(
        ...markers.map((m) => held.indexOf(m)).filter((i) => i >= 0)
      )
      if (Number.isFinite(at)) {
        const before = held.slice(0, at)
        markup = added = held.slice(at)
        held = ""
        return before
      }
      const keep = partialMarker(held, markers)
      const out = held.slice(0, held.length - keep)
      held = held.slice(out.length)
      return out
    },
    flush() {
      const rest = held
      held = ""
      return { text: rest, markup }
    },
    /** The tool-call markup the last push added. */
    get added() {
      return added
    }
  }
}

/** A value written the way Python (and LFM2) writes it. */
function pythonValue(value: unknown): string {
  if (value === true) return "True"
  if (value === false) return "False"
  if (value === null || value === undefined) return "None"
  return JSON.stringify(value)
}

/** Tool calls in LFM2's own format, as the model writes them. */
export function formatLfm2ToolCalls(calls: Array<{ name: string; args: Record<string, unknown> }>) {
  const list = calls
    .map(
      (c) =>
        `${c.name}(${Object.entries(c.args)
          .map(([k, v]) => `${k}=${pythonValue(v)}`)
          .join(", ")})`
    )
    .join(", ")
  return `<|tool_call_start|>[${list}]<|tool_call_end|>`
}

/**
 * The chat for a template that doesn't write `tool_calls` (the LFM2.5 ONNX
 * repositories' and LFM2-1.2B-Tool's): each past call written into its
 * turn's text in the model's own format, so the model still reads what it
 * called. llama.cpp passes `tool_calls` alone, and such a template drops them.
 */
export function withCallsInText<M extends { content: unknown; tool_calls?: Array<{ function: { name: string; arguments: Record<string, unknown> } }> }>(
  chat: Array<M>,
  format: ToolFormat
): Array<M> {
  if (format !== "lfm2") return chat
  return chat.map((m) => {
    if (!m.tool_calls?.length || typeof m.content !== "string") return m
    const { tool_calls, ...rest } = m
    return { ...rest, content: m.content + formatLfm2ToolCalls(tool_calls.map((c) => ({ name: c.function.name, args: c.function.arguments }))) } as M
  })
}
