/**
 * Tool calls' arguments as the model writes them: OpenAI's streamed
 * `tool_calls` deltas, read from the call markup while it's still coming
 * (see tool-calls.ts for the formats), so an app can show a call's input as
 * it's generated.
 *
 * A call goes out (its id and name, and `{`) once its name is written; then
 * its arguments' JSON piece by piece, as parseToolCalls will read them and
 * as llama.cpp master streams them (common/chat-peg-parser.cpp's mapper): a
 * value that is a string (a parameter that may only be one, in LFM3's XML; a
 * quoted value, in LFM2's Python style) as each character is written; a
 * value that can't be a string (a JSON parameter in XML; a list or a dict
 * in LFM2's calls) as its text is written, quotes normalized
 * (normalize_quotes_to_json); an XML parameter that may be either, and an
 * LFM2 bare value (a number, True), whole once it ends (only then is it
 * known what it reads as). What it can't yet be
 * sure of it holds back (a possible closing tag, an escape not yet whole,
 * trailing spaces). Everything sent is the start of the call's arguments as
 * the reply's end reads them, and the rest goes out then (see
 * createReplyReader).
 */
import type { ChatCompletionChunkToolCall } from "./openai.js"
import type { ChatTool } from "./tokenizer.js"
import { createPartialJson, firstOf, PARAMETER_CLOSE, pythonArgument, readXmlValue, xmlValueTypes } from "./tool-calls.js"
import { toolSchema } from "./tool-schemas.js"

/** A call as it has gone out so far. `closed`: all its arguments have. */
export type StreamedCall = { id: string; name: string; arguments: string; closed: boolean }

const XML_START = "<tool_call>"
const XML_END = "</tool_call>"
const PY_START = "<|tool_call_start|>"
const PY_END = "<|tool_call_end|>"
const FUNCTION_END = "</function>"

/**
 * After a Python string's closing quote: the next argument, the call's end,
 * or the block's (tool-calls.ts's BLOCK_VALUE_END, without the text's end,
 * which only the reply's end can tell).
 */
const STRING_END = /\s*(?:,\s*[A-Za-z_]\w*\s*=|,?\s*\)|(?:\]\s*)?<\|tool_call_end\|>)/y
/** What may still become the next argument or the call's end, to the text's end. */
const STRING_END_START = /\s*(?:,\s*(?:[A-Za-z_]\w*\s*)?)?$/y
/** What may come before the block's end marker after a string. */
const BEFORE_MARKER = /\s*(?:\]\s*)?/y

type State =
  | { at: "out" }
  | { at: "block"; functions: number }
  | { at: "function" }
  | { at: "parameter"; key: string; mode: "string" | "json" | "whole"; start: number; sent: number }
  | { at: "value"; bracket: boolean; sent: number }
  | { at: "list" }
  | { at: "arguments" }
  | { at: "string"; quote: string; sent: number }
  | { at: "between" }
  | { at: "after" }
  | { at: "done" }

/** The string's JSON escaping, without its quotes. */
const escaped = (text: string) => JSON.stringify(text).slice(1, -1)

/** Where the longest end of `text` (from `from`) that could start one of `needles` begins. */
function heldText(text: string, from: number, needles: ReadonlyArray<string>) {
  if (!needles.length) return text.length
  const longest = Math.max(...needles.map((n) => n.length))
  for (let n = Math.min(text.length - from, longest - 1); n > 0; n--) {
    const end = text.slice(text.length - n)
    if (needles.some((needle) => needle.startsWith(end))) return text.length - n
  }
  return text.length
}

/** One less where `end` would split a surrogate pair (its halves escape apart). */
const whole = (text: string, end: number) => (end > 0 && /[\uD800-\uDBFF]/.test(text[end - 1] ?? "") ? end - 1 : end)

export function createToolCallStreamer(options: {
  tools: ReadonlyArray<ChatTool>
  /** Off: only the first call goes out, as only it is kept. */
  parallel: boolean
  newId: () => string
  /**
   * The XML format: `<tool_call>` and `</tool_call>` are tags only as special
   * tokens' text (push's `tags`), as llama.cpp master's qwen3-coder parser
   * matches them (p.token). Off (LFM2), every one written is.
   */
  tokenTags?: boolean
}) {
  const calls: Array<StreamedCall> = []
  /** Where special tokens' text starts, counted from the markup's start; and how much of it `m` has dropped. */
  const tagAt = new Set<number>()
  let base = 0
  const isTag = (at: number) => !options.tokenTags || tagAt.has(base + at)
  const XML_TAGS = [XML_START, XML_END]
  /** The first of `needles` from `from` (an XML tag only where it's one). */
  const first = (text: string, from: number, needles: ReadonlyArray<string>) => firstOf(text, from, needles, isTag)
  /** Where text that may still become one of `needles` starts (an XML tag only where a special token's text does). */
  const held = (text: string, from: number, needles: ReadonlyArray<string>) => {
    if (!options.tokenTags) return heldText(text, from, needles)
    let at = heldText(text, from, needles.filter((n) => !XML_TAGS.includes(n)))
    for (let i = from; i < at; i++) if (isTag(i) && needles.some((n) => XML_TAGS.includes(n) && n.length > text.length - i && n.startsWith(text.slice(i)))) at = i
    return at
  }
  let state: State = { at: "out" }
  /** The markup not yet read (only what may still be needed is kept, so each piece is read once). */
  let m = ""
  /** Where in `m` reading continues. */
  let pos = 0
  /** A value that isn't a string, as far as it's been read (it goes out whole). */
  let valueParts: Array<string> = []
  let out: Array<ChatCompletionChunkToolCall> = []
  /** A value that goes out as written (see header): its text so far, and the JSON of it that went out. */
  let raw = ""
  let rawSent = ""
  let rawLost = false
  /** The value's JSON as its text is written (see createPartialJson), and the end of what went out that may still change. */
  let partial = createPartialJson()
  let rawRest = ""
  /** Where an LFM2 value's text stands: inside a quote, after a backslash, how deep in brackets. */
  let quote: string | null = null
  let escape = false
  let depth = 0
  const startRaw = () => {
    raw = rawSent = rawRest = ""
    rawLost = false
    partial = createPartialJson()
    quote = null
    escape = false
    depth = 0
  }
  /** Sends what more of the value's JSON `json` (all of it so far) adds to what went out. */
  const sendRaw = (json: string) => {
    if (rawLost) return
    if (!json.startsWith(rawSent)) {
      // (Text a later character reads otherwise: the end sends the value as it reads it, see createReplyReader.)
      rawLost = true
      return
    }
    send(json.slice(rawSent.length))
    rawSent = json
  }
  /**
   * Adds `text` to the value and sends what its JSON so far adds (an escape
   * not yet whole and trailing spaces held back, outside an LFM2 quote), as
   * sendRaw would send it, reading only the new text.
   */
  const addRaw = (text: string) => {
    raw += text
    if (rawLost) return
    partial.add(text)
    const read = partial.read(quote === null)
    // (What went out is the value's JSON for good, then `rawRest`.)
    const more = read && read.added + read.rest
    if (more === null || !more.startsWith(rawRest)) {
      rawLost = true
      return
    }
    send(more.slice(rawRest.length))
    rawSent += more.slice(rawRest.length)
    rawRest = (read as { rest: string }).rest
  }

  const send = (text: string) => {
    const call = calls[calls.length - 1]
    if (!call || !text) return
    call.arguments += text
    out.push({ index: calls.length - 1, function: { arguments: text } })
  }
  const open = (name: string) => {
    if (!options.parallel && calls.length) {
      state = { at: "done" }
      return false
    }
    const call = { id: options.newId(), name, arguments: "{", closed: false }
    calls.push(call)
    out.push({ index: calls.length - 1, id: call.id, type: "function", function: { name, arguments: "{" } })
    return true
  }
  const close = () => {
    send("}")
    const call = calls[calls.length - 1]
    if (call) call.closed = true
  }
  /** The text before this call's arguments: a comma after the first. */
  const comma = () => ((calls[calls.length - 1]?.arguments.length ?? 0) > 1 ? "," : "")
  /** The types the open call's parameter `key` is read by (see readXmlValue). */
  const typesOf = (key: string) => {
    const offered = options.tools.find((t) => t.function.name === calls[calls.length - 1]?.name)
    return xmlValueTypes(offered && toolSchema(offered), key)
  }
  /** One step of reading `m`; false when it needs more text. */
  const step = (): boolean => {
    switch (state.at) {
      case "out": {
        const found = first(m, pos, [XML_START, PY_START])
        if (!found) {
          pos = held(m, pos, [XML_START, PY_START])
          return false
        }
        pos = found.at + found.needle.length
        state = found.needle === XML_START ? { at: "block", functions: 0 } : { at: "list" }
        return true
      }

      // LFM3's XML.
      case "block": {
        if (state.functions === 0) {
          // A block that opens with `{` is a JSON call (see parseToolCalls): it goes out whole at the end.
          let at = pos
          while (at < m.length && /\s/.test(m[at] as string)) at++
          if (at === m.length) {
            pos = at
            return false
          }
          if (m[at] === "{") {
            state = { at: "done" }
            return false
          }
        }
        const found = first(m, pos, ["<function=", XML_END])
        if (!found) {
          pos = held(m, pos, ["<function=", XML_END])
          return false
        }
        if (found.needle === XML_END) {
          // A block that isn't XML (JSON, a Python-style call) is read apart: the stream ends.
          state = state.functions ? { at: "out" } : { at: "done" }
          pos = found.at + XML_END.length
          return state.at === "out"
        }
        const tag = /^<function=([^>\n]+)>/.exec(m.slice(found.at))
        if (!tag) {
          if (/^<function=[^>\n]*$/.test(m.slice(found.at))) return false
          pos = found.at + 1
          return true
        }
        state.functions++
        pos = found.at + tag[0].length
        if (!open(tag[1].trim())) return false
        state = { at: "function" }
        return true
      }
      case "function": {
        const found = first(m, pos, ["<parameter=", FUNCTION_END, XML_END])
        if (!found) {
          pos = held(m, pos, ["<parameter=", FUNCTION_END, XML_END])
          return false
        }
        if (found.needle !== "<parameter=") {
          close()
          pos = found.at + found.needle.length
          if (!options.parallel) state = { at: "done" }
          else state = found.needle === XML_END ? { at: "out" } : { at: "block", functions: 1 }
          return state.at !== "done"
        }
        const tag = /^<parameter=([^>\n]+)>/.exec(m.slice(found.at))
        if (!tag) {
          if (/^<parameter=[^>\n]*$/.test(m.slice(found.at))) return false
          pos = found.at + 1
          return true
        }
        const after = found.at + tag[0].length
        // The value starts after one newline, if there is one.
        if (after >= m.length) return false
        const key = tag[1].trim()
        // A string goes out as it's written, and JSON as its text is; a value that may be either once whole (see readXmlValue).
        const types = typesOf(key)
        const mode = !types.has("string") ? "json" : types.size === 1 ? "string" : "whole"
        const start = mode !== "whole" && m[after] === "\n" ? after + 1 : after
        if (mode === "string") send(`${comma()}${JSON.stringify(key)}:"`)
        if (mode === "json") {
          send(`${comma()}${JSON.stringify(key)}:`)
          startRaw()
        }
        state = { at: "parameter", key, mode, start, sent: start }
        pos = start
        return true
      }
      case "parameter": {
        // The value runs to its `\n</parameter>\n`: it may hold any other tag (see parseToolCalls).
        const found = first(m, pos, [PARAMETER_CLOSE])
        if (found) {
          const text = valueParts.join("") + m.slice(state.start, found.at)
          valueParts = []
          if (state.mode === "string") send(`${escaped(text.slice(state.sent - state.start))}"`)
          else if (state.mode === "json") {
            raw += m.slice(state.sent, found.at)
            // (Its JSON as the end reads it: the text as written, where it's JSON.)
            sendRaw(readXmlValue(`\n${raw}`, typesOf(state.key)).json)
          } else send(`${comma()}${JSON.stringify(state.key)}:${readXmlValue(text, typesOf(state.key)).json}`)
          pos = found.at + PARAMETER_CLOSE.length
          state = { at: "function" }
          return true
        }
        if (state.mode !== "whole") {
          const end = whole(m, held(m, state.sent, [PARAMETER_CLOSE]))
          if (end > state.sent) {
            if (state.mode === "string") send(escaped(m.slice(state.sent, end)))
            else addRaw(m.slice(state.sent, end))
            state.sent = end
          }
        }
        pos = Math.max(state.start, m.length - PARAMETER_CLOSE.length)
        return false
      }

      // LFM2's Python style.
      case "list": {
        // The block ends at its end marker outside a call's values (parseToolCalls).
        const name = /([A-Za-z_][\w.-]*)\(/g
        name.lastIndex = pos
        const found = name.exec(m)
        const marker = m.indexOf(PY_END, pos)
        if (marker >= 0 && (!found || found.index > marker)) {
          pos = marker + PY_END.length
          state = { at: "out" }
          return true
        }
        if (!found) {
          // The end marker, or a name, may still be being written at the end.
          let start = m.length
          while (start > pos && /[\w.-]/.test(m[start - 1] as string)) start--
          pos = Math.min(start, held(m, pos, [PY_END]))
          return false
        }
        pos = found.index + found[0].length
        if (!open(found[1] as string)) return false
        state = { at: "arguments" }
        return true
      }
      case "arguments": {
        const rest = m.slice(pos)
        const key = /^\s*([A-Za-z_]\w*)\s*=\s*/.exec(rest)
        if (!key) {
          // What can still become a key.
          if (/^\s*(?:[A-Za-z_]\w*\s*)?$/.test(rest)) return false
          // No argument here: the call ends.
          close()
          state = { at: "after" }
          return true
        }
        // The value's first character is still to come.
        if (key[0].length === rest.length) return false
        const at = pos + key[0].length
        const c = m[at]
        if (c === '"' || c === "'") {
          send(`${comma()}${JSON.stringify(key[1])}:"`)
          pos = at + 1
          state = { at: "string", quote: c, sent: at + 1 }
          return true
        }
        // Any other value goes out as it's written (see the header).
        send(`${comma()}${JSON.stringify(key[1])}:`)
        startRaw()
        pos = at
        state = { at: "value", bracket: c === "[" || c === "{", sent: at }
        return true
      }
      case "value": {
        // A list or a dict ends at its closing bracket, outside its strings; any other value at a comma, the
        // call's `)` or the block's end marker (see parseToolCalls).
        let i = state.sent
        let end = -1
        for (; i < m.length; i++) {
          const c = m[i] as string
          if (state.bracket) {
            if (escape) escape = false
            else if (quote !== null) {
              if (c === "\\") escape = true
              else if (c === quote) quote = null
            } else if (c === '"' || c === "'") quote = c
            else if (c === "[" || c === "{") depth++
            else if ((c === "]" || c === "}") && --depth === 0) {
              end = i + 1
              break
            }
          } else if (c === "," || c === ")" || m.startsWith(PY_END, i)) {
            end = i
            break
          }
        }
        if (end < 0) {
          // A bare value (a number, True…) goes out once it ends: what it reads as is known then.
          const upTo = state.bracket ? m.length : held(m, state.sent, [PY_END])
          if (state.bracket) addRaw(m.slice(state.sent, upTo))
          else raw += m.slice(state.sent, upTo)
          state.sent = upTo
          return false
        }
        raw += m.slice(state.sent, end)
        // (Its JSON as the end reads it, see pythonArgument.)
        quote = null
        sendRaw(pythonArgument(raw).json)
        pos = end
        state = { at: "between" }
        return true
      }
      case "string": {
        let text = ""
        let i = state.sent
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
              text += String.fromCharCode(parseInt(hex, 16))
              last = at
              i += 6
              continue
            }
            // `\u` and the start of four hex digits may still be one character.
            if (e === "u" && i + 2 + hex.length === m.length && /^[0-9a-fA-F]{0,3}$/.test(hex)) break
            text += e === "n" ? "\n" : e === "t" ? "\t" : e === "r" ? "\r" : e
            last = at
            i += 2
            continue
          }
          if (c === state.quote) {
            // The quote closes the string when what follows can come after one (tool-calls.ts's stringEnd).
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
          text += c
          last = at
          i++
        }
        if (!closed && /[\uD800-\uDBFF]$/.test(text)) {
          text = text.slice(0, -1)
          i = last
        }
        send(escaped(text))
        state.sent = i
        if (!closed) return false
        send('"')
        pos = i + 1
        state = { at: "between" }
        return true
      }
      case "between": {
        // After a value: a comma and the next argument, or the call's end.
        const rest = m.slice(pos)
        const separator = /^\s*,/.exec(rest)
        if (separator) {
          pos += separator[0].length
          state = { at: "arguments" }
          return true
        }
        if (/^\s*$/.test(rest)) return false
        close()
        state = { at: "after" }
        return true
      }
      case "after": {
        // The next call starts after this one's closing parenthesis, unless its block ends first.
        const paren = m.indexOf(")", pos)
        const marker = m.indexOf(PY_END, pos)
        if (marker >= 0 && (paren < 0 || marker < paren)) {
          pos = marker + PY_END.length
          state = { at: "out" }
          return true
        }
        if (paren < 0) {
          pos = held(m, pos, [PY_END])
          return false
        }
        pos = paren + 1
        if (!options.parallel) {
          state = { at: "done" }
          return false
        }
        state = { at: "list" }
        return true
      }
      case "done":
        return false
    }
  }

  return {
    /** The call markup so far (from its first marker): the deltas it adds. */
    push(piece: string, tags: ReadonlyArray<number> = []): Array<ChatCompletionChunkToolCall> {
      out = []
      for (const t of tags) tagAt.add(base + m.length + t)
      m += piece
      while (step());
      // Drop what's been read: reading resumes at `pos` (a string or a value from what went out of it).
      if (state.at === "parameter" && state.mode === "whole" && pos > state.start) {
        valueParts.push(m.slice(state.start, pos))
        state.start = pos
      }
      // A value's text before what went out of it isn't needed again.
      if (state.at === "parameter" && state.mode !== "whole") state.start = state.sent
      if (state.at === "string" || state.at === "value") pos = state.sent
      const keep = state.at === "parameter" ? Math.min(pos, state.start) : pos
      if (keep > 0) {
        base += keep
        m = m.slice(keep)
        pos -= keep
        if ("start" in state) state.start -= keep
        if ("sent" in state) state.sent -= keep
      }
      return out
    },
    /** The calls as they've gone out. */
    calls: calls as ReadonlyArray<StreamedCall>
  }
}
