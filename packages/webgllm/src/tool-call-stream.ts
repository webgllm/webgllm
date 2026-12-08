/**
 * Tool calls' arguments as the model writes them: OpenAI's streamed
 * `tool_calls` deltas, read from the call markup while it's still coming
 * (see tool-calls.ts for the formats), so an app can show a call's input as
 * it's generated.
 *
 * A call goes out (its id and name, and `{`) once its name is written; then
 * its arguments' JSON piece by piece, as parseToolCalls will read them: a
 * value that is a string (a parameter that may be one, in LFM3's XML; a
 * quoted value, in LFM2's Python style) as each character is written, any
 * other value whole once it ends. What it can't yet be sure of it holds back
 * (a possible closing tag, an escape not yet whole); what it can't read
 * ahead of the whole reply (a list or a dict, in LFM2's calls) ends the
 * stream there. Everything sent is the start of the call's arguments as the
 * reply's end reads them, and the rest goes out then (see createReplyReader).
 */
import type { ChatCompletionChunkToolCall } from "./openai.js"
import type { ChatTool } from "./tokenizer.js"
import { firstOf as first, parseValue, parseXmlValue } from "./tool-calls.js"
import { mayBeString, toolSchema } from "./tool-schemas.js"

/** A call as it has gone out so far. `closed`: all its arguments have. */
export type StreamedCall = { id: string; name: string; arguments: string; closed: boolean }

const XML_START = "<tool_call>"
const XML_END = "</tool_call>"
const PY_START = "<|tool_call_start|>"
const PY_END = "<|tool_call_end|>"
const FUNCTION_END = "</function>"
const PARAMETER_END = "</parameter>"

/** After a Python string's closing quote: the next argument, or the call's end (tool-calls.ts's VALUE_END, without the text's end). */
const VALUE_END = /^\s*(?:,\s*[A-Za-z_]\w*\s*=|,?\s*\))/
/** What may still become VALUE_END. */
const VALUE_END_START = /^\s*(?:,\s*(?:[A-Za-z_]\w*\s*)?)?$/

type State =
  | { at: "out" }
  | { at: "block"; functions: number }
  | { at: "function" }
  | { at: "parameter"; key: string; string: boolean; start: number; sent: number }
  | { at: "list"; end: number }
  | { at: "arguments"; end: number }
  | { at: "string"; end: number; quote: string; sent: number }
  | { at: "between"; end: number }
  | { at: "after"; end: number }
  | { at: "done" }

/** The string's JSON escaping, without its quotes. */
const escaped = (text: string) => JSON.stringify(text).slice(1, -1)

/** Where the longest end of `text` (from `from`) that could start one of `needles` begins. */
function held(text: string, from: number, needles: ReadonlyArray<string>) {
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
}) {
  const calls: Array<StreamedCall> = []
  let state: State = { at: "out" }
  /** The markup not yet read (only what may still be needed is kept, so each piece is read once). */
  let m = ""
  /** Where in `m` reading continues. */
  let pos = 0
  /** A value that isn't a string, as far as it's been read (it goes out whole). */
  let valueParts: Array<string> = []
  let out: Array<ChatCompletionChunkToolCall> = []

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
  const isString = (key: string) => {
    const offered = options.tools.find((t) => t.function.name === calls[calls.length - 1]?.name)
    if (!offered) return false
    const tool = toolSchema(offered)
    const declared = tool.properties.find(([name]) => name === key)
    return declared !== undefined && mayBeString(tool, declared[1])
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
        state = found.needle === XML_START ? { at: "block", functions: 0 } : { at: "list", end: -1 }
        return true
      }

      // LFM3's XML.
      case "block": {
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
        const start = m[after] === "\n" ? after + 1 : after
        const string = isString(key)
        if (string) send(`${comma()}${JSON.stringify(key)}:"`)
        state = { at: "parameter", key, string, start, sent: start }
        pos = start
        return true
      }
      case "parameter": {
        // The value runs to its closing tag: it may hold any other (see parseToolCalls).
        const found = first(m, pos, [PARAMETER_END])
        if (found) {
          // One newline before the closing tag isn't the value's.
          const raw = valueParts.join("") + m.slice(state.start, found.at)
          valueParts = []
          const value = raw.endsWith("\n") ? raw.slice(0, -1) : raw
          if (state.string) send(`${escaped(value.slice(state.sent - state.start))}"`)
          else send(`${comma()}${JSON.stringify(state.key)}:${JSON.stringify(parseXmlValue(value))}`)
          pos = found.at + PARAMETER_END.length
          state = { at: "function" }
          return true
        }
        if (state.string) {
          const end = whole(m, held(m, state.sent, [`\n${PARAMETER_END}`, PARAMETER_END]))
          if (end > state.sent) {
            send(escaped(m.slice(state.sent, end)))
            state.sent = end
          }
        }
        pos = Math.max(state.start, m.length - `\n${PARAMETER_END}`.length)
        return false
      }

      // LFM2's Python style.
      case "list": {
        if (state.end < 0) state.end = m.indexOf(PY_END, pos)
        const limit = state.end < 0 ? m.length : state.end
        const name = /([A-Za-z_][\w.-]*)\(/g
        name.lastIndex = pos
        const match = name.exec(m)
        const found = match && match.index + match[0].length <= limit ? match : null
        if (!found) {
          if (state.end < 0) {
            // A name may still be being written at the end.
            let start = m.length
            while (start > pos && /[\w.-]/.test(m[start - 1] as string)) start--
            pos = start
            return false
          }
          pos = state.end + PY_END.length
          state = { at: "out" }
          return true
        }
        pos = found.index + found[0].length
        if (!open(found[1])) return false
        state = { at: "arguments", end: state.end }
        return true
      }
      case "arguments": {
        if (state.end < 0) state.end = m.indexOf(PY_END, pos)
        const body = state.end < 0 ? m : m.slice(0, state.end)
        const rest = body.slice(pos)
        const key = /^\s*([A-Za-z_]\w*)\s*=\s*/.exec(rest)
        if (!key) {
          // What can still become a key.
          if (state.end < 0 && /^\s*(?:[A-Za-z_]\w*\s*)?$/.test(rest)) return false
          // No argument here: the call ends.
          close()
          state = { at: "after", end: state.end }
          return true
        }
        if (key[0].length === rest.length) {
          // The value's first character is still to come (none at all is a call the end reads).
          if (state.end >= 0) state = { at: "done" }
          return false
        }
        const at = pos + key[0].length
        const c = body[at]
        if (c === '"' || c === "'") {
          send(`${comma()}${JSON.stringify(key[1])}:"`)
          pos = at + 1
          state = { at: "string", end: state.end, quote: c, sent: at + 1 }
          return true
        }
        if (c === "[" || c === "{") {
          // Where a list or a dict ends depends on the whole reply's quotes: it goes out at the end.
          state = { at: "done" }
          return false
        }
        const bare = /^[^,)]*/.exec(body.slice(at))?.[0] ?? ""
        if (at + bare.length >= body.length && state.end < 0) return false
        send(`${comma()}${JSON.stringify(key[1])}:${JSON.stringify(parseValue(bare))}`)
        pos = at + bare.length
        state = { at: "between", end: state.end }
        return true
      }
      case "string": {
        if (state.end < 0) state.end = m.indexOf(PY_END, state.sent)
        const body = state.end < 0 ? m : m.slice(0, state.end)
        let text = ""
        let i = state.sent
        // Where the last character read starts: a high surrogate waits there for its pair.
        let last = i
        let at = i
        let closed = false
        while (i < body.length) {
          const c = body[i] as string
          at = i
          if (c === "\\") {
            const e = body[i + 1]
            if (e === undefined) break
            const hex = body.slice(i + 2, i + 6)
            if (e === "u" && /^[0-9a-fA-F]{4}$/.test(hex)) {
              text += String.fromCharCode(parseInt(hex, 16))
              last = at
              i += 6
              continue
            }
            // `\u` and the start of four hex digits may still be one character.
            if (e === "u" && state.end < 0 && i + 2 + hex.length === body.length && /^[0-9a-fA-F]{0,3}$/.test(hex)) break
            text += e === "n" ? "\n" : e === "t" ? "\t" : e === "r" ? "\r" : e
            last = at
            i += 2
            continue
          }
          if (c === state.quote) {
            const after = body.slice(i + 1)
            // The quote closes the string when what follows can come after one (tool-calls.ts's stringEnd).
            if (VALUE_END.test(after) || (state.end >= 0 && /^\s*$/.test(after))) {
              closed = true
              break
            }
            if (state.end < 0 && (VALUE_END_START.test(after) || PY_END.startsWith(after.trimStart()))) break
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
        state = { at: "between", end: state.end }
        return true
      }
      case "between": {
        // After a value: a comma and the next argument, or the call's end.
        if (state.end < 0) state.end = m.indexOf(PY_END, pos)
        const rest = (state.end < 0 ? m : m.slice(0, state.end)).slice(pos)
        const separator = /^\s*,/.exec(rest)
        if (separator) {
          pos += separator[0].length
          state = { at: "arguments", end: state.end }
          return true
        }
        if (/^\s*$/.test(rest) && state.end < 0) return false
        close()
        state = { at: "after", end: state.end }
        return true
      }
      case "after": {
        // The next call starts after this one's closing parenthesis.
        if (state.end < 0) state.end = m.indexOf(PY_END, pos)
        const body = state.end < 0 ? m : m.slice(0, state.end)
        const paren = body.indexOf(")", pos)
        if (paren < 0) {
          if (state.end < 0) return false
          pos = state.end
        } else pos = paren + 1
        if (!options.parallel) {
          state = { at: "done" }
          return false
        }
        state = { at: "list", end: state.end }
        return true
      }
      case "done":
        return false
    }
  }

  return {
    /** The call markup so far (from its first marker): the deltas it adds. */
    push(piece: string): Array<ChatCompletionChunkToolCall> {
      out = []
      m += piece
      while (step());
      // Drop what's been read: reading resumes at `pos` (a string from what went out of it).
      if (state.at === "parameter" && !state.string && pos > state.start) {
        valueParts.push(m.slice(state.start, pos))
        state.start = pos
      }
      // A string's text before what went out of it isn't needed again.
      if (state.at === "parameter" && state.string) state.start = state.sent
      if (state.at === "string") pos = state.sent
      const keep = state.at === "parameter" ? Math.min(pos, state.start) : pos
      if (keep > 0) {
        m = m.slice(keep)
        pos -= keep
        if ("start" in state) state.start -= keep
        if ("sent" in state) state.sent -= keep
        if ("end" in state && state.end >= 0) state.end -= keep
      }
      return out
    },
    /** The calls as they've gone out. */
    calls: calls as ReadonlyArray<StreamedCall>
  }
}
