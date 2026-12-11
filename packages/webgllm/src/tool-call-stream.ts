/**
 * Tool calls' arguments as the model writes them: OpenAI's streamed
 * `tool_calls` deltas, read from the call markup while it's still coming
 * (see tool-calls.ts for the formats), so an app can show a call's input as
 * it's generated.
 *
 * A call goes out (its id and name, and `{`) once its name is written (an
 * LFM2 call once its `(` is); then its arguments' JSON piece by piece, as
 * parseToolCalls will read them and as llama.cpp master streams them
 * (common/chat-peg-parser.cpp's mapper). In LFM3's XML: a parameter that
 * may only be a string as each character is written; one that can't be a
 * string as its text is written, quotes normalized
 * (normalize_quotes_to_json); one that may be either whole once it ends
 * (only then is it known what it reads as). In LFM2's Python style every
 * value as its text is written, quotes normalized, as createLfm2Reader
 * reads the block. What it can't yet be sure of it holds back (a possible
 * closing tag, an escape not yet whole, trailing spaces). Everything sent
 * is the start of the call's arguments as the reply's end reads them, and
 * the rest goes out then (see createReplyReader); a reply master's parser
 * rejects keeps what went out, as master streams it before its error.
 */
import type { ChatCompletionChunkToolCall } from "./openai.js"
import type { ChatTool } from "./tokenizer.js"
import { createLfm2Reader, createPartialJson, firstOf, heldText, PARAMETER_CLOSE, readXmlValue, xmlValueTypes } from "./tool-calls.js"
import { toolSchema } from "./tool-schemas.js"

/** A call as it has gone out so far. `closed`: all its arguments have. */
export type StreamedCall = { id: string; name: string; arguments: string; closed: boolean }

const XML_START = "<tool_call>"
const XML_END = "</tool_call>"
const PY_START = "<|tool_call_start|>"
const FUNCTION_END = "</function>"

type State =
  | { at: "out" }
  | { at: "block"; functions: number }
  | { at: "function" }
  | { at: "parameter"; key: string; mode: "string" | "json" | "whole"; start: number; sent: number }
  | { at: "lfm2"; reader: ReturnType<typeof createLfm2Reader>; first: number }
  | { at: "done" }

/** The string's JSON escaping, without its quotes. */
const escaped = (text: string) => JSON.stringify(text).slice(1, -1)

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
  const startRaw = () => {
    raw = rawSent = rawRest = ""
    rawLost = false
    partial = createPartialJson()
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
   * not yet whole and trailing spaces held back), as
   * sendRaw would send it, reading only the new text.
   */
  const addRaw = (text: string) => {
    raw += text
    if (rawLost) return
    partial.add(text)
    const read = partial.read(true)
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
  /** Reads LFM2 markup into the block's calls: what goes out of them, as the reader writes it. */
  const lfm2 = (text: string) => {
    if (state.at !== "lfm2") return
    const first = state.first
    for (const delta of state.reader.push(text)) {
      if (delta.open) {
        if (!open((state.reader.calls[delta.call] as { name: string }).name)) return
      } else if (delta.closed) {
        const call = calls[first + delta.call]
        if (call) call.closed = true
      } else if (calls.length === first + delta.call + 1) send(delta.text as string)
    }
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
        if (found.needle === XML_START) state = { at: "block", functions: 0 }
        else {
          // LFM2's block is read as llama.cpp master reads it, and is the reply's end (see createLfm2Reader).
          state = { at: "lfm2", reader: createLfm2Reader(options.tools, options.parallel), first: calls.length }
          lfm2(m.slice(pos))
          pos = m.length
        }
        return state.at === "block"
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

      case "lfm2":
      case "done":
        return false
    }
  }

  return {
    /** The call markup so far (from its first marker): the deltas it adds. */
    push(piece: string, tags: ReadonlyArray<number> = []): Array<ChatCompletionChunkToolCall> {
      out = []
      if (state.at === "lfm2") {
        lfm2(piece)
        return out
      }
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
