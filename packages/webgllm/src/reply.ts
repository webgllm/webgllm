/**
 * Reading Liquid AI models' replies as they stream: thinking
 * (`<think>…</think>`, in LFM2 and LFM3 alike) and the answer. Tool calls
 * are read in tool-calls.ts.
 */

import type { ToolFormat } from "./tool-calls.js"

export const THINK_OPEN = "<think>"
export const THINK_CLOSE = "</think>"

/** Length of the longest end of `text` that could be the start of `tag`. */
function partialTag(text: string, tag: string) {
  for (let n = Math.min(tag.length - 1, text.length); n > 0; n--) {
    if (tag.startsWith(text.slice(-n))) return n
  }
  return 0
}

const utf8 = new TextEncoder()
const CLOSE_BYTES = utf8.encode(THINK_CLOSE)
const OPEN_BYTES = utf8.encode(THINK_OPEN)

/** Where `needle` first starts in `bytes`, or -1. */
function indexOfBytes(bytes: Uint8Array, needle: Uint8Array) {
  outer: for (let i = 0; i + needle.length <= bytes.length; i++) {
    for (let j = 0; j < needle.length; j++) if (bytes[i + j] !== needle[j]) continue outer
    return i
  }
  return -1
}

/** Length of the longest end of `bytes` that could be the start of `needle`. */
const blank = (b: number) => b === 0x20 || b === 0x0a || b === 0x09 || b === 0x0d
/** By vocabulary: the tokens with a `>` (the only ones that can end a close) and their bytes, and the answers by `held`. */
const closingRefused = new WeakMap<object, { candidates: Array<[number, Uint8Array]>; refused: Array<Array<number>> }>()

/**
 * The tokens that, after a thought whose end holds the first `held` bytes of
 * a `</think>` written as text, would close it and go on with more than
 * whitespace: answer text in the token that ends the thought (LFM3's `>.`
 * after `</think`). The vocabulary (`key`) is read once, for its tokens
 * with a `>`; each `held` checks only those.
 */
export function closesWithText(key: object, size: number, bytesOf: (id: number) => Uint8Array | undefined, held: number): Array<number> {
  let known = closingRefused.get(key)
  if (!known) {
    const candidates: Array<[number, Uint8Array]> = []
    for (let id = 0; id < size; id++) {
      const b = bytesOf(id)
      // (The close ends inside the token, at its `>`: a token without one can't.)
      if (b?.includes(0x3e)) candidates.push([id, b])
    }
    closingRefused.set(key, (known = { candidates, refused: [] }))
  }
  const found = known.refused[held]
  if (found) return found
  const refused: Array<number> = []
  for (const [id, b] of known.candidates) {
    // The held start of the close, then the token: where the close ends, if it does.
    const all = new Uint8Array(held + b.length)
    all.set(CLOSE_BYTES.subarray(0, held))
    all.set(b, held)
    const close = indexOfBytes(all, CLOSE_BYTES)
    if (close >= 0 && !all.subarray(close + CLOSE_BYTES.length).every(blank)) refused.push(id)
  }
  return (known.refused[held] = refused)
}

/** By vocabulary: the tokens with a `>` (the only ones that can end an open) and their bytes, and the answers by `held`. */
const openingRefused = new WeakMap<object, { candidates: Array<[number, Uint8Array]>; refused: Array<Array<number>>; trailing: Array<Array<number>> }>()

/**
 * The tokens that, after a reply whose text so far is the first `held`
 * bytes of a `<think>` written as text, would complete it: what LFM2's
 * reply reader opens a thought at (see createThinkingTracker's `opening`).
 * With `trailing`, only those with bytes after the tag: a thought's text in
 * the token that opens it. The vocabulary (`key`) is read once, for its
 * tokens with a `>`.
 */
export function opensWithText(key: object, size: number, bytesOf: (id: number) => Uint8Array | undefined, held: number, trailing = false): Array<number> {
  let known = openingRefused.get(key)
  if (!known) {
    const candidates: Array<[number, Uint8Array]> = []
    for (let id = 0; id < size; id++) {
      const b = bytesOf(id)
      if (b?.includes(0x3e)) candidates.push([id, b])
    }
    openingRefused.set(key, (known = { candidates, refused: [], trailing: [] }))
  }
  const answers = trailing ? known.trailing : known.refused
  const found = answers[held]
  if (found) return found
  const rest = OPEN_BYTES.subarray(held)
  const refused: Array<number> = []
  for (const [id, b] of known.candidates) if (b.length >= rest.length + (trailing ? 1 : 0) && rest.every((c, j) => b[j] === c)) refused.push(id)
  return (answers[held] = refused)
}

function partialBytes(bytes: Uint8Array, needle: Uint8Array) {
  for (let n = Math.min(needle.length - 1, bytes.length); n > 0; n--) {
    let match = true
    for (let j = 0; j < n; j++) if (bytes[bytes.length - n + j] !== needle[j]) { match = false; break }
    if (match) return n
  }
  return 0
}

/**
 * A piece of a reply. `tags`: where in `text` a special token's text starts
 * (the XML format's tags are those alone, see createThinkingSplitter).
 */
export type ReplyPiece = { kind: "thinking" | "answer"; text: string; tags?: Array<number> }

/** The XML format's tags (llama.cpp master's qwen3-coder parser matches each with p.token, by token id). */
export const XML_TAGS = [THINK_OPEN, THINK_CLOSE, "<tool_call>", "</tool_call>"] as const

/**
 * Tag offsets for text whose every XML tag is a special token's: every
 * place one is written. For text that didn't come with its tokens (tests,
 * text the caller wrote).
 */
export function tagsIn(text: string): Array<number> {
  const at: Array<number> = []
  for (let i = text.indexOf("<"); i >= 0; i = text.indexOf("<", i + 1)) if (XML_TAGS.some((tag) => text.startsWith(tag, i))) at.push(i)
  return at
}

/**
 * Whether a reply is inside a thought, token by token, and how many of its
 * tokens are the thought's text, as the splitter below reads it. A `<think>`
 * opens a thought only as the reply's first text; anywhere else it's text,
 * the answer's or the thought's. A `</think>` closes one. With `tags:
 * "token"` (the XML format) the tags are special tokens alone, passed to
 * observe as `special`; else (LFM2) they're read from the text, as written
 * in any tokens, and a token is the thought's when any of its text is.
 */
export function createThinkingTracker(o: { startsInThinking: boolean; tags?: "token"; callOpens?: string }) {
  let thinking = o.startsInThinking
  let canThink = !o.startsInThinking
  // The reply's text while a `<think>` still opens a thought.
  let lead = ""
  let counted = 0
  // Inside a thought, by bytes (each token's own, wherever the stream decoder
  // puts its text): the end that may be the start of a `</think>` written as
  // text, and the tokens that lie wholly in it, not yet counted. (A token may
  // be counted for its first bytes and still hold the start of the close,
  // like LFM3's " </".) The close is ASCII, which UTF-8 never splits or
  // hides, so it's found in the bytes where the reader finds it in the text.
  let tail = new Uint8Array(0)
  let heldTokens: Array<number> = []

  /** Takes in a thought's bytes, one token's (or what's after a tag written as text, as part of its token). */
  const thoughtBytes = (bytes: Uint8Array) => {
    const all = new Uint8Array(tail.length + bytes.length)
    all.set(tail)
    all.set(bytes, tail.length)
    const close = indexOfBytes(all, CLOSE_BYTES)
    // Bytes before the close (or before what may begin one) are the thought's;
    // each token with any of them is counted. Held tokens end the tail; this one ends `all`.
    const known = close >= 0 ? close : all.length - partialBytes(all, CLOSE_BYTES)
    const tokens = [...heldTokens, bytes.length]
    let at = tail.length - heldTokens.reduce((sum, n) => sum + n, 0)
    let i = 0
    for (; i < tokens.length && at < known; i++) {
      counted++
      at += tokens[i]
    }
    if (close >= 0) {
      thinking = false
      tail = new Uint8Array(0)
      heldTokens = []
      return
    }
    tail = all.slice(known)
    heldTokens = tokens.slice(i)
  }

  return {
    get thinking() {
      return thinking
    },
    /** Inside a thought, how many bytes of a `</think>` written as text its end holds (0 outside one). */
    get closing() {
      return thinking ? tail.length : 0
    },
    /**
     * While the reply's text can still open a thought written as text (LFM2's tags, not the XML format's tokens):
     * how many bytes of a `<think>` it holds (0 before any text); else null.
     */
    get opening() {
      return o.tags !== "token" && canThink ? lead.length : null
    },
    /** Inside a thought, its tokens wholly in the start of a `</think>` written as text, not yet counted (0 outside one). */
    get held() {
      return thinking ? heldTokens.length : 0
    },
    /** The thought's tokens so far (a reply that ends in a thought: all its text is). */
    get tokens() {
      return counted + (thinking ? heldTokens.length : 0)
    },
    /**
     * Takes in a token of the reply: its text as the reply reader gets it,
     * which says where a thought opens, and its own bytes, which say what of
     * the thought is whose (the text's, without them).
     */
    observe(text: string, bytes: Uint8Array = utf8.encode(text), special?: string) {
      if (o.tags === "token") {
        // The XML format: tags are special tokens alone, as llama.cpp master's qwen3-coder parser matches them
        // (p.token): a `<think>` token as the reply's first opens a thought, a `</think>` or `<tool_call>` token
        // ends it; the same characters in ordinary tokens are text.
        if (canThink) {
          if (!text) return
          canThink = false
          thinking = special === THINK_OPEN && text === THINK_OPEN
          return
        }
        if (!thinking) return
        if (special === THINK_CLOSE || (o.callOpens !== undefined && special === o.callOpens)) thinking = false
        else counted++
        return
      }
      if (canThink) {
        lead += text
        if (lead.startsWith(THINK_OPEN)) {
          thinking = true
          canThink = false
          // (Text after the tag in the same token is the thought's.)
          const rest = lead.slice(THINK_OPEN.length)
          if (rest) thoughtBytes(utf8.encode(rest))
        } else if (!THINK_OPEN.startsWith(lead)) canThink = false
        return
      }
      if (!thinking) return
      thoughtBytes(bytes)
    }
  }
}

/**
 * Splits a reply into thinking and answer while it streams, as llama.cpp
 * master's parser for the model's format reads them (a thought opens only
 * with `<think>` as the reply's very first text; past it, marker-shaped
 * text is the answer's, stray closes and empty blocks included):
 *
 * - The XML format (LFM3, Qwen3.5; common/parsers/qwen3-coder.cpp): its
 *   tags are special tokens, matched by token id (p.token), so the same
 *   characters written in ordinary tokens are text; `push` gets where in
 *   each piece a special token's text starts (`tags`). Whitespace after
 *   `<think>` and after the thought isn't text, nor is one newline before
 *   `</think>`; a thought ends at `</think>` or at a call's opening
 *   `<tool_call>`, which starts the answer. Nothing is trimmed at the end.
 * - LFM2 (common/parsers/lfm2.cpp): tags are matched as text (p.literal),
 *   in any tokens; thought and answer exactly as written, the thought
 *   ending at `</think>` alone. Tags split across pieces are held back
 *   until they're complete.
 *
 * In both, a thought of whitespace alone is none (common/chat-peg-parser.cpp).
 */
export function createThinkingSplitter(o: { format?: ToolFormat } = {}) {
  return (o.format ?? "lfm3") !== "lfm2" ? xmlSplitter() : textSplitter()
}

/** The XML format's splitter (see createThinkingSplitter). */
function xmlSplitter() {
  const CALL = "<tool_call>"
  let state: "start" | "thinking" | "answer" = "start"
  let buffer = ""
  /** Where special tokens' text starts in `buffer`. */
  let tags: Array<number> = []
  let thought = false
  let answered = false

  const drop = (n: number) => {
    buffer = buffer.slice(n)
    tags = tags.filter((t) => t >= n).map((t) => t - n)
  }
  const think = (text: string, pieces: Array<ReplyPiece>) => {
    if (!thought) text = text.trimStart()
    if (!text) return
    thought = true
    pieces.push({ kind: "thinking", text })
  }
  const answer = (pieces: Array<ReplyPiece>) => {
    let skip = 0
    if (!answered) while (skip < buffer.length && /\s/.test(buffer[skip] as string) && !tags.includes(skip)) skip++
    const text = buffer.slice(skip)
    const at = tags.filter((t) => t >= skip).map((t) => t - skip)
    buffer = ""
    tags = []
    if (!text) return
    answered = true
    pieces.push({ kind: "answer", text, ...(at.length && { tags: at }) })
  }
  /** The first special token in the buffer whose text is (or may still become) one of `of`. */
  const firstTag = (of: ReadonlyArray<string>) => {
    for (const t of tags) {
      const rest = buffer.slice(t)
      const tag = of.find((x) => rest.startsWith(x))
      if (tag) return { at: t, tag }
      if (of.some((x) => x.startsWith(rest))) return { at: t, tag: null }
    }
    return null
  }

  function push(text: string, at: ReadonlyArray<number> = []): Array<ReplyPiece> {
    tags.push(...at.map((t) => t + buffer.length))
    buffer += text
    const pieces: Array<ReplyPiece> = []
    for (;;) {
      if (state === "start") {
        if (!buffer) return pieces
        if (tags[0] === 0 && buffer.length < THINK_OPEN.length && THINK_OPEN.startsWith(buffer)) return pieces
        if (tags[0] === 0 && buffer.startsWith(THINK_OPEN)) {
          drop(THINK_OPEN.length)
          state = "thinking"
        } else state = "answer"
      } else if (state === "thinking") {
        const found = firstTag([THINK_CLOSE, CALL])
        if (!found || found.tag === null) {
          // (One newline that may come before a `</think>` waits: it isn't the thought's then.)
          let end = found ? found.at : buffer.length
          if (!found && buffer.endsWith("\n")) end--
          if (found && buffer[end - 1] === "\n") end--
          think(buffer.slice(0, end), pieces)
          drop(end)
          return pieces
        }
        if (found.tag === THINK_CLOSE) {
          const text = buffer.slice(0, found.at)
          think(text.endsWith("\n") ? text.slice(0, -1) : text, pieces)
          drop(found.at + THINK_CLOSE.length)
        } else {
          // (The call's marker stays: it starts the answer's call.)
          think(buffer.slice(0, found.at), pieces)
          drop(found.at)
        }
        state = "answer"
      } else {
        answer(pieces)
        return pieces
      }
    }
  }

  function flush(): Array<ReplyPiece> {
    const pieces: Array<ReplyPiece> = []
    if (state === "thinking") think(buffer, pieces)
    else if (buffer) answer(pieces)
    buffer = ""
    tags = []
    return pieces
  }

  return { push, flush }
}

/** LFM2's splitter: tags as text (see createThinkingSplitter). */
function textSplitter() {
  let state: "start" | "thinking" | "answer" = "start"
  let buffer = ""
  let thought = false
  // (A thought's whitespace, held until text shows it isn't all there is.)
  let blank = ""

  const think = (text: string, pieces: Array<ReplyPiece>) => {
    if (!thought) {
      blank += text
      if (!blank.trim()) return
      text = blank
      blank = ""
    }
    if (!text) return
    thought = true
    pieces.push({ kind: "thinking", text })
  }
  const answer = (text: string): Array<ReplyPiece> => (text ? [{ kind: "answer", text }] : [])

  function push(text: string, _tags?: ReadonlyArray<number>): Array<ReplyPiece> {
    buffer += text
    const pieces: Array<ReplyPiece> = []
    for (;;) {
      if (state === "start") {
        if (buffer.startsWith(THINK_OPEN)) {
          buffer = buffer.slice(THINK_OPEN.length)
          state = "thinking"
        } else if (THINK_OPEN.startsWith(buffer)) {
          return pieces
        } else {
          state = "answer"
        }
      } else if (state === "thinking") {
        const close = buffer.indexOf(THINK_CLOSE)
        if (close < 0) {
          const keep = partialTag(buffer, THINK_CLOSE)
          think(buffer.slice(0, buffer.length - keep), pieces)
          buffer = buffer.slice(buffer.length - keep)
          return pieces
        }
        think(buffer.slice(0, close), pieces)
        buffer = buffer.slice(close + THINK_CLOSE.length)
        state = "answer"
      } else {
        pieces.push(...answer(buffer))
        buffer = ""
        return pieces
      }
    }
  }

  function flush(): Array<ReplyPiece> {
    const rest = buffer
    buffer = ""
    if (state === "thinking") {
      const pieces: Array<ReplyPiece> = []
      think(rest, pieces)
      return pieces
    }
    return answer(rest)
  }

  return { push, flush }
}

/**
 * Splits thinking from the answer in a whole reply (see createThinkingSplitter).
 * `tags`: where special tokens' text starts in it (the XML format's tags
 * are those alone); left out, every XML tag written is one (see tagsIn).
 */
export function splitThinking(text: string, o: { format?: ToolFormat; tags?: ReadonlyArray<number> } = {}) {
  const splitter = createThinkingSplitter(o.format ? { format: o.format } : {})
  const pieces = [...splitter.push(text, o.tags ?? tagsIn(text)), ...splitter.flush()]
  const join = (kind: ReplyPiece["kind"]) => pieces.filter((p) => p.kind === kind).map((p) => p.text).join("")
  return { thinking: join("thinking"), answer: join("answer") }
}

/**
 * Where in a reply's text the tokens a decoded piece holds the bytes of are: the piece's text starts at `at`, and
 * `parts` are the tokens' places and byte counts, in order (tokens that decoded to nothing yet, a character's first
 * bytes, then the one that completed it). A token spans the characters any of its bytes are in; one of no bytes sits
 * where its place in the bytes is. Where the bytes don't add up to the text's (a decoder that changed them, as an
 * unfinished character's become "\uFFFD"), each with bytes spans the whole piece.
 */
export function placeTokens(text: string, at: number, parts: ReadonlyArray<{ place: { from: number; to: number }; bytes: number }>) {
  // Each character's first byte and its place in the text.
  const bytes: number[] = []
  const chars: number[] = []
  let b = 0
  let c = 0
  for (const ch of text) {
    bytes.push(b)
    chars.push(c)
    const cp = ch.codePointAt(0)!
    b += cp < 0x80 ? 1 : cp < 0x800 ? 2 : cp < 0x10000 ? 3 : 4
    c += ch.length
  }
  chars.push(c)
  if (parts.reduce((n, p) => n + p.bytes, 0) !== b) {
    for (const { place, bytes: n } of parts) Object.assign(place, { from: at, to: n === 0 ? at : at + text.length })
    return
  }
  /** The character a byte is in (the text's end past it). */
  const charOf = (byte: number) => {
    if (byte >= b) return bytes.length
    let k = bytes.length - 1
    while (bytes[k]! > byte) k--
    return k
  }
  let off = 0
  for (const { place, bytes: n } of parts) {
    const first = charOf(off)
    place.from = at + chars[first]!
    place.to = n === 0 ? place.from : at + chars[charOf(off + n - 1) + 1]!
    off += n
  }
}

/**
 * The tags in a reply its reader reads as tags, as the reply is written, so that no stop sequence leaves a piece of
 * one in what's posted (see `safe`). One question for every tag, a token or text: would the reader read it as a tag
 * there? (See createThinkingSplitter and the tool call reader.)
 * - The XML format (special tokens' text alone): a `<think>` token as the reply's first text; the `</think>` or
 *   `<tool_call>` token that ends that thought; where the reader reads calls (`calls`), `<tool_call>` and
 *   `</tool_call>` tokens in the answer.
 * - LFM2 (text, in any tokens): `<think>` as the reply's first text, the `</think>` that ends that thought, and where
 *   the reader reads calls, `<|tool_call_start|>` and `<|tool_call_end|>` in the answer; a tag the text ends partway
 *   through included, until what comes next says.
 * Elsewhere those characters, and other special tokens' text, are text. Each piece of text is looked at once.
 */
export function createTagGuard(o: { format?: ToolFormat; calls: boolean }) {
  const xml = (o.format ?? "lfm3") !== "lfm2"
  const CALL_TAGS = xml ? ["<tool_call>", "</tool_call>"] : ["<|tool_call_start|>", "<|tool_call_end|>"]
  let phase: "start" | "thought" | "answer" = "start"
  /** The tags read so far, in order: where each starts and ends. */
  const tags: Array<[number, number]> = []
  /** Where a tag the text ends partway through may start (LFM2's), or -1. */
  let partial = -1
  /** Where the text is still to be looked at for LFM2's tags. */
  let from = 0
  let text = ""

  /** Where the first of `of` starts at `from` or later in the text, whole, or -1. */
  const first = (of: ReadonlyArray<string>) => {
    let at = -1
    let tag = ""
    for (const t of of) {
      const i = text.indexOf(t, from)
      if (i >= 0 && (at < 0 || i < at)) {
        at = i
        tag = t
      }
    }
    return { at, tag }
  }
  /** Where a tag of `of` the text ends partway through starts (not before `from`), or -1. */
  const unfinished = (of: ReadonlyArray<string>) => {
    const longest = Math.max(...of.map((t) => t.length))
    for (let k = Math.min(longest - 1, text.length - from); k > 0; k--) {
      const end = text.slice(-k)
      if (of.some((t) => t.length > k && t.startsWith(end))) return text.length - k
    }
    return -1
  }

  /** Takes in the reply's text so far (`all`; what's new is at its end) and the special token it ends with, if any. */
  function push(all: string, special?: string) {
    text = all
    partial = -1
    if (xml) {
      if (!special) {
        if (phase === "start" && text) phase = "answer"
        return
      }
      const at = text.length - special.length
      if (phase === "start") {
        if (at === 0 && special === THINK_OPEN) {
          tags.push([0, text.length])
          phase = "thought"
          return
        }
        phase = "answer"
      }
      if (phase === "thought") {
        if (special === THINK_CLOSE || special === "<tool_call>") {
          tags.push([at, text.length])
          phase = "answer"
        }
        return
      }
      if (o.calls && CALL_TAGS.includes(special)) tags.push([at, text.length])
      return
    }
    for (;;) {
      if (phase === "start") {
        if (text.length < THINK_OPEN.length && THINK_OPEN.startsWith(text)) {
          if (text) partial = 0
          return
        }
        if (text.startsWith(THINK_OPEN)) {
          tags.push([0, THINK_OPEN.length])
          phase = "thought"
          from = THINK_OPEN.length
        } else phase = "answer"
        continue
      }
      const of = phase === "thought" ? [THINK_CLOSE] : o.calls ? CALL_TAGS : []
      if (!of.length) return
      const found = first(of)
      if (found.at >= 0) {
        tags.push([found.at, found.at + found.tag.length])
        from = found.at + found.tag.length
        if (phase === "thought") phase = "answer"
        continue
      }
      partial = unfinished(of)
      // (What's before a tag's possible start is settled.)
      from = Math.max(from, text.length - Math.max(...of.map((t) => t.length)) + 1)
      return
    }
  }

  /** The last place at or before `end` that isn't inside a tag the reader reads (nor one the text ends partway through). */
  function safe(end: number) {
    let at = end
    if (partial >= 0 && at > partial) at = partial
    for (let k = tags.length - 1; k >= 0; k--) {
      const [start, stop] = tags[k]!
      if (stop <= at) break
      if (start < at) at = start
    }
    return at
  }

  return { push, safe }
}

/**
 * Where in a reply's text its reader shows a thought (see createThinkingSplitter), or null where it shows none: a
 * thought opens with `<think>` as the first text (in the XML format, the special token's), and ends at `</think>`
 * (the XML format's: the special token's, or a call's `<tool_call>`), or at the end of the text, which the reader
 * flushes as the thought's, an unfinished close's text too. The XML reader leaves out whitespace after `<think>` and
 * one newline before `</think>`; a thought of whitespace alone is none in both.
 * `specials`: where special tokens' text starts in `text`.
 */
export function shownThought(text: string, format: ToolFormat | undefined, specials: ReadonlyArray<number>): [number, number] | null {
  const xml = (format ?? "lfm3") !== "lfm2"
  if (!text.startsWith(THINK_OPEN) || (xml && !specials.includes(0))) return null
  let start = THINK_OPEN.length
  let end = text.length
  if (xml) {
    const tag = specials.filter((at) => at >= start).sort((a, b) => a - b).find((at) => text.startsWith(THINK_CLOSE, at) || text.startsWith("<tool_call>", at))
    if (tag !== undefined) {
      end = tag
      if (text.startsWith(THINK_CLOSE, tag) && text[end - 1] === "\n" && end - 1 >= start) end--
    }
    while (start < end && /\s/.test(text[start] as string)) start++
    return start < end ? [start, end] : null
  } else {
    const close = text.indexOf(THINK_CLOSE, start)
    if (close >= 0) end = close
  }
  return text.slice(start, end).trim() ? [start, end] : null
}

/**
 * The reply's thinking tokens as its reader shows the thought, whatever ended the reply (see shownThought): the reader
 * gets the reply's first `posted` characters (a stop sequence and what follows it never reach it). Each token with
 * bytes in the shown thought's characters (see placeTokens) is the thought's; one with no text (a control token)
 * isn't, nor are the budget's forced tokens.
 */
export function thoughtTokens(
  reply: { text: string; specials: ReadonlyArray<readonly [number, number]>; tokens: ReadonlyArray<{ from: number; to: number; forced: boolean }> },
  posted: number,
  format: ToolFormat | undefined
): number {
  const text = reply.text.slice(0, posted)
  const span = shownThought(text, format, reply.specials.map(([from]) => from))
  if (!span) return 0
  const [start, end] = span
  let n = 0
  for (const t of reply.tokens) {
    if (!t.forced && t.to > t.from && t.from < end && t.to > start) n++
  }
  return n
}
