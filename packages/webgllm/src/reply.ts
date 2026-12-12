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

/** ASCII whitespace. */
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

/** A token's bytes' own text where they're whole UTF-8 (undefined: bytes no decoder shows as they are). */
const strict = new TextDecoder("utf-8", { fatal: true })
export const textOf = (bytes: Uint8Array) => {
  try {
    return strict.decode(bytes)
  } catch {
    return undefined
  }
}

/**
 * Whether a reply is inside a thought, token by token, and how many of its
 * tokens are the thought's, as the reply reader reads it: a splitter of the
 * reply's format (createThinkingSplitter) takes in the reply's text, and
 * the thought is where its tags put it (`onTag`, `pending`), so the two
 * can't disagree. A token is the thought's when any of its text is (where
 * its bytes are in the text: see placeTokens), or when it holds bytes no
 * text has shown yet inside a thought (no tag's: a tag is ASCII, which
 * UTF-8 never splits or hides). The template's opening `<think>`
 * (`startsInThinking`) is read first, as the page's reader is given it.
 */
export function createThinkingTracker(o: { startsInThinking: boolean; format: ToolFormat }) {
  // Where the thought's text starts (after its `<think>`; -1: none yet) and where it ended (its end tag's start; -1: not).
  let thoughtFrom = -1
  let thoughtTo = -1
  const splitter = createThinkingSplitter({
    format: o.format,
    onTag: (from, to) => {
      // (A thought's tag in the answer, left out of it, neither opens nor ends a thought.)
      if (splitter.state === "answer") return
      if (thoughtFrom < 0) thoughtFrom = to
      else if (thoughtTo < 0) thoughtTo = from
    }
  })
  /** The reply's text taken in so far (the template's opening included). */
  let written = 0
  if (o.startsInThinking) {
    splitter.push(THINK_OPEN, [0])
    written = THINK_OPEN.length
  }
  /** Tokens whose bytes no text has shown yet, with their byte counts (see placeTokens), and those bytes' count. */
  let unplaced: Array<{ place: { from: number; to: number }; bytes: number; text?: string }> = []
  let unplacedBytes = 0
  /** Tokens placed in the text whose part in the thought isn't known yet: before it opens, or at a tag it waits on. */
  let undecided: Array<{ from: number; to: number }> = []
  let counted = 0

  /** Counts the placed tokens the thought holds, drops those it never will, keeps those it still may. */
  const settle = () => {
    const state = splitter.state
    if (state === "start") return
    // (Inside a thought, text at a tag it may end at waits; bytes no text has shown after it show it isn't one.)
    const waiting = state === "thinking" && splitter.pending >= 0 && unplacedBytes === 0
    const end = thoughtTo >= 0 ? thoughtTo : waiting ? splitter.pending : Infinity
    let i = 0
    for (; i < undecided.length; i++) {
      const { from, to } = undecided[i]!
      if (waiting && from >= end) break
      if (thoughtFrom >= 0 && from < end && (to > thoughtFrom || (to === from && from >= thoughtFrom))) counted++
    }
    undecided = i === undecided.length ? [] : undecided.slice(i)
  }
  const closing = () => (splitter.state === "thinking" && splitter.pending >= 0 && unplacedBytes === 0 ? written - splitter.pending : 0)

  return {
    get thinking() {
      return splitter.state === "thinking"
    },
    /** Whether the reply is past its thought, or past where one could open: in the answer. */
    get answering() {
      return splitter.state === "answer"
    },
    /** Inside a thought, how many characters (ASCII: bytes) of a `</think>` written as text its end holds (0 outside one). */
    get closing() {
      return closing()
    },
    /**
     * While the reply's text can still open a thought written as text (LFM2's tags, not the XML format's tokens):
     * how many characters (ASCII: bytes) of a `<think>` it holds (0 before any text); else null.
     */
    get opening() {
      return o.format === "lfm2" && splitter.state === "start" && unplacedBytes === 0 ? written : null
    },
    /** Inside a thought, its tokens wholly in the start of a `</think>` written as text, not yet counted (0 outside one). */
    get held() {
      return closing() > 0 ? undecided.length : 0
    },
    /** The thought's tokens so far (a reply that ends in a thought: all its text is). */
    get tokens() {
      return counted + (splitter.state === "thinking" ? undecided.length + unplaced.length : 0)
    },
    /**
     * Takes in a token of the reply: its text as the reply reader gets it
     * (`special`: a special token's own text, at its end; the XML format's
     * tags are those alone), and its own bytes (none for a token with no
     * text, like a control token), which say where in the text it is.
     */
    observe(text: string, bytes: Uint8Array = utf8.encode(text), special?: string) {
      const own = special ?? textOf(bytes)
      const size = special !== undefined ? utf8.encode(special).length : bytes.length
      unplaced.push({ place: { from: written, to: written }, bytes: size, ...(own !== undefined && { text: own }) })
      unplacedBytes += size
      // (Tokens of no bytes, no text after them: where the text is now.)
      if (text || unplacedBytes === 0) {
        if (text) placeTokens(text, written, unplaced)
        for (const part of unplaced) undecided.push(part.place)
        unplaced = []
        unplacedBytes = 0
      }
      splitter.push(text, special !== undefined ? [text.length - special.length] : [])
      written += text.length
      settle()
    }
  }
}

/**
 * Splits a reply into thinking and answer while it streams, as llama.cpp
 * master's parser for the model's format reads them (a thought opens only
 * with `<think>` as the reply's very first text; past it, marker-shaped
 * text is the answer's, stray closes and empty blocks included), but for
 * the XML format's thought tag tokens in the answer, which aren't shown:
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
export function createThinkingSplitter(o: { format?: ToolFormat } & SplitterWatch = {}) {
  return (o.format ?? "lfm3") !== "lfm2" ? xmlSplitter(o) : textSplitter(o)
}

/**
 * What a splitter reports of where things are in the reply's text it was given (its characters, counted from the
 * first): the tags it reads (`onTag`), each piece of thought it shows (`onThought`), and where the answer it shows
 * starts (`onAnswer`; from there the answer is the text as written, but for what it left out, `onDropped`). Its `pending` says where a tag it waits on may
 * start (-1: none).
 */
export type SplitterWatch = {
  onTag?: (from: number, to: number) => void
  onThought?: (from: number, to: number) => void
  onAnswer?: (from: number) => void
  /** Text left out of the answer shown (a thought's tag token there): where in the answer shown, and how long it was. */
  onDropped?: (at: number, length: number) => void
}

/** The XML format's splitter (see createThinkingSplitter). */
function xmlSplitter(watch: SplitterWatch = {}) {
  const CALL = "<tool_call>"
  let state: "start" | "thinking" | "answer" = "start"
  let buffer = ""
  /** Where `buffer` starts in the reply's text. */
  let base = 0
  /** Where special tokens' text starts in `buffer`. */
  let tags: Array<number> = []
  let thought = false
  let answered = false
  let pending = -1
  /** The answer's text shown so far. */
  let shown = 0

  const drop = (n: number) => {
    buffer = buffer.slice(n)
    base += n
    tags = tags.filter((t) => t >= n).map((t) => t - n)
  }
  /** A piece of thought, `from` where it starts in the reply's text. */
  const think = (text: string, from: number, pieces: Array<ReplyPiece>) => {
    if (!thought) {
      const trimmed = text.trimStart()
      from += text.length - trimmed.length
      text = trimmed
    }
    if (!text) return
    thought = true
    watch.onThought?.(from, from + text.length)
    pieces.push({ kind: "thinking", text })
  }
  const answer = (pieces: Array<ReplyPiece>) => {
    let skip = 0
    if (!answered) while (skip < buffer.length && /\s/.test(buffer[skip] as string) && !tags.includes(skip)) skip++
    let text = buffer.slice(skip)
    let at = tags.filter((t) => t >= skip).map((t) => t - skip)
    const from = base + skip
    // A thought's tag token in the answer, a `</think>` that closes no thought or a `<think>` that opens none,
    // isn't shown (a deliberate deviation from llama.cpp master, whose parser keeps stray tags in the content).
    // It's read as a tag all the same (onTag), and where it was left out of the answer shown is reported (onDropped).
    let kept = ""
    let last = 0
    const keptTags: Array<number> = []
    for (const t of at) {
      const tag = text.startsWith(THINK_CLOSE, t) ? THINK_CLOSE : text.startsWith(THINK_OPEN, t) ? THINK_OPEN : null
      if (!tag) {
        keptTags.push(kept.length + t - last)
        continue
      }
      kept += text.slice(last, t)
      watch.onTag?.(from + t, from + t + tag.length)
      watch.onDropped?.(shown + kept.length, tag.length)
      last = t + tag.length
    }
    if (last > 0) {
      text = kept + text.slice(last)
      at = keptTags
    }
    shown += text.length
    base += buffer.length
    buffer = ""
    tags = []
    if (!text) return
    if (!answered) watch.onAnswer?.(from)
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
    pending = -1
    const pieces: Array<ReplyPiece> = []
    for (;;) {
      if (state === "start") {
        if (!buffer) return pieces
        if (tags[0] === 0 && buffer.length < THINK_OPEN.length && THINK_OPEN.startsWith(buffer)) {
          pending = base
          return pieces
        }
        if (tags[0] === 0 && buffer.startsWith(THINK_OPEN)) {
          watch.onTag?.(base, base + THINK_OPEN.length)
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
          think(buffer.slice(0, end), base, pieces)
          drop(end)
          if (found) pending = base + (found.at - end)
          return pieces
        }
        if (found.tag === THINK_CLOSE) {
          const text = buffer.slice(0, found.at)
          think(text.endsWith("\n") ? text.slice(0, -1) : text, base, pieces)
          watch.onTag?.(base + found.at, base + found.at + THINK_CLOSE.length)
          drop(found.at + THINK_CLOSE.length)
        } else {
          // (The call's marker stays: it starts the answer's call. It's a tag all the same: it ended the thought.)
          think(buffer.slice(0, found.at), base, pieces)
          watch.onTag?.(base + found.at, base + found.at + CALL.length)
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
    if (state === "thinking") think(buffer, base, pieces)
    else if (buffer) answer(pieces)
    base += buffer.length
    buffer = ""
    tags = []
    pending = -1
    return pieces
  }

  return {
    push,
    flush,
    get pending() { return pending },
    /** Whether it's before the reply's first text decides (start), in a thought, or in the answer. */
    get state() { return state }
  }
}

/** LFM2's splitter: tags as text (see createThinkingSplitter). */
function textSplitter(watch: SplitterWatch = {}) {
  let state: "start" | "thinking" | "answer" = "start"
  let buffer = ""
  /** Where `buffer` starts in the reply's text. */
  let base = 0
  let thought = false
  let answered = false
  // (A thought's whitespace, held until text shows it isn't all there is, and where it starts.)
  let blank = ""
  let blankFrom = 0
  let pending = -1

  const think = (text: string, from: number, pieces: Array<ReplyPiece>) => {
    if (!thought) {
      if (!blank) blankFrom = from
      blank += text
      // What's held is all whitespace, so only the new text can end it: no rescan of the whole run.
      if (!text.trim()) return
      text = blank
      from = blankFrom
      blank = ""
    }
    if (!text) return
    thought = true
    watch.onThought?.(from, from + text.length)
    pieces.push({ kind: "thinking", text })
  }
  const answer = (text: string): Array<ReplyPiece> => {
    const from = base
    base += text.length
    if (!text) return []
    if (!answered) watch.onAnswer?.(from)
    answered = true
    return [{ kind: "answer", text }]
  }

  function push(text: string, _tags?: ReadonlyArray<number>): Array<ReplyPiece> {
    buffer += text
    pending = -1
    const pieces: Array<ReplyPiece> = []
    for (;;) {
      if (state === "start") {
        if (buffer.startsWith(THINK_OPEN)) {
          watch.onTag?.(base, base + THINK_OPEN.length)
          buffer = buffer.slice(THINK_OPEN.length)
          base += THINK_OPEN.length
          state = "thinking"
        } else if (THINK_OPEN.startsWith(buffer)) {
          if (buffer) pending = base
          return pieces
        } else {
          state = "answer"
        }
      } else if (state === "thinking") {
        const close = buffer.indexOf(THINK_CLOSE)
        if (close < 0) {
          const keep = partialTag(buffer, THINK_CLOSE)
          think(buffer.slice(0, buffer.length - keep), base, pieces)
          base += buffer.length - keep
          buffer = buffer.slice(buffer.length - keep)
          if (keep) pending = base
          return pieces
        }
        think(buffer.slice(0, close), base, pieces)
        watch.onTag?.(base + close, base + close + THINK_CLOSE.length)
        base += close + THINK_CLOSE.length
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
    pending = -1
    if (state === "thinking") {
      const pieces: Array<ReplyPiece> = []
      think(rest, base, pieces)
      base += rest.length
      return pieces
    }
    return answer(rest)
  }

  return {
    push,
    flush,
    get pending() { return pending },
    /** Whether it's before the reply's first text decides (start), in a thought, or in the answer. */
    get state() { return state }
  }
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
 * unfinished character's become "\uFFFD"), the last tokens whose own text is known (`text`: a special token's, or
 * whole UTF-8 bytes') and ends the piece have that, and each other with bytes spans the rest of the piece.
 */
export function placeTokens(text: string, at: number, parts: ReadonlyArray<{ place: { from: number; to: number }; bytes: number; text?: string }>) {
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
    // (The last tokens whose own text is known, and is what the piece ends with, have that text alone; the rest
    // share what's before them.)
    let end = at + text.length
    let k = parts.length
    while (k > 0) {
      const own = parts[k - 1]!.text
      if (own === undefined || !text.slice(0, end - at).endsWith(own)) break
      Object.assign(parts[k - 1]!.place, { from: end - own.length, to: end })
      end -= own.length
      k--
    }
    for (const part of parts.slice(0, k)) Object.assign(part.place, { from: at, to: part.bytes === 0 ? at : end })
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
 * The reply's thinking tokens: those with text in the thought its reader showed (`reasoning`, where in the reply's
 * text it is, in order: see createReplyReader). A token's place is where its bytes are (see placeTokens); one with no
 * text (a control token) has none, and the budget's forced tokens aren't counted.
 */
export function thoughtTokens(
  tokens: ReadonlyArray<{ from: number; to: number; forced: boolean }>,
  reasoning: ReadonlyArray<readonly [number, number]>
): number {
  let n = 0
  let k = 0
  for (const t of tokens) {
    if (t.forced || t.to <= t.from) continue
    while (k < reasoning.length && reasoning[k]![1] <= t.from) k++
    if (k < reasoning.length && reasoning[k]![0] < t.to) n++
  }
  return n
}
