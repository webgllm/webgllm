/**
 * Reading Liquid AI models' replies as they stream: thinking
 * (`<think>…</think>`, in LFM2 and LFM3 alike) and the answer. Tool calls
 * are read in tool-calls.ts.
 */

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

function partialBytes(bytes: Uint8Array, needle: Uint8Array) {
  for (let n = Math.min(needle.length - 1, bytes.length); n > 0; n--) {
    let match = true
    for (let j = 0; j < n; j++) if (bytes[bytes.length - n + j] !== needle[j]) { match = false; break }
    if (match) return n
  }
  return 0
}

export type ReplyPiece = { kind: "thinking" | "answer"; text: string }

/**
 * Whether a reply is inside a thought, token by token, and how many of its
 * tokens are the thought's text, read from the reply's text alone, as the
 * splitter below reads it (a marker token's text is its tag). A `<think>`
 * opens a thought only as the reply's first text, after nothing but
 * whitespace; anywhere else it's text, the answer's or the thought's. A
 * `</think>` closes one. A token is the thought's when any of its text is.
 */
export function createThinkingTracker(o: { startsInThinking: boolean; callOpens?: string }) {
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
    /** The thought's tokens so far (a reply that ends in a thought: all its text is). */
    get tokens() {
      return counted + (thinking ? heldTokens.length : 0)
    },
    /**
     * Takes in a token of the reply: its text as the reply reader gets it,
     * which says where a thought opens, and its own bytes, which say what of
     * the thought is whose (the text's, without them).
     */
    observe(text: string, bytes: Uint8Array = utf8.encode(text)) {
      if (canThink) {
        lead = (lead + text).trimStart()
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
      // A call's opening marker (a token of its own) ends the thought too, where the format says so (see createThinkingSplitter).
      const call = o.callOpens ? text.indexOf(o.callOpens) : -1
      if (call >= 0) {
        if (call > 0) thoughtBytes(utf8.encode(text.slice(0, call)))
        // (What the thought held back as a possible close was its text.)
        if (thinking) counted += heldTokens.length
        thinking = false
        tail = new Uint8Array(0)
        heldTokens = []
        return
      }
      thoughtBytes(bytes)
    }
  }
}

/**
 * Splits a reply into thinking and answer while it streams. A reply that
 * starts with `<think>` is thinking until `</think>`; the rest is the
 * answer, with any stray close left out. Tags split across tokens are held
 * back until they're complete.
 *
 * `callOpens`: a call's opening marker that ends the thinking too, and
 * starts the answer (the XML format's `<tool_call>`: llama.cpp master's
 * qwen3-coder handler, common/parsers/qwen3-coder.cpp, ends reasoning at
 * `</think>` or `<tool_call>`, with tools or without).
 */
export function createThinkingSplitter(o: { callOpens?: string } = {}) {
  const ends = o.callOpens ? [THINK_CLOSE, o.callOpens] : [THINK_CLOSE]
  let state: "start" | "thinking" | "answer" = "start"
  let buffer = ""
  let thought = false
  let answered = false

  const answer = (text: string): Array<ReplyPiece> => {
    const out = answered ? text : text.trimStart()
    if (!out) return []
    answered = true
    return [{ kind: "answer", text: out }]
  }

  function push(text: string): Array<ReplyPiece> {
    buffer += text
    const pieces: Array<ReplyPiece> = []
    for (;;) {
      if (state === "start") {
        const lead = buffer.trimStart()
        if (lead.startsWith(THINK_OPEN)) {
          buffer = lead.slice(THINK_OPEN.length)
          state = "thinking"
        } else if (THINK_OPEN.startsWith(lead)) {
          return pieces
        } else {
          state = "answer"
        }
      } else if (state === "thinking") {
        const close = buffer.indexOf(THINK_CLOSE)
        const call = o.callOpens ? buffer.indexOf(o.callOpens) : -1
        const byCall = call >= 0 && (close < 0 || call < close)
        const end = byCall ? call : close
        if (end === -1) {
          const keep = Math.max(...ends.map((tag) => partialTag(buffer, tag)))
          const done = buffer.slice(0, buffer.length - keep)
          buffer = buffer.slice(done.length)
          const text = thought ? done : done.trimStart()
          if (text) {
            thought = true
            pieces.push({ kind: "thinking", text })
          }
          return pieces
        }
        const text = thought
          ? buffer.slice(0, end)
          : buffer.slice(0, end).trimStart()
        if (text) {
          thought = true
          pieces.push({ kind: "thinking", text })
        }
        // (A call's marker stays: it starts the answer's call.)
        buffer = byCall ? buffer.slice(end) : buffer.slice(end + THINK_CLOSE.length)
        state = "answer"
      } else {
        if (!answered) {
          // A budgeted model may reopen thinking and immediately be closed again.
          // Strip only complete empty blocks before the first visible answer.
          const lead = buffer.trimStart()
          if ((lead.length < THINK_OPEN.length && THINK_OPEN.startsWith(lead)) || (lead.length < THINK_CLOSE.length && THINK_CLOSE.startsWith(lead))) return pieces
          if (lead.startsWith(THINK_CLOSE)) {
            buffer = lead.slice(THINK_CLOSE.length)
            continue
          }
          if (lead.startsWith(THINK_OPEN)) {
            const afterOpen = lead.slice(THINK_OPEN.length).trimStart()
            if (afterOpen.length < THINK_CLOSE.length && THINK_CLOSE.startsWith(afterOpen)) return pieces
            if (afterOpen.startsWith(THINK_CLOSE)) {
              buffer = afterOpen.slice(THINK_CLOSE.length)
              continue
            }
          }
        }
        // Once answer text starts, marker-shaped content is literal data.
        pieces.push(...answer(buffer))
        buffer = ""
        return pieces
      }
    }
  }

  function flush(): Array<ReplyPiece> {
    const rest = buffer
    buffer = ""
    if (!rest) return []
    return state === "thinking"
      ? [{ kind: "thinking", text: rest }]
      : answer(rest)
  }

  return { push, flush }
}

/** Splits thinking from the answer in a whole reply. */
export function splitThinking(text: string) {
  const splitter = createThinkingSplitter()
  const pieces = [...splitter.push(text), ...splitter.flush()]
  return {
    thinking: pieces
      .filter((p) => p.kind === "thinking")
      .map((p) => p.text)
      .join("")
      .trim(),
    answer: pieces
      .filter((p) => p.kind === "answer")
      .map((p) => p.text)
      .join("")
      .trim()
  }
}
