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

export type ReplyPiece = { kind: "thinking" | "answer"; text: string }

/**
 * Whether a reply is inside a thought, token by token, as the splitter below
 * reads it, and how many of its tokens are the thought's text. A `<think>`
 * (the marker token, or the tag written as text) opens one only as the
 * reply's first text, after nothing but whitespace; once there's other text,
 * a call or a closed thought, it's answer text. A `</think>` closes one.
 * The markers, and a tag written as text, aren't the thought's tokens.
 */
export function createThinkingTracker(o: { think: number | null; thinkEnd: number | null; startsInThinking: boolean }) {
  let thinking = o.startsInThinking
  let canThink = !o.startsInThinking
  // The reply's text while a `<think>` still opens a thought.
  let lead = ""
  let counted = 0
  // Inside a thought: the end of its text that may be the start of a `</think>`
  // written as text, and the tokens that lie wholly in it, not yet counted.
  // (A token may be counted for its first characters and still hold the
  // start of the close, like LFM3's " </".)
  let tail = ""
  let heldTokens: Array<number> = []

  /** Takes in a thought's text, one token's (or the text after a tag written as text, as part of its token). */
  const thoughtText = (text: string) => {
    const all = tail + text
    const close = all.indexOf(THINK_CLOSE)
    // Text before the close (or before what may begin one) is the thought's;
    // each token with any of it is counted. Held tokens end the tail; this one ends `all`.
    const known = close >= 0 ? close : all.length - partialTag(all, THINK_CLOSE)
    const tokens = [...heldTokens, text.length]
    let at = tail.length - heldTokens.reduce((sum, n) => sum + n, 0)
    let i = 0
    for (; i < tokens.length && at < known; i++) {
      counted++
      at += tokens[i]
    }
    if (close >= 0) {
      thinking = false
      tail = ""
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
    /** The thought's tokens so far (a reply that ends in a thought: all its text is). */
    get tokens() {
      return counted + (thinking ? heldTokens.length : 0)
    },
    /** Takes in a token of the reply and its text. */
    observe(token: number, text: string) {
      if (token === o.think) {
        // (After text like "<thi", the marker is answer text too, as the splitter reads "<thi<think>".)
        if (canThink && !lead) thinking = true
        canThink = false
        return
      }
      if (token === o.thinkEnd) {
        // What looked like the start of a close was the thought's.
        if (thinking) counted += heldTokens.length
        tail = ""
        heldTokens = []
        thinking = false
        canThink = false
        return
      }
      if (canThink) {
        lead = (lead + text).trimStart()
        if (lead.startsWith(THINK_OPEN)) {
          thinking = true
          canThink = false
          const rest = lead.slice(THINK_OPEN.length)
          if (rest) thoughtText(rest)
        } else if (!THINK_OPEN.startsWith(lead)) canThink = false
        return
      }
      if (thinking) thoughtText(text)
    }
  }
}

/**
 * Splits a reply into thinking and answer while it streams. A reply that
 * starts with `<think>` is thinking until `</think>`; the rest is the
 * answer, with any stray close left out. Tags split across tokens are held
 * back until they're complete.
 */
export function createThinkingSplitter() {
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
        const end = buffer.indexOf(THINK_CLOSE)
        if (end === -1) {
          const keep = partialTag(buffer, THINK_CLOSE)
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
        buffer = buffer.slice(end + THINK_CLOSE.length)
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
