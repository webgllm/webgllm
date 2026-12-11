/**
 * Stop sequences on a streaming reply: the reply ends where any of them
 * first appears in its text, thinking, markers and calls included, as
 * llama.cpp master's server matches them against all the text it generates
 * (tools/server/server-context.cpp, find_stopping_strings). Text is passed
 * through raw; text that could be the start of a stop sequence is held
 * back until it's resolved.
 */

export type StopFilter = {
  /** The text that can be sent now; `stopped` once a stop sequence ended the reply. */
  push(text: string): { text: string; stopped: boolean }
  /** What was held back, at the end of a reply no stop sequence ended. */
  flush(): string
  /** How many characters are held back now. */
  readonly held: number
}

/** Length of the longest end of `text` that is a proper start of one of `tags`. */
function heldEnd(text: string, tags: ReadonlyArray<string>, longest: number) {
  for (let n = Math.min(longest - 1, text.length); n > 0; n--) {
    const end = text.slice(-n)
    if (tags.some((tag) => tag.length > n && tag.startsWith(end))) return n
  }
  return 0
}

/** A filter for `stops` (empty strings ignored), or null if there are none. */
export function createStopFilter(stops: ReadonlyArray<string> | undefined): StopFilter | null {
  const sequences = [...new Set(stops ?? [])].filter((s) => s.length > 0)
  if (!sequences.length) return null
  const longest = Math.max(...sequences.map((s) => s.length))
  // Text not yet sent: what may start a stop.
  let buffer = ""
  let stopped = false

  const firstStop = () => {
    let at = -1
    for (const s of sequences) {
      const i = buffer.indexOf(s)
      if (i >= 0 && (at < 0 || i < at)) at = i
    }
    return at
  }

  function push(text: string) {
    if (stopped) return { text: "", stopped }
    buffer += text
    const at = firstStop()
    if (at >= 0) {
      stopped = true
      const out = buffer.slice(0, at)
      buffer = ""
      return { text: out, stopped }
    }
    const keep = heldEnd(buffer, sequences, longest)
    const out = buffer.slice(0, buffer.length - keep)
    buffer = buffer.slice(out.length)
    return { text: out, stopped }
  }

  function flush() {
    const out = stopped ? "" : buffer
    buffer = ""
    return out
  }

  return { push, flush, get held() { return buffer.length } }
}
