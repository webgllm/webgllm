/** Model configs declare no output cap: EOS or remaining context is the default. */
export function outputTokenLimit(remainingContext: number, requested?: number): number {
  if (requested === undefined) return remainingContext
  if (!Number.isSafeInteger(requested) || requested < 0) {
    throw new RangeError("maxTokens must be a nonnegative safe integer.")
  }
  return Math.min(requested, remainingContext)
}

/** Start the first decode step immediately. A slow step earns no credit for a later burst. */
export function decodePacer(rate: number, signal: AbortSignal) {
  let deadline = 0
  let previous = 0
  return (written: number) => {
    const now = performance.now()
    deadline = previous ? Math.max(now, deadline + (written - previous) * 1000 / rate) : now
    previous = written
    const delay = deadline - now
    if (delay < 1 || signal.aborted) return
    return new Promise<void>((resolve) => {
      const timer = setTimeout(finish, delay)
      function finish() {
        clearTimeout(timer)
        signal.removeEventListener("abort", finish)
        resolve()
      }
      signal.addEventListener("abort", finish, { once: true })
    })
  }
}
