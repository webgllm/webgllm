/**
 * A thinking budget, as llama.cpp's reasoning-budget sampler keeps it
 * (llama.cpp common/reasoning-budget.cpp): idle until a `<think>`, then
 * counting the thought's tokens down; at the budget it waits for a whole
 * UTF-8 character, then forces `</think>`; a `</think>` the model writes
 * ends it early, and so does another end tag of the chat format (the XML
 * format's `<tool_call>`). Forced delimiters still consume the total output
 * limit. In the reply, the thought it opens, counts and ends with is the
 * one the reply reader reads (see observe); the generation prompt's tokens
 * it reads by id, as llama.cpp does (see prefill).
 *
 * Once the thought has ended (`ended`), or the reply is past where one
 * could open, the worker refuses `<think>` for the rest of the reply, so
 * the budget's end is final. A deliberate
 * deviation from llama.cpp master, whose sampler re-arms a fresh budget
 * on a later `<think>` (REASONING_BUDGET_DONE in common_reasoning_budget_accept)
 * while its chat parsers read only a leading thought as reasoning: the
 * second thought reached the answer as text, raw tags included.
 */
type State = "idle" | "counting" | "waiting" | "forcing" | "done"

export class ThinkingBudget {
  private state: State = "idle"
  private remaining: number
  /** The next of `forcing` to force. */
  private at = 0
  /** What's being forced: `forced`, or the rest of a close written as text the budget ran out in (see observe). */
  private forcing: readonly number[] = []
  /**
   * What's forced at the budget: a message's tokens, then the chat format's end tag, as llama.cpp's server
   * passes them (reasoning_budget_forced, tools/server/server-schema.cpp). The forced tokens don't count.
   */
  private readonly forced: readonly number[]
  private tokens = 0
  /** The thought's tokens the generation prompt holds (a continued message's reasoning), which spend the budget too. */
  private prefilled = 0
  private exhausted = false
  /** The thought's text the reply has written, for `closersOf` (kept only with it). */
  private text = ""
  private readonly decoder = new TextDecoder()

  constructor(
    readonly limit: number,
    private readonly think: number,
    private readonly thinkEnd: number,
    /** A token's text with special tokens' left out (common_token_to_piece, special off): for the UTF-8 check. */
    private readonly bytesOf: (token: number) => Uint8Array,
    /** The message's tokens, forced before the end tag (llama.cpp's reasoning_budget_message). */
    message: readonly number[] = [],
    /**
     * Other tokens that end the thought, never forced: the chat format's other end tags, as llama.cpp's
     * server passes them (reasoning_budget_end_tags; the XML format's `<tool_call>`, common/parsers/qwen3-coder.cpp).
     */
    private readonly otherEnds: readonly number[] = [],
    /**
     * The tokens that close the code the thought's text left open (`openClosers`), forced before the message
     * and the end tag: a model's `budgetCloses`, webgllm's own. Unset, the message and the end tag alone.
     */
    private readonly closersOf?: (text: string) => readonly number[]
  ) {
    this.remaining = limit
    this.forced = [...message, thinkEnd]
    this.forcing = this.forced
  }

  /** Whether a token ends the thought (llama.cpp's end_matcher, single-token end tags). */
  private ends(token: number) { return token === this.thinkEnd || this.otherEnds.includes(token) }

  /**
   * Whether the thought has ended, closed by the budget or by the model (or
   * by the prompt, as a template with thinking off closes it), or the reply
   * reader is past where one could open: `<think>` is refused from here on
   * (see the class).
   */
  get ended() { return this.state === "done" }

  /** The token the budget forces next (the sampler's other tokens are refused), or null. */
  get forcedToken(): number | null {
    return this.state === "forcing" && this.at < this.forcing.length ? this.forcing[this.at]! : null
  }

  /**
   * The generation prompt's tokens, which llama.cpp feeds the budget before
   * the reply (common/sampling.cpp, common_sampler_init): a template that
   * opens the thought starts it counting, and what it writes after the
   * opening counts too (Qwen3.5's "\n" after `<think>`).
   *
   * Once it's forcing, a prompt token takes a forced place only if it's the
   * token forced there (or ends the thought, as "<think></think>" does): the
   * thought's text a continued message left open (LFM3's `<think>Test` with
   * a budget of 0) leaves the close still to force. A deliberate deviation
   * from llama.cpp master, whose sampler counts any token as a forced one
   * while forcing (common/reasoning-budget.cpp, REASONING_BUDGET_FORCING),
   * so there "Test" took the close's place and the thought went on unbounded.
   */
  prefill(tokens: Iterable<number>) {
    for (const token of tokens) {
      // With closers the forced tokens follow from the whole thought, so the prompt's never take their places:
      // past the budget they're the thought's text, and what closes all of it is forced after the prompt.
      if (this.state === "forcing" && !this.ends(token) && (this.closersOf || token !== this.forcing[this.at])) {
        if (this.closersOf) this.text += this.decoder.decode(this.bytesOf(token), { stream: true })
        continue
      }
      this.accept(token)
    }
    if (this.closersOf && this.state === "forcing") this.forcing = [...this.closersOf(this.text), ...this.forced]
    // (As llama.cpp's prefill spends it: the reply's thought has what's left, whichever way its tokens are counted.)
    if (this.state === "counting" || this.state === "waiting") this.prefilled = this.limit - this.remaining
  }

  /**
   * A token of the reply, with the thought as the reply reader reads it
   * after the token (createThinkingTracker: a splitter of the chat format
   * reading the reply's text): whether the reply is in one or past it, and
   * how many of the reply's tokens it holds. The budget opens, counts and
   * ends with that thought, so the two can't disagree: a `<think>` the
   * reader takes for text opens nothing, and a close it reads ends the
   * budget. Where the format's tags are special tokens (the XML format's,
   * matched by id as llama.cpp's qwen3-coder parser does) that's llama.cpp
   * master's budget, but for a `<think>` past the reply's start: its
   * sampler starts a budget at that token anywhere and forces a close into
   * what its parser reads as the answer; here the thought's place is past
   * (`ended`), and the worker refuses the token. Where they're text
   * (LFM2's: its reader matches `<think>` and `</think>` written in any
   * tokens, common/parsers/lfm2.cpp, p.literal), a deliberate deviation
   * from llama.cpp master too, whose budget matches the tags' tokens alone:
   * a thought opened in text ran unbounded there while its parser read it
   * as reasoning, and one closed in text was still counted, its forced
   * close landing in the answer.
   *
   * The thought's end may be the start of a `</think>` written as text
   * (`closing` bytes of it, in `held` tokens wholly of it): those tokens
   * aren't the thought's until the reply shows they aren't the close. If
   * they could take the budget past its end, or the budget runs out with
   * the start of a close written, the close is completed in text
   * (`completeClose`: the rest of `</think>`, as tokens), with no message
   * in the middle of the tag; the reasoning holds no part of it, and the
   * count is the reader's.
   */
  observe(token: number, thought: { thinking: boolean; answering: boolean; tokens: number; held: number; closing: number }, completeClose: (held: number) => readonly number[]) {
    if (this.spent) this.exhausted = true
    switch (this.state) {
      case "idle":
        if (thought.answering) this.state = "done"
        if (!thought.thinking) return
        this.state = "counting"
        this.count(token, thought, completeClose)
        return
      case "done":
        return
      case "counting":
      case "waiting":
        if (!thought.thinking) {
          this.tokens = thought.tokens
          this.state = "done"
          return
        }
        this.count(token, thought, completeClose)
        return
      case "forcing":
        // (The forced tokens don't count; the reader's close, wherever it comes, ends the forcing.)
        this.at++
        if (!thought.thinking || this.at >= this.forcing.length) this.state = "done"
    }
  }

  /** The thought's tokens so far, as the reader counts them: at the budget, after a whole UTF-8 character, the forcing. */
  private count(token: number, thought: { tokens: number; held: number; closing: number }, completeClose: (held: number) => readonly number[]) {
    // (Its tokens the reader knows are the thought's: not those held as the start of a close.)
    if (this.closersOf) this.text += this.decoder.decode(this.bytesOf(token), { stream: true })
    this.tokens = thought.tokens - thought.held
    this.remaining = this.limit - this.prefilled - this.tokens
    if (thought.closing > 0) {
      // Held tokens that turn out not to be the close count all at once: the close is completed before they could.
      if (this.remaining - thought.held <= 0) {
        this.state = "forcing"
        this.forcing = completeClose(thought.closing)
        this.at = 0
      }
      return
    }
    if (this.remaining > 0) return
    // (No thought's token of the reply yet: a budget the opening, or the prompt, has spent forces at once.)
    if (this.tokens === 0 || utf8Complete(this.bytesOf(token))) this.force()
    else this.state = "waiting"
  }

  private startCounting() {
    this.text = ""
    this.state = "counting"
    this.remaining = this.limit
    if (this.remaining <= 0) this.force()
  }

  private force() {
    this.state = "forcing"
    // (The closers first, then the message: the code ends, then the message is written outside it.)
    this.forcing = this.closersOf ? [...this.closersOf(this.text), ...this.forced] : this.forced
    this.at = 0
  }

  private get spent() { return this.state === "forcing" || this.state === "waiting" }

  private accept(token: number) {
    switch (this.state) {
      case "idle":
        if (token === this.think) this.startCounting()
        return
      case "done":
        // Final: the worker refuses a new `<think>` (see the class).
        return
      case "counting":
      case "waiting": {
        if (this.ends(token)) {
          this.state = "done"
          return
        }
        // (A continued message's thought is the thought too: code it opened is closed at the cut as well.)
        if (this.closersOf) this.text += this.decoder.decode(this.bytesOf(token), { stream: true })
        const complete = utf8Complete(this.bytesOf(token))
        if (this.state === "waiting") {
          if (complete) this.force()
        } else if (--this.remaining <= 0) {
          if (complete) this.force()
          else this.state = "waiting"
        }
        return
      }
      case "forcing":
        // (An end tag already in the prompt, as in "<think></think>", ends the forcing too; so does one a message holds.)
        this.at++
        if (this.ends(token) || this.at >= this.forcing.length) this.state = "done"
    }
  }

  get stats() {
    return {
      thinkingTokens: this.tokens,
      thinkingBudgetTokens: this.limit,
      thinkingBudgetExhausted: this.exhausted || this.spent
    }
  }
}

/**
 * Whether a token's bytes end in a whole UTF-8 character, as llama.cpp
 * judges a token's own piece (common/unicode.cpp, common_utf8_is_complete):
 * a piece of continuation bytes alone is not.
 */
export function utf8Complete(bytes: Uint8Array): boolean {
  if (bytes.length === 0) return true
  for (let i = 1; i <= Math.min(4, bytes.length); i++) {
    const c = bytes[bytes.length - i]!
    if ((c & 0xc0) !== 0x80) {
      const expected = c >= 0xf0 ? 4 : c >= 0xe0 ? 3 : c >= 0xc0 ? 2 : 1
      return i >= expected
    }
  }
  return false
}

/** With no budget, generation keeps its usual sampling and template behavior. */
export function createThinkingBudget(
  limit: number | undefined,
  markers: { think: number | null; thinkEnd: number | null },
  prefill: () => Iterable<number>,
  bytesOf: (token: number) => Uint8Array,
  /** Forced before the end tag at the budget (llama.cpp's reasoning_budget_message, tokenized). */
  message: readonly number[] = [],
  /** Other tokens that end the thought (llama.cpp's other reasoning_budget_end_tags), never forced. */
  otherEnds: readonly number[] = [],
  /** The tokens closing the code the thought's text left open, forced before the message (a model's `budgetCloses`). */
  closersOf?: (text: string) => readonly number[]
): ThinkingBudget | null {
  if (limit === undefined) return null
  if (!Number.isSafeInteger(limit) || limit < 0) {
    throw new Error("thinkingBudgetTokens must be a nonnegative safe integer.")
  }
  const { think, thinkEnd } = markers
  if (
    think === null || thinkEnd === null || think === thinkEnd ||
    !Number.isSafeInteger(think) || !Number.isSafeInteger(thinkEnd) ||
    think < 0 || thinkEnd < 0
  ) {
    throw new Error("A thinking budget requires distinct single-token <think> and </think> markers.")
  }
  const budget = new ThinkingBudget(limit, think, thinkEnd, bytesOf, message, otherEnds, closersOf)
  budget.prefill(prefill())
  return budget
}

type PromptTokenizer<Message, Options> = {
  applyChatTemplate(messages: Array<Message>, options?: Options): string
  encode(text: string, options?: { addSpecialTokens?: boolean }): Array<number>
  decode(ids: ArrayLike<number>): string
}

/**
 * The generation prompt's tokens: what the template writes for the reply's
 * turn before the reply (the prompt with add_generation_prompt less the
 * prompt without it; a continued message's opening, thought and text), as
 * llama.cpp finds it (common/chat.cpp,
 * common_chat_template_generation_prompt_impl) and tokenizes it, a leading
 * space some tokenizers put before its first token left out
 * (common/sampling.cpp, common_sampler_init).
 */
export function generationPromptTokens<Message, Options extends { addGenerationPrompt?: boolean; continueFinalMessage?: boolean | "content" | "reasoning" }>(
  tokenizer: PromptTokenizer<Message, Options>,
  chat: Array<Message>,
  options: Options
): Array<number> {
  const continued = !!options.continueFinalMessage
  const closed = { ...options, addGenerationPrompt: false, continueFinalMessage: false }
  const before = tokenizer.applyChatTemplate(continued ? chat.slice(0, -1) : chat, closed)
  const full = tokenizer.applyChatTemplate(chat, continued ? options : { ...options, addGenerationPrompt: true })
  let n = 0
  while (n < before.length && n < full.length && before[n] === full[n]) n++
  const text = full.slice(n)
  const ids = tokenizer.encode(text, { addSpecialTokens: false })
  if (ids.length && /^\s/.test(tokenizer.decode([ids[0]!])) && !/^\s/.test(text)) ids.shift()
  return ids
}

/**
 * What a cut thought's text left open as code: a code fence open in the
 * thought (inside it backticks are code, so only the fence is closed), or
 * else an inline code span open on its last line, closed by a run of
 * backticks as long as the one that opened it. Fences are read
 * as CommonMark reads them: a line opening with three or more backticks
 * (up to three spaces in) opens one, and only a line of at least as many
 * backticks and nothing else closes it, so backticks inside the code are
 * code. Cut inside open code, LFM3 picks it back up in its answer.
 */
export function openClosers(text: string): string {
  let fence = 0
  // (Windows' and old Macs' line ends are line ends too.)
  const lines = text.replace(/\r\n?/g, "\n").split("\n")
  for (const line of lines.slice(0, -1)) fence = fenceAfter(line, fence)
  const last = lines[lines.length - 1]!
  // (A last line that opens a fence, "```js", is in it; one that closes it is out of it.)
  const open = fenceAfter(last, fence)
  // Inside a fence backticks are code: only the fence is closed.
  if (open > 0) return "\n" + "`".repeat(open)
  // (A last line that closed the fence is its closing line: no span.)
  if (fence > 0) return ""
  // A code span opens with a run of backticks and closes with a run as long (CommonMark).
  let span = 0
  for (const [run] of last.matchAll(/`+/g)) span = span === 0 ? run.length : span === run.length ? 0 : span
  // (Apart from a backtick the thought ends in, or the two runs would read as one.)
  return span === 0 ? "" : (last.endsWith("`") ? " " : "") + "`".repeat(span)
}

/** The fence open after a line (its backtick count, 0 for none), given the one open before it. */
function fenceAfter(line: string, open: number): number {
  const run = /^ {0,3}(`{3,})(.*)$/.exec(line)
  if (open > 0) return run && run[1]!.length >= open && run[2]!.trim() === "" ? 0 : open
  return run && !run[2]!.includes("`") ? run[1]!.length : 0
}
