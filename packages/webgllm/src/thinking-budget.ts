/**
 * A thinking budget, as llama.cpp's reasoning-budget sampler keeps it
 * (llama.cpp common/reasoning-budget.cpp): idle until a `<think>`, then
 * counting the thought's tokens down; at the budget it waits for a whole
 * UTF-8 character, then forces `</think>`; a `</think>` the model writes
 * ends it early, and so does another end tag of the chat format (the XML
 * format's `<tool_call>`). Forced delimiters still consume the total output limit.
 *
 * Once the thought has ended (`ended`), the worker refuses `<think>` for
 * the rest of the reply, so the budget's end is final. A deliberate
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
  /** What's being forced: `forced`, or the rest of a close written as text the budget ran out in (see observeText). */
  private forcing: readonly number[] = []
  /**
   * What's forced at the budget: a message's tokens, then the chat format's end tag, as llama.cpp's server
   * passes them (reasoning_budget_forced, tools/server/server-schema.cpp). The forced tokens don't count.
   */
  private readonly forced: readonly number[]
  /** How many of `forced` are the message's. */
  private readonly messageLength: number
  private tokens = 0
  /** The thought's tokens the generation prompt holds (a continued message's reasoning), which spend the budget too. */
  private prefilled = 0
  private exhausted = false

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
    private readonly otherEnds: readonly number[] = []
  ) {
    this.remaining = limit
    this.forced = [...message, thinkEnd]
    this.forcing = this.forced
    this.messageLength = message.length
  }

  /** Whether a token ends the thought (llama.cpp's end_matcher, single-token end tags). */
  private ends(token: number) { return token === this.thinkEnd || this.otherEnds.includes(token) }

  /**
   * Whether the thought has ended, closed by the budget or by the model (or
   * by the prompt, as a template with thinking off closes it): `<think>` is
   * refused from here on (see the class).
   */
  get ended() { return this.state === "done" }

  /** The token the budget forces next (the sampler's other tokens are refused), or null. */
  get forcedToken(): number | null {
    return this.state === "forcing" && this.at < this.forcing.length ? this.forcing[this.at]! : null
  }

  /** Whether the token forced next is the close's (the end tag, or the rest of a close written as text), not the message's. */
  get forcingClose(): boolean {
    return this.forcedToken !== null && (this.forcing !== this.forced || this.at >= this.messageLength)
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
      if (this.state === "forcing" && !this.ends(token) && token !== this.forcing[this.at]) continue
      this.accept(token)
    }
    // (As llama.cpp's prefill spends it: the reply's thought has what's left, whichever way its tokens are counted.)
    if (this.state === "counting" || this.state === "waiting") this.prefilled = this.limit - this.remaining
  }

  /**
   * A token of the reply where the chat format's tags are text (LFM2's: its
   * reply reader matches `<think>` and `</think>` written in any tokens,
   * common/parsers/lfm2.cpp, p.literal), with the thought as that reader
   * reads it after the token: whether the reply is in one, and how many of
   * the reply's tokens it holds (a token wholly inside a tag is none; one
   * with text after `<think>` or before `</think>` is one). The budget opens,
   * counts and ends with that thought: a `<think>` or `</think>` written in
   * ordinary tokens opens or ends it as the token would, and nothing is
   * forced past the reader's close. A deliberate deviation from llama.cpp
   * master, whose budget matches the tags' tokens alone: a thought opened in
   * text ran unbounded there while its parser read it as reasoning, and one
   * closed in text was still counted, its forced close landing in the answer.
   *
   * The thought's end may be the start of a `</think>` (`closing` bytes of
   * it, in `held` tokens wholly of it): those tokens aren't the thought's
   * until the reply shows they aren't the close. If they could take the
   * budget past its end, or the budget runs out with the start of a close
   * written, the close is completed in text (`completeClose`: the rest of
   * `</think>`, as tokens), with no message in the middle of the tag; the
   * reasoning holds no part of it, and the count is the reader's.
   */
  observeText(token: number, thought: { thinking: boolean; tokens: number; held: number; closing: number }, completeClose: (held: number) => readonly number[]) {
    if (this.spent) this.exhausted = true
    switch (this.state) {
      case "idle":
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
        if (!thought.thinking || this.ends(token) || this.at >= this.forcing.length) this.state = "done"
    }
  }

  /** The thought's tokens so far, as the reader counts them: at the budget, after a whole UTF-8 character, the forcing. */
  private count(token: number, thought: { tokens: number; held: number; closing: number }, completeClose: (held: number) => readonly number[]) {
    // (Its tokens the reader knows are the thought's: not those held as the start of a close.)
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

  /** A token of the reply. Only emitted tokens count; rejected drafts and pipeline guesses never do. */
  observe(token: number) {
    if ((this.state === "counting" || this.state === "waiting") && !this.ends(token)) this.tokens++
    // (A budget the reply runs out of; one a prompt's own close ended isn't.)
    if (this.spent) this.exhausted = true
    this.accept(token)
  }

  private startCounting() {
    this.state = "counting"
    this.remaining = this.limit
    if (this.remaining <= 0) this.force()
  }

  private force() {
    this.state = "forcing"
    this.forcing = this.forced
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
  otherEnds: readonly number[] = []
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
  const budget = new ThinkingBudget(limit, think, thinkEnd, bytesOf, message, otherEnds)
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
