import assert from "node:assert/strict"
import { describe, test } from "node:test"
import { createThinkingTracker } from "./reply.js"
import { createThinkingBudget, generationPromptTokens, openClosers, ThinkingBudget, utf8Complete } from "./thinking-budget.js"

// Synthetic ids: the thinking delimiters, a newline, and text tokens (one ASCII byte each unless given).
const THINK = 64400, THINK_END = 64401, NL = 10
const markers = { think: THINK, thinkEnd: THINK_END }
const bytes: Record<number, number[]> = { [THINK]: [], [THINK_END]: [], 200: [0xe4], 201: [0xb8, 0x80], 202: [0xe4, 0xb8] }
const bytesOf = (t: number) => Uint8Array.from(bytes[t] ?? [t & 0x7f])
/**
 * A budget after a generation prompt (LFM3's ends in `<think>`, Qwen3.5's in `<think>\n`, none without thinking),
 * fed each token of the reply with the thought as the XML format's reader reads it, as the worker feeds it.
 */
const reading = (limit: number, prefill: number[], message: number[] = [], closersOf?: (text: string) => readonly number[]) => {
  const b = createThinkingBudget(limit, markers, () => prefill, bytesOf, message, [], closersOf)!
  const opened = prefill.lastIndexOf(THINK) > prefill.lastIndexOf(THINK_END)
  const thought = createThinkingTracker({ startsInThinking: opened, format: "lfm3" })
  const decoder = new TextDecoder()
  return Object.assign(b, {
    observe(token: number) {
      const special = token === THINK ? "<think>" : token === THINK_END ? "</think>" : undefined
      const bytes = special ? new TextEncoder().encode(special) : bytesOf(token)
      const text = special ? decoder.decode() + special : decoder.decode(bytes, { stream: true })
      thought.observe(text, bytes, special)
      ThinkingBudget.prototype.observe.call(b, token, thought, () => [])
    }
  })
}
const budget = (limit: number, prefill: number[] = [THINK]) => reading(limit, prefill)
const drain = (b: ReturnType<typeof budget>) => {
  const forced: number[] = []
  for (let token = b.forcedToken; token !== null; token = b.forcedToken) {
    forced.push(token)
    b.observe(token)
  }
  return forced
}

describe("thinking budget, as llama.cpp's reasoning-budget sampler", () => {
  test("an omitted budget leaves generation unchanged, even without markers", () => {
    assert.equal(createThinkingBudget(undefined, { think: null, thinkEnd: null }, () => [], bytesOf), null)
  })

  test("the exact cap forces </think> alone; forced tokens don't count", () => {
    const b = budget(2)
    b.observe(65)
    assert.equal(b.forcedToken, null)
    b.observe(66)
    assert.deepEqual(drain(b), [THINK_END])
    b.observe(67) // The answer is the model's own.
    assert.equal(b.forcedToken, null)
    assert.deepEqual(b.stats, { thinkingTokens: 2, thinkingBudgetTokens: 2, thinkingBudgetExhausted: true })
  })

  test("a natural close spends nothing more and forces nothing", () => {
    const b = budget(5)
    b.observe(65)
    b.observe(THINK_END)
    for (const t of [66, 67, 68, 69, 70, 71]) b.observe(t)
    assert.equal(b.forcedToken, null)
    assert.deepEqual(b.stats, { thinkingTokens: 1, thinkingBudgetTokens: 5, thinkingBudgetExhausted: false })
  })

  test("a </think> written in ordinary tokens doesn't end the budget", () => {
    const b = budget(3)
    for (const t of [65, 66]) b.observe(t) // "</thi", "nk>"
    assert.equal(b.forcedToken, null)
    b.observe(67)
    assert.equal(b.forcedToken, THINK_END)
  })

  test("its end is final: ended once the thought closes, by the budget or the model (the worker refuses a new <think>, unlike llama.cpp's re-arm)", () => {
    const b = budget(1)
    assert.equal(b.ended, false)
    b.observe(65)
    assert.equal(b.ended, false, "forcing isn't the end yet")
    assert.deepEqual(drain(b), [THINK_END])
    assert.equal(b.ended, true)
    b.observe(66)
    b.observe(THINK)
    b.observe(67)
    assert.equal(b.forcedToken, null, "nothing starts again")
    assert.equal(b.stats.thinkingTokens, 1)
    const natural = budget(5)
    natural.observe(65)
    natural.observe(THINK_END)
    assert.equal(natural.ended, true)
  })

  test("at the budget it waits for a whole UTF-8 character before forcing", () => {
    const b = budget(2)
    b.observe(65)
    b.observe(200) // E4: a character's first byte
    assert.equal(b.forcedToken, null)
    b.observe(201) // B8 80: continuation bytes alone count as unfinished, as llama.cpp judges a piece
    assert.equal(b.forcedToken, null)
    b.observe(66)
    assert.deepEqual(drain(b), [THINK_END])
    assert.equal(b.stats.thinkingTokens, 4)
    // A piece that holds a whole character's lead and continuation bytes is whole.
    assert.equal(utf8Complete(Uint8Array.of(0xe4, 0xb8, 0x80)), true)
    assert.equal(utf8Complete(Uint8Array.of(0xe4, 0xb8)), false)
    assert.equal(utf8Complete(new Uint8Array(0)), true)
  })

  test("zero after a prompt ending in <think> forces </think> at the first token (LFM3)", () => {
    const b = budget(0, [1, 2, THINK])
    assert.equal(b.forcedToken, THINK_END)
    assert.deepEqual(drain(b), [THINK_END])
    assert.deepEqual(b.stats, { thinkingTokens: 0, thinkingBudgetTokens: 0, thinkingBudgetExhausted: true })
  })

  test("zero after a prompt ending in <think>\\n forces </think> at the first token: the newline isn't the close (Qwen3.5; llama.cpp master forces its \"\\n</think>\" there, the newline its first piece)", () => {
    const b = budget(0, [1, 2, THINK, NL])
    assert.deepEqual(drain(b), [THINK_END])
    assert.equal(b.ended, true)
  })

  test("zero after a continued message's open thought: its text doesn't take the close's place, the close is still forced (llama.cpp master's sampler counts any prompt token as forced, and the thought goes on)", () => {
    const b = budget(0, [1, THINK, 65, 66])
    assert.equal(b.ended, false)
    assert.deepEqual(drain(b), [THINK_END])
    assert.equal(b.ended, true)
    assert.equal(b.stats.thinkingTokens, 0)
    // A prompt that holds the forced tokens themselves has written them: a message's, then the close.
    const message = reading(0, [THINK, 77], [77, 78])
    assert.deepEqual(drain(message), [78, THINK_END])
    const closed = reading(0, [THINK, 65, THINK_END], [77, 78])
    assert.equal(closed.ended, true)
    assert.equal(closed.forcedToken, null)
  })

  test("the generation prompt's tokens after <think> spend the budget", () => {
    const b = budget(2, [1, THINK, NL])
    b.observe(65)
    assert.equal(b.forcedToken, THINK_END)
    assert.equal(b.stats.thinkingTokens, 1, "the prompt's newline isn't the reply's")
  })

  test("a thought the prompt closed (thinking off) has ended before the reply; one the prompt left out hasn't", () => {
    const closed = budget(0, [1, THINK, THINK_END])
    assert.equal(closed.ended, true)
    assert.equal(closed.forcedToken, null)
    assert.equal(closed.stats.thinkingBudgetExhausted, false)
    const none = budget(0, [1])
    assert.equal(none.ended, false)
    none.observe(THINK)
    assert.equal(none.forcedToken, THINK_END)
    assert.deepEqual(drain(none), [THINK_END])
    assert.equal(none.ended, true)
  })

  test("a message's tokens are forced before </think>, uncounted, after a whole UTF-8 character (llama.cpp's reasoning_budget_message)", () => {
    const message = [77, 78]
    const b = reading(2, [THINK], message)
    b.observe(65)
    b.observe(200) // an unfinished character: the forcing waits
    assert.equal(b.forcedToken, null)
    b.observe(201) // continuation bytes alone: still unfinished, as llama.cpp judges a piece
    assert.equal(b.forcedToken, null)
    b.observe(66)
    assert.deepEqual(drain(b), [77, 78, THINK_END])
    assert.equal(b.ended, true)
    assert.deepEqual(b.stats, { thinkingTokens: 4, thinkingBudgetTokens: 2, thinkingBudgetExhausted: true })
    // Zero after <think>: the message at the first token.
    const zero = reading(0, [1, THINK], message)
    assert.deepEqual(drain(zero), [77, 78, THINK_END])
    // After Qwen3.5's <think>\n the whole message: the newline isn't its first token. (llama.cpp master counts the
    // newline as the first forced token, so its message loses its first token there.)
    const qwen = reading(0, [1, THINK, NL], message)
    assert.deepEqual(drain(qwen), [77, 78, THINK_END])
    // An end tag in the message ends the forcing there.
    const tagged = reading(0, [THINK], [77, THINK_END])
    assert.deepEqual(drain(tagged), [77, THINK_END])
    assert.equal(tagged.ended, true)
  })

  test("a model's budgetCloses: the code the thought's text left open is closed, then the message, then </think>", () => {
    const ascii = (text: string) => [...text].map((c) => c.charCodeAt(0))
    const closers = (text: string) => ascii(openClosers(text))
    const cut = (thought: string, limit = thought.length) => {
      const b = reading(limit, [THINK], ascii("M"), closers)
      for (const t of ascii(thought)) b.observe(t)
      return String.fromCharCode(...drain(b).filter((t) => t !== THINK_END))
    }
    assert.equal(cut("We call\n```\nmove({ cards: "), "\n```M")
    assert.equal(cut("call `addCardsByName({ cards: "), "`M")
    // Inside a fence backticks are code: only the fence is closed.
    assert.equal(cut("in\n```\nf(`a"), "\n```M")
    assert.equal(cut('the player said "add some'), "M")
    assert.equal(cut("plain thought"), "M")
    // Without closersOf the message and the close alone.
    const plain = reading(4, [THINK], ascii("M"))
    for (const t of ascii("```a")) plain.observe(t)
    assert.deepEqual(drain(plain), [...ascii("M"), THINK_END])
  })

  test("openClosers: fences as CommonMark reads them, else an inline span; a closed fence or span leaves nothing; quotes aren't closed", () => {
    assert.equal(openClosers("We need\n```\nmoveCardsToBoard = (_: {\n // cards: "), "\n```")
    assert.equal(openClosers("x\n```js\na `b"), "\n```")
    assert.equal(openClosers("done `b` ok"), "")
    assert.equal(openClosers("first line `open\nsecond line"), "")
    assert.equal(openClosers('she said "hello'), "")
    // Backticks inside the code are code, and only a line of at least as many backticks closes the fence.
    assert.equal(openClosers('```python\nprint("```")\n```\nThen we'), "")
    assert.equal(openClosers('```python\nprint("```")\nx = 1'), "\n```")
    assert.equal(openClosers("````md\n```\ninner"), "\n````")
    assert.equal(openClosers("```js\nfoo\n```  "), "")
    // Backticks in the middle of a line open no fence: a code span, closed by a run as long.
    assert.equal(openClosers("Use ``` here inline"), "```")
    assert.equal(openClosers("a ``x ` y"), "``")
    assert.equal(openClosers("a ``x`` and `y"), "`")
    // A run the thought ends in stays apart from the closing one.
    assert.equal(openClosers("a ``x `"), " ``")
    // Windows' and old Macs' line ends.
    assert.equal(openClosers("x\r\n```js\r\nfoo"), "\n```")
    assert.equal(openClosers("```js\r\nfoo\r\n```\r\nok"), "")
    assert.equal(openClosers("x\r```js\rfoo"), "\n```")
  })

  test("a continued message's thought counts for the closers: a fence it opened is closed, one it closed isn't reopened", () => {
    const ascii = (text: string) => [...text].map((c) => c.charCodeAt(0))
    const closers = (text: string) => ascii(openClosers(text))
    const cut = (prompt: string, reply: string) => {
      const b = reading(prompt.length + reply.length, [THINK, ...ascii(prompt)], ascii("M"), closers)
      for (const t of ascii(reply)) b.observe(t)
      return String.fromCharCode(...drain(b).filter((t) => t !== THINK_END))
    }
    assert.equal(cut("```js\n", "foo"), "\n```M")
    assert.equal(cut("```js\nfoo\n", "```\nok"), "M")
    // A budget the prompt's thought already spent: what closes all of it, not its text up to the budget.
    const spent = reading(1, [THINK, ...ascii("Test\n```js\nfoo")], ascii("M"), closers)
    assert.equal(String.fromCharCode(...drain(spent).filter((t) => t !== THINK_END)), "\n```M")
    // Even where a token of the prompt's thought is the message's first: the closers come first all the same.
    const nl = ascii("\n\nM")
    for (const [thought, closer] of [["Test\n\n```js\nfoo", "\n```"], ["Test\n\ncall `f(", "`"]] as const) {
      const matched = reading(1, [THINK, ...ascii(thought)], nl, closers)
      assert.equal(String.fromCharCode(...drain(matched).filter((t) => t !== THINK_END)), closer + "\n\nM", thought)
    }
  })

  test("a speculative batch stops acceptance immediately at the cap", () => {
    const b = budget(2)
    b.observe(65)
    let kept = 1
    let next = -1
    for (const token of [66, 67, 68]) {
      const forced = b.forcedToken
      if (forced !== null) { next = forced; break }
      kept++
      b.observe(token)
    }
    assert.equal(kept, 2)
    assert.equal(next, THINK_END)
  })

  test("rejects invalid budgets and missing or invalid single-token delimiters", () => {
    for (const limit of [-1, 0.5, NaN, Infinity, -Infinity, Number.MAX_SAFE_INTEGER + 1]) {
      assert.throws(() => createThinkingBudget(limit, markers, () => [], bytesOf), /nonnegative safe integer/)
    }
    for (const invalid of [
      { think: null, thinkEnd: 64401 }, { think: 64400, thinkEnd: null },
      { think: 1, thinkEnd: 1 }, { think: -1, thinkEnd: 2 },
      { think: 1, thinkEnd: 2.5 }, { think: NaN, thinkEnd: 2 }
    ]) {
      assert.throws(() => createThinkingBudget(1, invalid, () => [], bytesOf), /single-token/)
    }
  })
})

describe("generationPromptTokens", () => {
  type M = { role: string; content: string; reasoning_content?: string }
  type O = { addGenerationPrompt?: boolean; continueFinalMessage?: boolean }
  // A ChatML-like template: one id per character, <think> and </think> as one id each.
  const tokenizer = (opening: string) => ({
    applyChatTemplate: (messages: M[], o: O = {}) => {
      let text = messages.map((m) => `<|${m.role}|>${m.reasoning_content !== undefined ? `<think>${m.reasoning_content}</think>` : ""}${m.content}|`).join("")
      if (o.continueFinalMessage) {
        const last = messages[messages.length - 1]!
        text = messages.slice(0, -1).map((m) => `<|${m.role}|>${m.content}|`).join("") + `<|assistant|><think>${last.reasoning_content ?? ""}`
      } else if (o.addGenerationPrompt) text += `<|assistant|>${opening}`
      return text
    },
    encode: (text: string) => {
      const ids: number[] = []
      for (let i = 0; i < text.length; i++) {
        if (text.startsWith("<think>", i)) { ids.push(THINK); i += 6 }
        else if (text.startsWith("</think>", i)) { ids.push(THINK_END); i += 7 }
        else ids.push(text.charCodeAt(i))
      }
      return ids
    },
    decode: (ids: ArrayLike<number>) => String.fromCharCode(...Array.from(ids))
  })
  const chat: M[] = [{ role: "user", content: "hi" }]

  test("is what add_generation_prompt adds", () => {
    const ids = generationPromptTokens(tokenizer("<think>\n"), chat, { addGenerationPrompt: true })
    assert.deepEqual(ids.slice(-2), [THINK, NL])
    assert.equal(ids[0], "<".charCodeAt(0))
  })

  test("a continued message's opening and thought", () => {
    const ids = generationPromptTokens(tokenizer(""), [...chat, { role: "assistant", content: "", reasoning_content: "ab" }], { continueFinalMessage: true })
    assert.deepEqual(ids.slice(-3), [THINK, 97, 98])
  })
})
