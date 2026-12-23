import assert from "node:assert/strict"
import { test } from "node:test"
import type { Constraint } from "./constraint/index.js"
import { callVocab, ToolCallGrammar } from "./tool-call-grammar.js"
import type { ChatTool } from "./tokenizer.js"

// A vocabulary of every printable ASCII byte and newline (ids = the byte),
// some longer pieces, and special tokens from 1000.
const pieces = ["\n<function=", "get_weather", "<parameter=", ">\n", "\n</parameter>\n", "</function>\n", "Oslo", "Oslo\n", "city", "units", "(", ")", "=", "[", "]", ", ", "12", "get_time", "</think", ">.", "</think>.", "</think>\n", "</thi", "nk> ok"]
const START = 1000, END = 1001, EOS = 1002, THINK = 1003, THINK_END = 1004
const texts = new Map<number, string>()
for (let b = 32; b < 127; b++) texts.set(b, String.fromCharCode(b))
texts.set(10, "\n")
pieces.forEach((p, i) => texts.set(200 + i, p))
const specials = new Set([START, END, EOS, THINK, THINK_END])
const tokenizer = {
  vocabSize: 1005,
  tokenBytes: (id: number) => new TextEncoder().encode(texts.get(id) ?? ""),
  isSpecial: (id: number) => specials.has(id)
}
const idOf = (text: string) => [...texts].find(([, t]) => t === text)![0]
const allowed = (mask: Uint32Array | null, id: number) => !!mask && (mask[id >>> 5] & (1 << (id & 31))) !== 0

/** A JSON constraint for integers: digits, complete after one. */
function digits(): Constraint {
  let n = 0
  const make = (): Constraint => ({
    vocabSize: 1005,
    eosTokenId: EOS,
    get complete() { return n > 0 },
    computeMask() {
      const m = new Uint32Array(Math.ceil(1005 / 32))
      for (let b = 48; b < 58; b++) m[b >>> 5] |= 1 << (b & 31)
      const twelve = idOf("12")
      m[twelve >>> 5] |= 1 << (twelve & 31)
      if (n > 0) m[EOS >>> 5] |= 1 << (EOS & 31)
      return m
    },
    accept() { n++ },
    clone: () => make(),
    dispose() {}
  })
  return make()
}

const weather: ChatTool = {
  type: "function",
  function: {
    name: "get_weather",
    description: "",
    parameters: { type: "object", properties: { city: { type: "string" }, days: { type: "integer" } }, required: ["city"] }
  }
}
const time: ChatTool = { type: "function", function: { name: "get_time", description: "", parameters: {} } }

function grammar(format: "lfm3" | "lfm2", parallel = true, tools = [weather, time]) {
  return new ToolCallGrammar({
    format, tools, parallel, vocab: callVocab(tokenizer), start: START, end: END, eog: [EOS], think: THINK, thinkEnd: THINK_END,
    startsInThinking: false, json: async () => digits()
  })
}

/** Writes `text` one known piece or byte at a time, checking each against the mask. */
async function write(g: ToolCallGrammar, tokens: Array<number | string>) {
  for (const t of tokens) {
    const piece = typeof t === "string" ? [...texts].find(([, text]) => text === t)?.[0] : undefined
    const ids = typeof t === "number" ? [t] : piece !== undefined ? [piece] : [...t].map((c) => c.charCodeAt(0))
    for (const id of ids) {
      await g.ready()
      assert.ok(allowed(g.mask(), id), `${JSON.stringify(texts.get(id))} should be allowed`)
      g.observe(id)
    }
  }
}

test("outside a call nothing is constrained; in a thought, the XML marker ends it and starts the call (LFM2's doesn't)", async () => {
  const g = grammar("lfm3")
  assert.equal(g.mask(), null)
  g.observe(THINK)
  for (const c of "plan") g.observe(c.charCodeAt(0))
  g.observe(START)
  assert.equal(g.calling, true, "llama.cpp's qwen3-coder: <tool_call> ends the reasoning")
  await write(g, ["\n<function=", "get_time", ">\n", "</function>\n", END])
  const lfm2 = grammar("lfm2")
  lfm2.observe(THINK)
  lfm2.observe(START)
  assert.equal(lfm2.calling, false, "LFM2's reasoning ends at </think> alone")
  lfm2.observe(THINK_END)
  lfm2.observe(START)
  assert.equal(lfm2.calling, true)
})

test("LFM2: a <think> opens a thought only where the reply reader opens one: at the start of the reply", async () => {
  const say = (g: ToolCallGrammar, parts: Array<number | string>) => {
    for (const part of parts) for (const id of typeof part === "number" ? [part] : [...part].map((c) => c.charCodeAt(0))) g.observe(id)
  }
  // After answer text, <think> is text to the reader, so a call after it is a call.
  for (const think of [THINK, "<think>"]) {
    const g = grammar("lfm2")
    say(g, ["Hello", think])
    g.observe(START)
    assert.equal(g.calling, true)
  }
  // At the very start it opens a thought; after whitespace it's text (llama.cpp's lfm2 parser: no space before <think>).
  for (const lead of ["", " \n"]) {
    for (const think of [THINK, "<think>"]) {
      const g = grammar("lfm2")
      say(g, [lead, think])
      g.observe(START)
      assert.equal(g.calling, lead !== "")
    }
  }
  // A marker after text that could have begun a tag ("<thi") is answer text too.
  {
    const g = grammar("lfm2")
    say(g, ["<thi", THINK])
    g.observe(START)
    assert.equal(g.calling, true)
  }
  // A special token the reader sees as text ("<|im_start|>") before the marker: the marker is answer text.
  {
    const g = grammar("lfm2")
    g.observe(999, "<|im_start|>")
    g.observe(THINK)
    g.observe(START)
    assert.equal(g.calling, true)
  }
  // After a thought has closed, another <think> is text too.
  const g = grammar("lfm2")
  say(g, [THINK, "plan", THINK_END, THINK, "x"])
  g.observe(START)
  assert.equal(g.calling, true)
})

test("a required XML call (llama.cpp PR #33877): after the thinking, at most one line of 256 characters, then the call", async () => {
  const required = (startsInThinking: boolean, opensThinking: boolean, format: "lfm3" | "lfm2" = "lfm3") => new ToolCallGrammar({
    format, tools: [weather, time], parallel: true, vocab: callVocab(tokenizer), start: START, end: END, eog: [EOS], think: THINK, thinkEnd: THINK_END,
    startsInThinking, required: true, opensThinking, json: async () => digits()
  })
  // One line, then whitespace, then the call; the reply's end isn't among the tokens.
  {
    const g = required(false, false)
    assert.equal(g.holding, true)
    await g.ready()
    assert.ok(allowed(g.mask(), START) && allowed(g.mask(), "L".charCodeAt(0)) && !allowed(g.mask(), EOS))
    await write(g, ["Let me call it.", "\n", START, "\n<function=", "get_time", ">\n", "</function>\n", END])
    assert.equal(g.calling, false, "the call closed")
  }
  // A second line, or `<`, isn't allowed.
  {
    const g = required(false, false)
    await write(g, ["Hello!", "\n"])
    await g.ready()
    assert.ok(!allowed(g.mask(), "H".charCodeAt(0)) && allowed(g.mask(), START))
    const h = required(false, false)
    await write(h, ["a"])
    await h.ready()
    assert.ok(!allowed(h.mask(), "<".charCodeAt(0)))
  }
  // 256 characters, not 257 (characters, not bytes).
  {
    const g = required(false, false)
    await write(g, ["a".repeat(256)])
    await g.ready()
    assert.ok(!allowed(g.mask(), "a".charCodeAt(0)) && allowed(g.mask(), 10) && allowed(g.mask(), START))
  }
  // A model that writes its own <think> may open a thought first; thinking is free, and the line comes after it.
  {
    const g = required(false, true)
    await g.ready()
    assert.ok(allowed(g.mask(), THINK))
    g.observe(THINK)
    assert.equal(g.mask(), null, "thinking is free (the handler keeps the reply from ending)")
    assert.equal(g.holding, false)
    for (const c of "plan\nmore") g.observe(c.charCodeAt(0))
    g.observe(THINK_END)
    await g.ready()
    assert.equal(g.holding, true)
    assert.ok(allowed(g.mask(), "S".charCodeAt(0)) && allowed(g.mask(), START) && !allowed(g.mask(), THINK))
  }
  // A reply the template opens in a thought: free until it closes.
  {
    const g = required(true, false)
    assert.equal(g.mask(), null)
    g.observe(THINK_END)
    await write(g, ["\n", "\n", "Sure.", " ", START])
    assert.equal(g.calling, true)
  }
  // LFM2: any text before the call, as llama.cpp master's lfm2 grammar has it (#37).
  assert.equal(required(false, false, "lfm2").mask(), null)
  // Not required ("auto"): nothing is constrained outside a call.
  assert.equal(grammar("lfm3").mask(), null)
  assert.equal(grammar("lfm3").holding, false)
})

test("XML: required parameters in any order (schema order past 6), then optional ones in any order, repeats allowed", async () => {
  const props = (n: number) => Object.fromEntries(Array.from({ length: n }, (_, i) => [`p${i}`, { type: "string" }]))
  const tool = (n: number): ChatTool => ({ type: "function", function: { name: "get_weather", description: "", parameters: { type: "object", properties: { ...props(n), units: { type: "string" } }, required: Object.keys(props(n)) } } })
  const g = grammar("lfm3", true, [tool(2)])
  g.observe(START)
  await write(g, ["\n<function=", "get_weather", ">\n", "<parameter=", "p", "1", ">", "x", "\n</parameter>\n"])
  await g.ready()
  assert.ok(!allowed(g.mask(), idOf("</function>\n")), "p0 still required")
  await write(g, ["<parameter=", "p", "0", ">", "x", "\n</parameter>\n", "<parameter=", "units", ">", "x", "\n</parameter>\n", "<parameter=", "units", ">", "y", "\n</parameter>\n", "</function>\n", END])
  // Past 6, the schema's order.
  const h = grammar("lfm3", true, [tool(7)])
  h.observe(START)
  await write(h, ["\n<function=", "get_weather", ">\n", "<parameter=", "p"])
  await h.ready()
  assert.ok(allowed(h.mask(), "0".charCodeAt(0)) && !allowed(h.mask(), "1".charCodeAt(0)))
})

test("XML: a call to an offered tool, required parameters first, strings raw, other values held to their schema", async () => {
  const g = grammar("lfm3")
  g.observe(START)
  await g.ready()
  assert.ok(allowed(g.mask(), idOf("\n<function=")))
  assert.ok(!allowed(g.mask(), "x".charCodeAt(0)))
  await write(g, ["\n<function=", "get_weather", ">\n"])
  // `city` is required: it comes first, and the function can't close before it.
  await g.ready()
  assert.ok(!allowed(g.mask(), idOf("</function>\n")))
  await write(g, ["<parameter=", "city", ">\n"])
  // A raw string: any text, up to its closing tag; the token spanning both is fine.
  await g.ready()
  assert.ok(allowed(g.mask(), "<".charCodeAt(0)), "raw text may hold <")
  assert.ok(!allowed(g.mask(), START), "no special tokens in raw text")
  await write(g, ["Oslo", "\n</parameter>\n"])
  await write(g, ["<parameter=", "days", ">\n"])
  // An integer: digits only, then its closing tag once it's a whole value.
  await g.ready()
  assert.ok(!allowed(g.mask(), "x".charCodeAt(0)))
  assert.ok(!allowed(g.mask(), idOf("\n</parameter>\n")), "a value can't be empty")
  await write(g, ["12"])
  await g.ready()
  assert.ok(allowed(g.mask(), idOf("\n</parameter>\n")))
  assert.ok(!allowed(g.mask(), EOS))
  await write(g, ["\n</parameter>\n", "</function>\n"])
  await g.ready()
  assert.deepEqual([...Array(1005).keys()].filter((id) => allowed(g.mask(), id)), [END])
  g.observe(END)
  assert.equal(g.calling, false)
  // After the call: the reply ends, or (parallel) another call follows.
  assert.ok(allowed(g.mask(), EOS) && allowed(g.mask(), START) && allowed(g.mask(), 10))
  assert.ok(!allowed(g.mask(), "x".charCodeAt(0)))
  const one = grammar("lfm3", false)
  one.observe(START)
  await write(one, ["\n<function=", "get_time", ">\n", "</function>\n", END])
  assert.ok(allowed(one.mask(), EOS) && !allowed(one.mask(), START), "one call only")
  assert.ok(allowed(one.mask(), 10), "whitespace after it, as llama.cpp's p.space()")
  await write(one, ["\n"])
  assert.ok(allowed(one.mask(), EOS) && !allowed(one.mask(), "x".charCodeAt(0)))
})

test("XML: a split parameter close checks what follows its final newline", async () => {
  const end = "\n</parameter>\n"
  for (let cut = 1; cut < end.length; cut++) {
    const rest = end.slice(cut)
    const extra = [rest + "</function>\n", rest + "x", "x" + end + "x", "x" + end + "</function>\n"]
    const vocab = callVocab({
      ...tokenizer,
      tokenBytes: (id) => extra[id - 500] ? new TextEncoder().encode(extra[id - 500]) : tokenizer.tokenBytes(id)
    })
    const g = new ToolCallGrammar({
      format: "lfm3", tools: [weather], parallel: true, vocab, start: START, end: END, eog: [EOS],
      think: THINK, thinkEnd: THINK_END, startsInThinking: false, json: async () => digits()
    })
    g.observe(START)
    await write(g, ["\n<function=", "get_weather", ">\n", "<parameter=", "city", ">", "Oslo", end.slice(0, cut)])
    await g.ready()
    const mask = g.mask()
    assert.deepEqual(extra.map((_, i) => allowed(mask, 500 + i)), [true, false, false, true])
    assert.ok(allowed(mask, idOf("Oslo")) && !allowed(mask, END))
    await write(g, [500, END, EOS])
  }
})

test("XML: a string value needn't start with a newline; a JSON value does (llama.cpp's grammar)", async () => {
  const g = grammar("lfm3")
  g.observe(START)
  await write(g, ["\n<function=", "get_weather", ">\n", "<parameter=", "city", ">", "Oslo", "\n</parameter>\n", "<parameter=", "days", ">"])
  await g.ready()
  assert.ok(!allowed(g.mask(), "1".charCodeAt(0)) && allowed(g.mask(), 10))
})

test("XML: no tool that wasn't offered, no parameter it doesn't have", async () => {
  const g = grammar("lfm3", true, [time])
  g.observe(START)
  await g.ready()
  await write(g, ["\n<function="])
  await g.ready()
  assert.ok(!allowed(g.mask(), idOf("get_weather")))
  assert.ok(allowed(g.mask(), idOf("get_time")))
  await write(g, ["get_time", ">\n"])
  await g.ready()
  assert.ok(!allowed(g.mask(), idOf("<parameter=")), "get_time takes no parameters")
})

test("Python style: [name(key=value, ...)], strings quoted either way, other values held to their schema", async () => {
  const g = grammar("lfm2")
  g.observe(START)
  await write(g, ["[", "get_weather", "(", "city", "="])
  await g.ready()
  assert.ok(allowed(g.mask(), "'".charCodeAt(0)) && allowed(g.mask(), '"'.charCodeAt(0)))
  assert.ok(!allowed(g.mask(), "O".charCodeAt(0)), "a string is quoted")
  await write(g, ["'", "Oslo", "'", ", ", "days", "=", "12"])
  await g.ready()
  assert.ok(allowed(g.mask(), idOf(")")))
  await write(g, [")"])
  // Parallel: another call, or the list ends.
  await g.ready()
  assert.ok(allowed(g.mask(), idOf(", ")) && allowed(g.mask(), idOf("]")))
  await write(g, ["]", END])
  assert.ok(allowed(g.mask(), EOS) && !allowed(g.mask(), START), "the reply ends after the list")
})

// The same vocabulary with LFM3's tags as added tokens that aren't special (`"special": false` in its tokenizer.json):
// they have their text, as the tokenizer gives it.
const TAGS: Record<number, string> = { [START]: "<tool_call>", [END]: "</tool_call>", [THINK]: "<think>", [THINK_END]: "</think>" }
const tagTokenizer = {
  vocabSize: 1005,
  tokenBytes: (id: number) => new TextEncoder().encode(TAGS[id] ?? texts.get(id) ?? ""),
  isSpecial: (id: number) => id === EOS
}
const tagGrammar = (startsInThinking: boolean, parallel = true, mode: { required?: boolean; thinks?: boolean; tagsText?: boolean } = {}) => new ToolCallGrammar({
  format: "lfm3", tools: [weather, time], parallel, vocab: callVocab(mode.tagsText === false ? tokenizer : tagTokenizer), start: START, end: END, eog: [EOS],
  think: THINK, thinkEnd: THINK_END, startsInThinking, required: mode.required, thinks: mode.thinks ?? true, json: async () => digits()
})
/** A reply's tokens: ids as they are, a known piece as its token, other text byte by byte. */
const tokensOf = (parts: Array<number | string>) => parts.flatMap((p) => {
  if (typeof p === "number") return [p]
  const piece = [...texts].find(([, text]) => text === p)?.[0]
  return piece !== undefined ? [piece] : [...p].map((c) => c.charCodeAt(0))
})

test("XML tags that aren't special tokens: a second <tool_call> after a call is a call, after whitespace or none (llama.cpp's p.token)", async () => {
  const call = ["\n<function=", "get_time", ">\n", "</function>\n", END]
  for (const between of [["\n\n"], ["\n", "\n"], [" "], []]) {
    const g = tagGrammar(false)
    g.observe(START)
    await write(g, [...call, ...between, START, ...call, EOS])
  }
  // One call per reply: no second.
  const one = tagGrammar(false, false)
  one.observe(START)
  await write(one, [...call, "\n"])
  await one.ready()
  assert.ok(!allowed(one.mask(), START) && allowed(one.mask(), EOS))
})

test("XML: the call's tags are opaque, never text in a value, though they aren't special tokens; the thinking's are text there", async () => {
  // llama.cpp master names <tool_call> and </tool_call> in its qwen3-coder grammar (p.token), so they only match its
  // token rules (src/llama-grammar.cpp, `tok.opaque`); an automatic call's grammar doesn't name the thinking's tags.
  const g = tagGrammar(false)
  g.observe(START)
  await write(g, ["\n<function=", "get_weather", ">\n", "<parameter=", "city", ">", "Oslo"])
  await g.ready()
  assert.ok(!allowed(g.mask(), START) && !allowed(g.mask(), END))
  assert.ok(allowed(g.mask(), THINK) && allowed(g.mask(), THINK_END))
  assert.throws(() => g.observe(END), /didn't allow/)
  await write(g, [THINK_END, "\n</parameter>\n", "<parameter=", "days>\n"])
  await g.ready()
  assert.ok(!allowed(g.mask(), START) && !allowed(g.mask(), END), "nor in a JSON value")
})

test("XML: with a required call the thinking's tags are opaque in a value too, where the template thinks (llama.cpp's grammar holds the reasoning)", async () => {
  // A required call's grammar isn't lazy in llama.cpp master: it holds the whole reply, the reasoning's p.token("<think>")
  // and p.token("</think>") included, so they're named and opaque everywhere in it (common_peg_arena::build_grammar).
  for (const thinks of [true, false]) {
    const g = tagGrammar(false, true, { required: true, thinks })
    await write(g, [START, "\n<function=", "get_weather", ">\n", "<parameter=", "city", ">", "Oslo"])
    await g.ready()
    assert.ok(!allowed(g.mask(), START) && !allowed(g.mask(), END))
    assert.equal(allowed(g.mask(), THINK) && allowed(g.mask(), THINK_END), !thinks, `thinks ${thinks}: in a raw string`)
    if (thinks) assert.throws(() => g.observe(THINK_END), /didn't allow/)
    await write(g, ["\n</parameter>\n", "<parameter=", "days>\n"])
    await g.ready()
    assert.ok(!allowed(g.mask(), THINK) && !allowed(g.mask(), THINK_END) && !allowed(g.mask(), START), `thinks ${thinks}: in a JSON value`)
    await write(g, ["12", "\n</parameter>\n", "</function>\n", END, EOS])
  }
})

test("at every step of a call, every token the mask allows is taken in, and every other is refused (tags special or not, automatic or required, thinking on or off)", async () => {
  const weatherCall = ["\n<function=", "get_weather", ">\n", "<parameter=", "city", ">", "Oslo", "\n</parameter>\n", "<parameter=", "days>\n", "12", "\n</parameter>\n", "</function>\n", END]
  const timeCall = ["\n<function=", "get_time", ">\n", "</function>\n", END]
  const replies: Array<Array<number | string>> = [
    [START, ...weatherCall, EOS],
    [START, ...weatherCall, "\n\n", START, ...timeCall, EOS],
    [START, ...timeCall, START, ...weatherCall, EOS],
    ["ok", "\n", START, ...timeCall, EOS]
  ]
  const ids = [...Array(1005).keys()].filter((id) => tagTokenizer.tokenBytes(id).length || id === EOS)
  const said = (t: number) => TAGS[t] ?? texts.get(t) ?? String(t)
  for (const required of [false, true]) {
    for (const tagsText of [false, true]) {
      for (const thinking of [false, true]) {
        for (const reply of replies) {
          const make = () => tagGrammar(thinking, true, { required, tagsText })
          const tokens = tokensOf([...(thinking ? ["plan", THINK_END, "\n"] : []), ...reply])
          const firstCall = tokens.indexOf(START)
          // A grammar that took in the reply's first `n` tokens.
          const after = async (n: number) => {
            const g = make()
            for (const t of tokens.slice(0, n)) {
              await g.ready()
              g.observe(t)
            }
            await g.ready()
            return g
          }
          for (let i = 0; i < tokens.length; i++) {
            const mask = (await after(i)).mask()
            // (Outside a call, and in a required call's thinking, nothing is held: no mask, and every token is taken in.)
            if (mask === null) continue
            const before = i <= firstCall
            for (const id of ids) {
              // Before a required call, a token with no text there but its marker (the end of generation, the tags) leaves
              // the preamble as it is: the mask alone refuses it (the handler's, with the end of the reply).
              if (before && id !== START && [EOS, END, THINK, THINK_END].includes(id)) continue
              const g = await after(i)
              let taken = true
              try {
                g.observe(id)
              } catch {
                taken = false
              }
              // (Before a required call the grammar throws on nothing: text the preamble refuses leaves nothing held.)
              if (before) taken &&= g.holding
              const at = `required ${required}, tags ${tagsText ? "text" : "special"}, thinking ${thinking}: ${JSON.stringify(tokens.slice(0, i).map(said).join(""))} then ${JSON.stringify(said(id))}`
              assert.equal(taken, allowed(mask, id), at)
            }
          }
        }
      }
    }
  }
})

test("the vocabulary is read once per tokenizer", () => {
  assert.equal(callVocab(tokenizer), callVocab(tokenizer))
  const vocab = callVocab(tokenizer)
  assert.ok(!vocab.order.includes(START), "special tokens aren't text")
  assert.ok(vocab.whitespace.includes(10))
})

test("Python style, as llama.cpp's python_style_tool_calls: any order, repeats, none required, values any Python or JSON value", async () => {
  const g = grammar("lfm2")
  g.observe(START)
  await write(g, ["[", "get_weather", "("])
  await g.ready()
  // A tool with parameters takes at least one; none is required (the undeclared form still takes `get_weather()`).
  assert.ok(allowed(g.mask(), idOf(")")))
  await write(g, ["days", "=", "'", "Oslo", "'", ", ", "days", "=", "[", "]"])
  await g.ready()
  assert.ok(allowed(g.mask(), idOf(")")), "days repeated, held to no schema")
  await write(g, [", ", "city", "=", "'", "Oslo", "'", ")", "]", END])
  // A string parameter is quoted; True, None and JSON literals go elsewhere.
  const h = grammar("lfm2")
  h.observe(START)
  await write(h, ["[", "get_weather", "(", "days", "=", "True", ",", " ", "days", "=", "null", ")", "]", END])
  // (Checked restricted to the offered tools: the undeclared form takes any value.)
  const quotedOnly = new ToolCallGrammar({
    format: "lfm2", tools: [weather], restricted: true, parallel: true, vocab: callVocab(tokenizer), start: START, end: END, eog: [EOS], think: THINK, thinkEnd: THINK_END,
    startsInThinking: false, json: async () => digits()
  })
  quotedOnly.observe(START)
  await write(quotedOnly, ["[", "get_weather", "(", "city", "="])
  await quotedOnly.ready()
  assert.ok(!allowed(quotedOnly.mask(), "1".charCodeAt(0)), "city is a string: quoted")
  assert.ok(allowed(quotedOnly.mask(), "'".charCodeAt(0)) && allowed(quotedOnly.mask(), '"'.charCodeAt(0)))
  // A tool that wasn't offered may be called (llama.cpp's undeclared calls), unless the call is restricted to named tools.
  const any = grammar("lfm2")
  any.observe(START)
  await write(any, ["[", "o", "t", "h", "e", "r", "(", "x", "=", "12", ")", "]", END])
  const named = new ToolCallGrammar({
    format: "lfm2", tools: [time], restricted: true, parallel: true, vocab: callVocab(tokenizer), start: START, end: END, eog: [EOS], think: THINK, thinkEnd: THINK_END,
    startsInThinking: false, json: async () => digits()
  })
  named.observe(START)
  await write(named, ["["])
  await named.ready()
  assert.ok(!allowed(named.mask(), "o".charCodeAt(0)) && allowed(named.mask(), idOf("get_time")))
})

test("a parameter's references resolve against the whole tool, and a root $ref is followed to its object", async () => {
  const { toolSchema, valueSchema, mayBeString } = await import("./tool-schemas.js")
  const local = toolSchema({ type: "function", function: { name: "f", parameters: { type: "object", properties: { a: { type: "integer", minimum: 1 }, b: { $ref: "#/properties/a" } }, required: ["b"] } } })
  assert.deepEqual(valueSchema(local, local.properties[1]![1]), { type: "integer", minimum: 1 })
  // It compiles with the real JSON constraint (the reference alone didn't resolve).
  const { validateStructuredValue } = await import("./constraint/index.js")
  assert.equal(await validateStructuredValue(valueSchema(local, local.properties[1]![1]), 3), true)
  assert.equal(await validateStructuredValue(valueSchema(local, local.properties[1]![1]), 0), false)
  const rooted = toolSchema({
    type: "function",
    function: { name: "g", parameters: { $ref: "#/$defs/args", $defs: { args: { type: "object", properties: { city: { $ref: "#/$defs/city" } }, required: ["city"] }, city: { type: "string" } } } }
  })
  assert.deepEqual(rooted.properties.map(([name]) => name), ["city"])
  assert.deepEqual(rooted.required, ["city"])
  assert.equal(mayBeString(rooted, rooted.properties[0]![1]), true)
  // A definition reference stays, with the definitions beside it (a recursive one still compiles).
  const value = valueSchema(rooted, rooted.properties[0]![1]) as Record<string, unknown>
  assert.equal(value.$ref, "#/$defs/city")
  assert.ok((value.$defs as Record<string, unknown>).city)
  // The grammar asks for the root $ref's required parameter.
  const g = new ToolCallGrammar({
    format: "lfm3", tools: [{ type: "function", function: { name: "get_weather", description: "", parameters: { $ref: "#/$defs/args", $defs: { args: { type: "object", properties: { city: { type: "string" } }, required: ["city"] } } } } }],
    parallel: true, vocab: callVocab(tokenizer), start: START, end: END, eog: [EOS], think: THINK, thinkEnd: THINK_END, startsInThinking: false, json: async () => digits()
  })
  g.observe(START)
  await write(g, ["\n<function=", "get_weather", ">\n"])
  await g.ready()
  assert.ok(!allowed(g.mask(), idOf("</function>\n")), "city is required")
  assert.ok(allowed(g.mask(), idOf("<parameter=")))
})

test("references keep what's beside them, resolve inside definitions, and a repeated one is checked again", async () => {
  const { toolSchema, valueSchema, mayBeString } = await import("./tool-schemas.js")
  const { validateStructuredValue } = await import("./constraint/index.js")
  const tool = (parameters: Record<string, unknown>) => toolSchema({ type: "function", function: { name: "f", parameters } })
  // Beside a reference, keywords narrow it: both minimums hold.
  const narrowed = tool({ type: "object", properties: { a: { type: "integer", minimum: 10 }, b: { $ref: "#/properties/a", minimum: 0 } } })
  const b = valueSchema(narrowed, narrowed.properties[1]![1])
  assert.equal(await validateStructuredValue(b, 1), false)
  assert.equal(await validateStructuredValue(b, 12), true)
  // A root $ref's siblings require too.
  const rooted = tool({ $ref: "#/$defs/Args", required: ["city"], $defs: { Args: { type: "object", properties: { city: { type: "string" } } } } })
  assert.deepEqual(rooted.required, ["city"])
  // A definition that points elsewhere in the tool resolves there.
  const defined = tool({ type: "object", properties: { a: { type: "integer" }, b: { $ref: "#/$defs/B" } }, $defs: { B: { $ref: "#/properties/a" } } })
  const viaDef = valueSchema(defined, defined.properties[1]![1])
  assert.equal(await validateStructuredValue(viaDef, 1), true)
  assert.equal(await validateStructuredValue(viaDef, "x"), false)
  // The same reference in two branches: both say integer, so no string.
  const twice = tool({ type: "object", properties: { b: { anyOf: [{ $ref: "#/$defs/I" }, { $ref: "#/$defs/I" }] } }, $defs: { I: { type: "integer" } } })
  assert.equal(mayBeString(twice, twice.properties[0]![1]), false)
  // A reference to anything, with a type beside it: that type decides.
  const typed = tool({ type: "object", properties: { n: { $ref: "#/$defs/any", type: "integer" } }, $defs: { any: {} } })
  assert.equal(mayBeString(typed, typed.properties[0]![1]), false)
  const stringy = tool({ type: "object", properties: { s: { $ref: "#/$defs/code", minLength: 2 } }, $defs: { code: { type: "string" } } })
  assert.equal(mayBeString(stringy, stringy.properties[0]![1]), true)
})

// The real JSON constraint, over a vocabulary with the tokens LFM3's BPE
// writes around a value's end: every byte, and pieces like `"}]\n` that close
// a value and start the text after it in one token.
const realPieces = [
  "\n", "<function=", "edit_cards", ">\n", "<parameter=", "edits", "count", "\n</parameter>\n", "</parameter>", "</function>", "</function>\n",
  "[{\"", "{\"", " {\"", "action", "card", "board", "\":", "\":\"", " \"", "\",", "\",\"", ",\"", "add", "remove", "Thoughtseize", "main", "side", "board",
  "\"}]\n", "\"}]", "\"},", "\"},\n", "\"}", "\"}\n", "}]\n", "}]", "},", "}", "1", "1)", "1\n", "\"}])", "}])", "\"}]\n</parameter>", "\"}\n</",
  "[", "(", ")", "=", "]", ", ", "edit_cards(",
  "reply", "data", "patterned", "{\"", "message", "\":\"", "Done", ".\"}\n", ".\"", "[\"", "ab", "\"]\n", "\"]",
  "=[{\"", "=[", "={\"", "=1", ">\n[{\"", ">\n[", "reply(", "=[],", "=1)", "other(", "f(", "f", ">\n{\""
]
/** Pieces tokenize() writes only when asked (`extra`): one runs past the value into the next tag, as a BPE may have learned. */
const longPieces = new Set(["\"}]\n</parameter>", "\"}\n</", "=[{\"", "=[", "={\"", "=1", ">\n[{\"", ">\n[", "=[],", "=1)", ">\n{\""])
const R_START = 400, R_END = 401, R_EOS = 402
const realBytes: Array<Uint8Array> = []
for (let b = 0; b < 256; b++) realBytes.push(Uint8Array.of(b))
for (const p of realPieces) realBytes.push(new TextEncoder().encode(p))
const R_PIECES = realBytes.length
while (realBytes.length < R_START) realBytes.push(Uint8Array.of(0))
realBytes.push(new Uint8Array(0), new Uint8Array(0), new Uint8Array(0))
const realTokenizer = {
  vocabSize: realBytes.length,
  tokenBytes: (id: number) => realBytes[id],
  isSpecial: (id: number) => id >= R_START,
  // llguidance's own view of the same vocabulary.
  tokens: realBytes.map((b) => [...b]),
  eos_token_id: R_EOS,
  special_token_ids: [R_START, R_END, R_EOS]
}
const realText = (id: number) => new TextDecoder().decode(realBytes[id])

/** Longest-match tokenization over the vocabulary, as a BPE that learned these pieces writes them. */
function tokenize(text: string, extra: Array<string> = []) {
  const bytes = new TextEncoder().encode(text)
  const ids: Array<number> = []
  for (let i = 0; i < bytes.length;) {
    let best = bytes[i], len = 1
    for (let id = 256; id < R_PIECES; id++) {
      const p = realBytes[id]
      if (longPieces.has(realText(id)) && !extra.includes(realText(id))) continue
      if (p.length > len && p.every((b, j) => bytes[i + j] === b)) { best = id; len = p.length }
    }
    ids.push(best)
    i += len
  }
  return ids
}

const editCards: ChatTool = {
  type: "function",
  function: {
    name: "edit_cards",
    description: "",
    parameters: {
      type: "object", additionalProperties: false, required: ["edits"],
      properties: {
        edits: {
          type: "array",
          items: {
            type: "object", additionalProperties: false, required: ["action", "card"],
            properties: {
              action: { type: "string", enum: ["add", "remove", "move"] }, card: { type: "string" }, count: { type: "integer" },
              board: { type: "string", enum: ["mainboard", "sideboard", "maybeboard", "commanders"] }
            }
          }
        },
        count: { type: "integer" }
      }
    }
  }
}

function realGrammar(format: "lfm3" | "lfm2", tools = [editCards]) {
  return new ToolCallGrammar({
    format, tools, parallel: false, vocab: callVocab(realTokenizer), start: R_START, end: R_END, eog: [R_EOS], think: null, thinkEnd: null,
    startsInThinking: false, json: async (schema) => (await import("./constraint/index.js")).createConstraint({ schema, tokenizer: realTokenizer })
  })
}

/** Writes `text` as tokenize() splits it, each token checked against the mask, then the closing marker. */
async function writeCall(g: ToolCallGrammar, text: string, extra: Array<string> = []) {
  g.observe(R_START)
  let written = ""
  for (const id of tokenize(text, extra)) {
    await g.ready()
    assert.ok(allowed(g.mask(), id), `${JSON.stringify(realText(id))} should be allowed after ${JSON.stringify(written)}`)
    g.observe(id)
    written += realText(id)
  }
  await g.ready()
  assert.ok(allowed(g.mask(), R_END), `the call may close after ${JSON.stringify(written)}`)
  g.observe(R_END)
  g.dispose()
}

const xml = (edits: string) => `\n<function=edit_cards>\n<parameter=edits>\n${edits}\n</parameter>\n</function>\n`

test("XML: a token that closes a JSON value and starts the text after it is allowed (LFM3's `\"}]\\n`)", async () => {
  assert.deepEqual(tokenize(xml(`[{"action": "add", "card": "Thoughtseize", "board": "mainboard"}]`)).slice(-6).map(realText), ["main", "board", "\"}]\n", "</parameter>", "\n", "</function>\n"])
  await writeCall(realGrammar("lfm3"), xml(`[{"action": "add", "card": "Thoughtseize", "count": 1, "board": "mainboard"}]`))
  await writeCall(realGrammar("lfm3"), xml(`[{"action": "add", "card": "Thoughtseize", "count": 1}]`))
  await writeCall(realGrammar("lfm3"), xml(`[{"action":"add","card":"Thoughtseize","count":1,"board":"mainboard"}]`))
  await writeCall(realGrammar("lfm3"), xml(`[{"action": "remove", "card": "Thoughtseize", "board": "mainboard"}, {"action": "add", "card": "Thoughtseize", "board": "sideboard"}]`))
  // A token that runs further into the text after the value.
  const further = xml(`[{"action": "add", "card": "Thoughtseize", "board": "mainboard"}]`)
  const long = ["\"}]\n</parameter>"]
  assert.ok(tokenize(further, long).map(realText).includes(long[0]))
  await writeCall(realGrammar("lfm3"), further, long)
})

test("XML: the token is refused where its head doesn't end the value, and another item may still follow", async () => {
  const g = realGrammar("lfm3")
  g.observe(R_START)
  for (const id of tokenize(`\n<function=edit_cards>\n<parameter=edits>\n[{"action": "add", "card": "Thoughtseize", "board": "main`)) {
    await g.ready()
    g.observe(id)
  }
  const board = tokenize("board")[0]!
  await g.ready()
  g.observe(board)
  await g.ready()
  const mask = g.mask()
  for (const piece of ["\"}]\n", "\"}]", "\"},", "\"},\n"]) assert.ok(allowed(mask, tokenize(piece)[0]!), `${JSON.stringify(piece)} after a complete item`)
  assert.ok(!allowed(mask, tokenize("\"}\n</", ["\"}\n</"])[0]!), "the object closes but the array doesn't: no closing tag yet")
  g.dispose()
  // Before the required card, nothing closes.
  const early = realGrammar("lfm3")
  early.observe(R_START)
  for (const id of tokenize(`\n<function=edit_cards>\n<parameter=edits>\n[{"action": "add`)) {
    await early.ready()
    early.observe(id)
  }
  await early.ready()
  assert.ok(!allowed(early.mask(), tokenize("\"}]\n")[0]!), "card is required")
  assert.ok(!allowed(early.mask(), tokenize("\"}]")[0]!), "card is required")
  early.dispose()
})

test("Python style: a token that closes a JSON value and the call (`}])`, `1)`) is allowed", async () => {
  await writeCall(realGrammar("lfm2"), `[edit_cards(edits=[{"action": "add", "card": "Thoughtseize", "board": "mainboard"}])]`)
  await writeCall(realGrammar("lfm2"), `[edit_cards(edits=[{"action": "add", "card": "Thoughtseize", "count": 1}])]`)
  await writeCall(realGrammar("lfm2"), `[edit_cards(edits=[{"action": "add", "card": "Thoughtseize"}], count=1)]`)
})

const reply: ChatTool = {
  type: "function",
  function: {
    name: "reply",
    description: "",
    parameters: {
      type: "object", additionalProperties: false, required: ["data"],
      properties: {
        data: { type: "object", additionalProperties: false, required: ["message"], properties: { message: { type: "string" } } },
        patterned: { type: "array", items: { type: "string", pattern: "^ab$" } },
        n: { type: "integer" }
      }
    }
  }
}
const replyCall = (params: string) => `\n<function=reply>\n${params}</function>\n`

test("XML: the part of the token that ends the value may take several tokens (LFM3's `.\"}\n` after a string)", async () => {
  const text = replyCall(`<parameter=data>\n{"message":"Done."}\n</parameter>\n`)
  assert.ok(tokenize(text).map(realText).includes(".\"}\n"))
  assert.ok(!realPieces.includes(".\"}"), "the JSON part alone is no one token")
  await writeCall(realGrammar("lfm3", [reply]), text)
})

test("XML: a head the schema refuses only rules that token out (a pattern checked off the mask)", async () => {
  await writeCall(realGrammar("lfm3", [reply]), replyCall(`<parameter=data>\n{"message":"Done"}\n</parameter>\n<parameter=patterned>\n["ab"]\n</parameter>\n`))
})

test("a token may run from the call's text into a JSON value (`=[{\"`, `={\"`, `=1`, `>\\n[{\"`)", async () => {
  const lfm2 = `[edit_cards(edits=[{"action": "add", "card": "Thoughtseize", "board": "mainboard"}])]`
  const into = ["=[{\"", "={\"", "=1", ">\n[{\""]
  assert.ok(tokenize(lfm2, into).map(realText).includes("=[{\""))
  await writeCall(realGrammar("lfm2"), lfm2, into)
  const both = `[reply(data={"message": "Hi"}, n=12)]`
  assert.ok(["={\"", "=1"].every((piece) => tokenize(both, into).map(realText).includes(piece)))
  await writeCall(realGrammar("lfm2", [reply]), both, into)
  const xmlCall = xml(`[{"action": "add", "card": "Thoughtseize", "board": "mainboard"}]`)
  assert.ok(tokenize(xmlCall, into).map(realText).includes(">\n[{\""))
  await writeCall(realGrammar("lfm3"), xmlCall, into)
})

test("Python style: a value isn't held to its schema, so a token runs into any value (`={\"`, `=[`, `=1`)", async () => {
  const g = realGrammar("lfm2", [reply])
  g.observe(R_START)
  for (const id of tokenize("[reply(data")) {
    await g.ready()
    g.observe(id)
  }
  await g.ready()
  const mask = g.mask()
  for (const piece of ["={\"", "=[", "=1"]) assert.ok(allowed(mask, tokenize(piece, [piece])[0]!), piece)
  g.dispose()
})

test("a token may go into a JSON value, end it, and go on in the call's text (`=[],`, `=1)`)", async () => {
  const both = ["=[],", "=1)"]
  const lfm2 = `[edit_cards(edits=[], count=1)]`
  assert.deepEqual(tokenize(lfm2, both).map(realText).filter((t) => both.includes(t)), both)
  await writeCall(realGrammar("lfm2"), lfm2, both)
})

test("a schema the constraint can't compile only fails once its value is written, not while another tool is called", async () => {
  const f: ChatTool = { type: "function", function: { name: "f", description: "", parameters: { type: "object", properties: {} } } }
  const other: ChatTool = {
    type: "function",
    function: { name: "other", description: "", parameters: { type: "object", required: ["data"], properties: { data: { type: "object", properties: { a: { type: "string" } }, unevaluatedProperties: false } } } }
  }
  await writeCall(realGrammar("lfm3", [f, other]), `\n<function=f>\n</function>\n`)
  const g = realGrammar("lfm3", [f, other])
  g.observe(R_START)
  for (const id of tokenize("\n<function=other>\n<parameter=data>\n")) {
    await g.ready()
    g.observe(id)
  }
  await assert.rejects(g.ready(), /unsupported|Unsupported/)
  g.dispose()
})

test("a value's schema is readied only where a token of the vocabulary goes into it, not for every tool offered", async () => {
  const { createConstraint } = await import("./constraint/index.js")
  const noop: ChatTool = { type: "function", function: { name: "noop", description: "", parameters: { type: "object", properties: {} } } }
  const others: Array<ChatTool> = Array.from({ length: 32 }, (_, i) => ({
    type: "function",
    function: { name: `t${i}`, description: "", parameters: { type: "object", required: ["data"], properties: { data: { type: "object", properties: { [`k${i}`]: { type: "integer" } } } } } }
  }))
  const compiled: Array<string> = []
  const grammar = (format: "lfm3" | "lfm2", tools: Array<ChatTool>) => new ToolCallGrammar({
    format, tools, parallel: false, vocab: callVocab(realTokenizer), start: R_START, end: R_END, eog: [R_EOS], think: null, thinkEnd: null, startsInThinking: false,
    json: (schema) => { compiled.push(JSON.stringify(schema)); return createConstraint({ schema, tokenizer: realTokenizer }) }
  })
  await writeCall(grammar("lfm3", [noop, ...others]), `\n<function=noop>\n</function>\n`)
  await writeCall(grammar("lfm2", [noop, ...others]), `[noop()]`)
  assert.deepEqual(compiled, [], "no token spans the call's text into another tool's parameter")
  // Where one does (`>\n{"` after `<parameter=data`), that value's schema alone is readied, before its value starts.
  const g = grammar("lfm3", [reply, ...others])
  g.observe(R_START)
  for (const id of tokenize("\n<function=reply>\n<parameter=data")) {
    await g.ready()
    g.observe(id)
  }
  await g.ready()
  assert.equal(compiled.length, 1)
  assert.match(compiled[0]!, /message/)
  assert.ok(allowed(g.mask(), tokenize(">\n{\"", [">\n{\""])[0]!))
  g.dispose()
})

/** A vocabulary for the text before a required call: bytes, whitespace runs, split and whole characters, long pieces. */
function preambleVocab(extra: Array<Uint8Array> = []) {
  const e = (s: string) => new TextEncoder().encode(s)
  const list: Array<Uint8Array> = [9, 10, 13].map((b) => Uint8Array.of(b))
  for (let b = 32; b < 127; b++) list.push(Uint8Array.of(b))
  for (const s of ["  ", "\n\n", "\n  ", " \n", "\t\t", " ".repeat(24), "\n\n" + " ".repeat(19), "\n\n" + " ".repeat(20), "\n" + " ".repeat(21), " a", "a ", "ab ",
    "x".repeat(50), "x".repeat(100) + " ", "é", "€", "😀", "é ", "a\n", "a\n\n  ", "a\nb", "\n\nx", "\n\t x", " <", "a<", "\r\n", "x\n" + " ".repeat(21), " I", " will", " look", " it", " up"]) list.push(e(s))
  for (const b of [[0xc3], [0xa9], [0xe2, 0x82], [0xac], [0xf0, 0x9f], [0x98, 0x80], [0x9f, 0x98], [0x80], [0xff], [0xf8], [0xc3, 0x41]]) list.push(Uint8Array.from(b))
  for (const piece of extra) list.push(piece)
  const size = list.length + 3
  return {
    list,
    start: list.length, eos: list.length + 1, think: list.length + 2,
    tokenizer: { vocabSize: size, tokenBytes: (id: number) => list[id] ?? new Uint8Array(0), isSpecial: (id: number) => id >= list.length }
  }
}

/**
 * The rule written out plainly, as the reference: whitespace (nothing, a
 * space, or a newline, maybe another, and up to 20 spaces or tabs), a line
 * of up to 256 characters with no newline or `<`, whitespace. `complete`:
 * the call may start after all of `bytes`; otherwise they need only start
 * such a text (a character may be cut short at the end).
 */
function preambleReference(bytes: Uint8Array, complete: boolean) {
  const space = /^( |\n\n?[ \t]{0,20})?$/
  const latin = (b: Uint8Array) => String.fromCharCode(...b)
  const chars = (line: Uint8Array, cut: boolean): number | null => {
    let n = 0
    for (let i = 0; i < line.length;) {
      const b = line[i]!
      const more = b === 0x0a || b === 0x3c ? -1 : b < 0x80 ? 0 : b >= 0xc0 && b < 0xe0 ? 1 : b >= 0xe0 && b < 0xf0 ? 2 : b >= 0xf0 && b < 0xf8 ? 3 : -1
      if (more < 0) return null
      n++
      for (let k = 1; k <= more; k++) {
        if (i + k >= line.length) return cut ? n : null
        if (line[i + k]! < 0x80 || line[i + k]! >= 0xc0) return null
      }
      i += more + 1
    }
    return n
  }
  for (let a = 0; a <= Math.min(bytes.length, 23); a++) {
    if (!space.test(latin(bytes.subarray(0, a)))) continue
    for (let e = a; e <= bytes.length; e++) {
      // (Whitespace after the line is a space, or starts with a newline.)
      if (e < bytes.length - 1 && bytes[e] !== 0x0a) continue
      const rest = bytes.subarray(e)
      if (!space.test(latin(rest))) continue
      const n = chars(bytes.subarray(a, e), !complete && !rest.length)
      if (n !== null && n <= 256) return true
    }
  }
  return false
}

test("the text before a required call: its masks are exactly the rule's, token by token, over many preambles", async () => {
  const { list, start, eos, think, tokenizer } = preambleVocab()
  const vocab = callVocab(tokenizer)
  const make = () => new ToolCallGrammar({
    format: "lfm3", tools: [time], parallel: false, vocab, start, end: eos, eog: [eos], think, thinkEnd: null,
    startsInThinking: false, required: true, json: async () => digits()
  })
  const join = (a: Uint8Array, b: Uint8Array) => { const c = new Uint8Array(a.length + b.length); c.set(a); c.set(b, a.length); return c }
  const check = (mask: Uint32Array, text: Uint8Array, where: string) => {
    for (let id = 0; id < list.length; id++) assert.equal(allowed(mask, id), preambleReference(join(text, list[id]!), false), `${where}: token ${JSON.stringify(new TextDecoder().decode(list[id]))}`)
    assert.equal(allowed(mask, start), preambleReference(text, true), `${where}: the call's marker`)
    assert.ok(!allowed(mask, eos))
  }
  const idOfBytes = (s: string | Array<number>) => {
    const b = typeof s === "string" ? new TextEncoder().encode(s) : Uint8Array.from(s)
    return list.findIndex((x) => x.length === b.length && x.every((v, i) => v === b[i]))
  }
  // Written out: leading whitespace, the 256th character cut across tokens, whitespace after, indents to 20.
  const scripts: Array<Array<string | Array<number>>> = [
    [" I", " will", " look", " it", " up", "."],
    ["\n\n", " ", " ", " I", " ", "\n", "\t", "\t"],
    ["\n\t x", " ", "€", "\n\n" + " ".repeat(19), " "],
    [...Array(5).fill("x".repeat(50)), "x", "x", "x", "x", [0xf0, 0x9f], [0x98, 0x80], " ", "\n"],
    [...Array(5).fill("x".repeat(50)), "a", "b", "c", "d", "e", [0xc3], [0xa9], "\n\n", ...Array(20).fill(" ")],
    ["x".repeat(100) + " ", "x".repeat(100) + " ", "x".repeat(50), "ab "],
    [" ".repeat(24), "a"],
    [" ", "\n"]
  ]
  let rnd = 7
  const random = () => ((rnd = (Math.imul(rnd, 1103515245) + 12345) >>> 0) / 2 ** 32)
  for (let walk = 0; walk < scripts.length + 40; walk++) {
    const g = make()
    let text = new Uint8Array(0)
    const script = scripts[walk]
    for (let step = 0; step < 80; step++) {
      await g.ready()
      const mask = g.mask()!
      check(mask, text, `walk ${walk} after ${JSON.stringify(new TextDecoder().decode(text))}`)
      let id: number
      if (script) {
        if (step === script.length) break
        id = idOfBytes(script[step]!)
        assert.ok(id >= 0 && allowed(mask, id), `script ${walk} step ${step}`)
      } else {
        const ok = list.map((_, i) => i).filter((i) => allowed(mask, i))
        // Long pieces often, to reach the line's end.
        const long = ok.filter((i) => list[i]!.length >= 50)
        const from = long.length && random() < 0.3 ? long : ok
        if (!from.length || random() < 0.03) break
        id = from[Math.floor(random() * from.length)]!
      }
      g.observe(id)
      text = join(text, list[id]!)
    }
  }
})

test("the text before a required call: a step's mask doesn't walk the vocabulary again (125,000 tokens)", async () => {
  // Words, words after a space, whitespace runs and multi-byte pieces, as a real vocabulary has them.
  const extra: Array<Uint8Array> = []
  const e = new TextEncoder()
  let rnd = 3
  const random = () => ((rnd = (Math.imul(rnd, 1103515245) + 12345) >>> 0) / 2 ** 32)
  const alphabet = [..."abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,;:!?'\"()[]{}<>/\\-_=+*&^%$#@~`|éüñ東京😀€"]
  const seen = new Set<string>()
  while (extra.length < 125_000) {
    const len = 1 + Math.floor(random() * 10)
    let s = random() < 0.4 ? " " : random() < 0.05 ? "\n" : ""
    for (let i = 0; i < len; i++) s += alphabet[Math.floor(random() * alphabet.length)]
    if (!seen.has(s)) {
      seen.add(s)
      extra.push(e.encode(s))
    }
  }
  const { list, start, eos, tokenizer } = preambleVocab(extra)
  const vocab = callVocab(tokenizer)
  const g = new ToolCallGrammar({
    format: "lfm3", tools: [time], parallel: false, vocab, start, end: eos, eog: [eos], think: null, thinkEnd: null,
    startsInThinking: false, required: true, json: async () => digits()
  })
  const times: Array<number> = []
  for (const piece of ["I", " will", " look", " it", " up", "."]) {
    const at = performance.now()
    await g.ready()
    const mask = g.mask()!
    times.push(performance.now() - at)
    const id = list.findIndex((x) => new TextDecoder().decode(x) === piece)
    assert.ok(allowed(mask, id))
    g.observe(id)
  }
  // Was about 170 ms for the first and 120 ms for each after, with LFM3's 125,033 tokens; now about 18 and 1.
  assert.ok(times[0]! < 150, `first mask ${times[0]!.toFixed(1)} ms`)
  const rest = times.slice(1)
  assert.ok(rest.reduce((a, b) => a + b, 0) / rest.length < 25, `later masks ${rest.map((t) => t.toFixed(1)).join(", ")} ms`)
})
