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

test("outside a call nothing is constrained; inside a thought, the marker isn't a call", async () => {
  const g = grammar("lfm3")
  assert.equal(g.mask(), null)
  g.observe(THINK)
  g.observe(START)
  assert.equal(g.calling, false)
  g.observe(THINK_END)
  g.observe(START)
  assert.equal(g.calling, true)
})

test("a <think> opens a thought only where the reply reader opens one: at the start of the reply", async () => {
  // Text outside a call, one byte or special token at a time (nothing is constrained there).
  const say = (g: ToolCallGrammar, parts: Array<number | string>) => {
    for (const part of parts) for (const id of typeof part === "number" ? [part] : [...part].map((c) => c.charCodeAt(0))) g.observe(id)
  }
  // After answer text, <think> is text to the reader, so a call after it is a call and is held to its tool.
  for (const think of [THINK, "<think>"]) {
    const g = grammar("lfm3")
    say(g, ["Hello", think])
    g.observe(START)
    assert.equal(g.calling, true)
    await write(g, ["\n<function=", "get_weather", ">\n"])
    await g.ready()
    assert.ok(!allowed(g.mask(), idOf("</function>\n")), "city is still required")
  }
  // At the start (after whitespace too), it opens a thought, as before.
  for (const lead of ["", " \n"]) {
    for (const think of [THINK, "<think>"]) {
      const g = grammar("lfm3")
      say(g, [lead, think])
      g.observe(START)
      assert.equal(g.calling, false)
    }
  }
  // A marker after text that could have begun a tag ("<thi") is answer text too, as the reader reads "<thi<think>".
  {
    const g = grammar("lfm3")
    say(g, ["<thi", THINK])
    g.observe(START)
    assert.equal(g.calling, true)
  }
  // A special token the reader sees as text ("<|im_start|>") before the marker: the marker is answer text.
  {
    const g = grammar("lfm3")
    g.observe(999, "<|im_start|>")
    g.observe(THINK)
    g.observe(START)
    assert.equal(g.calling, true)
  }
  // A marker whose decoded text has something before it ("\uFFFD<think>"): answer text, as the reader reads it.
  {
    const g = grammar("lfm3")
    g.observe(THINK, "\uFFFD<think>")
    g.observe(START)
    assert.equal(g.calling, true)
  }
  // After a thought has closed, another <think> is text too (the reader keeps it in the answer).
  const g = grammar("lfm3")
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
