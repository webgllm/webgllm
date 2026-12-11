import assert from "node:assert/strict"
import { test } from "node:test"
import { createReplyReader } from "./chat-completions.js"
import { tagsIn } from "./reply.js"
import { createPartialJson, normalizeQuotesToJson } from "./tool-calls.js"
import type { StreamDelta } from "./chat-completions.js"
import type { ChatCompletionChunkToolCall } from "./openai.js"
import type { FinishReason } from "./protocol.js"
import type { ChatTool } from "./tokenizer.js"

const tools: Array<ChatTool> = [
  {
    type: "function",
    function: {
      name: "write_note",
      parameters: {
        type: "object",
        properties: { title: { type: "string" }, body: { type: "string" }, count: { type: "integer" }, tags: { type: "array", items: { type: "string" } } }
      }
    }
  },
  { type: "function", function: { name: "now", parameters: { type: "object", properties: {} } } },
  {
    type: "function",
    function: {
      name: "save",
      parameters: { type: "object", properties: { title: { type: "string" }, tags: { type: "array" }, count: { type: "integer" }, meta: { type: "object" }, any: {} } }
    }
  }
]

const ids = () => {
  let n = 0
  return () => `call_${n++}`
}

/**
 * Reads `raw` in `pieces` as a stream does: what went out as the calls were
 * written, what the end sends, and the calls the end reads (streamed and not).
 */
function stream(pieces: Array<string>, options: { format?: "lfm2" | "lfm3"; parallel?: boolean; finish?: FinishReason } = {}) {
  const read = (streamToolCalls: boolean) => {
    const reader = createReplyReader({ newId: ids(), parseTools: true, tools, streamToolCalls, format: options.format ?? "lfm3", ...(options.parallel === false && { parallelToolCalls: false }) })
    // (Every XML tag is a special token's text, by where it starts; see tagsIn.)
    const all = tagsIn(pieces.join(""))
    let at = 0
    const deltas: Array<StreamDelta> = pieces.flatMap((p) => {
      const tags = all.filter((t) => t >= at && t < at + p.length).map((t) => t - at)
      at += p.length
      return reader.push(p, tags)
    })
    const done = reader.finish({ finishReason: options.finish ?? "stop" })
    const toolCalls = reader.toolCalls(done.calls)
    return { deltas, done, toolCalls, unsent: reader.unsent(toolCalls) }
  }
  const streamed = read(true)
  const whole = read(false)
  const live = streamed.deltas.flatMap((d) => ("tool_call" in d ? [d.tool_call] : []))
  // An OpenAI client's view: pieces joined by index.
  const joined: Array<{ id?: string; name?: string; arguments: string }> = []
  for (const piece of [...live, ...streamed.unsent] as Array<ChatCompletionChunkToolCall>) {
    const call = (joined[piece.index] ??= { arguments: "" })
    if (piece.id) call.id = piece.id
    if (piece.function.name) call.name = piece.function.name
    call.arguments += piece.function.arguments ?? ""
  }
  return {
    live,
    joined,
    toolCalls: streamed.toolCalls,
    whole: whole.toolCalls,
    malformed: whole.done.malformed,
    content: streamed.deltas.flatMap((d) => ("content" in d ? [d.content] : [])).join("")
  }
}

/**
 * A reply llama.cpp master's parser rejects: read whole, it has no calls,
 * and its markup is text; streamed, what went out of it stays, as master
 * streams it before its error.
 */
function assertRejected(raw: string, options: Parameters<typeof stream>[1] = {}) {
  const markup = raw.slice(raw.indexOf("<|tool_call_start|>"))
  for (const pieces of [[raw], [...raw], raw.match(/[\s\S]{1,4}/g) as Array<string>]) {
    const r = stream(pieces, options)
    assert.deepEqual(r.whole, [], raw)
    assert.equal(r.malformed, markup, raw)
  }
}

/** Every way to split `raw` in two, and one character at a time. */
const splits = (raw: string) => [[...raw], ...Array.from({ length: raw.length - 1 }, (_, i) => [raw.slice(0, i + 1), raw.slice(i + 1)])]

/** What a client joins is the calls the end reads, as the reader reads them without streaming. */
function assertSame(raw: string, options: Parameters<typeof stream>[1] = {}) {
  for (const pieces of splits(raw)) {
    const r = stream(pieces, options)
    assert.deepEqual(r.joined, r.toolCalls.map((c) => ({ id: c.id, name: c.function.name, arguments: c.function.arguments })), JSON.stringify(pieces))
    assert.deepEqual(r.toolCalls.map((c) => c.function), r.whole.map((c) => c.function), JSON.stringify(pieces))
  }
}

const xml = (name: string, params: Array<[string, string]>) =>
  `<tool_call>\n<function=${name}>\n${params.map(([k, v]) => `<parameter=${k}>\n${v}\n</parameter>\n`).join("")}</function>\n</tool_call>`

test("an XML call's values go out as they're written: strings escaped, JSON as written", () => {
  const raw = `Noting.${xml("write_note", [["title", 'Say "hi" </b> \\ {x}'], ["count", "3"], ["tags", '["a", "b"]'], ["body", "line one\nline two\n"]])}`
  const r = stream([...raw])
  assert.equal(r.content, "Noting.")
  assert.deepEqual(r.live[0], { index: 0, id: "call_0", type: "function", function: { name: "write_note", arguments: "{" } })
  // The title arrives in many pieces, before the call ends.
  assert.ok(r.live.filter((p) => p.function.arguments && !p.id).length > 10)
  assert.equal(r.live.map((p) => p.function.arguments).join(""), '{"title":"Say \\"hi\\" </b> \\\\ {x}","count":3,"tags":["a", "b"],"body":"line one\\nline two\\n"}')
  assertSame(raw)
})

test("several XML calls each go out; with parallel calls off only the first", () => {
  const raw = xml("write_note", [["title", "One"]]) + "\n" + xml("now", []) + "\n" + xml("write_note", [["title", "Two"], ["count", "2"]])
  const r = stream([...raw])
  assert.deepEqual(r.joined.map((c) => [c.id, c.name, c.arguments]), [["call_0", "write_note", '{"title":"One"}'], ["call_1", "now", "{}"], ["call_2", "write_note", '{"title":"Two","count":2}']])
  assertSame(raw)
  const one = stream([...raw], { parallel: false })
  assert.deepEqual(one.joined.map((c) => c.arguments), ['{"title":"One"}'])
  assertSame(raw, { parallel: false })
})

test("an XML call cut off by the token limit goes out as far as it was written, as the end reads it", () => {
  const raw = xml("write_note", [["title", "Draft"], ["body", "It was a dark and storm"]]).split("storm")[0] + "storm"
  const r = stream([...raw], { finish: "length" })
  assert.equal(r.joined[0]?.arguments, '{"title":"Draft","body":"It was a dark and storm')
  assertSame(raw, { finish: "length" })
  // Cut inside a value that can't be a string: as far as its text went, as llama.cpp's mapper writes it.
  const cut = xml("write_note", [["title", "x"], ["count", "12"]]).split("12")[0] + "1"
  assert.equal(stream([...cut], { finish: "length" }).joined[0]?.arguments, '{"title":"x","count":1')
  assertSame(cut, { finish: "length" })
})

test("emoji and escapes split across pieces escape as the whole value does", () => {
  assertSame(xml("write_note", [["title", "Party 🎉 time\ttab"]]))
  assertSame(`<|tool_call_start|>[write_note(title="Party \\ud83c\\udf89 \\"q\\" it's", count=2)]<|tool_call_end|>`, { format: "lfm2" })
})

test("an LFM2 call's quoted values go out as they're written", () => {
  const raw = `<|tool_call_start|>[write_note(title="Don't, \\"stop\\")", count=3, body='a "quote", b=1'), now()]<|tool_call_end|>`
  const r = stream([...raw], { format: "lfm2" })
  assert.ok(r.live.filter((p) => p.function.arguments && !p.id).length > 10)
  assert.deepEqual(r.joined.map((c) => [c.name, c.arguments]), [["write_note", '{"title":"Don\'t, \\"stop\\")","count":3,"body":"a \\"quote\\", b=1"}'], ["now", "{}"]])
  assertSame(raw, { format: "lfm2" })
  // (Two calls without parallel calls: master's grammar takes one, and its parser rejects the reply.)
  assertRejected(raw, { format: "lfm2", parallel: false })
})

test("an LFM2 string value is its text as written, quotes normalized, as llama.cpp master writes it", () => {
  // Escapes stay as written (`\u00e9` isn't decoded), `\'` in single quotes is a quote, and a double quote in them is escaped.
  const raw = `<|tool_call_start|>[write_note(title="caf\\u00e9 \\n \\/ \\ud83c\\udf89 🎉", body='it\\'s "so"\ttab')]<|tool_call_end|>`
  assert.deepEqual(stream([raw], { format: "lfm2" }).whole.map((c) => c.function.arguments), ['{"title":"caf\\u00e9 \\n \\/ \\ud83c\\udf89 🎉","body":"it\'s \\"so\\"\\ttab"}'])
  assertSame(raw, { format: "lfm2" })
  // A quote ends the string where it stands, and escapes are master's (the quote, \\, /, b f n r t, \uXXXX): anything
  // else is a reply master's parser rejects.
  for (const value of ["'JWST's findings'", `"it\\'s"`, "'a\\\"b'", "'a\\qb'", "'a\\u12x'"]) assertRejected(`<|tool_call_start|>[write_note(title=${value})]<|tool_call_end|>`, { format: "lfm2" })
})

test("an LFM2 list or dict value goes out as it's written, quotes normalized (as llama.cpp streams it)", () => {
  const raw = `<|tool_call_start|>[write_note(title="Tags", tags=['a', "b", {'k': None}]), now()]<|tool_call_end|>`
  const r = stream([...raw], { format: "lfm2" })
  const live = r.live.map((p) => p.function.arguments).join("")
  assert.ok(live.startsWith('{"title":"Tags","tags":["a", "b", {"k": null}]}'), live)
  assert.ok(r.live.filter((p) => p.index === 0 && !p.id).length > 10, "piece by piece")
  assert.deepEqual(r.joined.map((c) => c.arguments), ['{"title":"Tags","tags":["a", "b", {"k": null}]}', "{}"])
  assertSame(raw, { format: "lfm2" })
})

test("an LFM2 call cut off by the token limit is as far as it was written, as llama.cpp master writes it", () => {
  // (Each as master 62e9a6c's lfm2 parser reads the reply, cut there.)
  const start = "<|tool_call_start|>["
  for (const [cut, args] of [
    ['write_note(title="Half a tit', '{"title":"Half a tit'],
    ["write_note(", "{"],
    ["write_note(tit", "{"],
    ["write_note(title=", '{"title":'],
    ['write_note(title="A, b", t', '{"title":"A, b"'],
    ["write_note(count=-1.", '{"count":-1.'],
    ["write_note(count=Tr", '{"count":tr'],
    ['write_note(tags=["a", ', '{"tags":["a", '],
    ['write_note(tags=["a\\u00', '{"tags":["a'],
    ['write_note(title="a\\u00', '{"title":"a'],
    ['write_note(tags=["a]b", "c\\"]d"]', '{"tags":["a]b", "c\\"]d"]'],
    ['write_note(title="x")', '{"title":"x"}']
  ]) {
    const raw = start + cut
    for (const pieces of [[raw], [...raw]]) {
      const r = stream(pieces, { format: "lfm2", finish: "length" })
      assert.deepEqual(r.joined.map((c) => c.arguments), [args], raw)
      assert.deepEqual(r.whole.map((c) => c.function.arguments), [args], raw)
    }
  }
  // A list's strings as master's normalize_quotes_to_json writes them: `\'` in single quotes is a quote; in double quotes
  // it's no escape master's parser takes.
  const quoted = `${start}write_note(tags=['it\\'s'])]<|tool_call_end|>`
  assert.deepEqual(stream([...quoted], { format: "lfm2" }).joined.map((c) => c.arguments), [`{"tags":["it's"]}`])
  assertSame(quoted, { format: "lfm2" })
  assertRejected(`${start}write_note(tags=["it\\'s"])]<|tool_call_end|>`, { format: "lfm2" })
})

test("a call block that isn't XML or Python style isn't streamed", () => {
  const raw = '<tool_call>{"name": "write_note", "arguments": {"title": "J"}}</tool_call>'
  const r = stream([...raw])
  assert.deepEqual(r.live, [])
  assert.deepEqual(r.joined.map((c) => [c.name, c.arguments]), [["write_note", '{"title":"J"}']])
})

test("a reply a stop string ends inside a value: the value is what was written, as it went out (an LFM2 call as master reads it)", () => {
  const xmlRaw = "<tool_call>\n<function=write_note>\n<parameter=title>\nhello "
  assertSame(xmlRaw)
  assert.deepEqual(stream([...xmlRaw]).joined.map((c) => c.arguments), ['{"title":"hello "}'])
  const pyRaw = '<|tool_call_start|>[write_note(title="hello '
  assertSame(pyRaw, { format: "lfm2" })
  // (An LFM2 call as llama.cpp master reads it there, as it reads one out of tokens: open.)
  assert.deepEqual(stream([...pyRaw], { format: "lfm2" }).joined.map((c) => c.arguments), ['{"title":"hello '])
  assert.deepEqual(stream([..."<|tool_call_start|>[write_note("], { format: "lfm2" }).joined.map((c) => c.arguments), ["{"])
})

test("a string value may hold any tag but its own closing one, as the grammar lets it", () => {
  const raw = xml("write_note", [["body", "Example: </function> and </tool_call> and <parameter=x>"], ["count", "2"]]) + xml("now", [])
  assertSame(raw)
  assert.deepEqual(stream([...raw]).joined.map((c) => c.arguments), ['{"body":"Example: </function> and </tool_call> and <parameter=x>","count":2}', "{}"])
})

test("an LFM2 block is the reply's end, as llama.cpp master's grammar has it: anything after it is a reply its parser rejects", () => {
  const block = "<|tool_call_start|>[now()]<|tool_call_end|>"
  for (const after of [block, `\n${block}`, xml("write_note", [["title", "A"]]), " ", "\n", "Done."]) assertRejected(block + after, { format: "lfm2" })
  // Text before it is the reply's text.
  const r = stream([..."Sure. " + block], { format: "lfm2" })
  assert.equal(r.content, "Sure. ")
  assert.deepEqual(r.joined.map((c) => [c.name, c.arguments]), [["now", "{}"]])
})

test("calls quoted in an LFM2 value are its text", () => {
  const quoted = `<|tool_call_start|>[write_note(body="see ${xml("now", []).replaceAll('"', "'")}"), now()]<|tool_call_end|>`
  assertSame(quoted, { format: "lfm2" })
  assert.deepEqual(stream([...quoted], { format: "lfm2" }).joined.map((c) => c.name), ["write_note", "now"])
})

test("an LFM2 block the token limit cuts before its end marker keeps its finished calls", () => {
  const raw = '<|tool_call_start|>[write_note(tags=["a","b"]), now()]'
  assertSame(raw, { format: "lfm2", finish: "length" })
  assert.deepEqual(stream([...raw], { format: "lfm2", finish: "length" }).joined.map((c) => [c.name, c.arguments]), [["write_note", '{"tags":["a","b"]}'], ["now", "{}"]])
})

test("an LFM2 list cut off unfinished ends its block: calls quoted inside it aren't calls", () => {
  for (const finish of ["length", "stop"] as const) {
    const r = stream(['<|tool_call_start|>[write_note(tags=["Use first() then now()'], { format: "lfm2", finish })
    assert.deepEqual(r.toolCalls.map((c) => c.function.name), ["write_note"])
  }
})

test("an LFM2 end marker split across pieces still ends its block", () => {
  const raw = `<|tool_call_start|>[now(), write_note(body="Example: format_date() returns today")]<|tool_call_end|>`
  assertSame(raw, { format: "lfm2" })
  assert.deepEqual(stream([...raw], { format: "lfm2" }).joined.map((c) => c.name), ["now", "write_note"])
})

test("an LFM2 end marker inside a quoted value is the value's text", () => {
  const raw = '<|tool_call_start|>[write_note(body="use <|tool_call_end|> to end"), now()]<|tool_call_end|>'
  assertSame(raw, { format: "lfm2" })
  assert.deepEqual(stream([...raw], { format: "lfm2" }).joined.map((c) => c.arguments), ['{"body":"use <|tool_call_end|> to end"}', "{}"])
})

test("arguments keep the order they were written in, integer-named ones too", () => {
  const raw = "<tool_call>\n<function=write_note>\n<parameter=title>\nOne\n</parameter>\n<parameter=0>\ntwo "
  assertSame(raw)
  assert.deepEqual(stream([...raw]).joined.map((c) => c.arguments), ['{"title":"One","0":"two "}'])
  assertSame(xml("write_note", [["title", "One"], ["0", "two"]]))
})

test("a parameter name of any length", () => {
  const long = "p".repeat(1014)
  const raw = xml("write_note", [[long, "v"]])
  assertSame(raw)
  assert.deepEqual(stream([raw]).joined.map((c) => c.arguments), [`{"${long}":"v"}`])
})

test("a JSON call block is JSON, whatever tags its values quote", () => {
  const raw = '<tool_call>{"name":"write_note","arguments":{"body":"show <function=now> as text"}}</tool_call>'
  assertSame(raw)
  assert.deepEqual(stream([...raw]).joined.map((c) => [c.name, c.arguments]), [["write_note", '{"body":"show <function=now> as text"}']])
})

test("an LFM2 call written otherwise than llama.cpp master's grammar writes one is a reply its parser rejects", () => {
  for (const block of [
    '[write_note(body="A"]', // no `)`
    "[write_note(count=2]",
    "[write_note(count=2",
    "[write_note(title = 'x')]", // spaces around `=`
    "[write_note(title='x' ,count=1)]", // a space before a comma
    "[save(tags=['a' , 'b'])]",
    "[write_note(count=01)]", // not a JSON number
    "[write_note(count=1.)]",
    "[write_note(count=none)]",
    "[now()] ", // a space before the end marker
    "[now() , now()]", // a space before the comma between calls
    "[get-weather(city='x')]" // not a declared tool, nor an undeclared name
  ])
    assertRejected(`<|tool_call_start|>${block}<|tool_call_end|>`, { format: "lfm2" })
  // A list or dict takes the spaces after it, so a comma may follow them; any value may follow `name(` spaces.
  const spaced = "<|tool_call_start|>[ save( tags=['a'] , meta={'k' : 1 , 'n':None} ,count=1 ), now( ) ]<|tool_call_end|>"
  assert.deepEqual(stream([spaced], { format: "lfm2" }).whole.map((c) => c.function.arguments), ['{"tags":["a"] ,"meta":{"k" : 1 , "n":null} ,"count":1}', "{}"])
  assertSame(spaced, { format: "lfm2" })
})

test("a JSON call block ends after its object, whatever its strings hold", () => {
  const raw = '<tool_call>{"name":"write_note","arguments":{"body":"document now() and </tool_call>"}}</tool_call>'
  assertSame(raw)
  assert.deepEqual(stream([...raw]).joined.map((c) => [c.name, c.arguments]), [["write_note", '{"body":"document now() and </tool_call>"}']])
})

test("a JSON call block missing a brace ends at its </tool_call>, and the next block still reads", () => {
  const raw = '<tool_call>{"name":"now","arguments":{}</tool_call><tool_call>{"name":"write_note","arguments":{"body":"document now()"}}</tool_call>'
  assertSame(raw)
  for (const pieces of [[raw], [...raw], raw.match(/.{1,4}/gs) as Array<string>])
    assert.deepEqual(stream(pieces).joined.map((c) => [c.name, c.arguments]), [["write_note", '{"body":"document now()"}']])
})

test("a JSON call block with an unterminated string reads the next block as its string: neither is dispatched", () => {
  const raw = '<tool_call>{"name":"write_note","arguments":{"body":"first note}}</tool_call><tool_call>{"name":"write_note","arguments":{"body":"actual second note"}}</tool_call>'
  assertSame(raw)
  for (const pieces of [[raw], [...raw], raw.match(/.{1,4}/gs) as Array<string>])
    assert.deepEqual(stream(pieces).joined, [])
  // A valid one whose string holds the marker still reads whole.
  assertSame('<tool_call>{"name":"write_note","arguments":{"body":"a </tool_call> b"}}</tool_call>')
})

test("a whole JSON call the reply ends before its </tool_call> stays one block, whatever its strings hold", () => {
  const raw = `<tool_call>{"name":"write_note","arguments":{"body":"end with </tool_call> then ${xml("now", []).replaceAll("\n", " ")}"}}`
  for (const finish of ["length", "stop"] as const) {
    assertSame(raw, { finish })
    for (const pieces of [[raw], [...raw], raw.match(/.{1,4}/gs) as Array<string>])
      assert.deepEqual(stream(pieces, { finish }).joined.map((c) => c.name), finish === "length" ? [] : ["write_note"])
  }
})

test("tags quoted in a JSON call's finished strings never end its block, wherever the reply or its braces stop", () => {
  const example = `end with </tool_call> then ${xml("now", []).replaceAll("\n", " ")}`
  const whole = `<tool_call>{"name":"write_note","arguments":{"body":"${example}"}}`
  // Cut after the object, before its last brace, and before both.
  for (const raw of [whole, whole.slice(0, -1), whole.slice(0, -2)])
    for (const finish of ["length", "stop"] as const) {
      assertSame(raw, { finish })
      for (const pieces of [[raw], [...raw], raw.match(/.{1,4}/gs) as Array<string>])
        assert.ok(!stream(pieces, { finish }).joined.some((c) => c.name === "now"), `${finish} ${raw.slice(-12)}`)
    }
  // A brace missing before the block's own </tool_call>: the next block still reads, and no quoted call.
  const raw = `${whole.slice(0, -1)}</tool_call><tool_call>{"name":"write_note","arguments":{"body":"second"}}</tool_call>`
  assertSame(raw)
  assert.deepEqual(stream([...raw]).joined.map((c) => [c.name, c.arguments]), [["write_note", '{"body":"second"}']])
})

test("wherever a two-field JSON call is cut, a call quoted in its finished string isn't read", () => {
  const whole = `<tool_call>{"name":"write_note","arguments":{"body":"end with </tool_call> then ${xml("now", []).replaceAll("\n", " ")}","title":"T"}}</tool_call>`
  const failures: Array<string> = []
  for (let cut = "<tool_call>".length + 1; cut <= whole.length; cut++) {
    const raw = whole.slice(0, cut)
    for (const finish of ["length", "stop"] as const)
      for (const pieces of [[raw], [...raw]]) {
        const r = stream(pieces, { finish })
        if (r.joined.some((c) => c.name === "now")) failures.push(`${finish} …${raw.slice(-16)}`)
        assert.deepEqual(r.joined, r.toolCalls.map((c) => ({ id: c.id, name: c.function.name, arguments: c.function.arguments })))
      }
  }
  assert.deepEqual(failures, [])
})

test("every cutoff of the malformed JSON blocks streams the calls the end reads, and never a quoted one", () => {
  const second = '<tool_call>{"name":"write_note","arguments":{"body":"say now()"}}</tool_call>'
  for (const whole of [
    `<tool_call>{"name":"write_note","arguments":{"body":"first note}}</tool_call>${second}`,
    `<tool_call>{"name":"now","arguments":{}</tool_call>${second}`,
    `<tool_call>{"name":"write_note","arguments":{"body":"a </tool_call> b"}}</tool_call>${second}`,
    `<tool_call>{"name":"write_note","arguments":{"body":"x </tool_call> <tool_call> <function=now> </function>"}} oops</tool_call>${second}`,
    `<tool_call>{"name":"write_note","arguments":{"body":"x </tool_call> <tool_call> <function=now> </function> </tool_call>";"title":"T"}}</tool_call>${second}`,
    `<tool_call>{"name":"write_note","arguments":{"body":"bad \\q </tool_call> <tool_call> <function=now> </function> </tool_call>"}}</tool_call>${second}`,
    `<tool_call>{"name":"write_note","arguments":{"body":"x </tool_call> <tool_call> <function=now> </function> </tool_call>";"title":"y </tool_call> <tool_call> <function=now> </function> </tool_call>"}}</tool_call>${second}`
  ])
    for (let cut = 1; cut <= whole.length; cut++)
      for (const finish of ["length", "stop"] as const) {
        const r = stream([...whole.slice(0, cut)], { finish })
        assert.deepEqual(r.joined, r.toolCalls.map((c) => ({ id: c.id, name: c.function.name, arguments: c.function.arguments })))
        assert.ok(r.joined.every((c) => c.name === "write_note"), `${finish} …${whole.slice(cut - 16, cut)}`)
        // Whole, the genuine second call is read, unless a string left open swallowed it (it may only be quoted).
        if (cut === whole.length && !whole.includes("first note}}"))
          assert.equal(r.joined.at(-1)?.arguments, '{"body":"say now()"}', whole)
      }
})

test("a later field left open frees no call, neither one an earlier string quotes nor one its own string swallows", () => {
  const example = `see </tool_call> ${xml("now", []).replaceAll("\n", " ")}`
  const second = '<tool_call>{"name":"write_note","arguments":{"body":"second"}}</tool_call>'
  const raw = `<tool_call>{"name":"write_note","arguments":{"body":"${example}","title":"T}}</tool_call>${second}`
  assertSame(raw)
  for (const pieces of [[raw], [...raw], raw.match(/.{1,4}/gs) as Array<string>]) assert.deepEqual(stream(pieces).joined, [])
  for (let cut = 1; cut <= raw.length; cut++)
    for (const finish of ["length", "stop"] as const) {
      const r = stream([...raw.slice(0, cut)], { finish })
      assert.deepEqual(r.joined, r.toolCalls.map((c) => ({ id: c.id, name: c.function.name, arguments: c.function.arguments })))
      assert.ok(r.joined.every((c) => c.name === "write_note"), `${finish} …${raw.slice(cut - 16, cut)}`)
    }
})

test("a JSON string the reply ends in holds whatever follows: a call after it isn't read", () => {
  // A string left open before an XML or LFM2 call reads the same as a note quoting one the reply was cut in:
  // the block stays open, and no call it may only quote is dispatched.
  for (const body of ["first note}}", "first note"])
    for (const [next, format] of [[xml("now", []), "lfm3"], ["<|tool_call_start|>[now()]<|tool_call_end|>", "lfm2"]] as const) {
      const raw = `<tool_call>{"name":"write_note","arguments":{"body":"${body}</tool_call>${next}`
      assertSame(raw, { format })
      for (const pieces of [[raw], [...raw], raw.match(/.{1,4}/gs) as Array<string>]) assert.deepEqual(stream(pieces, { format }).joined, [])
    }
})

test("a bad escape in a JSON string doesn't free a call quoted after it", () => {
  const second = '<tool_call>{"name":"write_note","arguments":{"body":"second"}}</tool_call>'
  const raw = `<tool_call>{"name":"write_note","arguments":{"body":"bad \\q then </tool_call> ${xml("now", []).replaceAll("\n", " ")}"}}</tool_call>${second}`
  assertSame(raw)
  for (const pieces of [[raw], [...raw], raw.match(/.{1,4}/gs) as Array<string>])
    assert.deepEqual(stream(pieces).joined.map((c) => [c.name, c.arguments]), [["write_note", '{"body":"second"}']])
})

test("every cutoff of a JSON string left open before an XML or LFM2 call streams the calls the end reads, and no other", () => {
  const open = '<tool_call>{"name":"write_note","arguments":{"body":"first note}}</tool_call>'
  for (const [next, format] of [[xml("now", []), "lfm3"], ["<|tool_call_start|>[now()]<|tool_call_end|>", "lfm2"]] as const) {
    const whole = open + next
    for (let cut = 1; cut <= whole.length; cut++)
      for (const finish of ["length", "stop"] as const) {
        const r = stream([...whole.slice(0, cut)], { format, finish })
        assert.deepEqual(r.joined, r.toolCalls.map((c) => ({ id: c.id, name: c.function.name, arguments: c.function.arguments })))
        assert.ok(r.joined.every((c) => c.name === "now"), `${finish} …${whole.slice(cut - 16, cut)}`)
      }
  }
})

test("a reply cut inside a JSON string that documents tool markup dispatches no call it quotes", () => {
  const whole = `<tool_call>{"name":"write_note","arguments":{"body":"End a call with }}</tool_call>, e.g. ${xml("now", []).replaceAll("\n", " ")} and so on."}}</tool_call>`
  assert.deepEqual(stream([whole]).joined.map((c) => c.name), ["write_note"])
  for (let cut = 1; cut <= whole.length; cut++)
    for (const finish of ["length", "stop"] as const)
      for (const pieces of [[whole.slice(0, cut)], [...whole.slice(0, cut)]]) {
        const r = stream(pieces, { finish })
        assert.deepEqual(r.joined, r.toolCalls.map((c) => ({ id: c.id, name: c.function.name, arguments: c.function.arguments })))
        assert.ok(r.joined.every((c) => c.name === "write_note"), `${finish} …${whole.slice(cut - 16, cut)}`)
      }
})

test("a separator error never ends a JSON block inside a string that closed", () => {
  const raw = `<tool_call>{"name":"write_note","arguments":{"body":"End a call with }}</tool_call>, e.g. ${xml("now", []).replaceAll("\n", " ")}";"title":"T"}}</tool_call>`
  for (const pieces of [[raw], [...raw], raw.match(/.{1,4}/gs) as Array<string>]) assert.deepEqual(stream(pieces).joined, [])
})

test("a missing comma never ends a JSON block at a marker a later string quotes", () => {
  const raw = `<tool_call>{"name":"write_note","arguments":{"body":"B" "title":"see </tool_call> ${xml("now", []).replaceAll("\n", " ")}"}}</tool_call>`
  for (const pieces of [[raw], [...raw], raw.match(/.{1,4}/gs) as Array<string>]) assert.deepEqual(stream(pieces).joined, [])
})

test("an XML value that can't be a string goes out as its text is written; one that may be either, whole", () => {
  const raw = xml("write_note", [["title", "x"], ["tags", '["a", "b"]'], ["count", "12"]])
  const r = stream([...raw])
  // "tags" piece by piece as written (spacing kept), before its closing tag.
  const pieces = r.live.filter((p) => p.index === 0 && !p.id).map((p) => p.function.arguments)
  assert.ok(pieces.includes('"a') || pieces.includes("a"), JSON.stringify(pieces))
  assert.deepEqual(r.joined.map((c) => c.arguments), ['{"title":"x","tags":["a", "b"],"count":12}'])
  assertSame(raw)
})

test("a JSON value's text normalizes piece by piece as it would whole, at every prefix", () => {
  // As the streamer once read it: normalizeQuotesToJson of all the text so far, held back.
  const reference = (text: string, trim: boolean) => {
    let end = text.length
    while (trim && end > 0 && /\s/.test(text[end - 1] as string)) end--
    let slashes = 0
    while (slashes < end && text[end - 1 - slashes] === "\\") slashes++
    if (slashes % 2) end--
    if (end > 0 && /[\uD800-\uDBFF]/.test(text[end - 1] as string)) end--
    // A string's `\u` escape whose digits the text ends before: held back too, as llama.cpp master's parser holds it.
    let single = false
    let double = false
    for (let i = 0; i < end; i++) {
      const c = text[i]
      if (c === "\\" && (single || double) && i + 1 < end) {
        if (text[i + 1] === "u" && end - (i + 2) < 4 && /^[0-9a-fA-F]*$/.test(text.slice(i + 2, end))) {
          end = i
          break
        }
        i++
      } else if (c === '"' && !single) double = !double
      else if (c === "'" && !double) single = !single
    }
    return normalizeQuotesToJson(text.slice(0, end))
  }
  const alphabet = ['"', "'", "\\", " ", "\n", "T", "r", "u", "e", "N", "o", "n", "F", "a", "l", "s", "x", "1", ",", "[", "]", "{", "}", ":", "\uD83C", "\uDF89", "\u0001"]
  let seed = 1
  const random = () => (seed = (seed * 48271) % 0x7fffffff) / 0x7fffffff
  for (let round = 0; round < 300; round++) {
    const text = Array.from({ length: 1 + Math.floor(random() * 30) }, () => alphabet[Math.floor(random() * alphabet.length)]).join("")
    for (const trim of [true, false]) {
      const partial = createPartialJson()
      let good = ""
      for (let at = 0; at < text.length; ) {
        const next = Math.min(text.length, at + 1 + Math.floor(random() * 4))
        partial.add(text.slice(at, next))
        at = next
        const read = partial.read(trim)
        assert.ok(read, JSON.stringify(text))
        good += read.added
        assert.equal(good + read.rest, reference(text.slice(0, at), trim), JSON.stringify([text.slice(0, at), trim]))
      }
    }
  }
})

test("a long JSON argument streams in time linear in its length, as the whole reader reads it", () => {
  const items: Array<string> = []
  for (let i = 0, length = 0; length < 64 * 1024; i++) {
    items.push(`'item ${i}', True`)
    length += items[items.length - 1]!.length + 2
  }
  const value = `[${items.join(", ")}]`
  const raw = xml("write_note", [["tags", value]])
  const started = performance.now()
  const r = stream(raw.match(/[\s\S]{1,4}/g) as Array<string>)
  const ms = performance.now() - started
  const json = `{"tags":${normalizeQuotesToJson(value)}}`
  assert.equal(r.live.map((p) => p.function.arguments).join(""), json)
  assert.deepEqual(r.joined.map((c) => c.arguments), [json])
  // (Reading all the text so far on every piece took about 7.6 s here; linear, about 0.02 s.)
  assert.ok(ms < 2000, `${ms} ms`)
  // An LFM2 call's list and string, each read once too.
  const block = `<|tool_call_start|>[write_note(tags=${value}, body='${"ab\\n ".repeat(16 * 1024)}')]<|tool_call_end|>`
  const lfm2Started = performance.now()
  const lfm2 = stream(block.match(/[\s\S]{1,4}/g) as Array<string>, { format: "lfm2" })
  const lfm2Ms = performance.now() - lfm2Started
  assert.deepEqual(lfm2.joined.map((c) => c.arguments), [`{"tags":${json.slice(8, -1)},"body":"${"ab\\n ".repeat(16 * 1024)}"}`])
  assert.ok(lfm2Ms < 2000, `${lfm2Ms} ms`)
})

test("wherever a stop string or the token limit ends a call, what streamed is the arguments the end reads", () => {
  // A stop inside a JSON value leaves it as it streamed, unclosed, as master's mapper writes a partial value.
  const array = '<tool_call>\n<function=write_note>\n<parameter=tags>\n["al'
  assert.deepEqual(stream([...array]).joined.map((c) => c.arguments), ['{"tags":["al'])
  const list = "<|tool_call_start|>[write_note(title=\"T\", tags=['a', 'b"
  assert.deepEqual(stream([...list], { format: "lfm2" }).joined.map((c) => c.arguments), ['{"title":"T","tags":["a", "b'])
  // `</parameter>` without its newlines is the value's text, as master reads it (until "\n</parameter>\n").
  const compact = "<tool_call>\n<function=write_note>\n<parameter=title>\nHello</parameter></function>\n</tool_call>"
  assert.deepEqual(stream([...compact]).joined.map((c) => c.arguments), ['{"title":"Hello</parameter></function>\\n</tool_call>"}'])
  const whole: Array<[string, "lfm2" | "lfm3"]> = [
    [
      xml("save", [
        ["title", 'A "t" \\ </parameter> x'],
        ["tags", '["a\\"b\\u00e9", -1.5e+3, true, null, {"k": [1, {}], "q": null}, [], "\\\\"]'],
        ["count", "-12"],
        ["meta", '{"x": {"y": false}, "z": "w"}'],
        ["any", "[1, 2]"]
      ]),
      "lfm3"
    ],
    [`<|tool_call_start|>[save(title="A, b", tags=['x "y"', True, None, {'k': [1, 2.5]}, 'it\\'s  '], count=3), now()]<|tool_call_end|>`, "lfm2"],
    [`<|tool_call_start|>[write_note(tags=["a]b", "c\\"]d", 'e\\'}f', "\\u00e9\\\\"], count=-2, title='x'), now(), save(meta={"k": {'z': [None, False]}}, any=[1, "2"])]<|tool_call_end|>`, "lfm2"],
    [`<|tool_call_start|>[save(any=True, count=12, title="caf\\u00e9 \\n x")]<|tool_call_end|>`, "lfm2"]
  ]
  const failures: Array<string> = []
  const cases: Array<[string, "lfm2" | "lfm3"]> = [[array, "lfm3"], [list, "lfm2"], [compact, "lfm3"]]
  for (const [raw, format] of whole) for (let i = 1; i <= raw.length; i++) cases.push([raw.slice(0, i), format])
  for (const [raw, format] of cases)
    for (const finish of ["stop", "length"] as const)
    for (const pieces of [[raw], [...raw], raw.match(/[\s\S]{1,4}/g) as Array<string>]) {
      const r = stream(pieces, { format, finish })
      const joined = r.joined.map((c) => c.arguments)
      if (JSON.stringify(joined) !== JSON.stringify(r.whole.map((c) => c.function.arguments))) failures.push(`${finish} ${JSON.stringify(raw.slice(-24))}: ${joined.join(" ")}`)
    }
  assert.deepEqual(failures, [])
  // Whole, the calls parse.
  for (const [raw, format] of whole) for (const c of stream([raw], { format }).joined) assert.doesNotThrow(() => JSON.parse(c.arguments), c.arguments)
})
