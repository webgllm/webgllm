import assert from "node:assert/strict"
import { test } from "node:test"
import { createThinkingSplitter, createThinkingTracker, splitThinking, tagsIn } from "./reply.js"

const join = (pieces: Array<{ kind: string; text: string }>, kind: string) => pieces.filter((p) => p.kind === kind).map((p) => p.text).join("")

/** Streams `chunks` through the XML format's splitter, every tag in them a special token's text (see tagsIn). */
function streamed(chunks: string[], o: { format?: "lfm2" | "lfm3" } = {}) {
  const splitter = createThinkingSplitter(o)
  const all = tagsIn(chunks.join(""))
  let at = 0
  const pieces = chunks.flatMap((chunk) => {
    const tags = all.filter((t) => t >= at && t < at + chunk.length).map((t) => t - at)
    at += chunk.length
    return splitter.push(chunk, tags)
  })
  return [...pieces, ...splitter.flush()]
}

test("XML format (llama.cpp's qwen3-coder): whitespace after <think> and after the thought isn't text, nor one newline before </think>", () => {
  for (const chunks of [["<think>\n plan\nmore\n</think>\n\nAnswer \n"], [..."<think>\n plan\nmore\n</think>\n\nAnswer \n"]]) {
    const pieces = streamed(chunks)
    assert.equal(join(pieces, "thinking"), "plan\nmore")
    assert.equal(join(pieces, "answer"), "Answer \n", "nothing trimmed at the end")
  }
  // Only one newline before </think> goes.
  assert.deepEqual(splitThinking("<think>a\n\n</think>b"), { thinking: "a\n", answer: "b" })
  // A thought of whitespace alone is none.
  assert.deepEqual(splitThinking("<think>\n \n</think>\nb"), { thinking: "", answer: "b" })
  // A thought opens only with <think> as the reply's first text: after whitespace it's the answer's, where its tag
  // tokens aren't shown (llama.cpp master shows them).
  assert.deepEqual(splitThinking(" <think>a</think>b"), { thinking: "", answer: "ab" })
  // The same characters in ordinary tokens are text, shown.
  assert.deepEqual(splitThinking(" <think>a</think>b", { tags: [] }), { thinking: "", answer: "<think>a</think>b" })
})

test("past the thought, the thought's tag tokens aren't shown, stray closes and empty blocks included (llama.cpp master shows them); other marker-shaped text is the answer's", () => {
  const pieces = streamed(["<think>plan</think>", "<think>\n</think>", " </think>21"])
  assert.equal(join(pieces, "thinking"), "plan")
  assert.equal(join(pieces, "answer"), "\n 21")
  // With thinking off the reply opens in the answer: a `</think>` the model writes there closes nothing.
  assert.equal(join(streamed(["Done.", " Wait, I passed the same text.", "</think>", "Fixed."]), "answer"), "Done. Wait, I passed the same text.Fixed.")
  // A whole tag token is left out; the start of one that never completes is text.
  for (const [suffix, shown] of [["<th", "<th"], ["<think> ", " "], ["<think> </thi", " </thi"]]) assert.equal(join(streamed(["<think>plan</think>", suffix!]), "answer"), shown)
})

test("LFM2 (llama.cpp's lfm2 parser): thought and answer exactly as written, unless the thought is all whitespace", () => {
  const raw = "<think>\n plan\n</think>\n\nAnswer \n"
  for (const chunks of [[raw], [...raw]]) {
    const splitter = createThinkingSplitter({ format: "lfm2" })
    const pieces = [...chunks.flatMap((c) => splitter.push(c)), ...splitter.flush()]
    assert.equal(join(pieces, "thinking"), "\n plan\n")
    assert.equal(join(pieces, "answer"), "\n\nAnswer \n")
  }
  assert.deepEqual(splitThinking("<think> \n</think>x", { format: "lfm2" }), { thinking: "", answer: "x" })
  assert.deepEqual(splitThinking("<think> \nx</think>", { format: "lfm2" }), { thinking: " \nx", answer: "" })
})

test("literal JSON retains Paris closing markers, nonempty thought tags and UTF-8 text exactly, written in ordinary tokens (the answer's grammar never draws the tag tokens)",()=>{
  const value="Paris</think>Paris <think>tag</think> héllo 👑"
  const raw=JSON.stringify({value})
  for(const chunks of [[raw],[...raw],raw.match(/.{1,3}/gu)??[raw]]){
    const splitter=createThinkingSplitter()
    const pieces=[...chunks.flatMap((chunk)=>splitter.push(chunk,[])),...splitter.flush()]
    const answer=pieces.filter(piece=>piece.kind==="answer").map(piece=>piece.text).join("")
    assert.equal(answer,raw)
    assert.equal(JSON.parse(answer).value,value)
    assert.equal(pieces.filter(piece=>piece.kind==="thinking").length,0)
  }
})

test("the thinking tracker finds a close that starts inside a token of the thought's text", () => {
  // LFM3 has a token " </": its space is the thought's, its "</" the start of the close.
  const t = createThinkingTracker({ startsInThinking: true, format: "lfm2" })
  for (const text of ["plan", " </", "think", ">", "Hello"]) t.observe(text)
  assert.equal(t.thinking, false)
  assert.equal(t.tokens, 2)
  // The same, with the rest of the close in one token.
  const u = createThinkingTracker({ startsInThinking: true, format: "lfm2" })
  for (const text of ["plan </", "think>", "Hi"]) u.observe(text)
  assert.equal(u.thinking, false)
  assert.equal(u.tokens, 1)
})

test("the thinking tracker reads thinking from the text alone, as the splitter does", () => {
  // A marker token decoded with text before it ("\uFFFD<think>" in one chunk) is answer text.
  const lead = createThinkingTracker({ startsInThinking: false, format: "lfm2" })
  lead.observe("\uFFFD<think>")
  assert.equal(lead.thinking, false)
  // A literal <think> inside a thought, the marker token included, is the thought's text.
  const inside = createThinkingTracker({ startsInThinking: true, format: "lfm2" })
  for (const text of ["Use ", "<think>", " liter", "ally", "</think>", "Hi"]) inside.observe(text)
  assert.equal(inside.thinking, false)
  assert.equal(inside.tokens, 4)
})

test("the thinking tracker counts a token whose text the stream decoder held back, not the close it came out with", () => {
  const utf8 = (text: string) => new TextEncoder().encode(text)
  // LFM3's "<think>\uFFFD</think>": the decoder emits nothing for the middle token (an invalid byte), then "\uFFFD</think>" with the close.
  const t = createThinkingTracker({ startsInThinking: false, format: "lfm2" })
  for (const [text, bytes] of [["<think>", utf8("<think>")], ["", Uint8Array.of(0xff)], ["\uFFFD</think>", utf8("</think>")], ["Hi", utf8("Hi")]] as const) t.observe(text, bytes)
  assert.equal(t.thinking, false)
  assert.equal(t.tokens, 1)
  // After some thinking too, and with the held text emitted beside more of the thought.
  const u = createThinkingTracker({ startsInThinking: true, format: "lfm2" })
  for (const [text, bytes] of [["plan", utf8("plan")], ["", Uint8Array.of(0xff)], ["\uFFFD more", utf8(" more")], ["</think>", utf8("</think>")]] as const) u.observe(text, bytes)
  assert.equal(u.tokens, 3)
})

test("the thinking tracker counts the thought's tokens by their own bytes, wherever the decoder puts their text", () => {
  const b = (...bytes: number[]) => Uint8Array.from(bytes)
  const utf8 = (text: string) => new TextEncoder().encode(text)
  // "\u{1F307}" (F0 9F 8C 87) in two tokens: the decoder emits nothing, then the whole emoji. Two tokens of thought.
  const emoji = createThinkingTracker({ startsInThinking: false, format: "lfm2" })
  emoji.observe("<think>", utf8("<think>"))
  emoji.observe("", b(0xf0, 0x9f))
  emoji.observe("\u{1F307}", b(0x8c, 0x87))
  emoji.observe("</think>", utf8("</think>"))
  assert.equal(emoji.thinking, false)
  assert.equal(emoji.tokens, 2)
  // One token whose bytes decode to two replacement characters, emitted with the close: one token of thought.
  const two = createThinkingTracker({ startsInThinking: false, format: "lfm2" })
  two.observe("<think>", utf8("<think>"))
  two.observe("", b(0xe2, 0x82))
  two.observe("\uFFFD\uFFFD</think>", utf8("</think>"))
  assert.equal(two.thinking, false)
  assert.equal(two.tokens, 1)
})

test("in the XML format, a <tool_call> token ends the thinking and starts the answer, as llama.cpp's qwen3-coder reads it", () => {
  const raw = "<think>I'll check.<tool_call>\n<function=f>\n</function>\n</tool_call>"
  for (const chunks of [[raw], [...raw]]) {
    const pieces = streamed(chunks)
    assert.equal(join(pieces, "thinking"), "I'll check.")
    assert.equal(join(pieces, "answer"), "<tool_call>\n<function=f>\n</function>\n</tool_call>")
  }
  // Without it (LFM2), the marker is the thought's text.
  assert.equal(splitThinking("<think>a<tool_call>b</think>c", { format: "lfm2" }).thinking, "a<tool_call>b")
  // The tracker ends the thought at the marker's token too.
  const tracker = createThinkingTracker({ startsInThinking: true, format: "lfm3" })
  tracker.observe("plan")
  tracker.observe("<tool_call>", undefined, "<tool_call>")
  assert.equal(tracker.thinking, false)
  assert.equal(tracker.tokens, 1)
})

test("the XML format's tags are special tokens alone (llama.cpp's p.token): the same characters in ordinary tokens are text", () => {
  // <think>, </think> and <tool_call> written in ordinary tokens: the answer's text, or the thought's.
  assert.deepEqual(splitThinking("<think>a</think>b", { tags: [] }), { thinking: "", answer: "<think>a</think>b" })
  assert.deepEqual(splitThinking("<think>a</think>b</think>c", { tags: [0, 17] }), { thinking: "a</think>b", answer: "c" })
  assert.deepEqual(splitThinking("<think>a<tool_call>b</think>c", { tags: [0, 20] }), { thinking: "a<tool_call>b", answer: "c" })
  // Streamed: the text-written close goes out as the thought's at once, not held back.
  const splitter = createThinkingSplitter()
  assert.deepEqual(splitter.push("<think>", [0]), [])
  assert.deepEqual(splitter.push("a</thi"), [{ kind: "thinking", text: "a</thi" }])
  assert.deepEqual(splitter.push("nk>"), [{ kind: "thinking", text: "nk>" }])
  assert.deepEqual(splitter.push("</think>", [0]), [])
  assert.deepEqual(splitter.push(" ok"), [{ kind: "answer", text: "ok" }])
  // The tracker: a close written as text doesn't end the thought; a </think> token does.
  const tracker = createThinkingTracker({ startsInThinking: false, format: "lfm3" })
  tracker.observe("<think>", undefined, "<think>")
  tracker.observe("</thi")
  tracker.observe("nk>")
  tracker.observe("<tool_call>")
  assert.equal(tracker.thinking, true)
  assert.equal(tracker.closing, 0)
  tracker.observe("</think>", undefined, "</think>")
  assert.equal(tracker.thinking, false)
  assert.equal(tracker.tokens, 3)
  // A <think> in ordinary tokens opens no thought.
  const plain = createThinkingTracker({ startsInThinking: false, format: "lfm3" })
  plain.observe("<think>")
  assert.equal(plain.thinking, false)
  // LFM2's tags are text (p.literal): written in any tokens they're tags.
  assert.deepEqual(splitThinking("<think>a</think>b", { format: "lfm2", tags: [] }), { thinking: "a", answer: "b" })
})
