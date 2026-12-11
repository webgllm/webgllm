import assert from "node:assert/strict"
import { test } from "node:test"
import hub from "./test-fixtures/hub.json" with { type: "json" }
import { loadTokenizer } from "./tokenizer.js"
import type { ChatMessage, ChatTool } from "./tokenizer.js"
import { withCallsInText, withSpaceBeforeCalls } from "./tool-calls.js"

const TEMPLATES = {
  lfm3: "https://huggingface.co/LiquidAI/LFM3-1.7B/resolve/main/chat_template.jinja",
  qwen: "https://huggingface.co/Qwen/Qwen3.5-2B/resolve/main/chat_template.jinja",
  lfm25: "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF/resolve/main/qad/chat_template.jinja",
  lfm25Onnx: "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-ONNX/resolve/main/chat_template.jinja"
}

/** A tokenizer with the model's real chat template, over a one-token vocabulary: only its prompts are checked. */
function withTemplate(url: string) {
  const chatTemplate = (hub as Record<string, { body: unknown }>)[url]?.body as string
  const specials = ["<|startoftext|>", "<|im_start|>", "<|im_end|>", "<|pad|>", "<think>", "</think>"]
  return loadTokenizer({
    tokenizerJson: {
      model: { type: "BPE", vocab: { x: 0 }, merges: [], unk_token: "x" },
      normalizer: null,
      pre_tokenizer: null,
      post_processor: null,
      decoder: null,
      added_tokens: specials.map((content, i) => ({ id: 10 + i, content, special: true, normalized: false }))
    },
    tokenizerConfig: { chat_template: chatTemplate, bos_token: "<|startoftext|>", eos_token: "<|im_end|>", pad_token: "<|pad|>" }
  } as never)
}

const call: ChatMessage = {
  role: "assistant",
  content: "",
  tool_calls: [{ id: "c", type: "function", function: { name: "get_weather", arguments: { city: "Oslo" } } }]
}

test("the templates that write past tool calls, and a turn's second one (llama.cpp's default for parallel calls)", () => {
  for (const url of [TEMPLATES.lfm3, TEMPLATES.qwen, TEMPLATES.lfm25]) {
    assert.equal(withTemplate(url).writesToolCalls(), true, url)
    assert.equal(withTemplate(url).writesParallelToolCalls(), true, url)
  }
  assert.equal(withTemplate(TEMPLATES.lfm25Onnx).writesToolCalls(), false)
  assert.equal(withTemplate(TEMPLATES.lfm25Onnx).writesParallelToolCalls(), false)
})

test("LFM2.5's template writes a past call itself; where a template can't, the call goes into the turn's text", () => {
  const chat: Array<ChatMessage> = [{ role: "user", content: "Weather?" }, call, { role: "tool", content: "18C", tool_call_id: "c" }]
  assert.match(withTemplate(TEMPLATES.lfm25).applyChatTemplate(chat), /<\|tool_call_start\|>\[get_weather\(city='Oslo'\)\]<\|tool_call_end\|>/)
  const onnx = withTemplate(TEMPLATES.lfm25Onnx)
  assert.doesNotMatch(onnx.applyChatTemplate(chat), /get_weather/, "the ONNX template drops tool_calls")
  assert.match(onnx.applyChatTemplate(withCallsInText(chat, "lfm2")), /<\|tool_call_start\|>\[get_weather\(city="Oslo"\)\]<\|tool_call_end\|>/)
  // Formats whose templates write tool_calls are left as they are.
  assert.equal(withCallsInText(chat, "lfm3"), chat)
})

test("LFM3: a turn that only calls tools is written with a space before the call, so after the result LFM3 replies", () => {
  const empty: ChatMessage = { ...call, content: null as never }
  const said: ChatMessage = { ...call, content: "Checking." }
  const chat: Array<ChatMessage> = [{ role: "user", content: "Weather?" }, call, { role: "tool", content: "18C", tool_call_id: "c" }, empty, { role: "tool", content: "18C", tool_call_id: "c" }, said, { role: "tool", content: "18C", tool_call_id: "c" }]
  const lfm3 = withTemplate(TEMPLATES.lfm3)
  // As the template writes it alone (llama.cpp too): `<think></think><tool_call>`, the way a turn with no thinking opens.
  assert.match(lfm3.applyChatTemplate(chat), /<think><\/think><tool_call>/)
  const spaced = lfm3.applyChatTemplate(withSpaceBeforeCalls(chat, "lfm3"), { enableThinking: false, addGenerationPrompt: true })
  assert.doesNotMatch(spaced, /<think><\/think><tool_call>/)
  assert.equal(spaced.match(/<think><\/think> <tool_call>/g)?.length, 2, "the empty and the null turn")
  assert.match(spaced, /<think><\/think>Checking\.<tool_call>/, "text is kept as it is")
  assert.ok(spaced.endsWith("<|im_start|>assistant\n<think></think>"), "the turn to write is left alone")
  // Other formats are left as they are.
  for (const format of ["lfm2", "qwen3.5"] as const) assert.equal(withSpaceBeforeCalls(chat, format), chat)
})

test("a last assistant message is continued as llama.cpp continues it", () => {
  const hi: ChatMessage = { role: "user", content: "Hi" }
  const lfm3 = withTemplate(TEMPLATES.lfm3)
  const asked = lfm3.applyChatTemplate([hi], { addGenerationPrompt: true })
  // Text: the generation prompt cut where it opens a thought, the thought closed, then the text.
  const text = lfm3.applyChatTemplate([hi, { role: "assistant", content: "Hel" }], { continueFinalMessage: true })
  assert.equal(text, asked.slice(0, asked.lastIndexOf("<think>")) + "<think></think>Hel")
  // Thinking and no text yet: the thought stays open.
  const thinking = lfm3.applyChatTemplate([hi, { role: "assistant", content: "", reasoning_content: "Hmm" }], { continueFinalMessage: true })
  assert.ok(thinking.endsWith("<|im_start|>assistant\n<think>Hmm"), JSON.stringify(thinking.slice(-40)))
  // Qwen3.5 with thinking off writes `<think>\n\n</think>\n\n`; a continuation writes its own thought instead.
  const qwen = withTemplate(TEMPLATES.qwen)
  const continued = qwen.applyChatTemplate([hi, { role: "assistant", content: "Hel" }], { continueFinalMessage: true })
  assert.ok(continued.endsWith("<|im_start|>assistant\n<think></think>Hel"), JSON.stringify(continued.slice(-40)))
  // A template without thinking tags: the generation prompt, then the text.
  const onnx = withTemplate(TEMPLATES.lfm25Onnx)
  assert.equal(
    onnx.applyChatTemplate([hi, { role: "assistant", content: "Hel" }], { continueFinalMessage: true }),
    onnx.applyChatTemplate([hi], { addGenerationPrompt: true }) + "Hel"
  )
})

test("XML values read by their parameter's schema: a string stays the text written, as llama.cpp reads it", async () => {
  const { parseToolCalls } = await import("./tool-calls.js")
  const tools: Array<ChatTool> = [{
    type: "function",
    function: {
      name: "f",
      description: "",
      parameters: {
        type: "object",
        $defs: { code: { type: "string" } },
        properties: { s: { type: "string" }, n: { type: "integer" }, b: { type: "boolean" }, r: { $ref: "#/$defs/code" }, maybe: { type: ["string", "null"] } }
      }
    }
  }]
  const call = (body: string) => `<tool_call>\n<function=f>\n${body}</function>\n</tool_call>`
  const p = (k: string, v: string) => `<parameter=${k}>\n${v}\n</parameter>\n`
  const [read] = parseToolCalls(call(p("s", "123") + p("n", "123") + p("b", "true") + p("r", "null") + p("maybe", "false")), false, tools)
  assert.deepEqual(read?.args, { s: "123", n: 123, b: true, r: "null", maybe: "false" })
  // A parameter the tool doesn't declare, or a tool not offered: JSON where it parses, as before.
  assert.deepEqual(parseToolCalls(call(p("other", "123")), false, tools)[0]?.args, { other: 123 })
  assert.deepEqual(parseToolCalls(call(p("s", "123")))[0]?.args, { s: 123 })
})

test("XML values as llama.cpp's qwen3-coder parser reads them: by the parameter's types, to `\\n</parameter>\\n`", async () => {
  const { parseToolCalls } = await import("./tool-calls.js")
  const tools: Array<ChatTool> = [{
    type: "function",
    function: {
      name: "f",
      description: "",
      parameters: { type: "object", properties: { s: { type: "string" }, either: { type: ["string", "integer"] }, any: {}, list: { type: "array" } } }
    }
  }]
  const call = (body: string) => `<tool_call>\n<function=f>\n${body}</function>\n</tool_call>`
  const read = (body: string) => parseToolCalls(call(body), false, tools)[0]!
  // A string or others: JSON of the others first (no JSON string), then the text.
  assert.deepEqual(read("<parameter=either>\n12\n</parameter>\n<parameter=any>\n{\"a\": 1}\n</parameter>\n").args, { either: 12, any: { a: 1 } })
  assert.deepEqual(read("<parameter=either>\ntrue\n</parameter>\n<parameter=any>\n\"q\"\n</parameter>\n").args, { either: "true", any: "\"q\"" })
  // (The JSON alternative starts with its newline: without one the value is the text.)
  assert.deepEqual(read("<parameter=either>12\n</parameter>\n").args, { either: "12" })
  // A string runs to `\n</parameter>\n`, so it may hold `</parameter>` itself; one leading newline isn't its.
  assert.deepEqual(read("<parameter=s>\n\na</parameter> b\n</parameter>\n").args, { s: "\na</parameter> b" })
  assert.deepEqual(read("<parameter=s>\n</parameter>\n").args, { s: "" })
  // A JSON value keeps the model's spacing in the arguments, as llama.cpp's do.
  assert.equal(read("<parameter=list>\n[1, 2]\n</parameter>\n<parameter=s>\nx\n</parameter>\n").json, '{"list":[1, 2],"s":"x"}')
})

test("a JSON value's text is quote-normalized as llama.cpp's normalize_quotes_to_json does", async () => {
  const { normalizeQuotesToJson } = await import("./tool-calls.js")
  assert.equal(normalizeQuotesToJson(`{'a': 'it\\'s', "b": [True, None, False]}`), `{"a": "it's", "b": [true, null, false]}`)
  assert.equal(normalizeQuotesToJson(`['say "hi"']`), `["say \\"hi\\""]`)
  assert.equal(normalizeQuotesToJson(`[Tr`), `[tr`)
})
