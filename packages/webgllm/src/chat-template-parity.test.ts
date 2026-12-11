import assert from "node:assert/strict"
import { test } from "node:test"
import hub from "./test-fixtures/hub.json" with { type: "json" }
import { loadTokenizer } from "./tokenizer.js"
import type { ChatMessage, ChatTool } from "./tokenizer.js"
import { withSpaceBeforeCalls } from "./tool-calls.js"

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

test("the templates that write a turn's second tool call (llama.cpp's default for parallel calls)", () => {
  for (const url of [TEMPLATES.lfm3, TEMPLATES.qwen, TEMPLATES.lfm25]) assert.equal(withTemplate(url).writesParallelToolCalls(), true, url)
  assert.equal(withTemplate(TEMPLATES.lfm25Onnx).writesParallelToolCalls(), false)
})

test("past calls go to the template as tool_calls only: a template that doesn't write them drops them, as in llama.cpp", () => {
  const chat: Array<ChatMessage> = [{ role: "user", content: "Weather?" }, call, { role: "tool", content: "18C", tool_call_id: "c" }]
  assert.match(withTemplate(TEMPLATES.lfm25).applyChatTemplate(chat), /<\|tool_call_start\|>\[get_weather\(city='Oslo'\)\]<\|tool_call_end\|>/)
  assert.doesNotMatch(withTemplate(TEMPLATES.lfm25Onnx).applyChatTemplate(chat), /get_weather/, "the ONNX template drops tool_calls")
})

test("LFM3 with thinking off: a turn that only calls tools is written with a space before the call, so after the result LFM3 replies", () => {
  const empty: ChatMessage = { ...call, content: null as never }
  const said: ChatMessage = { ...call, content: "Checking." }
  const chat: Array<ChatMessage> = [{ role: "user", content: "Weather?" }, call, { role: "tool", content: "18C", tool_call_id: "c" }, empty, { role: "tool", content: "18C", tool_call_id: "c" }, said, { role: "tool", content: "18C", tool_call_id: "c" }]
  const lfm3 = withTemplate(TEMPLATES.lfm3)
  // As the template writes it alone (llama.cpp too): `<think></think><tool_call>`, the way a turn with no thinking opens.
  assert.match(lfm3.applyChatTemplate(chat), /<think><\/think><tool_call>/)
  const spaced = lfm3.applyChatTemplate(withSpaceBeforeCalls(chat, "lfm3", false), { enableThinking: false, addGenerationPrompt: true })
  assert.doesNotMatch(spaced, /<think><\/think><tool_call>/)
  assert.equal(spaced.match(/<think><\/think> <tool_call>/g)?.length, 2, "the empty and the null turn")
  assert.match(spaced, /<think><\/think>Checking\.<tool_call>/, "text is kept as it is")
  assert.ok(spaced.endsWith("<|im_start|>assistant\n<think></think>"), "the turn to write is left alone")
  // Other formats are left as they are.
  for (const format of ["lfm2", "qwen3.5"] as const) assert.equal(withSpaceBeforeCalls(chat, format, false), chat)
  // With thinking on (or left to the template, which thinks), the chat is the template's, as in llama.cpp.
  assert.equal(withSpaceBeforeCalls(chat, "lfm3", true), chat)
  assert.equal(withSpaceBeforeCalls(chat, "lfm3", undefined), chat)
})

test("a last assistant message is continued as llama.cpp master's handler for the template continues it", () => {
  const hi: ChatMessage = { role: "user", content: "Hi" }
  const hel: ChatMessage = { role: "assistant", content: "Hel" }
  const hmm: ChatMessage = { role: "assistant", content: "", reasoning_content: "Hmm" }
  // LFM3 (Qwen3-Coder's handler, compact: its prompt with thinking off ends in <think></think>).
  const lfm3 = withTemplate(TEMPLATES.lfm3)
  const closed = lfm3.applyChatTemplate([hi])
  assert.equal(lfm3.applyChatTemplate([hi, hel], { continueFinalMessage: true }), closed + "<|im_start|>assistant\n<think></think>Hel")
  assert.equal(lfm3.applyChatTemplate([hi, { ...hel, reasoning_content: "Hmm" }], { continueFinalMessage: true }), closed + "<|im_start|>assistant\n<think>Hmm</think>Hel")
  // Thinking and no text yet: the thought stays open.
  assert.equal(lfm3.applyChatTemplate([hi, hmm], { continueFinalMessage: true }), closed + "<|im_start|>assistant\n<think>Hmm")
  assert.equal(lfm3.applyChatTemplate([hi, hmm], { continueFinalMessage: "content" }), closed + "<|im_start|>assistant\n<think>Hmm</think>")
  // Qwen3.5 (Qwen3-Coder's handler): newlines around the thought.
  const qwen = withTemplate(TEMPLATES.qwen)
  assert.equal(qwen.applyChatTemplate([hi, hel], { continueFinalMessage: true }), qwen.applyChatTemplate([hi]) + "<|im_start|>assistant\n<think>\n\n</think>\n\nHel")
  assert.equal(qwen.applyChatTemplate([hi, hmm], { continueFinalMessage: true }), qwen.applyChatTemplate([hi]) + "<|im_start|>assistant\n<think>\nHmm")
  // LFM2.5 (LFM2's handler): think tags even where the template has none, as there.
  const onnx = withTemplate(TEMPLATES.lfm25Onnx)
  assert.equal(onnx.applyChatTemplate([hi, hel], { continueFinalMessage: true }), onnx.applyChatTemplate([hi]) + "<|im_start|>assistant\n<think></think>Hel")
  // Text parts join with "\n\n".
  const parts: ChatMessage = { role: "assistant", content: [{ type: "text", text: "A" }, { type: "text", text: "B" }] }
  assert.ok(lfm3.applyChatTemplate([hi, parts], { continueFinalMessage: true }).endsWith("<think></think>A\n\nB"))
  // Another template (the generic handler): its generation prompt, then the text.
  const plain = withSource("{% for m in messages %}[{{ m.role }}:{{ m.content }}]{% endfor %}{% if add_generation_prompt %}[assistant:{% endif %}")
  assert.equal(plain.applyChatTemplate([hi, hel], { continueFinalMessage: true }), "[user:Hi][assistant:Hel")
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

/** A tokenizer whose template is `source`, over a one-token vocabulary. */
function withSource(source: string) {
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
    tokenizerConfig: { chat_template: source, bos_token: "<|startoftext|>", eos_token: "<|im_end|>", pad_token: "<|pad|>" }
  } as never)
}

const flag = (name: string) => `${name}={% if ${name} is defined %}{% if ${name} is boolean %}{{ '1' if ${name} else '0' }}{% else %}{{ ${name} }}{% endif %}{% else %}-{% endif %};`

test("the template's variables, as llama.cpp master sets them", () => {
  const names = ["bos_token", "eos_token", "enable_thinking", "add_generation_prompt", "datetime", "date_string", "reasoning_effort", "reasoning_strength", "preserve_thinking", "clear_thinking", "drop_thinking", "truncate_history_thinking", "pad_token"]
  const source = names.map(flag).join("") + "tools={{ 'set' if tools is defined else '-' }}"
  const hi: Array<ChatMessage> = [{ role: "user", content: "Hi" }]
  const read = (text: string) => Object.fromEntries(text.split(";").map((pair) => pair.split("=") as [string, string]))
  const plain = read(withSource(source).applyChatTemplate(hi))
  assert.equal(plain.bos_token, "<|startoftext|>")
  assert.equal(plain.eos_token, "<|im_end|>")
  assert.equal(plain.pad_token, "-", "only bos and eos")
  assert.equal(plain.enable_thinking, "0", "no <think> in the template: thinking isn't supported")
  assert.equal(plain.add_generation_prompt, "-", "only when true")
  assert.equal(plain.tools, "-", "only when there are tools")
  assert.match(plain.datetime, /^[A-Z][a-z]{2} \d{2} \d{4}$/)
  assert.match(plain.date_string, /^\d{2} [A-Z][a-z]{2} \d{4}$/)
  assert.equal(plain.reasoning_strength, "-")
  const set = read(withSource(source + "<think>").applyChatTemplate(hi, {
    addGenerationPrompt: true,
    tools: [{ type: "function", function: { name: "f" } }],
    reasoning_effort: "low",
    preserve_reasoning: false,
    bos_token: "no",
    datetime: "today"
  }))
  assert.equal(set.enable_thinking, "1", "a template that writes <think> supports thinking")
  assert.equal(set.add_generation_prompt, "1")
  assert.equal(set.tools.replace(/<think>$/, ""), "set")
  assert.equal(set.bos_token, "<|startoftext|>", "bos comes from the model, not the kwargs")
  assert.equal(set.datetime, "today", "kwargs go over llama.cpp's own variables")
  assert.deepEqual([set.reasoning_effort, set.reasoning_strength], ["low", "low"])
  assert.deepEqual([set.preserve_thinking, set.clear_thinking, set.drop_thinking, set.truncate_history_thinking], ["0", "1", "1", "1"])
})

test("datetime and date_string as llama.cpp formats them", async () => {
  const { dateVariables } = await import("./tokenizer.js")
  assert.deepEqual(dateVariables(new Date(2026, 11, 5)), { datetime: "Dec 05 2026", date_string: "05 Dec 2026" })
})

test("system messages stay where they are; a template without a system role gets the first merged into the next", () => {
  const qwen = withTemplate(TEMPLATES.qwen)
  const sys: ChatMessage = { role: "system", content: "Be brief." }
  const hi: ChatMessage = { role: "user", content: "Hi" }
  assert.match(qwen.applyChatTemplate([sys, hi]), /^<\|im_start\|>system\nBe brief\.<\|im_end\|>/)
  // As in llama.cpp, Qwen3.5's template refuses a system message after the first.
  assert.throws(() => qwen.applyChatTemplate([hi, sys]), /System message must be at the beginning/)
  // A template that never writes a system message's content.
  const plain = withSource("{% for m in messages %}{% if m.role != 'system' %}[{{ m.role }}:{{ m.content }}]{% endif %}{% endfor %}")
  assert.equal(plain.applyChatTemplate([sys, hi, sys, hi]), "[user:Be brief.\nHi][user:Hi]", "only the first system message is merged")
  assert.equal(plain.applyChatTemplate([sys]), "", "dropped when it's the only message")
})

test("text parts: as parts to templates that take them, joined with \"\\n\" for templates that take only strings", () => {
  const parts: ChatMessage = { role: "user", content: [{ type: "text", text: "Weather " }, { type: "text", text: "in Oslo?" }] }
  // LFM3's and Qwen3.5's templates take both: the parts, written as the template writes them.
  assert.match(withTemplate(TEMPLATES.lfm3).applyChatTemplate([parts]), /<\|im_start\|>user\nWeather in Oslo\?<\|im_end\|>/)
  assert.match(withTemplate(TEMPLATES.qwen).applyChatTemplate([parts]), /<\|im_start\|>user\nWeather in Oslo\?<\|im_end\|>/)
  // LFM2.5's ONNX template writes non-string content as JSON: it takes strings only.
  assert.match(withTemplate(TEMPLATES.lfm25Onnx).applyChatTemplate([parts]), /<\|im_start\|>user\nWeather \nin Oslo\?<\|im_end\|>/)
  // A template that only reads parts gets a string as one text part.
  const typed = withSource("{% for m in messages %}{% for p in m.content %}[{{ p.text }}]{% endfor %}{% endfor %}")
  assert.equal(typed.applyChatTemplate([{ role: "user", content: "Hi" }]), "[Hi]")
})

test("past calls' arguments: parsed for templates that read objects, as text for the others; text that isn't JSON is an error", () => {
  const user: ChatMessage = { role: "user", content: "Weather?" }
  const turn = (args: unknown): ChatMessage => ({ role: "assistant", content: "", tool_calls: [{ id: "c", type: "function", function: { name: "get_weather", arguments: args } }] })
  // LFM3 reads objects: JSON text is parsed, as llama.cpp parses it.
  const lfm3 = withTemplate(TEMPLATES.lfm3)
  assert.match(lfm3.applyChatTemplate([user, turn('{"city":"Oslo"}')]), /<parameter=city>\nOslo\n<\/parameter>/)
  assert.throws(() => lfm3.applyChatTemplate([user, turn('{"city":"Os')]), /Failed to parse tool call arguments as JSON/)
  // A template that writes only text arguments gets the text, a value as its JSON.
  const plain = withSource("{% for m in messages %}{% for c in m.tool_calls or [] %}[{% if c.function.arguments is string %}{{ c.function.arguments }}{% endif %}]{% endfor %}{% endfor %}")
  assert.equal(plain.applyChatTemplate([user, turn('{"city": "Oslo"}')]), '[{"city": "Oslo"}]')
  assert.equal(plain.applyChatTemplate([user, turn({ city: "Oslo" })]), '[{"city":"Oslo"}]')
})

test("the LFM2/LFM2.5 handler's templates get the thinking as `thinking` too, as llama.cpp's handler copies it", () => {
  const source = "{# List of tools: #}{% for m in messages %}[{{ m.thinking }}|{{ m.reasoning_content }}]{% endfor %}"
  const chat: Array<ChatMessage> = [{ role: "user", content: "Hi" }, { role: "assistant", content: "Hello", reasoning_content: "Greet." }]
  assert.equal(withSource(source).applyChatTemplate(chat), "[|][Greet.|Greet.]")
  // Other handlers' templates get reasoning_content alone.
  assert.equal(withSource(source.replace("List of tools: ", "")).applyChatTemplate(chat), "[|][|Greet.]")
})

test("the handler llama.cpp picks for each template", async () => {
  const { templateHandlerOf } = await import("./tokenizer.js")
  const source = (url: string) => (hub as Record<string, { body: unknown }>)[url]?.body as string
  const lfm2 = "https://huggingface.co/LiquidAI/LFM2-1.2B-Tool/resolve/main/chat_template.jinja"
  const vl = "https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-ONNX/resolve/main/chat_template.jinja"
  assert.equal(templateHandlerOf(source(lfm2)), "lfm2")
  assert.equal(templateHandlerOf(source(TEMPLATES.lfm25)), "lfm2")
  assert.equal(templateHandlerOf(source(TEMPLATES.lfm25Onnx)), "lfm2")
  assert.equal(templateHandlerOf(source(TEMPLATES.lfm3)), "qwen3-coder")
  assert.equal(templateHandlerOf(source(TEMPLATES.qwen)), "qwen3-coder")
  assert.equal(templateHandlerOf(source(vl)), "auto")
})

test("reasoning_effort reaches the template as llama-server gives it, by the levels the template renders", () => {
  const hi: Array<ChatMessage> = [{ role: "user", content: "Hi" }]
  const picky = withSource("{% if reasoning_effort is defined and reasoning_effort not in ['low', 'high'] %}{{ raise_exception('bad effort') }}{% endif %}[{{ reasoning_effort }}|{{ reasoning_strength }}]")
  assert.equal(picky.applyChatTemplate(hi, { reasoningEffort: "low" }), "[low|low]")
  assert.throws(() => picky.applyChatTemplate(hi, { reasoningEffort: "medium" }), /reasoning_effort "medium" is not supported by the chat template, supported levels: low, high/)
  // "none" isn't a level it renders: no reasoning_effort at all, even one from the kwargs.
  assert.equal(picky.applyChatTemplate(hi, { reasoningEffort: "none", reasoning_effort: "high" }), "[|]")
  // A template that renders "none" gets it.
  const withNone = withSource("{% if reasoning_effort == 'none' %}quiet{% elif reasoning_effort == 'high' %}loud{% endif %}")
  assert.equal(withNone.applyChatTemplate(hi, { reasoningEffort: "none" }), "quiet")
  // LFM3's template doesn't read it: any level passes and changes nothing.
  const lfm3 = withTemplate(TEMPLATES.lfm3)
  assert.equal(lfm3.applyChatTemplate(hi, { reasoningEffort: "max", addGenerationPrompt: true }), lfm3.applyChatTemplate(hi, { addGenerationPrompt: true }))
})

test("a message with images: its text as llama.cpp joins it around the media marker, the image where the marker is", async () => {
  const { userContent } = await import("./chat-completions.js")
  const content = userContent([
    { type: "text", text: "Look:" },
    { type: "image_url", image_url: { url: "data:image/png;base64,AA" } },
    { type: "text", text: "What is it?" },
    { type: "text", text: "Briefly." }
  ], true)
  // llama.cpp: "Look:<marker>What is it?\nBriefly.", the marker becoming <|vision_start|>, the image, <|vision_end|> (mtmd's Qwen3-VL wrap).
  const qwen = withTemplate(TEMPLATES.qwen)
  assert.match(qwen.applyChatTemplate([{ role: "user", content }]), /<\|im_start\|>user\nLook:<\|vision_start\|><\|image_pad\|><\|vision_end\|>What is it\?\nBriefly\.<\|im_end\|>/)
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
