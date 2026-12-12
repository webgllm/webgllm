import assert from "node:assert/strict"
import { test } from "node:test"
import {
  buildCompletion,
  createChunkWriter,
  createReplyReader,
  planCompletion,
  planRepairs,
  planTextCompletion,
  randomId,
  repairRequest,
  timingsOf,
  toChatMessages,
  usageOf
} from "./chat-completions.js"
import type { StreamDelta } from "./chat-completions.js"
import { WebGLLMError } from "./errors.js"
import { tagsIn } from "./reply.js"
import type { ChatCompletionCreateParams } from "./openai.js"
import { LFM3_BUDGET_MESSAGE, LFM3_BUDGET_TOOL_MESSAGE } from "./model-meta.js"
import type { RunTimings } from "./protocol.js"

const QWEN = "unsloth/Qwen3.5-2B-GGUF"
const LFM3 = "LiquidAI/LFM3-1.7B-GGUF"
const LFM2 = "LiquidAI/LFM2.5-1.2B-Instruct-GGUF"
const LFM2_THINKING = "LiquidAI/LFM2.5-1.2B-Thinking-GGUF"
const hi = [{ role: "user" as const, content: "hi" }]

const weather = {
  type: "function" as const,
  function: { name: "get_weather", parameters: { type: "object", properties: { city: { type: "string" } } } }
}

function code(fn: () => unknown): string | undefined {
  try {
    fn()
  } catch (error) {
    return error instanceof WebGLLMError ? error.code : (error as Error).name
  }
  return undefined
}

test("a plain request sends the model's table and nothing else: none where its own config has the card's values", () => {
  // LFM3's GGUF holds its card's sampling in its metadata: no table, the worker reads it.
  const plan = planCompletion({ model: LFM3, messages: hi })
  assert.equal(plan.stream, false)
  assert.deepEqual(plan.generate, {
    chat: [{ role: "user", content: "hi" }],
    tools: [],
    sampling: {}
  })
  assert.equal(plan.parseTools, false)
  // LFM2.5's GGUF has no sampling keys: its card's values, those it names only.
  assert.deepEqual(planCompletion({ model: LFM2, messages: hi }).generate.sampling, { temperature: 0.1, top_k: 50, repetition_penalty: 1.05 })
})

test("the request's fields go over the model's table, field by field", () => {
  assert.deepEqual(planCompletion({ model: LFM2, messages: hi, temperature: 0.7, top_p: 0.5 }).generate.sampling, {
    temperature: 0.7,
    top_k: 50,
    repetition_penalty: 1.05,
    top_p: 0.5
  })
  assert.deepEqual(planCompletion({ model: LFM3, messages: hi, repeat_last_n: -1 }).generate.sampling, { repeat_last_n: -1 })
})

test("request fields map onto the generate request", () => {
  const plan = planCompletion({
    model: QWEN,
    messages: hi,
    stream: true,
    stream_options: { include_usage: true },
    max_tokens: 10,
    max_completion_tokens: 20,
    temperature: 0.5,
    top_p: 0.9,
    presence_penalty: 0,
    stop: "END",
    seed: 7,
    top_k: 5,
    min_p: 0.05,
    repetition_penalty: 1.2,
    cache_prompt: false,
    frequency_penalty: 0,
    n: 1,
    logprobs: false,
    user: "u"
  })
  assert.equal(plan.stream, true)
  assert.equal(plan.includeUsage, true)
  assert.equal(plan.generate.maxTokens, 20)
  assert.deepEqual(plan.generate.stop, ["END"])
  assert.equal(plan.generate.seed, 7)
  assert.equal(plan.generate.cachePrompt, false)
  assert.deepEqual(plan.generate.sampling, {
    temperature: 0.5,
    top_k: 5,
    repetition_penalty: 1.2,
    top_p: 0.9,
    min_p: 0.05,
    presence_penalty: 0,
    frequency_penalty: 0
  })
})

test("max_tokens alone is the limit", () => {
  assert.equal(planCompletion({ model: LFM3, messages: hi, max_tokens: 3 }).generate.maxTokens, 3)
})

test("reasoning_effort as llama.cpp reads it: \"none\" or \"off\" turns thinking off; other levels go to the template", () => {
  const off = planCompletion({ model: QWEN, messages: hi, reasoning_effort: "none" })
  assert.equal(off.generate.thinking, false)
  assert.equal(off.generate.reasoningEffort, "none")
  assert.equal(off.generate.sampling.top_p, 1, "the sampling of thinking off")
  assert.equal(planCompletion({ model: QWEN, messages: hi, reasoning_effort: "off" }).generate.thinking, false)
  // Whatever the model: one that always thinks gets enable_thinking false too, as llama.cpp gives it.
  assert.equal(planCompletion({ model: LFM2_THINKING, messages: hi, reasoning_effort: "none" }).generate.thinking, false)
  // Another level leaves thinking as it was (the template's default) and goes to the template.
  const high = planCompletion({ model: QWEN, messages: hi, reasoning_effort: "high" })
  assert.equal("thinking" in high.generate, false)
  assert.equal(high.generate.reasoningEffort, "high")
  assert.equal(high.generate.sampling.presence_penalty, 1.5, "a thinking model thinks by default: its thinking sampling")
  assert.equal(planCompletion({ model: QWEN, messages: hi, reasoning_effort: "max" }).generate.reasoningEffort, "max")
  assert.equal("thinking" in planCompletion({ model: QWEN, messages: hi }).generate, false)
  assert.equal(planCompletion({ model: QWEN, messages: hi }).generate.sampling.presence_penalty, 1.5)
  assert.equal(code(() => planCompletion({ model: QWEN, messages: hi, reasoning_effort: 1 as never })), "TypeError")
})

test("the thinking budget: llama.cpp's reasoning_budget_tokens or thinking_budget_tokens; not passed with thinking off; skipped for a model that doesn't think", () => {
  assert.equal(planCompletion({ model: QWEN, messages: hi, reasoning_budget_tokens: 64 }).generate.thinkingBudgetTokens, 64)
  assert.equal("thinking" in planCompletion({ model: QWEN, messages: hi, reasoning_budget_tokens: 64 }).generate, false, "a budget only")
  assert.equal(planCompletion({ model: QWEN, messages: hi, thinking_budget_tokens: 32 }).generate.thinkingBudgetTokens, 32)
  assert.equal(planCompletion({ model: QWEN, messages: hi, reasoning_budget_tokens: 64, thinking_budget_tokens: 32 }).generate.thinkingBudgetTokens, 64)
  // With thinking off the worker holds a thought the model opens itself to 0 (see worker-generation.test.ts): the request's budget isn't passed.
  const off = planCompletion({ model: QWEN, messages: hi, reasoning_effort: "none", reasoning_budget_tokens: 64 }).generate
  assert.equal(off.thinking, false)
  assert.equal("thinkingBudgetTokens" in off, false)
  // llama.cpp's reasoning_budget_message, with a budget: empty is none; not with thinking off.
  assert.equal(planCompletion({ model: QWEN, messages: hi, reasoning_budget_tokens: 64, reasoning_budget_message: "Time to answer." }).generate.thinkingBudgetMessage, "Time to answer.")
  assert.equal("thinkingBudgetMessage" in planCompletion({ model: QWEN, messages: hi, reasoning_budget_tokens: 64, reasoning_budget_message: "" }).generate, false)
  assert.equal("thinkingBudgetMessage" in planCompletion({ model: QWEN, messages: hi, reasoning_budget_message: "Time to answer." }).generate, false)
  assert.equal("thinkingBudgetMessage" in planCompletion({ model: QWEN, messages: hi, reasoning_effort: "none", reasoning_budget_tokens: 64, reasoning_budget_message: "Time to answer." }).generate, false)
  assert.throws(() => planCompletion({ model: QWEN, messages: hi, reasoning_budget_tokens: 64, reasoning_budget_message: 1 as never }), TypeError)
  assert.equal("thinkingBudgetTokens" in planCompletion({ model: QWEN, messages: hi, reasoning_budget_tokens: -1 }).generate, false)
  assert.equal("thinkingBudgetTokens" in planCompletion({ model: LFM2, messages: hi, reasoning_budget_tokens: 64 }).generate, false)
  // OpenRouter's reasoning object isn't llama.cpp's: ignored, as there.
  const openrouter = planCompletion({ model: QWEN, messages: hi, reasoning: { effort: "none", max_tokens: 64 } } as never).generate
  assert.equal("thinking" in openrouter, false)
  assert.equal("thinkingBudgetTokens" in openrouter, false)
})

test("LFM3's own budget message: forced when a budget above 0 cuts a thought; not at 0, without a budget or with thinking off; the request's message wins and \"\" turns it off; LFM3 text models only", () => {
  const message = (model: string, extra: Partial<ChatCompletionCreateParams>) => planCompletion({ model, messages: hi, ...extra } as ChatCompletionCreateParams).generate.thinkingBudgetMessage
  for (const model of [LFM3, "onnx-community/LFM3-1.7B-ONNX"]) {
    assert.equal(message(model, { reasoning_budget_tokens: 128 }), LFM3_BUDGET_MESSAGE, model)
    assert.equal(message(model, { reasoning_budget_tokens: 128, reasoning_effort: "high" }), LFM3_BUDGET_MESSAGE, model)
    // A budget of 0 cuts no thought: the close alone, as before.
    assert.equal(message(model, { reasoning_budget_tokens: 0 }), undefined, model)
    assert.equal(message(model, {}), undefined, model)
    assert.equal(message(model, { reasoning_budget_tokens: -1 }), undefined, model)
    assert.equal(message(model, { reasoning_effort: "none", reasoning_budget_tokens: 128 }), undefined, model)
    assert.equal(message(model, { reasoning_budget_tokens: 128, reasoning_budget_message: "Go." }), "Go.", model)
    assert.equal(message(model, { reasoning_budget_tokens: 128, reasoning_budget_message: "" }), undefined, model)
    assert.equal(message(model, { reasoning_budget_tokens: 128, reasoning_budget_message: null }), LFM3_BUDGET_MESSAGE, model)
    // With a tool it can call, the message that leaves room for the call; with none, or tool_choice "none", or a JSON answer, the reply's.
    assert.equal(message(model, { reasoning_budget_tokens: 128, tools: [weather] }), LFM3_BUDGET_TOOL_MESSAGE, model)
    assert.equal(message(model, { reasoning_budget_tokens: 128, tools: [weather], tool_choice: "required" }), LFM3_BUDGET_TOOL_MESSAGE, model)
    assert.equal(message(model, { reasoning_budget_tokens: 128, tools: [weather], tool_choice: "none" }), LFM3_BUDGET_MESSAGE, model)
    assert.equal(message(model, { reasoning_budget_tokens: 128, tools: [] }), LFM3_BUDGET_MESSAGE, model)
    assert.equal(message(model, { reasoning_budget_tokens: 128, tools: [weather], response_format: { type: "json_object" } }), LFM3_BUDGET_MESSAGE, model)
    // The request's own message at a budget of 0 is forced, as llama.cpp forces it.
    assert.equal(message(model, { reasoning_budget_tokens: 0, reasoning_budget_message: "Go." }), "Go.", model)
  }
  for (const model of [QWEN, LFM2_THINKING, "LiquidAI/LFM3-VL-2B-GGUF", "LiquidAI/LFM3-VL-2B-ONNX"]) {
    assert.equal(message(model, { reasoning_budget_tokens: 128 }), undefined, model)
  }
})

test("LFM3's own message closes what the cut thought left open; a request's message doesn't", () => {
  const closes = (model: string, extra: Partial<ChatCompletionCreateParams>) => planCompletion({ model, messages: hi, ...extra } as ChatCompletionCreateParams).generate.thinkingBudgetCloses === true
  for (const model of [LFM3, "onnx-community/LFM3-1.7B-ONNX"]) {
    assert.equal(closes(model, { reasoning_budget_tokens: 128 }), true, model)
    assert.equal(closes(model, { reasoning_budget_tokens: 128, reasoning_budget_message: null }), true, model)
    assert.equal(closes(model, { reasoning_budget_tokens: 128, reasoning_budget_message: "Go." }), false, model)
    assert.equal(closes(model, { reasoning_budget_tokens: 128, reasoning_budget_message: "" }), false, model)
    assert.equal(closes(model, { reasoning_budget_tokens: 0 }), false, model)
    assert.equal(closes(model, {}), false, model)
    assert.equal(closes(model, { reasoning_effort: "none", reasoning_budget_tokens: 128 }), false, model)
  }
  for (const model of [QWEN, LFM2_THINKING, "LiquidAI/LFM3-VL-2B-GGUF"]) assert.equal(closes(model, { reasoning_budget_tokens: 128 }), false, model)
})

test("chat_template_kwargs go to the template, enable_thinking too, as llama.cpp passes them", () => {
  const kw = planCompletion({ model: QWEN, messages: hi, chat_template_kwargs: { enable_thinking: true, preserve_thinking: true } }).generate
  assert.equal(kw.thinking, true)
  assert.deepEqual(kw.templateVariables, { enable_thinking: true, preserve_thinking: true })
  // reasoning_effort "none" wins over the kwargs' enable_thinking; another level leaves it be.
  assert.equal(planCompletion({ model: QWEN, messages: hi, reasoning_effort: "none", chat_template_kwargs: { enable_thinking: true } }).generate.thinking, false)
  const low = planCompletion({ model: QWEN, messages: hi, reasoning_effort: "low", chat_template_kwargs: { enable_thinking: false } }).generate
  assert.equal(low.thinking, false)
  assert.equal(low.sampling.top_p, 1, "the sampling of thinking off")
  assert.equal("templateVariables" in planCompletion({ model: QWEN, messages: hi }).generate, false)
  assert.equal(code(() => planCompletion({ model: QWEN, messages: hi, chat_template_kwargs: { enable_thinking: "yes" } })), "TypeError")
  assert.equal(code(() => planCompletion({ model: QWEN, messages: hi, chat_template_kwargs: [] as never })), "TypeError")
})

test("unsupported OpenAI fields throw unsupported-parameter", () => {
  const bad: Array<Partial<ChatCompletionCreateParams> & Record<string, unknown>> = [
    { n: 2 },
    { messages: [{ role: "user", content: [{ type: "image_url", image_url: { url: "x" } } as never] }] },
    { response_format: { type: "grammar" } as never },
    { tools: [{ type: "custom", custom: { name: "x" } } as never] },
    { modalities: ["text", "audio"] }
  ]
  for (const fields of bad) {
    assert.equal(code(() => planCompletion({ model: LFM3, messages: hi, ...fields } as ChatCompletionCreateParams)), "unsupported-parameter", JSON.stringify(fields))
  }
})

test("models outside the catalog and malformed values are refused", () => {
  assert.equal(code(() => planCompletion({ model: "gpt-4o", messages: hi })), "model-not-supported")
  assert.equal(code(() => planCompletion({ messages: hi } as never)), "TypeError")
  assert.equal(code(() => planCompletion({ model: LFM3, messages: [] })), "TypeError")
  assert.equal(code(() => planCompletion({ model: LFM3, messages: hi, temperature: 3 })), "RangeError")
  assert.equal(code(() => planCompletion({ model: LFM3, messages: hi, max_tokens: 1.5 })), "RangeError")
  assert.equal(code(() => planCompletion({ model: LFM3, messages: hi, top_k: "5" as never })), "TypeError")
  // Zero would divide the seen logits by zero (and turn masked ones into NaN).
  assert.equal(code(() => planCompletion({ model: LFM3, messages: hi, repetition_penalty: 0 } as ChatCompletionCreateParams)), "RangeError")
  assert.equal(
    code(() => planCompletion({ model: LFM3, messages: hi, response_format: { type: "json_schema", json_schema: { name: "x", schema: [] as never } } })),
    "invalid-schema"
  )
})

test("response_format becomes the output schema", () => {
  assert.deepEqual(planCompletion({ model: LFM3, messages: hi, response_format: { type: "json_object" } }).generate.outputSchema, { type: "object" })
  const schema = { type: "object", properties: { a: { type: "number" } }, required: ["a"] }
  const plan = planCompletion({
    model: LFM3,
    messages: hi,
    tools: [weather],
    response_format: { type: "json_schema", json_schema: { name: "a", schema, strict: true } }
  })
  assert.deepEqual(plan.generate.outputSchema, { ...schema, additionalProperties: false })
  assert.equal(plan.parseTools, false)
  assert.equal("outputSchema" in planCompletion({ model: LFM3, messages: hi, response_format: { type: "text" } }).generate, false)
})

test("json_schema objects that don't set additionalProperties are closed, as tools' are", () => {
  const outputSchema = (schema: Record<string, unknown>) =>
    planCompletion({ model: LFM3, messages: hi, response_format: { type: "json_schema", json_schema: { name: "a", schema } } }).generate.outputSchema
  // Nested objects too: an open object's free-form keys are slow to constrain and let a model invent keys.
  assert.deepEqual(
    outputSchema({ type: "object", properties: { author: { type: "object", properties: { name: { type: "string" } } } } }),
    { type: "object", properties: { author: { type: "object", properties: { name: { type: "string" } }, additionalProperties: false } }, additionalProperties: false }
  )
  // Saying so keeps an object open.
  const open = { type: "object", properties: { a: { type: "string" } }, additionalProperties: true }
  assert.deepEqual(outputSchema(open), open)
  // JSON mode is any object.
  assert.deepEqual(planCompletion({ model: LFM3, messages: hi, response_format: { type: "json_object" } }).generate.outputSchema, { type: "object" })
})

test("allowed_tools as llama.cpp master reads it: auto or required, names that each match one tool", () => {
  const time = { type: "function" as const, function: { name: "get_time", parameters: { type: "object", properties: {} } } }
  const allowed = (mode: string, names: Array<string>) => ({ type: "allowed_tools", allowed_tools: { mode, tools: names.map((name) => ({ type: "function", function: { name } })) } })
  const plan = (tool_choice: unknown) => planCompletion({ model: LFM3, messages: hi, tools: [weather, time], tool_choice } as never)
  assert.deepEqual(plan(allowed("required", ["get_time"])).generate.toolChoice, { mode: "required", names: ["get_time"] })
  assert.deepEqual(plan(allowed("auto", ["get_time"])).generate.toolChoice, { mode: "auto", names: ["get_time"] })
  // An empty list: "none" for auto, refused for required.
  assert.equal(plan(allowed("auto", [])).generate.toolChoice, "none")
  assert.equal(code(() => plan(allowed("required", []))), "TypeError")
  assert.equal(code(() => plan(allowed("required", ["nope"]))), "TypeError")
  assert.equal(code(() => plan(allowed("sometimes", ["get_time"]))), "TypeError")
})

test("tools and tool_choice", () => {
  const auto = planCompletion({ model: LFM3, messages: hi, tools: [weather] })
  assert.equal(auto.parseTools, true)
  assert.equal("toolChoice" in auto.generate, false)
  assert.deepEqual(auto.generate.tools[0], { type: "function", function: { description: "", ...weather.function } })
  // "none" keeps the tools in the prompt, as llama.cpp does, and reads no calls.
  const none = planCompletion({ model: LFM3, messages: hi, tools: [weather], tool_choice: "none" })
  assert.deepEqual(none.generate.tools, auto.generate.tools)
  assert.equal(none.generate.toolChoice, "none")
  assert.equal(none.parseTools, false)
  const named = planCompletion({ model: LFM3, messages: hi, tools: [weather], tool_choice: { type: "function", function: { name: "get_weather" } } })
  assert.deepEqual(named.generate.toolChoice, { name: "get_weather" })
  // A named call is written in the model's format and read like any call.
  assert.equal(named.parseTools, true)
  assert.equal(planCompletion({ model: LFM3, messages: hi, tools: [weather], tool_choice: "required" }).generate.toolChoice, "required")
  // A required or named call can't share the reply with a JSON answer: refused, not one dropped.
  const json = { type: "json_schema", json_schema: { name: "x", schema: { type: "object" } } }
  for (const tool_choice of ["required", { type: "function", function: { name: "get_weather" } }]) {
    assert.throws(() => planCompletion({ model: LFM3, messages: hi, tools: [weather], tool_choice, response_format: json } as never), /response_format can't be combined/)
  }
  assert.equal(planCompletion({ model: LFM3, messages: hi, tools: [weather], response_format: json } as never).generate.outputSchema !== undefined, true, "auto with a JSON answer stays")
  // Its call comes as markup, read like auto's (and repaired like it).
  assert.equal(planCompletion({ model: LFM3, messages: hi, tools: [weather], tool_choice: "required" }).parseTools, true)
  assert.equal(code(() => planCompletion({ model: LFM3, messages: hi, tool_choice: "required" })), "TypeError")
  assert.equal(
    code(() => planCompletion({ model: LFM3, messages: hi, tools: [weather], tool_choice: { type: "function", function: { name: "nope" } } })),
    "TypeError"
  )
  assert.equal(planCompletion({ model: LFM3, messages: hi, tools: [weather], parallel_tool_calls: false }).parallelToolCalls, false)
  // Set either way, it goes to the worker; unset, the worker takes the template's default (llama.cpp's).
  assert.equal(planCompletion({ model: LFM3, messages: hi, tools: [weather], parallel_tool_calls: false }).generate.parallelToolCalls, false)
  assert.equal(planCompletion({ model: LFM3, messages: hi, tools: [weather], parallel_tool_calls: true }).generate.parallelToolCalls, true)
  assert.equal("parallelToolCalls" in planCompletion({ model: LFM3, messages: hi, tools: [weather] }).generate, false)
  // A tool without a description or parameters, as llama.cpp passes it: "" and {}.
  const bare = planCompletion({ model: LFM3, messages: hi, tools: [{ type: "function", function: { name: "now" } }] })
  assert.deepEqual(bare.generate.tools[0]?.function, { name: "now", description: "", parameters: {} })
})

test("messages: system and developer stay where they are; parts stay parts; call arguments stay their JSON text", () => {
  const chat = toChatMessages([
    { role: "system", content: "Be brief." },
    { role: "user", content: [{ type: "text", text: "Weather " }, { type: "text", text: "in Paris?" }] },
    { role: "developer", content: "Use tools." },
    {
      role: "assistant",
      content: null,
      reasoning_content: "Need the tool.",
      tool_calls: [{ id: "call_1", type: "function", function: { name: "get_weather", arguments: '{"city":"Paris"}' } }]
    },
    { role: "tool", tool_call_id: "call_1", content: "18C" }
  ])
  assert.deepEqual(chat, [
    { role: "system", content: "Be brief." },
    { role: "user", content: [{ type: "text", text: "Weather " }, { type: "text", text: "in Paris?" }] },
    { role: "system", content: "Use tools." },
    {
      role: "assistant",
      content: "",
      reasoning_content: "Need the tool.",
      tool_calls: [{ id: "call_1", type: "function", function: { name: "get_weather", arguments: '{"city":"Paris"}' } }]
    },
    // A tool result's name only where the message gives one, as llama.cpp reads it.
    { role: "tool", content: "18C", tool_call_id: "call_1" }
  ])
})

test("messages: as llama.cpp passes them: thinking on every assistant turn, calls as tool_calls, empty messages kept", () => {
  const chat = toChatMessages([
    { role: "user", content: "Weather?" },
    {
      role: "assistant",
      content: "",
      reasoning_content: "hmm",
      tool_calls: [{ id: "c", type: "function", function: { name: "get_weather", arguments: '{"city":"Oslo"}' } }]
    },
    { role: "tool", tool_call_id: "c", content: "", name: "get_weather" } as never,
    { role: "assistant", content: "It's 18C.", reasoning_content: "done" },
    { role: "user", content: "" },
    { role: "assistant", content: null } as never
  ])
  assert.deepEqual(chat, [
    { role: "user", content: "Weather?" },
    {
      role: "assistant",
      content: "",
      reasoning_content: "hmm",
      tool_calls: [{ id: "c", type: "function", function: { name: "get_weather", arguments: '{"city":"Oslo"}' } }]
    },
    { role: "tool", content: "", tool_call_id: "c", name: "get_weather" },
    { role: "assistant", content: "It's 18C.", reasoning_content: "done" },
    { role: "user", content: "" },
    { role: "assistant", content: "" }
  ])
  // Text is kept as given (the tokenizer parses it for templates that read objects); a value becomes its JSON.
  const given = toChatMessages([
    { role: "user", content: "Weather?" },
    { role: "assistant", content: "", tool_calls: [{ id: "c", type: "function", function: { name: "get_weather", arguments: '{"city":"Os' } }] },
    { role: "assistant", content: "", tool_calls: [{ id: "d", type: "function", function: { name: "get_weather", arguments: { city: "Oslo" } as never } }] }
  ])
  assert.equal(given[1]?.tool_calls?.[0]?.function.arguments, '{"city":"Os')
  assert.equal(given[2]?.tool_calls?.[0]?.function.arguments, '{"city":"Oslo"}')
  assert.throws(
    () => toChatMessages([{ role: "user", content: "x" }, { role: "assistant", content: "", tool_calls: [{ id: "c", type: "function", function: { name: "f" } }] } as never]),
    TypeError
  )
})

test("messages: a refusal part is refused, as llama-server refuses parts it doesn't read", () => {
  assert.throws(
    () => toChatMessages([{ role: "user", content: "Hi" }, { role: "assistant", content: [{ type: "refusal", refusal: "No." }] } as never]),
    { code: "unsupported-parameter" }
  )
})

test("messages: a name goes to the template on any message; a message without content is refused, as llama-server refuses it", () => {
  assert.deepEqual(toChatMessages([{ role: "user", content: "Hi", name: "Ana" }, { role: "assistant", content: "Hello", name: "Bot" } as never]), [
    { role: "user", content: "Hi", name: "Ana" },
    { role: "assistant", content: "Hello", name: "Bot" }
  ])
  assert.throws(() => toChatMessages([{ role: "user" } as never]), /All non-assistant messages must contain 'content'/)
  assert.throws(() => toChatMessages([{ role: "user", content: "Hi" }, { role: "assistant" } as never]), /Assistant message must contain either 'content' or 'tool_calls'/)
  // An assistant message with tool calls and no content is fine.
  assert.equal(toChatMessages([{ role: "user", content: "Hi" }, { role: "assistant", tool_calls: [{ id: "c", type: "function", function: { name: "f", arguments: "{}" } }] } as never])[1]?.content, "")
})

test("continue_final_message and add_generation_prompt, as llama-server reads them", () => {
  const withReply = [...hi, { role: "assistant" as const, content: "Hel" }]
  // A last assistant message is continued by default (prefill_assistant), with no generation prompt.
  const prefill = planCompletion({ model: LFM3, messages: withReply }).generate
  assert.equal(prefill.continueFinalMessage, true)
  assert.equal("addGenerationPrompt" in prefill, false)
  // Explicitly: with add_generation_prompt false, as llama.cpp requires.
  assert.equal(planCompletion({ model: LFM3, messages: withReply, continue_final_message: "content", add_generation_prompt: false }).generate.continueFinalMessage, "content")
  assert.equal(planCompletion({ model: LFM3, messages: hi, continue_final_message: "reasoning_content", add_generation_prompt: false }).generate.continueFinalMessage, "reasoning")
  assert.throws(() => planCompletion({ model: LFM3, messages: hi, continue_final_message: true }), /Cannot set both add_generation_prompt and continue_final_message/)
  assert.throws(() => planCompletion({ model: LFM3, messages: hi, continue_final_message: "yes", add_generation_prompt: false } as never), /Invalid continue_final_message/)
  // No generation prompt, no continuation.
  assert.equal(planCompletion({ model: LFM3, messages: hi, add_generation_prompt: false }).generate.addGenerationPrompt, false)
  assert.equal("addGenerationPrompt" in planCompletion({ model: LFM3, messages: hi }).generate, false)
  assert.throws(() => planCompletion({ model: LFM3, messages: [...withReply, { role: "assistant", content: "x" }] }), /Cannot have 2 or more assistant messages/)
  assert.throws(
    () => planCompletion({ model: LFM3, messages: [...hi, { role: "assistant", content: "", tool_calls: [{ id: "c", type: "function", function: { name: "f", arguments: "{}" } }] }] }),
    /Cannot continue an assistant message that contains tool calls/
  )
})

const end = { finishReason: "stop" as const }
const ids = () => {
  let n = 0
  return () => `call_${n++}`
}

/** Pieces with where special tokens' text starts in each: every XML tag in the whole text is one (see tagsIn), by where it starts. */
function withTags(pieces: Array<string>): Array<[string, Array<number>]> {
  const all = tagsIn(pieces.join(""))
  let at = 0
  return pieces.map((p) => {
    const tags = all.filter((t) => t >= at && t < at + p.length).map((t) => t - at)
    at += p.length
    return [p, tags]
  })
}

function readAll(pieces: Array<string>, options: Parameters<typeof createReplyReader>[0], last: Parameters<ReturnType<typeof createReplyReader>["finish"]>[0] = end) {
  const reader = createReplyReader({ newId: ids(), ...options })
  const deltas: Array<StreamDelta> = withTags(pieces).flatMap(([p, tags]) => reader.push(p, tags))
  const done = reader.finish(last)
  // Unrepaired markup shows as text (repair is tested apart: planRepairs).
  const all: Array<StreamDelta> = [...deltas, ...done.deltas, ...(done.malformed !== undefined ? [{ content: done.malformedText ?? done.malformed }] : [])]
  const toolCalls = reader.toolCalls(done.calls)
  return {
    streamed: deltas,
    content: all.map((d) => ("content" in d ? d.content : "")).join(""),
    reasoning: all.map((d) => ("reasoning_content" in d ? d.reasoning_content : "")).join(""),
    toolCalls,
    finishReason: toolCalls.length ? "tool_calls" : done.finishReason
  }
}

test("the reader splits thinking from the answer, tags split across pieces", () => {
  const r = readAll(["<th", "ink>Let me ", "think.</th", "ink>\n\nHello", " there"], { parseTools: false })
  assert.equal(r.reasoning, "Let me think.")
  assert.equal(r.content, "Hello there")
  assert.equal(r.finishReason, "stop")
  // The answer streams as it comes.
  assert.ok(r.streamed.some((d) => "content" in d && d.content === "Hello"))
})

test("a thought's tag token in the answer isn't shown (llama.cpp master shows it): thinking off, a stray </think>, then a call; the reader's places after it are where they are in the reply", () => {
  const call = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
  const pieces = ["Done. Wait, that's the same text.", "</think>", call]
  const r = readAll(pieces, { format: "lfm3", parseTools: true, tools: [weather] })
  assert.equal(r.content, "Done. Wait, that's the same text.")
  assert.equal(r.reasoning, "")
  assert.deepEqual(r.toolCalls.map((c) => [c.function.name, JSON.parse(c.function.arguments)]), [["get_weather", { city: "Paris" }]])
  // No stop leaves a piece of the left-out tag, nor of the call's marker after it.
  const reader = createReplyReader({ newId: ids(), format: "lfm3", parseTools: true, tools: [weather] })
  for (const [p, tags] of withTags(pieces)) reader.push(p, tags)
  const at = pieces[0]!.length
  assert.equal(reader.outside(at + 3), at)
  assert.equal(reader.outside(at + 8 + 3), at + 8)
})

test("a thought's tag token is left out of the shown text alone: never out of a call's markup or arguments, and never joining text into a call; a leading one shifts nothing", () => {
  // Marker pieces with a </think> token between them are text, as on main: no call.
  const split = readAll(["Hello<|tool_call_", "</think>", "start|>[get_weather(city=\"Oslo\")]<|tool_call_end|>"], { format: "lfm3", parseTools: true, tools: [weather] })
  assert.equal(split.toolCalls.length, 0)
  assert.equal(split.content, "Hello<|tool_call_start|>[get_weather(city=\"Oslo\")]<|tool_call_end|>")
  // A call's argument holding a </think> token is the call's, as written, streamed or not.
  const call = ["<tool_call>", "\n<function=get_weather>\n<parameter=city>\nOslo", "</think>", "a\n</parameter>\n</function>\n", "</tool_call>"]
  for (const streamToolCalls of [false, true]) {
    const r = readAll(call, { format: "lfm3", parseTools: true, tools: [weather], streamToolCalls })
    assert.deepEqual(r.toolCalls.map((c) => JSON.parse(c.function.arguments)), [{ city: "Oslo</think>a" }], `streamed ${streamToolCalls}`)
  }
  // A stray close first: the call's marker is where it is in the reply, for the stop guard.
  const reader = createReplyReader({ newId: ids(), format: "lfm3", parseTools: true, tools: [weather] })
  const lead = ["</think>", "<tool_call>", "\n<function=get_weather>\n"]
  for (const [p, tags] of withTags(lead)) reader.push(p, tags)
  assert.equal(reader.outside(8 + 5), 8)
  assert.equal(reader.outside(5), 0)
  // Without tools the shown text leaves it out too, and its place is a tag's.
  const plain = createReplyReader({ newId: ids(), format: "lfm3", parseTools: false })
  const out = withTags(["Hi", "</think>", " there"]).flatMap(([p, tags]) => plain.push(p, tags))
  assert.equal(out.map((d) => ("content" in d ? d.content : "")).join(""), "Hi there")
  assert.equal(plain.outside(2 + 4), 2)
})

test("markup no call parses from is shown without a thought's tag tokens, kept as written for repair; a stop in markup cuts where llama.cpp's would, and what it leaves of a tag is text, as on main", () => {
  const pieces = ["Hello<|tool_call_start|>oops", "</think>", "Done"]
  const reader = createReplyReader({ newId: ids(), format: "lfm3", parseTools: true, tools: [weather] })
  for (const [p, tags] of withTags(pieces)) reader.push(p, tags)
  // Markup is read as written: a stop may cut inside a tag token there, as on main.
  const at = pieces[0]!.length
  assert.equal(reader.outside(at + 5), at + 5)
  const done = reader.finish(end)
  assert.equal(done.malformed, "<|tool_call_start|>oops</think>Done")
  assert.equal(done.malformedText, "<|tool_call_start|>oopsDone")
  assert.equal(readAll(pieces, { format: "lfm3", parseTools: true, tools: [weather] }).content, "Hello<|tool_call_start|>oopsDone")
})

test("a stop inside a call's argument cuts it where llama.cpp's would: a thought's tag token there is the argument's text", () => {
  const pieces = ["<tool_call>", "\n<function=get_weather>\n<parameter=city>\nOslo", "</think>", "a\n</parameter>\n</function>\n", "</tool_call>"]
  const reader = createReplyReader({ newId: ids(), format: "lfm3", parseTools: true, tools: [weather] })
  for (const [p, tags] of withTags(pieces)) reader.push(p, tags)
  const at = pieces[0]!.length + pieces[1]!.length
  assert.equal(reader.outside(at + 5), at + 5)
  // What a stop leaves of a special token at the end of markup shown as content is text, as on main, whichever
  // token it was (a reader can't tell `</t` of `</think>` from `</t` of `</tool_call>`).
  for (const piece of ["</th", "</t"]) {
    const cut = createReplyReader({ newId: ids(), format: "lfm3", parseTools: true, tools: [weather] })
    cut.push("Hello<|tool_call_start|>oops", [])
    cut.push(piece, [0])
    const done = cut.finish(end)
    assert.equal(done.malformed, "<|tool_call_start|>oops" + piece)
    assert.equal(done.malformedText, "<|tool_call_start|>oops" + piece)
  }
})

test("the reader parses LFM3/Qwen XML tool calls and streams the text before them", () => {
  const raw = "Checking.<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
  const r = readAll([...raw], { parseTools: true })
  assert.equal(r.content, "Checking.")
  assert.deepEqual(r.toolCalls, [{ id: "call_0", type: "function", function: { name: "get_weather", arguments: '{"city":"Paris"}' } }])
  assert.equal(r.finishReason, "tool_calls")
})

test("the reader parses LFM2 calls, several per reply unless parallel calls are off", () => {
  const raw = '<|tool_call_start|>[get_weather(city="Paris"), get_weather(city="Rome")]<|tool_call_end|>'
  assert.equal(readAll([raw], { parseTools: true, format: "lfm2" }).toolCalls.length, 2)
  // Without parallel calls llama.cpp master's grammar takes one call (`[` call `]`): its parser rejects two, so they're text.
  const one = readAll([raw], { parseTools: true, format: "lfm2", parallelToolCalls: false })
  assert.deepEqual(one.toolCalls, [])
  assert.equal(one.content, raw)
  const single = readAll(['<|tool_call_start|>[get_weather(city="Paris")]<|tool_call_end|>'], { parseTools: true, format: "lfm2", parallelToolCalls: false })
  assert.deepEqual(single.toolCalls.map((c) => c.function.arguments), ['{"city":"Paris"}'])
})

test("markup that isn't a tool call stays text; no tools means no parsing", () => {
  assert.equal(readAll(["<tool_call>oops"], { parseTools: true }).content, "<tool_call>oops")
  const r = readAll(["a <tool_call>\n<function=x>\n</function>\n</tool_call>"], { parseTools: false })
  assert.equal(r.toolCalls.length, 0)
  assert.ok(r.content.includes("<function=x>"))
})

test("a structured answer after thinking is just the JSON", () => {
  const r = readAll(["<think>plan</think>", "\n", '{"a":', "1}"], { parseTools: false })
  assert.equal(r.reasoning, "plan")
  assert.deepEqual(JSON.parse(r.content), { a: 1 })
})

test("length passes through as the finish reason", () => {
  assert.equal(readAll(["abc"], { parseTools: false }, { finishReason: "length" }).finishReason, "length")
})

const stats: RunTimings = {
  inputTokens: 100,
  cachedTokens: 40,
  outputTokens: 11,
  firstTokenMs: 250,
  promptMs: 200,
  decodeMs: 500,
  thinkingTokens: 4
}

test("usage and timings from the worker's stats", () => {
  assert.deepEqual(usageOf(stats), {
    prompt_tokens: 100,
    completion_tokens: 11,
    total_tokens: 111,
    prompt_tokens_details: { cached_tokens: 40 },
    completion_tokens_details: { reasoning_tokens: 4 }
  })
  assert.deepEqual(timingsOf(stats), {
    first_token_ms: 250,
    prompt_ms: 200,
    decode_ms: 500,
    prompt_tokens_per_second: 300,
    decode_tokens_per_second: 20
  })
  assert.equal(timingsOf({ ...stats, decodeMs: 0, outputTokens: 1 }).decode_tokens_per_second, 0)
})

test("chunks: role on the first, tool calls indexed, finish then usage", () => {
  const w = createChunkWriter({ id: "chatcmpl-x", created: 1, model: LFM3 })
  const first = w.delta({ content: "Hi" })
  assert.deepEqual(first.choices[0]?.delta, { role: "assistant", content: "Hi" })
  assert.equal(first.object, "chat.completion.chunk")
  assert.deepEqual(w.delta({ reasoning_content: "x" }).choices[0]?.delta, { reasoning_content: "x" })
  const calls = [
    { index: 0, id: "a", type: "function" as const, function: { name: "f", arguments: "{}" } },
    { index: 1, id: "b", type: "function" as const, function: { name: "g", arguments: "{}" } }
  ].map((call) => w.delta({ tool_call: call }))
  assert.deepEqual(calls.map((c) => c.choices[0]?.delta.tool_calls?.[0]?.index), [0, 1])
  const finish = w.finish("tool_calls")
  assert.equal(finish.choices[0]?.finish_reason, "tool_calls")
  assert.equal(finish.timings, undefined)
  const usage = w.usage(usageOf(stats), timingsOf(stats))
  assert.deepEqual(usage.choices, [])
  assert.equal(usage.usage?.total_tokens, 111)
  // A reply with nothing to stream still sends the role, on its finish chunk.
  const empty = createChunkWriter({ id: "c", created: 1, model: LFM3 }).finish("stop", timingsOf(stats))
  assert.deepEqual(empty.choices[0]?.delta, { role: "assistant" })
  assert.equal(empty.timings?.prompt_ms, 200)
})

test("a whole completion: content null when only tool calls", () => {
  const meta = { id: "chatcmpl-x", created: 1, model: LFM3 }
  const text = buildCompletion(meta, [{ reasoning_content: "r" }, { content: "a" }, { content: "b" }], [], "stop", stats)
  assert.deepEqual(text.choices[0]?.message, { role: "assistant", content: "ab", reasoning_content: "r", refusal: null })
  assert.equal(text.object, "chat.completion")
  const call = { id: "c", type: "function" as const, function: { name: "f", arguments: "{}" } }
  const calls = buildCompletion(meta, [], [call], "tool_calls", stats)
  assert.deepEqual(calls.choices[0]?.message, { role: "assistant", content: null, tool_calls: [call], refusal: null })
})

test("ids look like OpenAI's", () => {
  assert.match(randomId("call_"), /^call_[A-Za-z0-9]{24}$/)
})

const weatherTool = {
  type: "function" as const,
  function: { name: "get_weather", parameters: { type: "object", properties: { city: { type: "string" } }, required: ["city"] } }
}

test("planRepairs: valid calls pass; bad arguments, unknown tools and unparsed markup are repaired", async () => {
  const tools = [weatherTool]
  const ok = { name: "get_weather", args: { city: "Paris" } }
  assert.deepEqual(await planRepairs([ok], undefined, tools), [])
  // Open objects take extra keys in the tool's own schema; a missing required one fails.
  const town = { name: "get_weather", args: { town: "Paris" } }
  assert.deepEqual(await planRepairs([town], undefined, tools), [{ index: 0, problem: "invalid-arguments", choice: { name: "get_weather" }, draft: town }])
  const typed = { name: "get_weather", args: { city: 3 } }
  assert.equal((await planRepairs([typed], undefined, tools))[0]?.problem, "invalid-arguments")
  const unknown = { name: "get_time", args: {} }
  assert.deepEqual(await planRepairs([ok, unknown], undefined, tools), [{ index: 1, problem: "unknown-tool", choice: "any", draft: unknown }])
  assert.deepEqual(await planRepairs([], "<tool_call>junk</tool_call>", tools), [{ index: 0, problem: "malformed", choice: "any", markup: "<tool_call>junk</tool_call>" }])
  // No tools offered: markup stays text.
  assert.deepEqual(await planRepairs([], "<tool_call>junk</tool_call>", []), [])
  // A schema the validator can't check passes.
  const odd = { type: "function" as const, function: { name: "odd", parameters: { type: "object", unevaluatedProperties: false } } }
  assert.deepEqual(await planRepairs([{ name: "odd", args: { a: 1 } }], undefined, [odd]), [])
})

test("planRepairs keeps a named choice's or allowed_tools' callable tools", async () => {
  const time = { type: "function" as const, function: { name: "get_time", parameters: { type: "object", properties: {} } } }
  const news = { type: "function" as const, function: { name: "get_news", parameters: { type: "object", properties: {} } } }
  const tools = [weatherTool, time, news]
  const timeCall = { name: "get_time", args: {} }
  // A call to an offered tool the request didn't allow is repaired, held to the allowed ones; markup too.
  for (const choice of [{ name: "get_weather" }, { mode: "auto" as const, names: ["get_weather"] }, { mode: "required" as const, names: ["get_weather"] }]) {
    assert.deepEqual(await planRepairs([timeCall], undefined, tools, "stop", choice), [{ index: 0, problem: "unknown-tool", choice: { name: "get_weather" }, draft: timeCall }])
    assert.deepEqual((await planRepairs([], "junk", tools, "stop", choice))[0]?.choice, { name: "get_weather" })
  }
  const two = { mode: "auto" as const, names: ["get_weather", "get_news"] }
  assert.deepEqual((await planRepairs([timeCall], undefined, tools, "stop", two))[0]?.choice, { mode: "required", names: ["get_weather", "get_news"] })
  assert.deepEqual(await planRepairs([{ name: "get_news", args: {} }], undefined, tools, "stop", two), [])
  // Unrestricted choices repair over every tool.
  for (const choice of ["auto" as const, "required" as const, undefined]) {
    assert.deepEqual(await planRepairs([timeCall], undefined, tools, "stop", choice), [])
    assert.equal((await planRepairs([], "junk", tools, "stop", choice))[0]?.choice, "any")
  }
  // The note names only the callable tools; every tool stays in the prompt.
  const plan = planCompletion({ model: "unsloth/Qwen3.5-2B-GGUF", messages: hi, tools: [weatherTool, time], tool_choice: { type: "function", function: { name: "get_weather" } } })
  const request = repairRequest(plan, { index: 0, problem: "unknown-tool", choice: { name: "get_weather" }, draft: timeCall })
  assert.deepEqual(request.tools.map((t) => t.function.name), ["get_weather", "get_time"])
  assert.equal(request.chat.at(-1)?.content, "get_time can't be called here. Call one of these instead: get_weather.")
})

test("repairRequest appends the failed call and a note, keeps stop strings and closes thinking", () => {
  const qwen = planCompletion({ model: "unsloth/Qwen3.5-2B-GGUF", messages: hi, tools: [weatherTool], stop: ["END"], chat_template_kwargs: { enable_thinking: true }, reasoning_budget_tokens: 300 })
  const draft = { name: "get_weather", args: { town: "Paris" } }
  const request = repairRequest(qwen, { index: 0, problem: "invalid-arguments", choice: { name: "get_weather" }, draft })
  // The prompt so far is kept as it was (the cache covers it).
  assert.deepEqual(request.chat.slice(0, qwen.generate.chat.length), qwen.generate.chat)
  const [attempt, note] = request.chat.slice(qwen.generate.chat.length)
  assert.deepEqual(attempt?.tool_calls?.[0]?.function, { name: "get_weather", arguments: { town: "Paris" } })
  assert.equal(note?.role, "user")
  assert.match(String(note?.content ?? ""), /get_weather/)
  assert.deepEqual(request.tools, qwen.generate.tools)
  assert.deepEqual(request.toolChoice, { name: "get_weather" })
  assert.deepEqual(request.stop, ["END"], "the caller's stops apply, as llama.cpp applies them to all text")
  assert.equal(request.thinkingBudgetTokens, 0)
  assert.equal(request.thinking, true)
  // Thinking off stays off, with no budget.
  const off = planCompletion({ model: "unsloth/Qwen3.5-2B-GGUF", messages: hi, tools: [weatherTool], reasoning_effort: "none" })
  const malformed = repairRequest(off, { index: 0, problem: "malformed", choice: "any", markup: "<tool_call>junk" })
  assert.equal(malformed.thinking, false)
  assert.equal(malformed.thinkingBudgetTokens, undefined)
  assert.equal(malformed.chat.at(-2)?.content, "<tool_call>junk")
  // LFM2's failed call goes as tool_calls too: its template writes it.
  const lfm2 = planCompletion({ model: "LiquidAI/LFM2.5-350M-GGUF", messages: hi, tools: [weatherTool] })
  const written = repairRequest(lfm2, { index: 0, problem: "unknown-tool", choice: "any", draft: { name: "get_time", args: {} } })
  assert.equal(written.chat.at(-2)?.tool_calls?.[0]?.function.name, "get_time")
  assert.match(String(written.chat.at(-1)?.content ?? ""), /no tool named get_time/)
})

test("usage sums the reply and its repairs", () => {
  const stats = { inputTokens: 100, cachedTokens: 0, outputTokens: 20, firstTokenMs: 1, promptMs: 1, decodeMs: 1, thinkingTokens: 5 }
  const repair = { ...stats, cachedTokens: 99, outputTokens: 8, thinkingTokens: 0 }
  assert.deepEqual(usageOf(stats, [repair]), {
    prompt_tokens: 200,
    completion_tokens: 28,
    total_tokens: 228,
    prompt_tokens_details: { cached_tokens: 99 },
    completion_tokens_details: { reasoning_tokens: 5 }
  })
})

test("repair_tool_calls must be a boolean and defaults to off, as llama.cpp has no repair", () => {
  assert.equal(planCompletion({ model: "unsloth/Qwen3.5-2B-GGUF", messages: hi }).repairToolCalls, false)
  assert.equal(planCompletion({ model: "unsloth/Qwen3.5-2B-GGUF", messages: hi, repair_tool_calls: true }).repairToolCalls, true)
  assert.equal(planCompletion({ model: "unsloth/Qwen3.5-2B-GGUF", messages: hi, repair_tool_calls: false }).repairToolCalls, false)
  assert.throws(() => planCompletion({ model: "unsloth/Qwen3.5-2B-GGUF", messages: hi, repair_tool_calls: "yes" as never }), TypeError)
})

test("logprobs, top_logprobs and logit_bias go to the worker", () => {
  const plan = planCompletion({ model: LFM3, messages: hi, logprobs: true, top_logprobs: 3, logit_bias: { "12": 5, "13": 0 } })
  assert.equal(plan.logprobs, true)
  assert.equal(plan.generate.logprobs, true)
  assert.equal(plan.generate.topLogprobs, 3)
  assert.deepEqual(plan.generate.logitBias, { "12": 5 })
  const plain = planCompletion({ model: LFM3, messages: hi, logprobs: false, logit_bias: {} })
  assert.equal(plain.logprobs, false)
  assert.equal("logprobs" in plain.generate, false)
  assert.equal("logitBias" in plain.generate, false)
  assert.equal(code(() => planCompletion({ model: LFM3, messages: hi, top_logprobs: 2 })), "TypeError")
  assert.equal(code(() => planCompletion({ model: LFM3, messages: hi, logprobs: true, top_logprobs: 21 })), "RangeError")
  assert.equal(code(() => planCompletion({ model: LFM3, messages: hi, logit_bias: { hello: 1 } })), "TypeError")
  assert.equal(code(() => planCompletion({ model: LFM3, messages: hi, logit_bias: { "1": 101 } })), "TypeError")
})

test("chunks and whole completions carry log probabilities when asked for", () => {
  const entry = (token: string) => ({ token, logprob: -0.5, bytes: [...new TextEncoder().encode(token)], top_logprobs: [] })
  const w = createChunkWriter({ id: "chatcmpl-x", created: 1, model: LFM3 }, true)
  w.logprobs([entry("Hel")])
  // Its text is still held by the reader: it goes with the next chunk.
  w.logprobs([entry("lo")])
  assert.deepEqual(w.delta({ content: "Hello" }).choices[0]?.logprobs, { content: [entry("Hel"), entry("lo")], refusal: null })
  assert.deepEqual(w.finish("stop").choices[0]?.logprobs, { content: [], refusal: null })
  const whole = buildCompletion({ id: "chatcmpl-x", created: 1, model: LFM3 }, [{ content: "Hello" }], [], "stop", stats, [], [entry("Hello")])
  assert.deepEqual(whole.choices[0]?.logprobs, { content: [entry("Hello")], refusal: null })
  assert.equal(buildCompletion({ id: "chatcmpl-x", created: 1, model: LFM3 }, [{ content: "Hello" }], [], "stop", stats).choices[0]?.logprobs, null)
})

test("a Completions request: a raw prompt, no chat, the card's sampling", () => {
  const plan = planTextCompletion({ model: LFM3, prompt: "Once upon a time", max_tokens: 8, stop: "\n", echo: true, logprobs: true, top_logprobs: 1 })
  assert.equal(plan.generate.prompt, "Once upon a time")
  assert.deepEqual(plan.generate.chat, [])
  assert.deepEqual(plan.generate.tools, [])
  assert.equal(plan.generate.maxTokens, 8)
  assert.deepEqual(plan.generate.stop, ["\n"])
  assert.equal(plan.echo, "Once upon a time")
  assert.equal(plan.generate.topLogprobs, 1)
  assert.deepEqual(plan.generate.sampling, {})
  assert.equal(planTextCompletion({ model: LFM3, prompt: "x" }).echo, undefined)
  assert.equal(code(() => planTextCompletion({ model: LFM3 } as never)), "TypeError")
  assert.equal(code(() => planTextCompletion({ model: LFM3, prompt: ["a"] } as never)), "TypeError")
  assert.equal(code(() => planTextCompletion({ model: LFM3, prompt: "x", n: 2 })), "unsupported-parameter")
  assert.equal(code(() => planTextCompletion({ model: LFM3, prompt: "x", suffix: "y" })), "unsupported-parameter")
  assert.equal(code(() => planTextCompletion({ model: "gpt-4o", prompt: "x" })), "model-not-supported")
})

test("a last assistant message is continued: one, without tool calls, as llama.cpp allows", () => {
  const prefill = planCompletion({ model: LFM3, messages: [...hi, { role: "assistant", content: "Hel" }] })
  assert.deepEqual(prefill.generate.chat.at(-1), { role: "assistant", content: "Hel" })
  assert.equal(code(() => planCompletion({ model: LFM3, messages: [...hi, { role: "assistant", content: "a" }, { role: "assistant", content: "b" }] })), "TypeError")
  assert.equal(
    code(() =>
      planCompletion({
        model: LFM3,
        messages: [...hi, { role: "assistant", content: null, tool_calls: [{ id: "c", type: "function", function: { name: "f", arguments: "{}" } }] }]
      })
    ),
    "TypeError"
  )
})

test("frequency_penalty goes to the sampler, as llama.cpp's penalty_freq", () => {
  assert.equal(planCompletion({ model: LFM3, messages: hi, frequency_penalty: 0.5 }).generate.sampling.frequency_penalty, 0.5)
  assert.equal(planCompletion({ model: LFM3, messages: hi, frequency_penalty: 0 }).generate.sampling.frequency_penalty, 0)
  assert.equal(code(() => planCompletion({ model: LFM3, messages: hi, frequency_penalty: 3 })), "RangeError")
})

test("reasoning and text around a call per format, as llama.cpp master's parsers read them", () => {
  const call = "<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>"
  const raw = "<think>\nI'll look.\n</think>\n\nSure.\n\n" + call
  for (const pieces of [[raw], [...raw]]) {
    // XML (qwen3-coder): whitespace after <think> and the thought, one newline before </think>, and up to two before the call go.
    const xml = readAll(pieces, { format: "lfm3", parseTools: true, tools: [weather] })
    assert.equal(xml.reasoning, "I'll look.")
    assert.equal(xml.content, "Sure.")
    assert.equal(xml.toolCalls.length, 1)
    // Three newlines: one stays.
    assert.equal(readAll(["Sure.\n\n\n" + call], { format: "lfm3", parseTools: true, tools: [weather] }).content, "Sure.\n")
    // No call: nothing trimmed at the end.
    assert.equal(readAll(["Sure.\n\n"], { format: "lfm3", parseTools: true, tools: [weather] }).content, "Sure.\n\n")
  }
  // LFM2: as written.
  const lfm2 = readAll(["<think>\nplan\n</think>\n\nSure.\n<|tool_call_start|>[get_weather(city=\"Oslo\")]<|tool_call_end|>"], { format: "lfm2", parseTools: true, tools: [weather] })
  assert.equal(lfm2.reasoning, "\nplan\n")
  assert.equal(lfm2.content, "\n\nSure.\n")
  assert.equal(lfm2.toolCalls.length, 1)
})

test("XML format: <tool_call> opens a call only as a special token's text (llama.cpp's p.token); written in ordinary tokens it's content", () => {
  const call = "<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>"
  const read = (tags: Array<number>, pieces = [call]) => {
    const reader = createReplyReader({ newId: ids(), format: "lfm3", parseTools: true, tools: [weather], streamToolCalls: true })
    const deltas = pieces.flatMap((p, i) => reader.push(p, i === 0 ? tags : []))
    const done = reader.finish(end)
    return { content: [...deltas, ...done.deltas].map((d) => ("content" in d ? d.content : "")).join(""), calls: done.calls, streamed: deltas.filter((d) => "tool_call" in d).length }
  }
  // Ordinary tokens: the whole thing is the answer's text, and nothing streams as a call.
  assert.deepEqual(read([]), { content: call, calls: [], streamed: 0 })
  // Special tokens: a call.
  const special = read([0, call.length - "</tool_call>".length])
  assert.equal(special.content, "")
  assert.deepEqual(special.calls.map((c) => c.args), [{ city: "Oslo" }])
  assert.ok(special.streamed > 0)
  // Its </tool_call> written as text isn't the block's end: the call is cut off there (not closed).
  const open = read([0])
  assert.deepEqual(open.calls.map((c) => c.args), [{ city: "Oslo" }])
  // LFM2's marker is matched as text (p.literal, common/parsers/lfm2.cpp).
  const lfm2 = createReplyReader({ newId: ids(), format: "lfm2", parseTools: true, tools: [weather] })
  lfm2.push('<|tool_call_start|>[get_weather(city="Oslo")]<|tool_call_end|>', [])
  assert.equal(lfm2.finish(end).calls.length, 1)
})
