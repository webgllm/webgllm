/**
 * OpenAI's Chat Completions on the engine: a request checked and turned
 * into the worker's generate request, and the worker's raw text (thinking
 * and tool-call markup inline, as the model writes them) turned back into
 * a completion or its chunks. No worker here: webgllm.ts runs it.
 */
import { validateStructuredValue } from "./constraint/index.js"
import { WebGLLMError } from "./errors.js"
import { knownModelMeta, modelMeta } from "./model-meta.js"
import type { WebGlModelMeta } from "./model-meta.js"
import type {
  ChatCompletion,
  ChatCompletionChunk,
  ChatCompletionChunkDelta,
  ChatCompletionContent,
  ChatCompletionCreateParams,
  ChatCompletionUserContent,
  ChatCompletionMessageParam,
  ChatCompletionChunkToolCall,
  ChatCompletionMessageToolCall,
  ChatCompletionTool,
  Completion,
  CompletionCreateParams,
  CompletionTimings,
  CompletionUsage,
  FinishReason
} from "./openai.js"
import type { FinishReason as WorkerFinishReason, RunTimings, TokenLogprob, ToolChoice, WorkerRequest } from "./protocol.js"
import { withoutThoughtTags, createThinkingSplitter } from "./reply.js"
import type { SamplingSettings } from "./sampler.js"
import type { ChatContentPart, ChatMessage, ChatTool } from "./tokenizer.js"
import { createToolCallStreamer } from "./tool-call-stream.js"
import { createToolCallSplitter, parseToolCalls } from "./tool-calls.js"
import { closeObjects } from "./tool-choice.js"
import type { ParsedToolCall, ToolFormat } from "./tool-calls.js"

/** The generate request's fields a completion decides (the page adds id, model and context). */
export type GenerateFields = Omit<
  Extract<WorkerRequest, { type: "generate" }>,
  "type" | "id" | "model" | "contextLength" | "reportPhases"
>

/** A checked request: what to send the worker and how to read its reply. */
export type CompletionPlan = {
  model: string
  stream: boolean
  includeUsage: boolean
  /** The request asked for log probabilities: `choices[].logprobs` isn't null. */
  logprobs: boolean
  generate: GenerateFields
  /** Read tool-call markup out of the answer. */
  parseTools: boolean
  /** False keeps only the first tool call. */
  parallelToolCalls: boolean
  /** Check parsed tool calls against their tools, and regenerate bad ones (see planRepairs). */
  repairToolCalls: boolean
}

const unsupported = (message: string) => new WebGLLMError("unsupported-parameter", message)

/** A number field: unset (undefined or null), or a finite number in range. */
function numberField(
  body: Record<string, unknown>,
  key: string,
  range: { min?: number; max?: number; integer?: boolean; positive?: boolean } = {}
): number | undefined {
  const value = body[key]
  if (value === undefined || value === null) return undefined
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${key} must be a number.`)
  }
  if (range.integer && !Number.isSafeInteger(value)) {
    throw new RangeError(`${key} must be an integer.`)
  }
  if ((range.min !== undefined && value < range.min) || (range.max !== undefined && value > range.max)) {
    throw new RangeError(`${key} must be between ${range.min ?? "-∞"} and ${range.max ?? "∞"}.`)
  }
  if (range.positive && !(value > 0)) throw new RangeError(`${key} must be greater than 0.`)
  return value
}

/**
 * A user message's content as the chat template takes it: its text, or its
 * parts (text, and images where the model reads them: `images`); audio is
 * refused. With images, the text is joined as llama.cpp joins a message
 * with media into one string (common_chat_msg::to_json_oaicompat,
 * common/chat.cpp): each text part after "\n", except next to an image; the
 * images stay parts, where the template writes their placeholders (the
 * tokens llama.cpp's mtmd writes at its media marker).
 */
export function userContent(content: ChatCompletionUserContent | null | undefined, images: boolean): ChatMessage["content"] {
  if (!Array.isArray(content) || !content.some((part) => (part as { type?: unknown })?.type === "image_url"))
    return contentOf(content as ChatCompletionContent | null | undefined)
  if (!images) throw unsupported("This model doesn't read images: pick one whose models.list() entry has supports.images.")
  const parts: Array<ChatContentPart> = []
  let written = false
  let afterImage = false
  for (const part of content as Array<{ type?: unknown; text?: unknown; image_url?: { url?: unknown; detail?: unknown } }>) {
    if (part?.type === "image_url") {
      const url = part.image_url?.url
      if (typeof url !== "string" || !/^(https?:|data:)/i.test(url))
        throw new TypeError("An image_url part's url must be an http(s) URL or a base64 data URL.")
      const detail = part.image_url?.detail
      if (detail !== undefined && detail !== "auto" && detail !== "low" && detail !== "high")
        throw new TypeError('image_url.detail must be "auto", "low" or "high".')
      parts.push({ type: "image", image: url, ...(detail && detail !== "auto" && { detail }) })
      written = true
      afterImage = true
    } else if (part?.type === "text" && typeof part.text === "string") {
      const text: string = (written && !afterImage ? "\n" : "") + part.text
      const last = parts[parts.length - 1]
      if (last?.type === "text") last.text += text
      else parts.push({ type: "text", text })
      written ||= text !== ""
      afterImage = false
    } else throw unsupported(`Content parts of type "${String(part?.type)}" aren't supported: text and image_url are.`)
  }
  return parts
}

/**
 * A message's content as llama.cpp reads it (common_chat_msgs_parse_oaicompat,
 * common/chat.cpp): a string, or its text parts kept as parts; the template
 * gets them as parts, or joined with "\n" if it takes only strings (see the
 * tokenizer). Other parts, `refusal` too, are refused, as llama-server
 * refuses them.
 */
export function contentOf(content: ChatCompletionContent | null | undefined): ChatMessage["content"] {
  if (content === undefined || content === null) return ""
  if (typeof content === "string") return content
  if (!Array.isArray(content)) throw new TypeError("A message's content must be a string or an array of parts.")
  return (content as Array<{ type?: unknown; text?: unknown }>).map((part) => {
    if (part?.type === "text" && typeof part.text === "string") return { type: "text", text: part.text }
    throw unsupported(`Content parts of type "${String(part?.type)}" aren't supported: the models read text only.`)
  })
}

/**
 * A past call's arguments as llama.cpp keeps them
 * (common_chat_msgs_parse_oaicompat): text as given, a value as its JSON.
 * The template gets them parsed where it reads objects (see the tokenizer),
 * and arguments that aren't JSON are an error there, as in llama.cpp.
 */
function argumentsText(args: unknown): string {
  if (typeof args === "string") return args
  if (args === undefined) throw new TypeError("A tool call's function.arguments is required.")
  return JSON.stringify(args)
}

/** An assistant turn with tool calls, as `tool_calls`: the template writes them in its own format. */
function assistantToolTurn(content: ChatMessage["content"], calls: Array<{ id: string; name: string; args: string | Record<string, unknown> }>): ChatMessage {
  return {
    role: "assistant",
    content,
    tool_calls: calls.map((c) => ({ id: c.id, type: "function", function: { name: c.name, arguments: c.args } }))
  }
}

/**
 * OpenAI messages as chat-template messages, as llama.cpp passes them to a
 * chat template: each message as given and where it is, developer as
 * system (common/chat.cpp's map_developer_role_to_system), its thinking as
 * `reasoning_content` and its tool calls as `tool_calls`, so the template
 * decides what of them it writes. (A template without a system role gets
 * the first system message merged into the next: see the tokenizer.)
 */
export function toChatMessages(
  messages: Array<ChatCompletionMessageParam>,
  /** Whether the model reads images (user messages' image_url parts). */
  images = false
): Array<ChatMessage> {
  if (!Array.isArray(messages) || messages.length === 0) throw new TypeError("messages must be a non-empty array.")
  const chat: Array<ChatMessage> = []
  for (const m of messages) {
    // As llama-server requires (oaicompat_chat_params_parse): content on every message, content or tool_calls on an assistant's.
    if (m && typeof m === "object" && !("content" in m) && (m.role !== "assistant" || !("tool_calls" in m))) {
      throw new TypeError(m.role === "assistant" ? "Assistant message must contain either 'content' or 'tool_calls'!" : "All non-assistant messages must contain 'content'")
    }
    // A name on any message goes to the template, as llama.cpp passes it.
    const name = (m as { name?: unknown } | undefined)?.name
    const named = typeof name === "string" && name ? { name } : {}
    switch (m?.role) {
      case "system":
      case "developer":
        chat.push({ role: "system", content: contentOf(m.content), ...named })
        break
      case "user":
        chat.push({ role: "user", content: userContent(m.content, images), ...named })
        break
      case "tool":
        chat.push({ role: "tool", content: contentOf(m.content), ...(m.tool_call_id && { tool_call_id: m.tool_call_id }), ...named })
        break
      case "assistant": {
        const text = contentOf(m.content)
        const calls = (m.tool_calls ?? []).map((call) => {
          if (call?.type !== "function" || typeof call.function?.name !== "string") {
            throw unsupported("Assistant tool calls must be function calls.")
          }
          return { id: call.id, name: call.function.name, args: argumentsText(call.function.arguments) }
        })
        const turn: ChatMessage = { ...(calls.length ? assistantToolTurn(text, calls) : { role: "assistant", content: text }), ...named }
        chat.push(m.reasoning_content ? { ...turn, reasoning_content: m.reasoning_content } : turn)
        break
      }
      default:
        throw unsupported(`Messages with role "${String((m as { role?: unknown })?.role)}" aren't supported.`)
    }
  }
  return chat
}

/**
 * llama.cpp's continue_final_message (common_chat_continuation_parse,
 * common/chat.cpp): true (by the message: its thinking left open where it
 * has no content), "content" or "reasoning_content"; false or null for none.
 */
function continuationOf(value: unknown): true | "content" | "reasoning" | undefined {
  if (value === undefined || value === null || value === false) return undefined
  if (value === true || value === "content") return value
  if (value === "reasoning_content") return "reasoning"
  throw new TypeError('Invalid continue_final_message: expected a boolean, "content" or "reasoning_content"')
}

function toTools(tools: Array<ChatCompletionTool>): Array<ChatTool> {
  return tools.map((tool) => {
    if (tool?.type !== "function" || typeof tool.function?.name !== "string") {
      throw unsupported(`Tools of type "${String(tool?.type)}" aren't supported: only "function".`)
    }
    // As llama.cpp passes a tool: no description is "", no parameters {}.
    return {
      type: "function",
      function: { name: tool.function.name, description: tool.function.description ?? "", parameters: tool.function.parameters ?? {} }
    }
  })
}

function toToolChoice(choice: unknown, tools: Array<ChatTool>): ToolChoice {
  if (choice === undefined || choice === null || choice === "auto") return "auto"
  if (choice === "none") return "none"
  if (choice === "required") {
    if (!tools.length) throw new TypeError('tool_choice "required" needs tools.')
    return "required"
  }
  const named = choice as { type?: unknown; function?: { name?: unknown } }
  if (named?.type === "function" && typeof named.function?.name === "string") {
    const name = named.function.name
    if (!tools.some((t) => t.function.name === name)) throw new TypeError(`tool_choice names "${name}", which isn't in tools.`)
    return { name }
  }
  // OpenAI's allowed_tools, as llama.cpp master reads it (common/chat.cpp common_chat_tool_choice_parse_oaicompat).
  const allowed = choice as { type?: unknown; allowed_tools?: { mode?: unknown; tools?: unknown } }
  if (allowed?.type === "allowed_tools") {
    const { mode, tools: list } = allowed.allowed_tools ?? {}
    if ((mode !== "auto" && mode !== "required") || !Array.isArray(list)) throw new TypeError("allowed_tools requires mode auto or required and a tools array.")
    const names = list.map((t: { type?: unknown; function?: { name?: unknown } }) => {
      if (t?.type !== "function" || typeof t.function?.name !== "string") throw new TypeError("allowed_tools entries must have type function and a name.")
      return t.function.name
    })
    for (const name of names) {
      if (tools.filter((t) => t.function.name === name).length !== 1) throw new TypeError(`tool_choice function name must match exactly one supplied tool: ${name}`)
    }
    if (!names.length) {
      if (mode === "required") throw new TypeError("Required allowed_tools must contain at least one function.")
      return "none"
    }
    return { mode, names }
  }
  throw unsupported(`tool_choice ${JSON.stringify(choice)} isn't supported.`)
}

/**
 * llama.cpp's thinking budget: `reasoning_budget_tokens`, else
 * `thinking_budget_tokens` (-1 for none), as llama-server reads them
 * (oaicompat_chat_params_parse, tools/server/server-common.cpp).
 */
function budgetOf(body: Record<string, unknown>): number | undefined {
  const budget =
    numberField(body, "reasoning_budget_tokens", { min: -1, integer: true }) ??
    numberField(body, "thinking_budget_tokens", { min: -1, integer: true })
  return budget === -1 ? undefined : budget
}

/**
 * llama.cpp's `reasoning_budget_message`: written before the closing tag
 * when the budget runs out (tools/server/server-schema.cpp); empty is none.
 * Unset, the model's own (`budgetMessage`, webgllm's), only for a budget
 * above 0: a budget of 0 cuts no thought.
 */
function budgetMessageOf(body: Record<string, unknown>, meta: WebGlModelMeta, budget: number | undefined, calls: boolean): string | undefined {
  const message = body.reasoning_budget_message
  if (message === undefined || message === null) {
    if (!budget) return undefined
    return calls ? meta.budgetToolMessage ?? meta.budgetMessage : meta.budgetMessage
  }
  if (typeof message !== "string") throw new TypeError("reasoning_budget_message must be a string.")
  return message || undefined
}

/** Whether the cut closes the code the thought left open: with the model's own message (`budgetCloses`), not a request's. */
function budgetClosesOf(body: Record<string, unknown>, meta: WebGlModelMeta, budget: number | undefined): boolean {
  return !!budget && (body.reasoning_budget_message === undefined || body.reasoning_budget_message === null) && meta.budgetCloses === true
}

/**
 * OpenAI's `reasoning_effort`, as llama-server reads it: any string. "none"
 * or "off" turns thinking off; the rest only go to the template (see the
 * tokenizer's reasoningEffort).
 */
function effortOf(body: Record<string, unknown>): string | undefined {
  const effort = body.reasoning_effort
  if (effort === undefined || effort === null) return undefined
  if (typeof effort !== "string") throw new TypeError("reasoning_effort must be a string.")
  return effort
}

/**
 * llama.cpp's `chat_template_kwargs`: more chat template variables, all of
 * them going to the template, and its `enable_thinking` (a boolean) for
 * thinking.
 */
function templateKwargsOf(body: Record<string, unknown>): { variables: Record<string, unknown>; enableThinking: boolean | undefined } {
  const kwargs = body.chat_template_kwargs
  if (kwargs === undefined || kwargs === null) return { variables: {}, enableThinking: undefined }
  if (typeof kwargs !== "object" || Array.isArray(kwargs)) throw new TypeError("chat_template_kwargs must be an object.")
  const variables = kwargs as Record<string, unknown>
  const enable = variables.enable_thinking
  if (enable !== undefined && enable !== null && typeof enable !== "boolean") {
    throw new TypeError("chat_template_kwargs.enable_thinking must be a boolean.")
  }
  return { variables, enableThinking: enable ?? undefined }
}

/**
 * The sampling the request sets, over the model's table (its thinking
 * table when thinking is on): what neither sets, the worker takes from the
 * model's own config and llama.cpp's defaults (see model-sampling.ts).
 */
function samplingFor(body: Record<string, unknown>, meta: WebGlModelMeta, thinking: boolean | undefined): SamplingSettings {
  const table = (thinking ? (meta.thinkingSampling ?? meta.sampling) : meta.sampling) ?? {}
  const requested: SamplingSettings = {
    temperature: numberField(body, "temperature", { min: 0, max: 2 }),
    top_k: numberField(body, "top_k", { min: 0, integer: true }),
    top_p: numberField(body, "top_p", { min: 0, max: 1 }),
    min_p: numberField(body, "min_p", { min: 0, max: 1 }),
    repetition_penalty: numberField(body, "repetition_penalty", { positive: true }),
    presence_penalty: numberField(body, "presence_penalty", { min: -2, max: 2 }),
    frequency_penalty: numberField(body, "frequency_penalty", { min: -2, max: 2 }),
    // llama.cpp's name: how many of the last tokens the penalties look at (-1 for all).
    repeat_last_n: numberField(body, "repeat_last_n", { min: -1, integer: true })
  }
  const sampling: SamplingSettings = { ...table }
  for (const [field, value] of Object.entries(requested) as Array<[keyof SamplingSettings, number | undefined]>) {
    if (value !== undefined) sampling[field] = value
  }
  return sampling
}

function outputSchemaFor(format: unknown): object | undefined {
  if (format === undefined || format === null) return undefined
  const f = format as { type?: unknown; json_schema?: { schema?: unknown } }
  if (f.type === "text") return undefined
  // Any JSON object: the grammar of OpenAI's JSON mode.
  if (f.type === "json_object") return { type: "object" }
  if (f.type === "json_schema") {
    const schema = f.json_schema?.schema ?? {}
    if (typeof schema !== "object" || schema === null || Array.isArray(schema)) {
      throw new WebGLLMError("invalid-schema", "response_format.json_schema.schema must be a JSON Schema object.")
    }
    // Closed as tools' are (OpenAI's strict mode): a free-form key costs the
    // constraint about a second a token on a real vocabulary
    // (https://github.com/nico-martin/llguidance-js/issues/5).
    return closeObjects(schema) as object
  }
  throw unsupported(`response_format type "${String(f.type)}" isn't supported.`)
}

/** OpenAI's logit_bias: token ids to a bias from -100 to 100. Undefined when it biases nothing. */
export function logitBiasOf(value: unknown): Record<string, number> | undefined {
  if (value === undefined || value === null) return undefined
  if (typeof value !== "object" || Array.isArray(value)) throw new TypeError("logit_bias must be an object of token ids to numbers.")
  const bias: Record<string, number> = {}
  for (const [token, amount] of Object.entries(value)) {
    if (!/^\d+$/.test(token)) throw new TypeError(`logit_bias's keys are token ids: ${JSON.stringify(token)} isn't one.`)
    if (typeof amount !== "number" || !(amount >= -100 && amount <= 100)) throw new TypeError("logit_bias's values are numbers from -100 to 100.")
    if (amount !== 0) bias[token] = amount
  }
  return Object.keys(bias).length ? bias : undefined
}

/** Checks a request and plans its generation. Throws on unsupported or malformed fields. */
export function planCompletion(params: ChatCompletionCreateParams): CompletionPlan {
  if (!params || typeof params !== "object") throw new TypeError("The request must be an object.")
  const body = params as unknown as Record<string, unknown>
  if (typeof body.model !== "string" || !body.model) throw new TypeError("model is required.")
  const model = body.model
  // Resolved first (resolveModel) when it isn't a catalog model.
  const meta = knownModelMeta(model)
  if (!meta) throw new WebGLLMError("model-not-supported", `${model} isn't a model webgllm runs (see models.list()).`)

  const n = numberField(body, "n", { min: 1, integer: true })
  if (n !== undefined && n > 1) throw unsupported("n > 1 isn't supported: one choice per request.")
  if (body.logprobs !== undefined && body.logprobs !== null && typeof body.logprobs !== "boolean") throw new TypeError("logprobs must be a boolean.")
  const logprobs = body.logprobs === true
  const topLogprobs = numberField(body, "top_logprobs", { min: 0, max: 20, integer: true })
  if (topLogprobs !== undefined && !logprobs) throw new TypeError("top_logprobs needs logprobs: true.")
  const logitBias = logitBiasOf(body.logit_bias)
  if (body.audio || (Array.isArray(body.modalities) && body.modalities.some((m) => m !== "text"))) {
    throw unsupported("Only text output is supported.")
  }
  if (body.prediction) throw unsupported("Predicted outputs aren't supported.")

  const chat = toChatMessages(body.messages as Array<ChatCompletionMessageParam>, meta.supports.input.includes("image"))

  // The last message continued, as llama-server decides it (oaicompat_chat_params_parse,
  // tools/server/server-common.cpp): as continue_final_message asks, or a last assistant
  // message (prefill_assistant, on by default there), which turns the generation prompt off.
  if (body.add_generation_prompt !== undefined && body.add_generation_prompt !== null && typeof body.add_generation_prompt !== "boolean") {
    throw new TypeError("add_generation_prompt must be a boolean.")
  }
  let addGenerationPrompt = body.add_generation_prompt ?? true
  let continueFinalMessage = continuationOf(body.continue_final_message)
  if (continueFinalMessage === undefined && chat.at(-1)?.role === "assistant") {
    if (chat.at(-2)?.role === "assistant") throw new TypeError("Cannot have 2 or more assistant messages at the end of the list.")
    continueFinalMessage = true
    addGenerationPrompt = false
  }
  if (continueFinalMessage !== undefined && addGenerationPrompt) {
    throw new TypeError("Cannot set both add_generation_prompt and continue_final_message to true.")
  }
  if (continueFinalMessage !== undefined && chat.at(-1)?.role === "assistant" && chat.at(-1)?.tool_calls?.length) {
    throw new TypeError("Cannot continue an assistant message that contains tool calls.")
  }
  if (body.tools !== undefined && body.tools !== null && !Array.isArray(body.tools)) throw new TypeError("tools must be an array.")
  const offered = toTools((body.tools as Array<ChatCompletionTool> | null | undefined) ?? [])
  if (offered.length && !meta.supports.capabilities.includes("tools")) throw unsupported(`${model} doesn't take tools.`)
  const toolChoice = toToolChoice(body.tool_choice, offered)
  // "none" keeps the tools in the prompt, as llama.cpp does: only no call is constrained or read.
  const tools = offered

  const effort = effortOf(body)
  const budgetTokens = budgetOf(body)
  const kwargs = templateKwargsOf(body)
  // As llama-server sets enable_thinking: the kwargs' (llama.cpp's
  // --reasoning default aside), which effort "none" or "off" turns off,
  // whatever the model. Unset, the template's default: whether its handler
  // supports thinking (see the tokenizer), which for webgllm's models is
  // whether the model thinks; the sampling table follows that value.
  const thinking = effort === "none" || effort === "off" ? false : kwargs.enableThinking
  const thinks = thinking ?? meta.reasoning !== undefined
  const templateVariables = kwargs.variables
  // A budget for a model that doesn't think is skipped, as llama.cpp skips it for a template without thinking tags.
  const budget = meta.reasoning ? budgetTokens : undefined

  const maxTokens =
    numberField(body, "max_completion_tokens", { min: 0, integer: true }) ??
    numberField(body, "max_tokens", { min: 0, integer: true })
  const seed = numberField(body, "seed", { integer: true })
  const stop = typeof body.stop === "string" ? [body.stop] : body.stop
  if (stop !== undefined && stop !== null && (!Array.isArray(stop) || stop.some((s) => typeof s !== "string"))) {
    throw new TypeError("stop must be a string or an array of strings.")
  }
  const stops = (stop ?? []).filter(Boolean) as Array<string>
  const outputSchema = outputSchemaFor(body.response_format)
  // The model's own message for a request that can call a tool, or for one that can only reply.
  const budgetMessage = budgetMessageOf(body, meta, budget, readsToolCalls({ tools, outputSchema, toolChoice }))
  const budgetCloses = budgetClosesOf(body, meta, budget)
  // A required or named call and a JSON answer can't both be the reply: refused, not one quietly dropped.
  const optional = toolChoice === "auto" || toolChoice === "none" || (typeof toolChoice === "object" && "mode" in toolChoice && toolChoice.mode === "auto")
  if (outputSchema && tools.length && !optional) {
    throw new TypeError("response_format can't be combined with a required or named tool_choice: the reply is either the call or the JSON.")
  }
  if (body.cache_prompt !== undefined && body.cache_prompt !== null && typeof body.cache_prompt !== "boolean") {
    throw new TypeError("cache_prompt must be a boolean.")
  }
  if (body.repair_tool_calls !== undefined && body.repair_tool_calls !== null && typeof body.repair_tool_calls !== "boolean") {
    throw new TypeError("repair_tool_calls must be a boolean.")
  }

  const generate: GenerateFields = {
    chat,
    tools,
    sampling: samplingFor(body, meta, thinks),
    ...(thinking !== undefined && { thinking }),
    ...(Object.keys(templateVariables).length && { templateVariables }),
    ...(effort !== undefined && { reasoningEffort: effort }),
    ...(continueFinalMessage !== undefined && { continueFinalMessage }),
    ...(!addGenerationPrompt && continueFinalMessage === undefined && { addGenerationPrompt: false }),
    // With thinking switched off the worker applies a budget of 0, which refuses a `<think>` of the model's own
    // (a deliberate deviation from llama.cpp, see the handler): a request's budget has nothing to cap.
    ...(budget !== undefined && thinking !== false && { thinkingBudgetTokens: budget }),
    ...(budget !== undefined && thinking !== false && budgetMessage !== undefined && { thinkingBudgetMessage: budgetMessage }),
    ...(budget !== undefined && thinking !== false && budgetCloses && { thinkingBudgetCloses: true }),
    ...(outputSchema && { outputSchema }),
    ...(maxTokens !== undefined && { maxTokens }),
    ...(stops.length && { stop: stops }),
    ...(seed !== undefined && { seed }),
    ...(toolChoice !== "auto" && { toolChoice }),
    ...(typeof body.parallel_tool_calls === "boolean" && { parallelToolCalls: body.parallel_tool_calls }),
    ...(body.cache_prompt === false && { cachePrompt: false }),
    ...(logprobs && { logprobs, ...(topLogprobs !== undefined && { topLogprobs }) }),
    ...(logitBias && { logitBias })
  }
  return {
    model,
    stream: body.stream === true,
    includeUsage: (body.stream_options as { include_usage?: boolean } | undefined)?.include_usage === true,
    logprobs,
    generate,
    // A JSON answer can't hold markup; "none" reads no calls.
    parseTools: readsToolCalls({ tools, outputSchema, toolChoice }),
    parallelToolCalls: body.parallel_tool_calls !== false,
    repairToolCalls: body.repair_tool_calls === true
  }
}

const ID_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"

/** `prefix` and 24 random characters, like OpenAI's ids. */
export function randomId(prefix: string): string {
  const bytes = crypto.getRandomValues(new Uint8Array(24))
  let id = prefix
  for (const b of bytes) id += ID_CHARS[b % ID_CHARS.length]
  return id
}

/** A piece of the reply: thinking or answer text. */
export type ReplyDelta = { reasoning_content: string } | { content: string }

/** A piece of the reply as it streams: thinking, answer text, or a tool call's next piece (see tool-call-stream.ts). */
export type StreamDelta = ReplyDelta | { tool_call: ChatCompletionChunkToolCall }

/** How the worker ended a generation. */
export type GenerationEnd = {
  finishReason: WorkerFinishReason
}

/** Whether a reply's calls are read (its reader's parseTools): tools offered, no JSON answer (which can't hold markup), and a choice that isn't "none". */
export function readsToolCalls(o: { tools?: ReadonlyArray<unknown>; outputSchema?: object | undefined; toolChoice?: ToolChoice | undefined }) {
  return (o.tools?.length ?? 0) > 0 && !o.outputSchema && (o.toolChoice ?? "auto") !== "none"
}

/**
 * Reads the worker's raw text as it streams: thinking into
 * `reasoning_content`, the answer into `content` (shown as it comes, up to
 * the first tool call's markup), and the tool calls parsed once the reply
 * ends. With `streamToolCalls`, the calls also go out as they're written
 * (see tool-call-stream.ts), and the reply's end sends the rest of each.
 * Linear in the text: each piece is looked at once (the splitters hold back
 * only a possible partial tag).
 */
export function createReplyReader(options: {
  format?: ToolFormat
  parseTools: boolean
  /** The offered tools: how their calls' values read (see parseToolCalls). */
  tools?: ReadonlyArray<ChatTool>
  parallelToolCalls?: boolean
  /** Send tool calls' pieces as they're written (`tool_call` deltas). */
  streamToolCalls?: boolean
  newId?: () => string
}) {
  // Where in the reply's text the reader reads tags and markers (in order), where it shows thought, and where its
  // answer starts (see outside and reasoning).
  const syntax: Array<[number, number]> = []
  const thought: Array<[number, number]> = []
  let answerFrom = 0
  // Thinking and answer as llama.cpp reads them in the model's format (see createThinkingSplitter).
  const thinking = createThinkingSplitter({
    ...(options.format && { format: options.format }),
    onTag: (from, to) => { syntax.push([from, to]) },
    onThought: (from, to) => {
      const last = thought[thought.length - 1]
      if (last && last[1] === from) last[1] = to
      else thought.push([from, to])
    },
    onAnswer: (from) => { answerFrom = from }
  })
  const tools = options.parseTools
    ? createToolCallSplitter({ ...(options.format && { format: options.format }), onTag: (from, to) => { syntax.push([answerFrom + from, answerFrom + to]) } })
    : null
  const newId = options.newId ?? (() => randomId("call_"))
  const streamer = tools && options.streamToolCalls
    ? createToolCallStreamer({ tools: options.tools ?? [], parallel: options.parallelToolCalls !== false, newId, tokenTags: (options.format ?? "lfm3") !== "lfm2" })
    : null

  /** The answer's text read so far, as written. */
  let answerRead = 0
  const read = (pieces: ReturnType<typeof thinking.push>, out: Array<StreamDelta>) => {
    for (const piece of pieces) {
      if (piece.kind === "thinking") out.push({ reasoning_content: piece.text })
      else {
        const at = answerFrom + answerRead
        answerRead += piece.text.length
        // A thought's tag token in the answer shown isn't shown (see withoutThoughtTags); calls are read as written.
        const text = tools
          ? tools.push(piece.text, piece.tags)
          : piece.tags ? withoutThoughtTags(piece.text, piece.tags, (from, to) => { syntax.push([at + from, at + to]) }) : piece.text
        if (text) out.push({ content: text })
        if (streamer && tools?.added) for (const call of streamer.push(tools.added, tools.addedTags)) out.push({ tool_call: call })
      }
    }
    return out
  }

  return {
    /**
     * The last place at or before `end` in the reply's text so far that isn't inside a tag or marker the reader reads
     * as one, nor in one it waits on: where the text can end without leaving a piece of one.
     */
    outside(end: number): number {
      let at = end
      const waiting = [thinking.pending, tools && tools.pending >= 0 ? answerFrom + tools.pending : -1].filter((p) => p >= 0)
      for (const p of waiting) if (at > p) at = p
      for (let k = syntax.length - 1; k >= 0; k--) {
        const [from, to] = syntax[k]!
        if (to <= at) break
        if (from < at) at = from
      }
      return at
    },
    /** Where in the reply's text the thought it showed is, in order. */
    get reasoning(): ReadonlyArray<readonly [number, number]> {
      return thought
    },
    /** `tags`: where in `text` a special token's text starts (the XML format's tags are those alone, see createThinkingSplitter). */
    push(text: string, tags?: ReadonlyArray<number>): Array<StreamDelta> {
      return read(thinking.push(text, tags), [])
    },
    /**
     * The rest of the reply and its tool calls as parsed, not yet checked
     * (see settleToolCalls). `malformed` is tool-call markup no call parsed from, or one llama.cpp master rejects.
     */
    finish(end: GenerationEnd): {
      deltas: Array<ReplyDelta>
      calls: Array<ParsedToolCall>
      malformed?: string
      /** `malformed` as it's shown as content, without a thought's tag tokens (see withoutThoughtTags). */
      malformedText?: string
      finishReason: WorkerFinishReason
    } {
      // The end streams no call pieces: what's left of the calls goes out with them (see unsent).
      const deltas = read(thinking.flush(), []).filter((d): d is ReplyDelta => !("tool_call" in d))
      let calls: Array<ParsedToolCall> = []
      let malformed: string | undefined
      let malformedText: string | undefined
      // Out of tokens: a call it cut off is sent as written, as llama.cpp sends it (see
      // finishReasonOf), and nothing in the reply is repaired (see planRepairs).
      const cut = end.finishReason === "length"
      if (tools) {
        const { text, markup, isTag, tags: markupTags } = tools.flush()
        if (text) deltas.push({ content: text })
        const parsed = markup ? parseToolCalls(markup, cut, options.tools, isTag, options.parallelToolCalls !== false) : null
        calls = parsed?.calls ?? []
        // Markup no call parsed from, or that llama.cpp master's parser rejects (cut off or not): its text.
        if (markup && ((calls.length === 0 && !cut) || parsed?.rejected)) {
          malformed = markup
          // Shown as content if no repair replaces it: without a thought's tag tokens, as any shown text.
          malformedText = withoutThoughtTags(markup, markupTags, undefined, { ended: true })
        }
      }
      return { deltas, calls, ...(malformed !== undefined && { malformed, malformedText: malformedText ?? malformed }), finishReason: end.finishReason }
    },
    /**
     * Checked calls as OpenAI's tool calls (one only when parallel calls are
     * off). A call that went out as it was written keeps its index, id and
     * name; its arguments are as the end reads them where they go on from
     * what went out (as they went out where they're the same values), or else
     * as they went out, which is what a client holds.
     */
    toolCalls(calls: Array<ParsedToolCall>): Array<ChatCompletionMessageToolCall> {
      const kept = options.parallelToolCalls === false ? calls.slice(0, 1) : calls
      const streamed = streamer?.calls ?? []
      const out: Array<ChatCompletionMessageToolCall> = []
      for (let i = 0; i < Math.max(kept.length, streamed.length); i++) {
        const call = kept[i]
        const written = call && (call.partial ?? call.json ?? JSON.stringify(call.args))
        const sent = streamed[i]
        if (!sent) {
          if (call) out.push({ id: newId(), type: "function", function: { name: call.name, arguments: written as string } })
          continue
        }
        let args = sent.arguments
        if (call?.name === sent.name && written !== undefined && !(sent.closed && sameJson(sent.arguments, call.args)) && written.startsWith(sent.arguments)) args = written
        out.push({ id: sent.id, type: "function", function: { name: sent.name, arguments: args } })
      }
      return out
    },
    /**
     * What of `toolCalls` hasn't gone out yet, as stream pieces: a streamed
     * call's arguments past what went out (where they go on from it), and
     * every other call whole.
     */
    unsent(toolCalls: Array<ChatCompletionMessageToolCall>): Array<ChatCompletionChunkToolCall> {
      const streamed = streamer?.calls ?? []
      const out: Array<ChatCompletionChunkToolCall> = []
      toolCalls.forEach((call, index) => {
        const sent = streamed[index]
        if (sent?.id !== call.id) {
          out.push({ index, id: call.id, type: "function", function: { ...call.function } })
          return
        }
        const rest = call.function.arguments.startsWith(sent.arguments) ? call.function.arguments.slice(sent.arguments.length) : ""
        if (rest) out.push({ index, function: { arguments: rest } })
      })
      return out
    }
  }
}

/** Whether arguments written as JSON hold the same values as `args`. */
function sameJson(json: string, args: Record<string, unknown>) {
  try {
    return JSON.stringify(JSON.parse(json)) === JSON.stringify(args)
  } catch {
    return false
  }
}

/** Token counts, summed over the reply and any tool-call repairs it took. */
export function usageOf(stats: RunTimings, repairs: ReadonlyArray<RunTimings> = []): CompletionUsage {
  const all = [stats, ...repairs]
  const sum = (pick: (s: RunTimings) => number) => all.reduce((total, s) => total + pick(s), 0)
  const prompt = sum((s) => s.inputTokens)
  const completion = sum((s) => s.outputTokens)
  return {
    prompt_tokens: prompt,
    completion_tokens: completion,
    total_tokens: prompt + completion,
    prompt_tokens_details: { cached_tokens: sum((s) => s.cachedTokens) },
    completion_tokens_details: { reasoning_tokens: sum((s) => s.thinkingTokens ?? 0) }
  }
}

/**
 * A reply's finish reason as llama-server gives it: "length" for one that
 * ran out of tokens (its calls too), otherwise "tool_calls" for one with calls.
 */
export function finishReasonOf(calls: ReadonlyArray<unknown>, finishReason: WorkerFinishReason): WorkerFinishReason | "tool_calls" {
  if (finishReason === "length") return "length"
  return calls.length ? "tool_calls" : finishReason
}

/**
 * A tool call to generate again, constrained to its tool: `index` replaces
 * that call. `draft` is the call as the model wrote it, or `markup` the
 * call text that didn't parse.
 */
export type ToolRepair =
  | { index: number; problem: "invalid-arguments" | "unknown-tool"; choice: ToolChoice; draft: ParsedToolCall }
  | { index: number; problem: "malformed"; choice: ToolChoice; markup: string }

const EMPTY_ARGUMENTS = { type: "object", properties: {}, additionalProperties: false }

/**
 * The tools a request's calls may name: all of them, or those its named
 * choice or allowed_tools lists (the rest stay in the prompt only).
 */
export function callableTools(tools: ReadonlyArray<ChatTool>, choice: ToolChoice | undefined): ReadonlyArray<ChatTool> {
  if (typeof choice !== "object") return tools
  const names = "name" in choice ? [choice.name] : choice.names
  return tools.filter((t) => names.includes(t.function.name))
}

/**
 * A repair's choice of a call to any of the callable tools, held to them as
 * the request was: a named choice or allowed_tools stays a list of names
 * even when it lists every offered tool, since "any" lets LFM2 call a name
 * that isn't offered (as llama.cpp's grammar does).
 */
function anyOf(callable: ReadonlyArray<ChatTool>, choice: ToolChoice | undefined): ToolChoice {
  if (typeof choice !== "object") return "any"
  const names = callable.map((t) => t.function.name)
  return names.length === 1 ? { name: names[0]! } : { mode: "required", names }
}

/**
 * Which of an automatic reply's tool calls need generating again: a call
 * to a tool the request doesn't let it call (any callable tool will do),
 * arguments that fail their tool's schema (that tool), or call markup
 * that didn't parse as any call (any callable tool). `choice` is the
 * request's tool_choice: a named tool or allowed_tools keeps repairs to
 * those. A schema the validator can't check passes.
 */
export async function planRepairs(
  calls: ReadonlyArray<ParsedToolCall>,
  malformed: string | undefined,
  tools: ReadonlyArray<ChatTool>,
  finishReason?: WorkerFinishReason,
  choice?: ToolChoice
): Promise<Array<ToolRepair>> {
  const repairs: Array<ToolRepair> = []
  // A reply cut off by its token limit is sent as written (see finishReasonOf): nothing in it is repaired.
  if (finishReason === "length") return repairs
  const callable = callableTools(tools, choice)
  for (const [index, call] of calls.entries()) {
    const tool = callable.find((t) => t.function.name === call.name)
    if (!tool) {
      repairs.push({ index, problem: "unknown-tool", choice: anyOf(callable, choice), draft: call })
      continue
    }
    let valid = true
    try {
      valid = await validateStructuredValue(tool.function.parameters ?? EMPTY_ARGUMENTS, call.args)
    } catch {
      // Unsupported by the validator: nothing to check against.
    }
    if (!valid) repairs.push({ index, problem: "invalid-arguments", choice: { name: call.name }, draft: call })
  }
  if (malformed !== undefined && calls.length === 0 && callable.length > 0) {
    repairs.push({ index: 0, problem: "malformed", choice: anyOf(callable, choice), markup: malformed })
  }
  return repairs
}

/**
 * The request again with the model's own failed call appended as its turn,
 * a note on what was wrong, and a call required, held to the tools as it's
 * written (see tool-call-grammar.ts). The draft keeps what the model got
 * right (calling from the bare prompt loses it), and appending keeps the
 * prompt's cache. The caller's stop strings
 * apply, as to any reply (llama.cpp's server applies them to all text), and
 * thinking closes at once where the model takes a budget: it already
 * thought in the reply being repaired.
 */
export function repairRequest(plan: CompletionPlan, repair: ToolRepair): GenerateFields {
  const { thinkingBudgetTokens: _budget, thinkingBudgetMessage: _message, thinkingBudgetCloses: _closes, ...rest } = plan.generate
  const meta = modelMeta(plan.model)
  // Every tool stays in the prompt, as in the request; the note names only those the repair may call.
  const names = callableTools(plan.generate.tools, plan.generate.toolChoice).map((t) => t.function.name).join(", ")
  const attempt: ChatMessage =
    repair.problem === "malformed"
      ? { role: "assistant", content: repair.markup }
      : assistantToolTurn("", [{ ...repair.draft, id: "call_0" }])
  const note =
    repair.problem === "invalid-arguments"
      ? `The arguments of that ${repair.draft.name} call don't match its parameters. Call ${repair.draft.name} again with arguments that do.`
      : repair.problem === "unknown-tool"
        ? plan.generate.tools.some((t) => t.function.name === repair.draft.name)
          ? `${repair.draft.name} can't be called here. Call one of these instead: ${names}.`
          : `There's no tool named ${repair.draft.name}. Call one of these instead: ${names}.`
        : `That tool call couldn't be read. Call one of these tools again: ${names}.`
  const budget = plan.generate.thinking !== false && meta.reasoning?.budget
  return {
    ...rest,
    chat: [...plan.generate.chat, attempt, { role: "user", content: note }],
    toolChoice: repair.choice,
    ...(budget && { thinkingBudgetTokens: 0 })
  }
}

const perSecond = (tokens: number, ms: number) => (ms > 0 && tokens > 0 ? (tokens * 1000) / ms : 0)

export function timingsOf(stats: RunTimings): CompletionTimings {
  return {
    first_token_ms: stats.firstTokenMs,
    prompt_ms: stats.promptMs,
    decode_ms: stats.decodeMs,
    prompt_tokens_per_second: perSecond(stats.inputTokens - stats.cachedTokens, stats.promptMs),
    // The first token comes from reading the prompt; decoding makes the rest.
    decode_tokens_per_second: perSecond(stats.outputTokens - 1, stats.decodeMs),
    ...(stats.imagesMs !== undefined && { images_ms: stats.imagesMs })
  }
}

/** Builds one stream's chunks: the role on the first, finish_reason and usage at the end. */
export function createChunkWriter(meta: { id: string; created: number; model: string }, logprobs = false) {
  let roleSent = false
  // Log probabilities of tokens whose text hasn't made a chunk yet (held by the reader): they go with the next one.
  const unsent: Array<TokenLogprob> = []
  const chunk = (
    delta: ChatCompletionChunkDelta,
    finish_reason: FinishReason | null = null
  ): ChatCompletionChunk => {
    if (!roleSent) {
      roleSent = true
      delta = { role: "assistant", ...delta }
    }
    return {
      id: meta.id,
      object: "chat.completion.chunk",
      created: meta.created,
      model: meta.model,
      choices: [{ index: 0, delta, finish_reason, logprobs: logprobs ? { content: unsent.splice(0), refusal: null } : null }]
    }
  }
  return {
    /** Tokens' log probabilities, for the next chunk. */
    logprobs: (entries: ReadonlyArray<TokenLogprob> | undefined) => void (entries && unsent.push(...entries)),
    delta: (delta: StreamDelta) => chunk("tool_call" in delta ? { tool_calls: [delta.tool_call] } : delta),
    finish(reason: FinishReason, timings?: CompletionTimings): ChatCompletionChunk {
      const last = chunk({}, reason)
      return timings ? { ...last, timings } : last
    },
    usage(usage: CompletionUsage, timings: CompletionTimings): ChatCompletionChunk {
      return { id: meta.id, object: "chat.completion.chunk", created: meta.created, model: meta.model, choices: [], usage, timings }
    }
  }
}

/** A whole completion from a reply's deltas and its end. */
export function buildCompletion(
  meta: { id: string; created: number; model: string },
  deltas: Array<ReplyDelta>,
  toolCalls: Array<ChatCompletionMessageToolCall>,
  finishReason: FinishReason,
  stats: RunTimings,
  repairs: ReadonlyArray<RunTimings> = [],
  /** The written tokens' log probabilities, when the request asked for them. */
  logprobs?: Array<TokenLogprob>
): ChatCompletion {
  let content = ""
  let reasoning = ""
  for (const d of deltas) {
    if ("content" in d) content += d.content
    else reasoning += d.reasoning_content
  }
  return {
    id: meta.id,
    object: "chat.completion",
    created: meta.created,
    model: meta.model,
    choices: [
      {
        index: 0,
        message: {
          role: "assistant",
          content: content || !toolCalls.length ? content : null,
          ...(reasoning && { reasoning_content: reasoning }),
          ...(toolCalls.length && { tool_calls: toolCalls }),
          refusal: null
        },
        finish_reason: finishReason,
        logprobs: logprobs ? { content: logprobs, refusal: null } : null
      }
    ],
    usage: usageOf(stats, repairs),
    timings: timingsOf(stats)
  }
}

/** A checked Completions request: what to send the worker. */
export type TextCompletionPlan = {
  model: string
  stream: boolean
  includeUsage: boolean
  logprobs: boolean
  /** The prompt, when `echo` writes it before the completion. */
  echo: string | undefined
  generate: GenerateFields
}

/** Checks a Completions request (a raw prompt) and plans its generation. */
export function planTextCompletion(params: CompletionCreateParams): TextCompletionPlan {
  if (!params || typeof params !== "object") throw new TypeError("The request must be an object.")
  const body = params as unknown as Record<string, unknown>
  if (typeof body.model !== "string" || !body.model) throw new TypeError("model is required.")
  const model = body.model
  const meta = knownModelMeta(model)
  if (!meta) throw new WebGLLMError("model-not-supported", `${model} isn't a model webgllm runs (see models.list()).`)
  if (typeof body.prompt !== "string") throw new TypeError("prompt must be a string.")
  // (The reply is sampled from the logits after the prompt's last token.)
  if (!body.prompt) throw new TypeError("prompt must not be empty.")
  for (const key of ["n", "best_of"]) {
    const count = numberField(body, key, { min: 1, integer: true })
    if (count !== undefined && count > 1) throw unsupported(`${key} > 1 isn't supported: one choice per request.`)
  }
  if (body.suffix !== undefined && body.suffix !== null) throw unsupported("suffix isn't supported.")
  if (body.logprobs !== undefined && body.logprobs !== null && typeof body.logprobs !== "boolean") throw new TypeError("logprobs must be a boolean.")
  const logprobs = body.logprobs === true
  const topLogprobs = numberField(body, "top_logprobs", { min: 0, max: 20, integer: true })
  if (topLogprobs !== undefined && !logprobs) throw new TypeError("top_logprobs needs logprobs: true.")
  const logitBias = logitBiasOf(body.logit_bias)
  const maxTokens = numberField(body, "max_tokens", { min: 0, integer: true })
  const seed = numberField(body, "seed", { integer: true })
  const stop = typeof body.stop === "string" ? [body.stop] : body.stop
  if (stop !== undefined && stop !== null && (!Array.isArray(stop) || stop.some((s) => typeof s !== "string"))) {
    throw new TypeError("stop must be a string or an array of strings.")
  }
  const stops = (stop ?? []).filter(Boolean) as Array<string>
  if (body.echo !== undefined && body.echo !== null && typeof body.echo !== "boolean") throw new TypeError("echo must be a boolean.")
  if (body.cache_prompt !== undefined && body.cache_prompt !== null && typeof body.cache_prompt !== "boolean") {
    throw new TypeError("cache_prompt must be a boolean.")
  }
  return {
    model,
    stream: body.stream === true,
    includeUsage: (body.stream_options as { include_usage?: boolean } | undefined)?.include_usage === true,
    logprobs,
    echo: body.echo === true ? body.prompt : undefined,
    generate: {
      chat: [],
      tools: [],
      prompt: body.prompt,
      sampling: samplingFor(body, meta, undefined),
      ...(maxTokens !== undefined && { maxTokens }),
      ...(stops.length && { stop: stops }),
      ...(seed !== undefined && { seed }),
      ...(body.cache_prompt === false && { cachePrompt: false }),
      ...(logprobs && { logprobs, ...(topLogprobs !== undefined && { topLogprobs }) }),
      ...(logitBias && { logitBias })
    }
  }
}

/** A Completion: a whole one (with `usage`), or one chunk of a stream. */
export function textCompletion(
  meta: { id: string; created: number; model: string },
  text: string,
  finishReason: "stop" | "length" | null,
  logprobs: Array<TokenLogprob> | undefined,
  stats?: RunTimings
): Completion {
  return {
    id: meta.id,
    object: "text_completion",
    created: meta.created,
    model: meta.model,
    choices: [{ index: 0, text, finish_reason: finishReason, logprobs: logprobs ? { content: logprobs, refusal: null } : null }],
    ...(stats && { usage: usageOf(stats), timings: timingsOf(stats) })
  }
}
