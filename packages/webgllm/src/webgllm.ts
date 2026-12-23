/**
 * WebGLLM: the public API. OpenAI's Chat Completions and Models on models
 * running in the page, each in a Web Worker on WebGL 2.
 */
import { Images } from "./images.js"
import { isImageModel } from "./image-models.js"
import {
  buildCompletion,
  callableTools,
  createChunkWriter,
  createReplyReader,
  planCompletion,
  finishReasonOf,
  planRepairs,
  planTextCompletion,
  randomId,
  repairRequest,
  textCompletion,
  timingsOf,
  usageOf
} from "./chat-completions.js"
import type { CompletionPlan, ReplyDelta } from "./chat-completions.js"
import type { ParsedToolCall } from "./tool-calls.js"
import type { FinishReason, RunTimings, TokenLogprob } from "./protocol.js"
import { defaultWorker, hasWebGl2 } from "./client.js"
import type { OnToken } from "./client.js"
import { abortable, abortError, OUTPUT_SO_FAR_LIMIT, throwIfAborted, WebGLLMError, withOutputSoFar } from "./errors.js"
import { browserStorage, fileKey, storedModelFiles } from "./model-files.js"
import type { ModelStorage } from "./model-files.js"
import { defaultMemoryBudget } from "./model-memory.js"
import { knownModelMeta, knownModels, modelMeta, rememberModel } from "./model-meta.js"
import type { WebGlModelId } from "./model-meta.js"
import { isModelId, resolveModel } from "./resolve-model.js"
import type {
  ChatCompletion,
  ChatCompletionChunk,
  ChatCompletionCreateParams,
  ChatCompletionCreateParamsNonStreaming,
  ChatCompletionCreateParamsStreaming,
  Completion,
  CompletionCreateParams,
  CompletionCreateParamsNonStreaming,
  CompletionCreateParamsStreaming,
  LoadProgress,
  ModelInfo,
  WebGLLMEventMap
} from "./openai.js"
import { ModelPool } from "./pool.js"
import type { LogLevel } from "./pool.js"

export type { LogLevel }

export type WebGLLMOptions = {
  /** Every load's progress, however it started (loadModel, a completion, downloadModel). */
  onProgress?: (progress: LoadProgress) => void
  /** The context a completion loads a model for: the model's own when left out. */
  contextLength?: number
  /** Bytes all loaded models may take together: picked from the device when left out. */
  memoryBudget?: number
  /**
   * Bytes of prompt prefixes each loaded model keeps saved (128 MiB when
   * left out; 0 keeps none). A chat completion's system prompt and tools
   * are saved once read, so a later request starting with them reads only
   * the rest, even after requests with other system prompts. Least
   * recently used prefixes go first. The bytes count toward the model's
   * memory (see `memoryBudget`).
   */
  promptCacheBytes?: number
  /**
   * Bytes of those prefixes each model keeps on disk, in the Origin Private
   * File System (512 MiB when left out; 0 keeps none, and deletes those
   * there). A page loaded again reads a system prompt it read before from
   * there instead of from scratch. Only files made for the same weights,
   * webgllm's kernels and this GPU are used. Deleting the model
   * (`models.delete`) deletes them too.
   */
  promptCacheDiskBytes?: number
  /** Which worker and engine messages reach the console ("warn" by default). */
  logLevel?: LogLevel
  /**
   * "auto" (the default): models run on WebGPU where the browser has it, on
   * WebGL 2 elsewhere. false: on WebGL 2 even where there's WebGPU. Read
   * when a model's worker starts: set it in the constructor.
   */
  webgpu?: "auto" | false
  /**
   * A Web Worker of your own to run models in, in place of the ones webgllm
   * starts: one running `WebGLLMWorkerHandler`. It holds one model, so
   * loading another replaces the one there (whatever `keepLoaded` says), and
   * unloading frees the model and leaves the worker running.
   */
  worker?: Worker
  /**
   * Called each time a model's worker claims memory, with the bytes the
   * model will hold in all (replacing its previous claim). The worker
   * allocates only after the returned promise resolves, so the host can
   * make room elsewhere first. Rejecting fails the load (or the cache
   * growth) as a refused claim does. `signal` aborts when the model is
   * unloaded or the claimant goes away; stop waiting then.
   * The model's memory is free again at its "unload" event.
   */
  onMemoryClaim?: (claim: { model: string; bytes: number; signal: AbortSignal }) => Promise<void> | void
}

export type LoadModelOptions = {
  /**
   * Most tokens a chat may hold, prompt and reply together: the instance's
   * `contextLength`, else the model's own, when left out (never more than
   * the model's own). Loaded for another value, the model loads again.
   */
  contextLength?: number
  /** Never unloaded to make room for another model past the memory budget. */
  keepLoaded?: boolean
  onProgress?: (progress: LoadProgress) => void
  /** Aborting stops the load (unless another call is waiting for it too). */
  signal?: AbortSignal
}

export type DownloadModelOptions = {
  onProgress?: (progress: LoadProgress) => void
  /** Aborting stops the download; what came is kept, and the next one resumes. */
  signal?: AbortSignal
}

export type RequestOptions = {
  /** Set false to wait for the sampler before running the next token. Prompt lookup is independent. */
  pipeline?: boolean
  /** Target average writing rate (at least 1 token/s). Unlimited by default. */
  targetTokensPerSecond?: number
  /** Aborting rejects with an AbortError and stops the generation. */
  signal?: AbortSignal
  /** The model's load progress, when this call loads it. */
  onProgress?: (progress: LoadProgress) => void
}

function configureDecode(generate: CompletionPlan["generate"], { pipeline, targetTokensPerSecond }: RequestOptions) {
  if (pipeline !== undefined) {
    if (typeof pipeline !== "boolean") throw new TypeError("pipeline must be a boolean.")
    generate.pipeline = pipeline
  }
  if (targetTokensPerSecond !== undefined) {
    if (!Number.isFinite(targetTokensPerSecond) || targetTokensPerSecond < 1)
      throw new RangeError("targetTokensPerSecond must be a finite number of at least 1.")
    generate.targetTokensPerSecond = targetTokensPerSecond
  }
}

const LEVELS: Record<LogLevel, number> = { debug: 0, info: 1, warn: 2, error: 3, silent: 4 }

/**
 * `model` resolved (the catalog's meta, or one built from the Hub) so its
 * meta can be read synchronously from here on.
 */
async function resolved(model: unknown, signal?: AbortSignal): Promise<string> {
  throwIfAborted(signal)
  if (typeof model === "string" && knownModelMeta(model)) return model
  if (typeof model !== "string") {
    throw new WebGLLMError("model-not-supported", `${String(model)} isn't a model webgllm runs (see models.list()).`)
  }
  return (await resolveModel(model, signal)).name
}

const notSupported = (model: unknown) =>
  new WebGLLMError("model-not-supported", `${String(model)} isn't a model webgllm runs (see models.list()).`)

/** What the tests swap (storage, the workers webgllm starts, the support check); not exported from the package. */
export const internals = {
  storage: browserStorage as ModelStorage,
  createWorker: defaultWorker as () => Worker,
  hasWebGl2
}

export class WebGLLM {
  /** Whether this browser can run the engine (WebGL 2 with float render targets, in a worker). */
  static isSupported(): boolean {
    return internals.hasWebGl2()
  }

  /**
   * Where requests go, as an OpenAI client reports it: in this page, not over
   * the network. With `chat.completions.create`, it's what an OpenAI client
   * offers that TanStack AI's Chat Completions adapters use for streaming and
   * structured output; it isn't a whole OpenAI client (no `withOptions`, so no
   * `wrapFetch`), and its type isn't theirs.
   */
  readonly baseURL = "webgllm:"
  readonly chat: { readonly completions: Completions }
  /** OpenAI's Completions: a raw prompt, with no chat template. */
  readonly completions: TextCompletions
  readonly models: Models
  /** Image generation: `images.generate({ prompt })` (Tessera-small: 16 × 16 pixel art). */
  readonly images: Images
  private readonly pool: ModelPool
  /** Listeners by event type (typed at addEventListener and dispatch). */
  private readonly listeners = new Map<keyof WebGLLMEventMap, Set<(event: unknown) => void>>()
  private readonly storage: ModelStorage
  private checked = false
  /** The last forwardTokensAndSample or resetChat, once it has ended (see inOrder). */
  private tokenCalls: Promise<void> = Promise.resolve()

  constructor(private readonly options: WebGLLMOptions = {}) {
    const level = LEVELS[options.logLevel ?? "warn"]
    const cacheBytes = options.promptCacheBytes
    const diskBytes = options.promptCacheDiskBytes
    for (const [name, bytes] of [["promptCacheBytes", cacheBytes], ["promptCacheDiskBytes", diskBytes]] as const)
      if (bytes !== undefined && (typeof bytes !== "number" || !Number.isFinite(bytes) || bytes < 0))
        throw new TypeError(`${name} must be a nonnegative number.`)
    if (options.webgpu !== undefined && options.webgpu !== "auto" && options.webgpu !== false)
      throw new TypeError(`webgpu must be "auto" or false.`)
    this.storage = internals.storage
    this.pool = new ModelPool({
      createWorker: internals.createWorker,
      ...(options.worker && { worker: options.worker }),
      memoryBudget: () => options.memoryBudget ?? defaultMemoryBudget(),
      ...(options.webgpu !== undefined && { webgpu: options.webgpu }),
      storage: this.storage,
      onProgress: (progress) => {
        options.onProgress?.(progress)
        this.dispatch("progress", progress)
      },
      onModelEvent: ({ type, ...event }) => this.dispatch(type, event as never),
      ...(options.onMemoryClaim && { onMemoryClaim: options.onMemoryClaim }),
      log: (at, text) => {
        if (LEVELS[at] < level) return
        if (at === "error") console.error(text)
        else if (at === "warn") console.warn(text)
        else console.info(text)
      }
    })
    this.chat = {
      completions: new Completions({
        checkSupport: () => this.checkSupport(),
        contextLength: options.contextLength,
        ...(cacheBytes !== undefined && { promptCacheBytes: cacheBytes }),
        ...(diskBytes !== undefined && { promptCacheDiskBytes: diskBytes })
      }, this.pool)
    }
    this.completions = new TextCompletions({ checkSupport: () => this.checkSupport(), contextLength: options.contextLength }, this.pool)
    this.models = new Models(this, this.pool, this.storage)
    this.images = new Images({
      createWorker: internals.createWorker,
      ...(options.worker && { worker: options.worker }),
      ...(options.webgpu !== undefined && { webgpu: options.webgpu }),
      checkSupport: () => this.checkSupport(),
      onProgress: (progress) => {
        options.onProgress?.(progress)
        this.dispatch("progress", progress)
      },
      dispatch: (type, event) => this.dispatch(type, event),
      // Its memory shares the text models' budget and the host's onMemoryClaim.
      claim: (model, bytes, unload, keepLoaded, signal) => this.pool.claimExternal(model, bytes, unload, keepLoaded, signal),
      setKeepLoaded: (model, keep) => this.pool.setExternalKeepLoaded(model, keep),
      touch: (model) => this.pool.touchExternal(model),
      release: (model) => this.pool.releaseExternal(model)
    })
  }

  /**
   * Listens for load progress ("progress") and models' lifecycle:
   * "loadstart", "load" (ready), "error" and "unload", whatever started
   * them: loadModel, a completion loading on demand, or room made for
   * another model.
   */
  addEventListener<K extends keyof WebGLLMEventMap>(type: K, listener: (event: WebGLLMEventMap[K]) => void): void {
    let set = this.listeners.get(type)
    if (!set) this.listeners.set(type, (set = new Set()))
    set.add(listener as (event: unknown) => void)
  }

  removeEventListener<K extends keyof WebGLLMEventMap>(type: K, listener: (event: WebGLLMEventMap[K]) => void): void {
    this.listeners.get(type)?.delete(listener as (event: unknown) => void)
  }

  private dispatch<K extends keyof WebGLLMEventMap>(type: K, event: WebGLLMEventMap[K]) {
    // A throwing listener mustn't break the engine's bookkeeping.
    for (const listener of this.listeners.get(type) ?? []) {
      try {
        listener(event)
      } catch (error) {
        console.error(error)
      }
    }
  }

  /**
   * Loads `model` (downloading it the first time) for chats of up to
   * `contextLength` tokens. Other models stay loaded while they fit the
   * memory budget; past it, the least recently used go (not ones kept loaded).
   * In a worker of your own (`worker`), it replaces the model loaded there.
   */
  async loadModel(model: WebGlModelId, options: LoadModelOptions = {}): Promise<void> {
    throwIfAborted(options.signal)
    if (isImageModel(model)) {
      await this.images.load(model, {
        ...(options.onProgress && { onProgress: options.onProgress }),
        ...(options.signal && { signal: options.signal }),
        ...(options.keepLoaded !== undefined && { keepLoaded: options.keepLoaded })
      })
      return
    }
    // Before resolving: an unload asked for meanwhile stops this load.
    const since = typeof model === "string" ? this.pool.unloadMark(model) : 0
    // (Without a wait for a known model: its load starts in this call.)
    const id = typeof model === "string" && knownModelMeta(model) ? model : await resolved(model, options.signal)
    this.checkSupport()
    await this.pool.load(id, {
      since,
      contextLength: options.contextLength ?? this.options.contextLength,
      ...(options.keepLoaded !== undefined && { keepLoaded: options.keepLoaded }),
      ...(options.onProgress && { onProgress: options.onProgress }),
      ...(options.signal && { signal: options.signal })
    })
  }

  /**
   * Unloads `model`, or every model, freeing its memory; its running
   * generation fails. webgllm's own worker for the model is ended, which
   * frees it all at once, and a new one waits 30 s for the next load. A
   * worker of your own (`worker`) frees the model and stays running: Safari
   * keeps a freed model's memory until the worker's garbage collector runs,
   * so it makes garbage first (about 0.5 s on an iPhone), which frees it in
   * most runs but not all (end your worker for certain). Resolves, after
   * the model's "unload" event, once the worker has freed it.
   */
  async unloadModel(model?: WebGlModelId): Promise<void> {
    if (model === undefined) await Promise.all([this.pool.unload(), this.images.unload()])
    else if (isImageModel(model)) await this.images.unload(model)
    else await this.pool.unload(model)
  }

  /**
   * WebLLM's forwardTokensAndSample: reads `inputIds` into the model's cache,
   * after what it holds, and returns the next token, sampled with the model
   * card's settings (from its logit processor's logits, if the worker's
   * handler has one for it). The token isn't read in: pass it in next.
   * `isPrefill` is accepted for WebLLM's signature and not used. `modelId`
   * is needed only when more than one model is loaded; one that isn't loaded
   * is loaded first.
   */
  async forwardTokensAndSample(inputIds: Array<number>, isPrefill: boolean, modelId?: WebGlModelId): Promise<number> {
    void isPrefill
    if (!Array.isArray(inputIds) || !inputIds.every((t) => Number.isInteger(t) && t >= 0)) throw new TypeError("inputIds must be an array of token ids.")
    // Before it waits for anything: an unload asked for meanwhile stops it.
    const asked = typeof modelId === "string" ? this.pool.unloadMark(modelId) : undefined
    return this.inOrder(async () => {
      const model = await this.modelFor(modelId)
      const since = asked ?? this.pool.unloadMark(model)
      if (!this.pool.isLoaded(model)) this.checkSupport()
      // In a worker of the caller's (one model): its turn, as a completion's, from its load on.
      const end = await this.pool.turn()
      try {
        return await this.pool.forward(model, inputIds, modelMeta(model).sampling ?? {}, { contextLength: this.options.contextLength, since })
      } finally {
        end()
      }
    })
  }

  /**
   * Token forwards and resets run in the order they were called, each after
   * the one before has ended: a reset called after a forward (still loading
   * its model, say) resets what that forward read, not what was there before.
   */
  private inOrder<T>(task: () => Promise<T>): Promise<T> {
    const result = this.tokenCalls.then(task)
    this.tokenCalls = result.then(
      () => undefined,
      () => undefined
    )
    return result
  }

  /**
   * WebLLM's resetChat: the model forgets what its cache holds (the next
   * forwardTokensAndSample starts a new sequence), and its logit processor
   * resets. `keepStats` is accepted for WebLLM's signature and not used.
   */
  async resetChat(keepStats?: boolean, modelId?: WebGlModelId): Promise<void> {
    void keepStats
    await this.inOrder(async () => this.pool.reset(await this.modelFor(modelId)))
  }

  /** `modelId` resolved, or the one model loaded when it's left out. */
  private async modelFor(modelId: WebGlModelId | undefined): Promise<string> {
    if (modelId !== undefined) return resolved(modelId)
    const loaded = this.pool.loadedModels()
    if (loaded.length === 1) return loaded[0]!
    throw new WebGLLMError("model-not-loaded", loaded.length ? "More than one model is loaded: say which with modelId." : "No model is loaded: load one, or say which with modelId.")
  }

  /**
   * Downloads `model`'s files to the browser's storage, without loading it:
   * what it loads for text. A model that reads images downloads its vision
   * encoder with the first request that has an image (so images need the
   * network once).
   */
  async downloadModel(model: WebGlModelId, options: DownloadModelOptions = {}): Promise<void> {
    await this.pool.download(await resolved(model, options.signal), options)
  }

  /** The page can't run the engine: say so before a worker fails at it. */
  private checkSupport() {
    if (this.checked) return
    if (!internals.hasWebGl2()) {
      throw new WebGLLMError("webgl2-unavailable", "This browser can't run webgllm: it needs WebGL 2 with float render targets in a worker.")
    }
    this.checked = true
  }
}

/** What completions need of their WebGLLM. */
type CompletionContext = {
  checkSupport: () => void
  /** The context completions load models for (undefined: the model's own). */
  contextLength: number | undefined
  /** See WebGLLMOptions.promptCacheBytes. */
  promptCacheBytes?: number
  /** See WebGLLMOptions.promptCacheDiskBytes. */
  promptCacheDiskBytes?: number
}

class Completions {
  constructor(
    private readonly llm: CompletionContext,
    private readonly pool: ModelPool
  ) {}

  /**
   * A chat completion, as OpenAI's `chat.completions.create`: a whole
   * completion, or with `stream: true` its chunks. Loads `body.model`
   * first if it isn't loaded.
   */
  create(body: ChatCompletionCreateParamsStreaming, options?: RequestOptions): Promise<AsyncIterable<ChatCompletionChunk>>
  create(body: ChatCompletionCreateParamsNonStreaming, options?: RequestOptions): Promise<ChatCompletion>
  create(body: ChatCompletionCreateParams, options?: RequestOptions): Promise<ChatCompletion | AsyncIterable<ChatCompletionChunk>>
  async create(body: ChatCompletionCreateParams, options: RequestOptions = {}): Promise<ChatCompletion | AsyncIterable<ChatCompletionChunk>> {
    // Any Hugging Face model: resolved before the request is checked against it.
    const { signal, onProgress } = options
    throwIfAborted(signal)
    const named = body && typeof body === "object" && typeof body.model === "string" && body.model ? body.model : undefined
    // Before resolving: an unload asked for meanwhile stops this call.
    const since = named === undefined ? undefined : this.pool.unloadMark(named)
    if (named !== undefined && !knownModelMeta(named)) await resolveModel(named, signal)
    const plan = planCompletion(body)
    configureDecode(plan.generate, options)
    if (this.llm.promptCacheBytes !== undefined) plan.generate.promptCacheBytes = this.llm.promptCacheBytes
    if (this.llm.promptCacheDiskBytes !== undefined) plan.generate.promptCacheDiskBytes = this.llm.promptCacheDiskBytes
    if (!this.pool.isLoaded(plan.model)) this.llm.checkSupport()
    // In a worker of the caller's (one model): its turn, from this load to its last token.
    const end = await this.pool.turn(signal)
    try {
      // Loaded before the call resolves, so load failures reject it.
      await this.pool.ensureLoaded(plan.model, this.llm.contextLength, onProgress, signal, since)
      const meta = { id: randomId("chatcmpl-"), created: Math.floor(Date.now() / 1000), model: plan.model }
      if (plan.stream) return this.stream(plan, meta, options, end)
      return await this.complete(plan, meta, options).finally(end)
    } catch (error) {
      end()
      throw error
    }
  }

  private async complete(plan: CompletionPlan, meta: { id: string; created: number; model: string }, options: RequestOptions): Promise<ChatCompletion> {
    const reader = readerFor(plan)
    const deltas: Array<ReplyDelta> = []
    const logprobs: Array<TokenLogprob> = []
    let written = ""
    const end = await abortable(
      this.pool.generate(plan.model, plan.generate, {
        contextLength: this.llm.contextLength,
        onToken: (text, scored, special) => {
          written = keepTail(written + text)
          if (scored) logprobs.push(...scored)
          for (const d of reader.push(text, special)) if (!("tool_call" in d)) deltas.push(d)
        },
        ...(options.onProgress && { onProgress: options.onProgress }),
        ...(options.signal && { signal: options.signal })
      }),
      options.signal
    ).catch((error: unknown) => {
      throw withOutputSoFar(error, written)
    })
    if (end.logprobs) logprobs.push(...end.logprobs)
    const last = reader.finish(end)
    for (const d of last.deltas) deltas.push(d)
    const settled = await this.settleToolCalls(plan, last, options.signal)
    for (const d of settled.deltas) deltas.push(d)
    const toolCalls = reader.toolCalls(settled.calls)
    return buildCompletion(meta, deltas, toolCalls, finishReasonOf(settled.calls, settled.finishReason), end.stats, settled.repairs, plan.logprobs ? logprobs : undefined)
  }

  /**
   * Checks an automatic reply's tool calls and generates bad ones again,
   * each held to its tools (see planRepairs). A repair takes a call's place
   * only once it's checked valid; one cut off by the token limit stays cut
   * off (its `partial` arguments, and "length" for the reply), as any reply
   * cut off in a call does. Unrepaired malformed markup is shown as the text
   * it is.
   */
  private async settleToolCalls(
    plan: CompletionPlan,
    last: { calls: Array<ParsedToolCall>; malformed?: string; malformedText?: string; finishReason: FinishReason },
    signal: AbortSignal | undefined
  ): Promise<{ calls: Array<ParsedToolCall>; deltas: Array<ReplyDelta>; repairs: Array<RunTimings>; finishReason: FinishReason }> {
    let calls = [...last.calls]
    const repairs: Array<RunTimings> = []
    let finishReason = last.finishReason
    let malformed = last.malformed
    if (plan.parseTools && plan.repairToolCalls) {
      for (const repair of await planRepairs(calls, malformed, plan.generate.tools, last.finishReason, plan.generate.toolChoice)) {
        throwIfAborted(signal)
        // The call is read from the repair's reply as any reply's is; its text and thinking aren't shown.
        const reader = createReplyReader({ format: modelMeta(plan.model).toolFormat ?? "lfm3", parseTools: true, parallelToolCalls: false, tools: plan.generate.tools })
        let written = ""
        const end = await abortable(
          this.pool.generate(plan.model, repairRequest(plan, repair), {
            contextLength: this.llm.contextLength,
            onToken: (text, _scored, special) => {
              written = keepTail(written + text)
              reader.push(text, special)
            },
            ...(signal && { signal })
          }),
          signal
        ).catch((error: unknown) => {
          // What the repair had written: it's the generation that failed.
          throw withOutputSoFar(error, written)
        })
        const done = reader.finish(end)
        const [call] = done.calls
        repairs.push(end.stats)
        if (done.finishReason === "length") {
          // Cut off: the call as far as it was written (none written: the call stays), and the reply ends as one cut off.
          // A call to a tool the request can't call doesn't take the call's place, cut off or not.
          if (call && !callableTools(plan.generate.tools, plan.generate.toolChoice).some((t) => t.function.name === call.name)) continue
          if (call) calls[repair.index] = call
          finishReason = "length"
          malformed = undefined
          continue
        }
        if (!call) throw new Error("A tool call couldn't be repaired.")
        // Only a repair that checks out takes the call's place; otherwise the call stays as the model wrote it.
        if ((await planRepairs([call], undefined, plan.generate.tools, done.finishReason, plan.generate.toolChoice)).length > 0) continue
        calls[repair.index] = { name: call.name, args: call.args }
        malformed = undefined
      }
      // A call the request can't make never comes back: one a repair didn't replace (cut off before its call, or failing its check) is dropped.
      const callable = callableTools(plan.generate.tools, plan.generate.toolChoice)
      calls = calls.filter((c) => callable.some((t) => t.function.name === c.name))
    }
    // (Unrepaired, it's shown as content without a thought's tag tokens, as any shown text.)
    return { calls, deltas: malformed !== undefined ? [{ content: last.malformedText ?? malformed }] : [], repairs, finishReason }
  }

  /**
   * The chunks as the worker writes the reply. The generation starts at
   * once; chunks wait for the reader. Leaving the loop early stops it.
   */
  private stream(plan: CompletionPlan, meta: { id: string; created: number; model: string }, options: RequestOptions, end: () => void): AsyncIterable<ChatCompletionChunk> {
    const reader = readerFor(plan, true)
    const writer = createChunkWriter(meta, plan.logprobs)
    return streamChunks<ChatCompletionChunk>(options.signal, end, async (emit, signal) => {
      let written = ""
      const ended = await this.pool.generate(plan.model, plan.generate, {
        contextLength: this.llm.contextLength,
        onToken: (text, scored, special) => {
          written = keepTail(written + text)
          writer.logprobs(scored)
          emit(...reader.push(text, special).map((d) => writer.delta(d)))
        },
        ...(options.onProgress && { onProgress: options.onProgress }),
        signal
      }).catch((error: unknown) => {
        throw withOutputSoFar(error, written)
      })
      writer.logprobs(ended.logprobs)
      const last = reader.finish(ended)
      emit(...last.deltas.map((d) => writer.delta(d)))
      const settled = await this.settleToolCalls(plan, last, signal)
      emit(...settled.deltas.map((d) => writer.delta(d)))
      const toolCalls = reader.toolCalls(settled.calls)
      emit(...reader.unsent(toolCalls).map((call) => writer.delta({ tool_call: call })))
      const timings = timingsOf(ended.stats)
      emit(writer.finish(finishReasonOf(settled.calls, settled.finishReason), plan.includeUsage ? undefined : timings))
      if (plan.includeUsage) emit(writer.usage(usageOf(ended.stats, settled.repairs), timings))
    })
  }
}

/** A reply's text kept for its errors: a little past what they show, so they can tell it was cut (see withOutputSoFar). */
const keepTail = (text: string) => (text.length > OUTPUT_SO_FAR_LIMIT * 2 ? text.slice(-OUTPUT_SO_FAR_LIMIT - 1) : text)

/**
 * The chunks `run` emits, as it emits them. `run` starts at once; chunks
 * wait for the reader. Leaving the loop early, or aborting `signal`, aborts
 * the signal `run` is given. `end` is called when `run` has ended.
 */
function streamChunks<T>(
  signal: AbortSignal | undefined,
  end: () => void,
  run: (emit: (...chunks: Array<T>) => void, signal: AbortSignal) => Promise<void>
): AsyncIterable<T> {
  const stop = new AbortController()
  const chunks: Array<T> = []
  let finished = false
  // Set by return(): reads end, and later messages are dropped.
  let closed = false
  let failure: { error: unknown } | null = null
  let wake: (() => void) | null = null
  const notify = () => {
    wake?.()
    wake = null
  }
  const emit = (...more: Array<T>) => {
    if (!closed) chunks.push(...more)
    notify()
  }
  const onAbort = () => {
    stop.abort(signal?.reason)
    notify()
  }
  if (signal?.aborted) stop.abort(signal.reason)
  else signal?.addEventListener("abort", onAbort, { once: true })
  run(emit, stop.signal)
    .then(
      () => undefined,
      (error: unknown) => {
        failure = { error }
      }
    )
    .finally(() => {
      finished = true
      end()
      signal?.removeEventListener("abort", onAbort)
      notify()
    })

  const read = async (): Promise<IteratorResult<T>> => {
    for (;;) {
      if (closed) return { value: undefined, done: true }
      if (signal?.aborted) throw abortError(signal)
      if (chunks.length) return { value: chunks.shift() as T, done: false }
      if (finished) {
        if (failure) {
          const { error } = failure
          failure = null
          throw error
        }
        return { value: undefined, done: true }
      }
      await new Promise<void>((resolve) => {
        wake = resolve
      })
    }
  }
  // Reads run one at a time, in call order: two waiting at once would
  // share the one wake callback, and one would never wake.
  let reads: Promise<unknown> = Promise.resolve()
  const iterator: AsyncIterator<T> = {
    next() {
      const result = reads.then(read)
      reads = result.catch(() => undefined)
      return result
    },
    async return() {
      // The reader left early: stop the worker too.
      if (!finished) stop.abort(abortError())
      closed = true
      chunks.length = 0
      notify()
      return { value: undefined, done: true }
    }
  }
  return { [Symbol.asyncIterator]: () => iterator }
}

/** OpenAI's Completions, as WebLLM has them: a raw prompt, with no chat template. */
class TextCompletions {
  constructor(
    private readonly llm: CompletionContext,
    private readonly pool: ModelPool
  ) {}

  /**
   * A completion of `body.prompt`, read as it is: a whole Completion, or
   * with `stream: true` its chunks. Loads `body.model` first if it isn't loaded.
   */
  create(body: CompletionCreateParamsStreaming, options?: RequestOptions): Promise<AsyncIterable<Completion>>
  create(body: CompletionCreateParamsNonStreaming, options?: RequestOptions): Promise<Completion>
  create(body: CompletionCreateParams, options?: RequestOptions): Promise<Completion | AsyncIterable<Completion>>
  async create(body: CompletionCreateParams, options: RequestOptions = {}): Promise<Completion | AsyncIterable<Completion>> {
    const { signal, onProgress } = options
    throwIfAborted(signal)
    const named = body && typeof body === "object" && typeof body.model === "string" && body.model ? body.model : undefined
    const since = named === undefined ? undefined : this.pool.unloadMark(named)
    if (named !== undefined && !knownModelMeta(named)) await resolveModel(named, signal)
    const plan = planTextCompletion(body)
    configureDecode(plan.generate, options)
    if (!this.pool.isLoaded(plan.model)) this.llm.checkSupport()
    const end = await this.pool.turn(signal)
    try {
      await this.pool.ensureLoaded(plan.model, this.llm.contextLength, onProgress, signal, since)
      const meta = { id: randomId("cmpl-"), created: Math.floor(Date.now() / 1000), model: plan.model }
      const generate = (onToken: OnToken, stop: AbortSignal | undefined) =>
        this.pool.generate(plan.model, plan.generate, {
          contextLength: this.llm.contextLength,
          onToken,
          ...(onProgress && { onProgress }),
          ...(stop && { signal: stop })
        })
      if (plan.stream) {
        return streamChunks<Completion>(signal, end, async (emit, stop) => {
          const scored: Array<TokenLogprob> = []
          const chunk = (text: string, finish: "stop" | "length" | null = null) =>
            textCompletion(meta, text, finish, plan.logprobs ? scored.splice(0) : undefined)
          if (plan.echo) emit(chunk(plan.echo))
          const ended = await generate((text, logprobs) => {
            if (logprobs) scored.push(...logprobs)
            emit(chunk(text))
          }, stop)
          if (ended.logprobs) scored.push(...ended.logprobs)
          const timings = timingsOf(ended.stats)
          emit({ ...chunk("", ended.finishReason), ...(!plan.includeUsage && { timings }) })
          if (plan.includeUsage) emit({ ...textCompletion(meta, "", null, undefined), choices: [], usage: usageOf(ended.stats), timings })
        })
      }
      let text = plan.echo ?? ""
      const scored: Array<TokenLogprob> = []
      const ended = await abortable(
        generate((piece, logprobs) => {
          text += piece
          if (logprobs) scored.push(...logprobs)
        }, signal),
        signal
      ).finally(end)
      if (ended.logprobs) scored.push(...ended.logprobs)
      return textCompletion(meta, text, ended.finishReason, plan.logprobs ? scored : undefined, ended.stats)
    } catch (error) {
      end()
      throw error
    }
  }
}

/** A plan's reply reader. Streamed, its calls go out as they're written, unless they may be repaired (one may then take another's place). */
const readerFor = (plan: CompletionPlan, stream = false) =>
  createReplyReader({
    format: modelMeta(plan.model).toolFormat ?? "lfm3",
    parseTools: plan.parseTools,
    parallelToolCalls: plan.parallelToolCalls,
    tools: plan.generate.tools,
    streamToolCalls: stream && !plan.repairToolCalls
  })

class Models {
  constructor(
    private readonly llm: WebGLLM,
    private readonly pool: ModelPool,
    private readonly storage: ModelStorage
  ) {}

  /**
   * The catalog's models, and any other Hugging Face model used on this
   * page, with whether each is downloaded and loaded.
   */
  async list(): Promise<Array<ModelInfo>> {
    return Promise.all((await this.allModels()).map((model) => this.info(model)))
  }

  /** The catalog, models used on the page, and downloaded ones (from their stored meta). */
  private async allModels(): Promise<Array<string>> {
    for (const meta of await this.storage.manifests()) if (!knownModelMeta(meta.name)) rememberModel(meta)
    return knownModels()
  }

  /** `model`'s info: any Hugging Face model with a supported architecture, resolved first. */
  async retrieve(model: WebGlModelId): Promise<ModelInfo> {
    return this.info(await resolved(model))
  }

  /**
   * Whether `model` is ready to load without a download: every file it
   * loads (for text; see downloadModel) is in storage, or it's loaded. Reads storage only, with no network
   * request (unlike retrieve, which also asks for sizes and context length).
   */
  async downloaded(model: WebGlModelId): Promise<boolean> {
    if (!isModelId(model)) throw notSupported(model)
    // A model outside the catalog is downloaded only with its stored meta: no Hub request.
    let meta = knownModelMeta(model)
    if (!meta) {
      meta = await this.storage.manifest(model)
      if (!meta) return false
      rememberModel(meta)
    }
    return this.pool.isLoaded(model) || this.storage.downloaded(model)
  }

  /** Removes `model`'s files from storage, unloading it first if it's loaded. */
  async delete(model: WebGlModelId): Promise<void> {
    const id = await resolved(model)
    await this.llm.unloadModel(id)
    // (Nothing writes its files any more once this resolves.)
    await this.pool.cancelDownload(id)
    // Files another model also reads stay: one downloaded or loaded, and one
    // still loading or downloading, which is writing them now.
    const keep = new Set<string>()
    for (const other of await this.allModels()) {
      if (other === id) continue
      if (this.pool.inUse(other) || (await this.storage.downloaded(other))) {
        for (const file of storedModelFiles(modelMeta(other))) keep.add(fileKey(file))
      }
    }
    // A stored meta is a downloaded model, even partly: its files stay.
    for (const meta of await this.storage.manifests()) {
      if (meta.name !== id) for (const file of storedModelFiles(meta)) keep.add(fileKey(file))
    }
    await this.storage.remove(id, keep)
  }

  private async info(model: string): Promise<ModelInfo> {
    const meta = modelMeta(model)
    const loaded = this.pool.isLoaded(model)
    const [contextLength, size, downloaded] = await Promise.all([
      this.storage.contextLength(model),
      this.storage.size(model),
      loaded ? Promise.resolve(true) : this.storage.downloaded(model)
    ])
    const requested = this.pool.requestedContext(model)
    return {
      id: model,
      format: meta.format,
      contextLength,
      size,
      downloaded,
      loaded,
      ...(loaded && {
        loadedContextLength:
          this.pool.loadedContext(model) ??
          (requested === undefined ? contextLength : contextLength ? Math.min(requested, contextLength) : requested)
      }),
      supports: {
        tools: meta.supports.capabilities.includes("tools"),
        thinking: meta.supports.capabilities.includes("thinking"),
        images: meta.supports.input.includes("image")
      }
    }
  }
}
