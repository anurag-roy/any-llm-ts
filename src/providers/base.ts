import type { JsonObject } from "../types.js";
import {
  AnyLLMError,
  UnsupportedOperationError,
  UnsupportedParameterError,
  normalizeProviderError,
} from "../errors.js";
import type {
  ChatCompletion,
  ChatCompletionChunk,
  Batch,
  BatchResult,
  CompletionOperationOptions,
  CompletionParams,
  CreateBatchParams,
  DownloadFileParams,
  EmbeddingParams,
  EmbeddingResponse,
  FileDeleted,
  FileDownload,
  FileMetadata,
  FilePage,
  FileResourceParams,
  ImageEditParams,
  ImageGenerationParams,
  ImageGenerationResponse,
  ListBatchesParams,
  ListFilesParams,
  Model,
  MessageResponse,
  MessageStreamEvent,
  MessagesParams,
  ModerationParams,
  ModerationResponse,
  ProviderMetadata,
  ProviderOptions,
  ReasoningEffort,
  RerankParams,
  RerankResponse,
  ResponsesParams,
  Response,
  ResponseStreamEvent,
  SpeechParams,
  Transcription,
  TranscriptionParams,
  UploadFileParams,
  VideoGenerationParams,
  VideoJob,
} from "../types.js";
import { downloadVideoUrl } from "../video.js";
import {
  completionStreamToMessageEvents,
  completionToMessageResponse,
  messagesToCompletionParams,
  normalizeMessagesContainer,
} from "../messages-compat.js";
import { includeWhen, isNumber, mapAsyncIterableErrors } from "../utils.js";

const deepSeekV4Model = /\bdeepseek-v4(?!\d)/iu;

function deepSeekV4Effort(effort: ReasoningEffort): ReasoningEffort {
  switch (effort) {
    case "medium":
    case "xhigh":
      return "high";
    case "minimal":
      return "low";
    default:
      return effort;
  }
}

interface OwnedProviderResource {
  destroy?(): void;
  close?(): Promise<void> | void;
}

export abstract class BaseProvider {
  abstract readonly metadata: ProviderMetadata;
  /** Whether a Messages `outputFormat` type can be streamed by this provider. */
  readonly supportsMessagesStructuredOutputStreaming: boolean = false;
  /** Whether the Messages API accepts Anthropic's `inferenceGeo`; other providers reject it. */
  readonly supportsMessagesInferenceGeo: boolean = false;
  /** Whether the Messages bridge should pass `cacheControl` breakpoints in `extraContent`. */
  protected readonly readsCacheControlSideChannel: boolean = false;
  protected readonly unifiedExceptions: boolean;

  constructor(options: ProviderOptions = {}) {
    this.unifiedExceptions = options.unifiedExceptions !== false;
  }

  private readonly ownedResources = new Map<OwnedProviderResource, () => Promise<void> | void>();
  private closing: Promise<void> | undefined;

  protected ownResource(
    resource: OwnedProviderResource,
    cleanup: () => Promise<void> | void,
  ): void {
    this.ownedResources.set(resource, cleanup);
  }

  /** Close only resources owned by this provider, once, even if one cleanup fails. */
  close(): Promise<void> {
    this.closing ??= Promise.resolve().then(async () => {
      let failure: unknown;
      let failed = false;
      for (const cleanup of this.ownedResources.values()) {
        try {
          await cleanup();
        } catch (error) {
          if (!failed) failure = error;
          failed = true;
        }
      }
      this.ownedResources.clear();
      if (failed) throw failure;
    });
    return this.closing;
  }

  [Symbol.asyncDispose](): Promise<void> {
    return this.close();
  }

  abstract completion(
    params: CompletionParams,
    options?: CompletionOperationOptions,
  ): Promise<AsyncIterable<ChatCompletionChunk> | ChatCompletion>;

  responses(_params: ResponsesParams): Promise<AsyncIterable<ResponseStreamEvent> | Response> {
    return Promise.reject(new UnsupportedOperationError("the Responses API", this.metadata.name));
  }

  embedding(_params: EmbeddingParams): Promise<EmbeddingResponse> {
    return Promise.reject(new UnsupportedOperationError("embeddings", this.metadata.name));
  }

  listModels(_providerOptions?: JsonObject): Promise<Model[]> {
    return Promise.reject(new UnsupportedOperationError("model listing", this.metadata.name));
  }

  imageGeneration(_params: ImageGenerationParams): Promise<ImageGenerationResponse> {
    return Promise.reject(new UnsupportedOperationError("image generation", this.metadata.name));
  }

  imageEdit(_params: ImageEditParams): Promise<ImageGenerationResponse> {
    return Promise.reject(new UnsupportedOperationError("image edit", this.metadata.name));
  }

  transcription(_params: TranscriptionParams): Promise<Transcription> {
    return Promise.reject(new UnsupportedOperationError("audio transcription", this.metadata.name));
  }

  speech(_params: SpeechParams): Promise<Uint8Array> {
    return Promise.reject(new UnsupportedOperationError("text-to-speech", this.metadata.name));
  }

  moderation(_params: ModerationParams): Promise<ModerationResponse> {
    return Promise.reject(new UnsupportedOperationError("moderation", this.metadata.name));
  }

  createBatch(_params: CreateBatchParams): Promise<Batch> {
    return Promise.reject(new UnsupportedOperationError("batch completions", this.metadata.name));
  }

  retrieveBatch(_batchId: string, _providerOptions?: JsonObject): Promise<Batch> {
    return Promise.reject(new UnsupportedOperationError("batch completions", this.metadata.name));
  }

  cancelBatch(_batchId: string, _providerOptions?: JsonObject): Promise<Batch> {
    return Promise.reject(new UnsupportedOperationError("batch completions", this.metadata.name));
  }

  listBatches(_params: ListBatchesParams = {}): Promise<Batch[]> {
    return Promise.reject(new UnsupportedOperationError("batch completions", this.metadata.name));
  }

  retrieveBatchResults(_batchId: string, _providerOptions?: JsonObject): Promise<BatchResult> {
    return Promise.reject(new UnsupportedOperationError("batch completions", this.metadata.name));
  }

  rerank(_params: RerankParams): Promise<RerankResponse> {
    return Promise.reject(new UnsupportedOperationError("reranking", this.metadata.name));
  }

  uploadFile(_params: UploadFileParams): Promise<FileMetadata> {
    return Promise.reject(new UnsupportedOperationError("file uploads", this.metadata.name));
  }

  listFiles(_params: ListFilesParams = {}): Promise<FilePage> {
    return Promise.reject(new UnsupportedOperationError("file listing", this.metadata.name));
  }

  retrieveFile(_params: FileResourceParams): Promise<FileMetadata> {
    return Promise.reject(new UnsupportedOperationError("file retrieval", this.metadata.name));
  }

  deleteFile(_params: FileResourceParams): Promise<FileDeleted> {
    return Promise.reject(new UnsupportedOperationError("file deletion", this.metadata.name));
  }

  downloadFile(_params: DownloadFileParams): Promise<FileDownload> {
    return Promise.reject(new UnsupportedOperationError("file downloads", this.metadata.name));
  }

  videoGeneration(_params: VideoGenerationParams): Promise<VideoJob> {
    return Promise.reject(new UnsupportedOperationError("video generation", this.metadata.name));
  }

  retrieveVideo(
    _videoId: string,
    _providerOptions?: JsonObject,
    _signal?: AbortSignal,
  ): Promise<VideoJob> {
    return Promise.reject(new UnsupportedOperationError("video generation", this.metadata.name));
  }

  completeVideoJob(_payload: JsonObject, _model?: string): VideoJob {
    throw new UnsupportedOperationError("video job webhooks", this.metadata.name);
  }

  downloadVideo(url: string, providerOptions: JsonObject = {}): Promise<Uint8Array> {
    return this.execute(async () => {
      const timeout = providerOptions.timeout;
      if (!isNumber(timeout)) return downloadVideoUrl(url);
      return downloadVideoUrl(url, { signal: AbortSignal.timeout(timeout * 1_000) });
    });
  }

  /**
   * Whether `messages()` for this model talks to a real Anthropic Messages
   * endpoint instead of the Completions compatibility bridge.
   */
  servesMessagesNatively(_model: string): boolean {
    return this.metadata.messagesNative;
  }

  /**
   * Whether a chat completion for `model` may carry `responseFormat`.
   *
   * When this is false, a request with one raises `UnsupportedParameterError`
   * before it reaches the provider, so a caller can leave the parameter out.
   */
  supportsCompletionResponseFormat(_model: string): boolean {
    return this.metadata.supportsCompletionResponseFormat;
  }

  /**
   * The level `model` accepts in place of `reasoningEffort`.
   *
   * Hosts serving DeepSeek V4 or V4.1 render it with a chat template that
   * lacks some levels, so they are mapped by model name rather than per provider.
   */
  reasoningEffortForModel(
    reasoningEffort: ReasoningEffort | undefined,
    model: string,
  ): ReasoningEffort | undefined {
    if (reasoningEffort !== undefined && deepSeekV4Model.test(model)) {
      return deepSeekV4Effort(reasoningEffort);
    }
    return reasoningEffort;
  }

  async messages(
    params: MessagesParams,
    options?: CompletionOperationOptions,
  ): Promise<AsyncIterable<MessageStreamEvent> | MessageResponse> {
    if (params.container !== undefined) {
      normalizeMessagesContainer(params.container);
      throw new UnsupportedOperationError("Messages container continuity", this.metadata.name);
    }
    if (params.safeguards !== undefined)
      throw new UnsupportedOperationError("Messages safeguards", this.metadata.name);
    if (params.contextManagement !== undefined || (params.betas?.length ?? 0) > 0) {
      throw new UnsupportedOperationError(
        "Messages context management and beta features",
        this.metadata.name,
      );
    }
    try {
      const completionParams = messagesToCompletionParams(params, {
        cacheBreakpoints: this.readsCacheControlSideChannel,
      });
      const reasoningEffort = this.reasoningEffortForModel(
        completionParams.reasoningEffort,
        completionParams.model,
      );
      const result = await this.completion(
        {
          ...completionParams,
          ...includeWhen(reasoningEffort !== undefined, { reasoningEffort }),
        },
        options,
      );
      return Symbol.asyncIterator in result
        ? completionStreamToMessageEvents(result)
        : completionToMessageResponse(result);
    } catch (error) {
      if (
        error instanceof UnsupportedParameterError &&
        error.parameterName === "parallelToolCalls" &&
        params.toolChoice?.disableParallelToolUse === true
      ) {
        throw new UnsupportedParameterError(
          "toolChoice.disableParallelToolUse",
          this.metadata.name,
        );
      }
      throw error;
    }
  }

  protected async execute<T>(
    operation: () => Promise<T>,
    conversion: { fileOperation?: boolean } = {},
  ): Promise<T> {
    try {
      return await operation();
    } catch (error) {
      if (!this.unifiedExceptions && !(error instanceof AnyLLMError)) throw error;
      throw normalizeProviderError(error, this.metadata.name, conversion);
    }
  }

  protected protectStream<T>(
    stream: AsyncIterable<T>,
    conversion: { fileOperation?: boolean } = {},
  ): AsyncIterable<T> {
    return mapAsyncIterableErrors(stream, this.metadata.name, {
      ...conversion,
      unifiedExceptions: this.unifiedExceptions,
    });
  }
}
