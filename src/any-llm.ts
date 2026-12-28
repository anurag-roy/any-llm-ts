import { hasEmbeddingContentParts } from "./embedding.js";
import { withoutBridgedThinkingSignatures } from "./messages-compat.js";
import { includeWhen } from "./utils.js";
import type { JsonValue } from "./types.js";
import type { JsonObject } from "./types.js";
import {
  InvalidModelSyntaxError,
  InvalidRequestError,
  UnsupportedOperationError,
  UnsupportedParameterError,
} from "./errors.js";
import type {
  Batch,
  BatchResult,
  ChatCompletion,
  ChatCompletionChunk,
  CompletionOperationOptions,
  CompletionParams,
  CompletionResult,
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
  MessageResult,
  MessageStreamEvent,
  MessagesParams,
  ModerationParams,
  ModerationResponse,
  OpenAICompatibleOptions,
  ProviderMetadata,
  ProviderOptions,
  ParsedChatCompletion,
  ParsedMessageResponse,
  ParsedResponse,
  RerankParams,
  RerankResponse,
  ResponseResult,
  Response,
  ResponseStreamEvent,
  ResponsesParams,
  SpeechParams,
  StructuredCompletionParams,
  StructuredMessagesParams,
  StructuredResponsesParams,
  Transcription,
  TranscriptionParams,
  UploadFileParams,
  PollVideoOptions,
  VideoGenerationParams,
  VideoJob,
  VideoOutput,
} from "./types.js";
import { decodeVideoData, delay } from "./video.js";
import {
  completionResponseFormat,
  isStructuredOutputFormat,
  messagesOutputFormat,
  parseCompletion,
  parseMessage,
  parseResponse,
  responsesTextFormat,
} from "./structured-output.js";
import { isAsyncIterable } from "./utils.js";
import { completionParamsWithValidatedN, validateProviderMetadata } from "./provider-metadata.js";
import type { BaseProvider } from "./providers/base.js";
import { OpenAIProvider } from "./providers/openai.js";
import {
  createProvider,
  getAllProviderMetadata,
  getProviderMetadata,
  getSupportedProviders,
  servesMessagesNatively,
  supportsCompletionResponseFormat,
} from "./providers/registry.js";

export class AnyLLM {
  readonly metadata: ProviderMetadata;
  private readonly adapter: BaseProvider;

  private constructor(adapter: BaseProvider) {
    validateProviderMetadata(adapter.metadata);
    this.adapter = adapter;
    this.metadata = structuredClone(adapter.metadata);
  }

  /** Dispose library-owned provider resources; injected SDK clients remain caller-owned. */
  close(): Promise<void> {
    return this.adapter.close();
  }

  [Symbol.asyncDispose](): Promise<void> {
    return this.close();
  }

  static create(provider: string, options: ProviderOptions = {}): AnyLLM {
    return new AnyLLM(createProvider(provider, options));
  }

  static fromProvider(adapter: BaseProvider): AnyLLM {
    return new AnyLLM(adapter);
  }

  static createOpenAICompatible(options: OpenAICompatibleOptions): AnyLLM {
    if (options.name.trim().length === 0) throw new TypeError("The provider name cannot be empty.");
    const capabilities = options.metadata?.capabilities;
    const config = {
      apiBase: options.apiBase,
      documentationUrl:
        options.metadata?.documentationUrl ?? "https://platform.openai.com/docs/api-reference",
      name: options.name.trim().toLowerCase(),
      promptCacheKeySupport: "passthrough" as const,
      supportsCompletionN: options.metadata?.supportsCompletionN ?? true,
      supportsCompletionResponseFormat: options.metadata?.supportsCompletionResponseFormat ?? true,
      ...includeWhen(!(capabilities === undefined), {
        capabilities,
      }),
      ...includeWhen(!(options.envApiBase === undefined), { envApiBase: options.envApiBase }),
      ...includeWhen(options.allowEnvApiKey !== false && options.envApiKey !== undefined, {
        envApiKey: options.envApiKey,
      }),
      ...includeWhen(!(options.requiresApiKey === undefined), {
        requiresApiKey: options.requiresApiKey,
      }),
    };
    return new AnyLLM(
      new OpenAIProvider(config, {
        apiBase: options.apiBase,
        ...includeWhen(!(options.apiKey === undefined), { apiKey: options.apiKey }),
        ...includeWhen(!(options.clientOptions === undefined), {
          clientOptions: options.clientOptions,
        }),
        ...includeWhen(!(options.maxRetries === undefined), {
          maxRetries: options.maxRetries,
        }),
        ...includeWhen(!(options.unifiedExceptions === undefined), {
          unifiedExceptions: options.unifiedExceptions,
        }),
      }),
    );
  }

  static getSupportedProviders(): string[] {
    return getSupportedProviders();
  }

  static getProviderMetadata(provider: string): ProviderMetadata {
    return getProviderMetadata(provider);
  }

  static getProviderDescriptor(provider: string): ProviderMetadata {
    return getProviderMetadata(provider);
  }

  static getAllProviderMetadata(): ProviderMetadata[] {
    return getAllProviderMetadata();
  }

  static getAllProviderDescriptors(): ProviderMetadata[] {
    return getAllProviderMetadata();
  }

  /**
   * Whether this provider serves `model` through a real Anthropic Messages
   * endpoint. Only those requests keep fields the Completions bridge cannot
   * carry, such as `betas` and `contextManagement`.
   */
  static servesMessagesNatively(provider: string, model: string): boolean {
    return servesMessagesNatively(provider, model);
  }

  servesMessagesNatively(model: string): boolean {
    return this.adapter.servesMessagesNatively(model);
  }

  /**
   * Whether a chat completion for `model` may carry `responseFormat`.
   * When this is false, a request with one raises before it reaches the provider.
   */
  static supportsCompletionResponseFormat(provider: string, model: string): boolean {
    return supportsCompletionResponseFormat(provider, model);
  }

  supportsCompletionResponseFormat(model: string): boolean {
    return this.adapter.supportsCompletionResponseFormat(model);
  }

  static splitModelProvider(model: string) {
    const colon = model.indexOf(":");
    if (colon > 0 && colon < model.length - 1) {
      return {
        model: model.slice(colon + 1),
        provider: model.slice(0, colon).trim().toLowerCase(),
      };
    }

    const slash = model.indexOf("/");
    const prefix = slash > 0 ? model.slice(0, slash).trim().toLowerCase() : "";
    if (slash > 0 && slash < model.length - 1 && getSupportedProviders().includes(prefix)) {
      process.emitWarning(
        `Model syntax "${model}" is deprecated. Use "${prefix}:${model.slice(slash + 1)}" instead.`,
        { code: "ANY_LLM_LEGACY_MODEL_SYNTAX", type: "DeprecationWarning" },
      );
      return { model: model.slice(slash + 1), provider: prefix };
    }

    throw new InvalidModelSyntaxError(
      `No provider was specified for model "${model}". Pass provider separately or use "provider:model".`,
    );
  }

  get provider(): string {
    return this.metadata.name;
  }

  private validatePromptCacheKey(value: string | undefined): void {
    if (value !== undefined && this.metadata.promptCacheKeySupport === "unsupported") {
      throw new UnsupportedParameterError("promptCacheKey", this.provider);
    }
  }

  completion<T>(
    params: StructuredCompletionParams<T>,
    operation?: CompletionOperationOptions,
  ): Promise<ParsedChatCompletion<T>>;
  completion(
    params: CompletionParams & { stream: true },
    operation?: CompletionOperationOptions,
  ): Promise<AsyncIterable<ChatCompletionChunk>>;
  completion(
    params: CompletionParams & { stream?: false | undefined },
    operation?: CompletionOperationOptions,
  ): Promise<ChatCompletion>;
  completion<TStream extends boolean | undefined>(
    params: CompletionParams & { stream?: TStream },
    operation?: CompletionOperationOptions,
  ): Promise<CompletionResult<TStream>>;
  async completion(
    params: CompletionParams | StructuredCompletionParams<unknown>,
    operation: CompletionOperationOptions = {},
  ): Promise<
    AsyncIterable<ChatCompletionChunk> | ChatCompletion | ParsedChatCompletion<JsonValue>
  > {
    this.validatePromptCacheKey(params.promptCacheKey);
    const reasoningEffort = this.adapter.reasoningEffortForModel(
      params.reasoningEffort,
      params.model,
    );
    const request = completionParamsWithValidatedN(
      {
        ...params,
        ...includeWhen(reasoningEffort !== undefined, { reasoningEffort }),
      },
      this.metadata,
    );
    if (isStructuredOutputFormat(request.responseFormat)) {
      if (request.stream === true)
        throw new TypeError("stream is not supported with structured responseFormat.");
      const format = request.responseFormat;
      const { stream, ...rest } = request;
      const response = await this.adapter.completion(
        {
          ...rest,
          responseFormat: completionResponseFormat(format),
          ...includeWhen(!(stream === undefined), { stream }),
        },
        operation,
      );
      if (isAsyncIterable(response))
        throw new TypeError("A provider returned a stream for a non-streaming request.");
      return parseCompletion(response, format);
    }
    // SAFETY: The provider contract establishes the asserted representation at this boundary.
    return this.adapter.completion(request as CompletionParams, operation);
  }

  responses<T>(params: StructuredResponsesParams<T>): Promise<ParsedResponse<T>>;
  responses(
    params: ResponsesParams & { stream: true },
  ): Promise<AsyncIterable<ResponseStreamEvent>>;
  responses(params: ResponsesParams & { stream?: false | undefined }): Promise<Response>;
  responses<TStream extends boolean | undefined>(
    params: ResponsesParams & { stream?: TStream },
  ): Promise<ResponseResult<TStream>>;
  async responses(
    params: ResponsesParams | StructuredResponsesParams<unknown>,
  ): Promise<AsyncIterable<ResponseStreamEvent> | ParsedResponse<JsonValue> | Response> {
    this.validatePromptCacheKey(params.promptCacheKey);
    if (isStructuredOutputFormat(params.responseFormat)) {
      if (params.stream === true)
        throw new TypeError("stream is not supported with structured responseFormat.");
      const format = params.responseFormat;
      const { stream, ...request } = params;
      const response = await this.adapter.responses({
        ...request,
        responseFormat: responsesTextFormat(format),
        ...includeWhen(!(stream === undefined), { stream }),
      });
      if (isAsyncIterable(response))
        throw new TypeError("A provider returned a stream for a non-streaming request.");
      return parseResponse(response, format);
    }
    // SAFETY: The provider contract establishes the asserted representation at this boundary.
    return this.adapter.responses(params as ResponsesParams);
  }

  embedding(params: EmbeddingParams): Promise<EmbeddingResponse> {
    if (
      hasEmbeddingContentParts(params.input) &&
      this.adapter.metadata.embeddingInputModalities === undefined
    )
      return Promise.reject(
        new UnsupportedParameterError("multimodal embedding input", this.provider),
      );
    return this.adapter.embedding(params);
  }

  listModels(providerOptions?: JsonObject): Promise<Model[]> {
    return this.adapter.listModels(providerOptions);
  }

  imageGeneration(params: ImageGenerationParams): Promise<ImageGenerationResponse> {
    return this.adapter.imageGeneration(params);
  }

  imageEdit(params: ImageEditParams): Promise<ImageGenerationResponse> {
    if (!this.metadata.capabilities.imageEdit) {
      return Promise.reject(new UnsupportedOperationError("image edit", this.provider));
    }
    return this.adapter.imageEdit(params);
  }

  transcription(params: TranscriptionParams): Promise<Transcription> {
    return this.adapter.transcription(params);
  }

  speech(params: SpeechParams): Promise<Uint8Array> {
    return this.adapter.speech(params);
  }

  moderation(params: ModerationParams): Promise<ModerationResponse> {
    return this.adapter.moderation(params);
  }

  createBatch(params: CreateBatchParams): Promise<Batch> {
    return this.adapter.createBatch(params);
  }

  retrieveBatch(batchId: string, providerOptions?: JsonObject): Promise<Batch> {
    return this.adapter.retrieveBatch(batchId, providerOptions);
  }

  cancelBatch(batchId: string, providerOptions?: JsonObject): Promise<Batch> {
    return this.adapter.cancelBatch(batchId, providerOptions);
  }

  listBatches(params: ListBatchesParams = {}): Promise<Batch[]> {
    return this.adapter.listBatches(params);
  }

  retrieveBatchResults(batchId: string, providerOptions?: JsonObject): Promise<BatchResult> {
    return this.adapter.retrieveBatchResults(batchId, providerOptions);
  }

  async rerank(params: RerankParams): Promise<RerankResponse> {
    const response = await this.adapter.rerank(params);
    if (response.model === undefined || response.model.length === 0) {
      return { ...response, model: params.model };
    }
    return response;
  }

  uploadFile(params: UploadFileParams): Promise<FileMetadata> {
    return this.adapter.uploadFile(params);
  }

  listFiles(params: ListFilesParams = {}): Promise<FilePage> {
    return this.adapter.listFiles(params);
  }

  retrieveFile(params: FileResourceParams): Promise<FileMetadata> {
    return this.adapter.retrieveFile(params);
  }

  deleteFile(params: FileResourceParams): Promise<FileDeleted> {
    return this.adapter.deleteFile(params);
  }

  downloadFile(params: DownloadFileParams): Promise<FileDownload> {
    return this.adapter.downloadFile(params);
  }

  videoGeneration(params: VideoGenerationParams): Promise<VideoJob> {
    if (!this.metadata.capabilities.videoGeneration) {
      return Promise.reject(new UnsupportedOperationError("video generation", this.provider));
    }
    return this.adapter.videoGeneration(params);
  }

  retrieveVideo(
    videoId: string,
    providerOptions?: JsonObject,
    signal?: AbortSignal,
  ): Promise<VideoJob> {
    if (!this.metadata.capabilities.videoGeneration) {
      return Promise.reject(new UnsupportedOperationError("video generation", this.provider));
    }
    return this.adapter.retrieveVideo(videoId, providerOptions, signal);
  }

  completeVideoJob(payload: JsonObject, model?: string): VideoJob {
    if (!this.metadata.capabilities.videoGeneration) {
      throw new UnsupportedOperationError("video generation", this.provider);
    }
    return this.adapter.completeVideoJob(payload, model);
  }

  async pollVideo(videoId: string, options: PollVideoOptions = {}): Promise<VideoJob> {
    const pollInterval = options.pollInterval ?? 5;
    const timeout = options.timeout === undefined ? 600 : options.timeout;
    if (timeout !== null && (!Number.isFinite(timeout) || timeout < 0))
      throw new TypeError("timeout must be nonnegative and finite, or null.");
    if (!Number.isFinite(pollInterval) || pollInterval < 0)
      throw new TypeError("pollInterval must be nonnegative and finite.");
    const controller = new AbortController();
    let status = "unknown";
    let timer: ReturnType<typeof setTimeout> | undefined;
    const deadline =
      timeout === null
        ? undefined
        : new Promise<never>((_resolve, reject) => {
            timer = setTimeout(() => {
              const error = new Error(
                `Video job ${videoId} is still ${status} after ${timeout} seconds.`,
              );
              reject(error);
              controller.abort(error);
            }, timeout * 1000);
          });
    const withinBudget = <T>(operation: Promise<T>): Promise<T> =>
      deadline === undefined ? operation : Promise.race([operation, deadline]);
    try {
      for (;;) {
        const job = await withinBudget(
          this.retrieveVideo(
            videoId,
            options.providerOptions,
            timeout === null ? undefined : controller.signal,
          ),
        );
        status = job.status;
        if (job.done) return job;
        await withinBudget(
          delay(pollInterval * 1000, timeout === null ? undefined : controller.signal),
        );
      }
    } finally {
      if (timer !== undefined) clearTimeout(timer);
    }
  }

  downloadVideo(output: VideoOutput, providerOptions?: JsonObject): Promise<Uint8Array> {
    if (output.b64Data !== undefined) return Promise.resolve(decodeVideoData(output.b64Data));
    if (output.url === undefined) {
      return Promise.reject(
        new InvalidRequestError("Video output has neither a URL nor inline data to download."),
      );
    }
    return this.adapter.downloadVideo(output.url, providerOptions);
  }

  messages<T>(params: StructuredMessagesParams<T>): Promise<ParsedMessageResponse<T>>;
  messages(params: MessagesParams & { stream: true }): Promise<AsyncIterable<MessageStreamEvent>>;
  messages(params: MessagesParams & { stream?: false | undefined }): Promise<MessageResponse>;
  messages<TStream extends boolean | undefined>(
    params: MessagesParams & { stream?: TStream },
  ): Promise<MessageResult<TStream>>;
  async messages(
    params: MessagesParams | StructuredMessagesParams<unknown>,
  ): Promise<
    AsyncIterable<MessageStreamEvent> | MessageResponse | ParsedMessageResponse<JsonValue>
  > {
    params = { ...params, messages: withoutBridgedThinkingSignatures(params.messages) };
    this.validatePromptCacheKey(params.promptCacheKey);
    if (params.inferenceGeo !== undefined && !this.adapter.supportsMessagesInferenceGeo) {
      throw new UnsupportedParameterError("inference_geo", this.provider);
    }
    // A raw output_config dict streams as JSON text deltas. Only a typed format needs a
    // finished message to parse into, which a stream never produces.
    if (
      isStructuredOutputFormat(params.outputFormat) &&
      params.stream === true &&
      !this.adapter.supportsMessagesStructuredOutputStreaming
    ) {
      throw new TypeError("stream is not supported with structured outputFormat.");
    }
    if (isStructuredOutputFormat(params.outputFormat)) {
      const format = params.outputFormat;
      if (params.stream === true) {
        return this.adapter.messages({
          ...params,
          outputFormat: messagesOutputFormat(format),
          stream: true,
        });
      }
      const { stream, ...request } = params;
      const response = await this.adapter.messages({
        ...request,
        outputFormat: messagesOutputFormat(format),
        ...includeWhen(!(stream === undefined), { stream }),
      });
      if (isAsyncIterable(response))
        throw new TypeError("A provider returned a stream for a non-streaming request.");
      return parseMessage(response, format);
    }
    // SAFETY: The provider contract establishes the asserted representation at this boundary.
    return this.adapter.messages(params as MessagesParams);
  }
}
