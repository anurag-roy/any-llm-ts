import type {
  ParsedResponse as OpenAIParsedResponse,
  Response as OpenAIResponse,
  ResponseInput as OpenAIResponseInput,
  ResponseOutputMessage as OpenAIResponseOutputMessage,
  ResponseStreamEvent as OpenAIResponseStreamEvent,
} from "openai/resources/responses/responses";

export type JsonPrimitive = boolean | number | string | null;
export type JsonValue = JsonObject | JsonPrimitive | JsonValue[];

export interface JsonObject {
  [key: string]: JsonValue | undefined;
}

export type MessageRole = "assistant" | "developer" | "system" | "tool" | "user";

export interface TextContentPart {
  type: "text";
  text: string;
  cacheControl?: JsonObject;
}

export interface ImageUrlContentPart {
  type: "image_url";
  image_url: string | { detail?: "auto" | "high" | "low"; url: string };
}

export interface VideoUrlContentPart {
  type: "video_url";
  video_url:
    | string
    | {
        url: string;
        bucketOwner?: string;
        bucket_owner?: string;
      };
}

export interface FileContentPart {
  type: "file";
  file: {
    file_data?: string;
    file_id?: string;
    filename?: string;
  };
}

export interface InputAudioContentPart {
  type: "input_audio";
  input_audio: {
    data: string;
    format: string;
  };
}

export type MessageContentPart =
  | FileContentPart
  | ImageUrlContentPart
  | InputAudioContentPart
  | TextContentPart
  | VideoUrlContentPart
  | ({ type: string } & JsonObject);

export interface FunctionCall {
  arguments: string;
  name: string;
}

export interface ToolCall {
  function: FunctionCall;
  id: string;
  type: "function";
  extraContent?: JsonObject;
}

export interface ImageContent {
  type: "image_url";
  image_url: { url: string };
}

export interface ChatCompletionAudio {
  data: string;
  expiresAt: number;
  id: string;
  transcript: string;
}

export interface ChatCompletionDeltaAudio {
  data?: string;
  expiresAt?: number;
  id?: string;
  transcript?: string;
}

export interface MessageCitation {
  url: string;
  date?: string;
  description?: string;
  favicon?: string;
  image?: string;
  title?: string;
}

export interface ChatMessage {
  content: MessageContentPart[] | string | null;
  role: MessageRole;
  /** OpenAI-compatible audio object for inline media responses. */
  audio?: ChatCompletionAudio | null;
  /** Anthropic-style cache breakpoint on a chat message, as LiteLLM and OpenRouter accept it. */
  cacheControl?: JsonObject;
  /** Web references, as Exa and Liner return them on an answer. */
  citations?: MessageCitation[];
  extraContent?: JsonObject;
  /** OpenAI-compatible inline images, typically Gemini data URLs. */
  images?: ImageContent[] | null;
  isError?: boolean;
  name?: string;
  reasoning?: string | null;
  /** Provider-typed safety refusal; present when finishReason is content_filter. */
  refusal?: string | null;
  toolCallId?: string;
  toolCalls?: ToolCall[];
}

export interface FunctionTool {
  function: {
    description?: string;
    name: string;
    parameters?: JsonObject;
    strict?: boolean;
  };
  type: "function";
}

export type Tool = FunctionTool | JsonObject;

export type ReasoningEffort =
  | "auto"
  | "high"
  | "low"
  | "max"
  | "medium"
  | "minimal"
  | "none"
  | "xhigh";

export interface CompletionParams {
  messages: ChatMessage[];
  model: string;
  frequencyPenalty?: number;
  logitBias?: Record<string, number>;
  logprobs?: boolean;
  maxCompletionTokens?: number;
  maxTokens?: number;
  n?: number;
  parallelToolCalls?: boolean;
  presencePenalty?: number;
  promptCacheKey?: string;
  providerOptions?: JsonObject;
  reasoningEffort?: ReasoningEffort;
  responseFormat?: JsonObject;
  seed?: number;
  serviceTier?: string;
  stop?: string | string[];
  stream?: boolean;
  streamOptions?: JsonObject;
  temperature?: number;
  /** Per-request timeout in seconds. */
  timeout?: number;
  toolChoice?: JsonObject | string;
  tools?: Tool[];
  topLogprobs?: number;
  topP?: number;
  user?: string;
}

/** Controls one completion invocation without adding transport concerns to its JSON payload. */
export interface CompletionOperationOptions {
  /** Receives the adapter boundary crossed immediately before a Provider SDK invocation. */
  onDispatch?: (evidence: ProviderDispatchEvidence) => void;
  /** Controls application-level retries performed by the Provider SDK. */
  retryPolicy?: ProviderRetryPolicy;
  /** Cancels this invocation and, for streams, continued upstream iteration. */
  signal?: AbortSignal;
}

export interface ProviderDispatchEvidence {
  boundary: "provider_sdk";
  operation: "completion";
  providerId: string;
}

export type ProviderRetryPolicy = "none" | "provider_default";

export interface DirectCompletionParams extends CompletionParams {
  apiBase?: string;
  apiKey?: string;
  clientOptions?: JsonObject;
  provider?: string;
}

export interface CacheCreationTokenDetails {
  ephemeral1hInputTokens?: number;
  ephemeral5mInputTokens?: number;
  [key: string]: JsonValue | undefined;
}

export interface PromptTokensDetails {
  audioTokens?: number;
  cacheCreationTokenDetails?: CacheCreationTokenDetails;
  cacheWriteTokens?: number;
  /** Audio tokens included in the cached prompt-token count. */
  cachedAudioTokens?: number;
  cachedTokens?: number;
  [key: string]: JsonValue | undefined;
}

export interface ServerToolUsage {
  /** Web searches the provider ran, each one a query it sent to its search engine. */
  webSearchRequests?: number;
}

export interface CompletionUsage {
  completionTokens: number;
  promptTokens: number;
  totalTokens: number;
  completionTime?: number;
  completionTokensDetails?: JsonObject;
  evalDuration?: number;
  /** The region the request ran in, as Anthropic reports it (such as `us` or `global`). */
  inferenceGeo?: string;
  loadDuration?: number;
  promptEvalDuration?: number;
  promptTime?: number;
  promptTokensDetails?: PromptTokensDetails;
  queueTime?: number;
  /** Calls to tools the provider ran itself during the request, named as in Anthropic's usage. */
  serverToolUse?: ServerToolUsage;
  totalDuration?: number;
  totalTime?: number;
}

export type KnownFinishReason =
  | "content_filter"
  | "function_call"
  | "length"
  | "stop"
  | "tool_calls";

/** OpenAI's five values, or the provider's own string when it sends something else. */
export type FinishReason = KnownFinishReason | (string & {}) | null;

export interface ChatCompletionChoice {
  finishReason: FinishReason;
  index: number;
  message: ChatMessage & { role: "assistant" };
  logprobs?: unknown;
}

export interface ChatCompletion {
  choices: ChatCompletionChoice[];
  created: number;
  id: string;
  model: string;
  object: "chat.completion";
  provider: string;
  metadata?: Record<string, string>;
  serviceTier?: string | null;
  systemFingerprint?: string | null;
  usage?: CompletionUsage;
  raw?: unknown;
}

export interface StructuredOutputFormat<T> {
  jsonSchema: JsonObject;
  name: string;
  parse: <Value>(value: Value) => T;
  strict?: boolean;
}

export interface ParsedChatCompletionMessage<T> extends ChatMessage {
  role: "assistant";
  parsed: T | null;
}

export interface ParsedChatCompletionChoice<T> extends Omit<ChatCompletionChoice, "message"> {
  message: ParsedChatCompletionMessage<T>;
}

export interface ParsedChatCompletion<T> extends Omit<ChatCompletion, "choices"> {
  choices: ParsedChatCompletionChoice<T>[];
}

export type StructuredCompletionParams<T> = Omit<CompletionParams, "responseFormat" | "stream"> & {
  responseFormat: StructuredOutputFormat<T>;
  stream?: false | undefined;
};

export interface ToolCallDelta {
  function?: Partial<FunctionCall>;
  id?: string;
  index: number;
  type?: "function";
  extraContent?: JsonObject;
}

export interface ChatCompletionDelta {
  content?: string | null;
  audio?: ChatCompletionDeltaAudio | null;
  citations?: MessageCitation[];
  extraContent?: JsonObject;
  images?: ImageContent[] | null;
  reasoning?: string | null;
  refusal?: string | null;
  role?: "assistant";
  toolCalls?: ToolCallDelta[];
}

export interface ChatCompletionChunkChoice {
  delta: ChatCompletionDelta;
  finishReason: FinishReason;
  index: number;
  logprobs?: unknown;
}

export interface ChatCompletionChunk {
  choices: ChatCompletionChunkChoice[];
  created: number;
  id: string;
  model: string;
  object: "chat.completion.chunk";
  provider: string;
  serviceTier?: string | null;
  systemFingerprint?: string | null;
  usage?: CompletionUsage;
  raw?: unknown;
}

export interface Embedding {
  embedding: number[] | string;
  index: number;
  object: "embedding";
}

export interface EmbeddingResponse {
  data: Embedding[];
  model: string;
  object: "list";
  provider: string;
  usage: {
    promptTokens: number;
    totalTokens: number;
  };
  raw?: unknown;
}

export interface EmbeddingParams {
  /** Each nested content-part array is embedded as one vector, when supported by the adapter. */
  input: number[] | number[][] | string | string[] | (string | MessageContentPart[])[];
  model: string;
  dimensions?: number;
  encodingFormat?: "base64" | "float";
  providerOptions?: JsonObject;
  user?: string;
}

export interface Model {
  created: number;
  id: string;
  object: "model";
  ownedBy: string;
  /**
   * How many tokens the model's context holds as this provider serves it.
   * Self-hosted engines such as vLLM report the length they were started with,
   * which can be below the model's own maximum.
   */
  contextWindow?: number;
  raw?: unknown;
}

export interface ResponsesParams {
  input: ResponseInput;
  model: string;
  background?: boolean;
  contextManagement?: JsonObject[];
  conversation?: JsonObject | string;
  frequencyPenalty?: number;
  include?: string[];
  instructions?: string;
  maxOutputTokens?: number;
  maxToolCalls?: number;
  metadata?: Record<string, string>;
  parallelToolCalls?: boolean;
  presencePenalty?: number;
  previousResponseId?: string;
  promptCacheKey?: string;
  promptCacheRetention?: string;
  providerOptions?: JsonObject;
  reasoning?: JsonObject;
  responseFormat?: JsonObject;
  safetyIdentifier?: string;
  serviceTier?: string;
  store?: boolean;
  stream?: boolean;
  streamOptions?: JsonObject;
  temperature?: number;
  text?: JsonObject;
  /** Per-request timeout in seconds. */
  timeout?: number;
  toolChoice?: JsonObject | string;
  tools?: JsonObject[];
  topLogprobs?: number;
  topP?: number;
  truncation?: string;
  user?: string;
}

export type Response = OpenAIResponse;
export type ParsedResponse<T> = OpenAIParsedResponse<T>;
export type ResponseInputItem = OpenAIResponseInput;
export type ResponseOutputMessage = OpenAIResponseOutputMessage;
export type ResponseStreamEvent = OpenAIResponseStreamEvent;
export type ResponseInput = string | JsonObject[] | ResponseInputItem;

export type StructuredResponsesParams<T> = Omit<ResponsesParams, "responseFormat" | "stream"> & {
  responseFormat: StructuredOutputFormat<T>;
  stream?: false | undefined;
};

export interface ImageGenerationParams {
  model: string;
  prompt: string;
  background?: "auto" | "opaque" | "transparent";
  n?: number;
  outputFormat?: "jpeg" | "png" | "webp";
  providerOptions?: JsonObject;
  quality?: string;
  responseFormat?: "b64_json" | "url";
  size?: string;
  style?: string;
  user?: string;
}

/** A path, bytes, Blob, or a `(filename, content[, mimeType])` tuple. */
export type ImageFile =
  | FileInput
  | readonly [string | null, FileInput]
  | readonly [string | null, FileInput, string | null];

export type ImageInput = ImageFile | ImageFile[];

export interface ImageEditParams {
  image: ImageInput;
  model: string;
  prompt: string;
  mask?: ImageFile;
  n?: number;
  providerOptions?: JsonObject;
  quality?: string;
  responseFormat?: "b64_json" | "url";
  size?: string;
  user?: string;
}

export interface ImageUsage {
  inputTokens: number;
  inputTokensDetails: { imageTokens: number; textTokens: number };
  outputTokens: number;
  outputTokensDetails: { imageTokens: number; textTokens: number };
  totalTokens: number;
}

export interface ImageGenerationResponse {
  created: number;
  data: {
    b64Json?: string;
    revisedPrompt?: string;
    url?: string;
  }[];
  outputFormat?: "jpeg" | "png" | "webp";
  provider: string;
  raw?: unknown;
  usage?: ImageUsage;
}

/** Lifecycle of a video job. Providers' own words (`pending`, `processing`, `success`) map onto these. */
export type VideoStatus = "queued" | "in_progress" | "completed" | "failed";

export interface VideoError {
  /** What went wrong, in the provider's words. */
  message: string;
  /** The provider's error code, when it gives one. */
  code?: string;
}

export interface VideoOutput {
  /** Where the video can be fetched. Some providers' URLs need their credentials; `downloadVideo` adds them. */
  url?: string;
  /** The video, base64-encoded, when the provider returns it inline. */
  b64Data?: string;
  /** Media type of the video. */
  mimeType?: string;
}

export interface VideoJob {
  /** Provider-assigned job ID; pass it to `retrieveVideo`. */
  id: string;
  /** Model that renders the video. */
  model: string;
  /** Where the job is. Providers' own words map onto these four. */
  status: VideoStatus;
  /** `true` once `status` is `completed` or `failed`. */
  done: boolean;
  /** Unix timestamp of the request, when the provider reports it. */
  createdAt?: number;
  /** Unix timestamp of completion, when the provider reports it. */
  completedAt?: number;
  /** Percent complete, when the provider reports it. */
  progress?: number;
  /** Length of the video in seconds, when the provider reports it. */
  seconds?: number;
  /** `WIDTHxHEIGHT` of the output, when the provider reports it. */
  size?: string;
  /** What the provider charged for the job, in USD, when it reports it. */
  cost?: number;
  /** The units the provider bills the job by, when it bills video by tokens and reports them. */
  tokens?: number;
  /** Why a `failed` job failed. */
  error?: VideoError;
  /** The rendered videos; empty until `completed`. */
  outputs: VideoOutput[];
}

export interface VideoGeometry {
  /** What the caller wrote, for error messages. */
  described: string;
  /** Exact `(width, height)`, only when the shape came from `size`. */
  dimensions?: [number, number];
  /** Width over height, so 16:9 is about 1.78 and a portrait video is below 1. */
  ratio?: number;
  /** Pixels on the short side, which names the resolution tier (720 for `720p`). */
  shortSide?: number;
}

export interface VideoGenerationParams {
  /** The provider's own model ID, without a `provider:` prefix. */
  model: string;
  /** What the video shows. */
  prompt: string;
  /** Length of the video in seconds. */
  seconds?: number;
  /** `WIDTHxHEIGHT`, such as `1280x720`. Says both how sharp and what shape; not combined with `resolution` or `aspectRatio`. */
  size?: string;
  /** How sharp, by short side: `480p`, `720p`, `1080p` or `4k`. Pair it with `aspectRatio` for the shape. */
  resolution?: string;
  /** What shape, as `WIDTH:HEIGHT` such as `16:9` or `9:16`. */
  aspectRatio?: string;
  /** Seed for reproducible generation. */
  seed?: number;
  /** What the video should not contain. */
  negativePrompt?: string;
  /** Image URLs, provider file URIs or `data:` URLs the video takes its subjects or style from. */
  referenceImages?: string[];
  /** Audio URLs the video follows, for lip sync, beat-matched motion or a sound track. */
  referenceAudios?: string[];
  /** Video URLs or provider file URIs the video takes its motion, subjects or style from. */
  referenceVideos?: string[];
  /** Image the video starts from, in the same forms as `referenceImages`. */
  firstFrame?: string;
  /** Image the video ends on, in the same forms as `referenceImages`. */
  lastFrame?: string;
  /** Whether the video carries a sound track. `undefined` leaves the provider's default. */
  generateAudio?: boolean;
  providerOptions?: JsonObject;
}

export interface PollVideoOptions {
  /** Seconds to wait between retrievals. */
  pollInterval?: number;
  /** Seconds to wait in total before giving up, or `null` to wait forever. */
  timeout?: number | null;
  providerOptions?: JsonObject;
}

export interface TranscriptionParams {
  file: FileInput;
  model: string;
  /** Name to upload the audio under. Defaults to the path or file object's name. */
  filename?: string;
  language?: string;
  /** Content type to upload the audio under. Defaults to one guessed from `filename` or the bytes. */
  mimeType?: string;
  prompt?: string;
  providerOptions?: JsonObject;
  responseFormat?: "json" | "srt" | "text" | "verbose_json" | "vtt";
  temperature?: number;
  timestampGranularities?: ("segment" | "word")[];
}

export interface Transcription {
  text: string;
  provider: string;
  raw?: unknown;
}

export interface SpeechParams {
  input: string;
  model: string;
  voice: string;
  instructions?: string;
  providerOptions?: JsonObject;
  responseFormat?: "aac" | "flac" | "mp3" | "opus" | "pcm" | "wav";
  speed?: number;
}

export interface ModerationInputPart {
  type: string;
  [key: string]: JsonValue;
}

export interface ModerationParams {
  input: ModerationInputPart[] | string | string[];
  model?: string;
  includeRaw?: boolean;
  providerOptions?: JsonObject;
}

export interface ModerationResult {
  categories: Record<string, boolean>;
  categoryScores: Record<string, number>;
  flagged: boolean;
  categoryAppliedInputTypes?: Record<string, string[]>;
  providerRaw?: JsonObject;
}

export interface ModerationResponse {
  id: string;
  model: string;
  results: ModerationResult[];
}

export type BatchStatus =
  | "cancelled"
  | "cancelling"
  | "completed"
  | "expired"
  | "failed"
  | "finalizing"
  | "in_progress"
  | "validating";

export interface BatchRequestCounts {
  completed: number;
  failed: number;
  total: number;
}

export interface Batch {
  completionWindow: string;
  createdAt: number;
  endpoint: string;
  id: string;
  object: "batch";
  provider: string;
  status: BatchStatus;
  cancelledAt?: number;
  cancellingAt?: number;
  completedAt?: number;
  errorFileId?: string | null;
  errors?: unknown;
  expiredAt?: number;
  expiresAt?: number;
  failedAt?: number;
  finalizingAt?: number;
  inProgressAt?: number;
  inputFileId?: string;
  metadata?: Record<string, string> | null;
  model?: string;
  outputFileId?: string | null;
  requestCounts?: BatchRequestCounts;
  usage?: JsonObject;
  raw?: unknown;
}

export interface CreateBatchParams {
  endpoint: string;
  inputFilePath: string;
  completionWindow?: string;
  metadata?: Record<string, string>;
  providerOptions?: JsonObject;
}

export interface ListBatchesParams {
  after?: string;
  limit?: number;
  providerOptions?: JsonObject;
}

export interface BatchResultError {
  code: string;
  message: string;
}

export interface BatchResultItem {
  customId: string;
  error?: BatchResultError;
  result?: ChatCompletion;
}

export interface BatchResult {
  results: BatchResultItem[];
}

export type FileOperation = "delete" | "download" | "list" | "retrieve" | "upload";

export type FileInput = ArrayBuffer | Blob | NodeJS.ReadableStream | Uint8Array | string;

export interface FileMetadata {
  id: string;
  createdAt?: string;
  downloadable?: boolean;
  expiresAt?: string;
  filename?: string;
  mimeType?: string;
  purpose?: string;
  sizeBytes?: number;
  status?: string;
  [key: string]: JsonValue | undefined;
}

export interface FilePage {
  data: FileMetadata[];
  nextCursor?: string;
  [key: string]: FileMetadata[] | JsonValue | undefined;
}

export interface FileDeleted {
  id: string;
  deleted?: boolean;
  [key: string]: JsonValue | undefined;
}

export interface FileDownload extends AsyncIterable<Uint8Array> {
  readonly headers: Record<string, string>;
  readonly statusCode: number;
  close(): Promise<void>;
  [Symbol.asyncDispose](): Promise<void>;
}

export interface UploadFileParams {
  file: FileInput;
  expiresIn?: number;
  filename?: string;
  mimeType?: string;
  providerOptions?: JsonObject;
  purpose?: string;
}

export interface ListFilesParams {
  cursor?: string;
  limit?: number;
  providerOptions?: JsonObject;
  purpose?: string;
}

export interface FileResourceParams {
  fileId: string;
  /** OpenAI and Azure OpenAI Code Interpreter container that produced this file. */
  containerId?: string;
  providerOptions?: JsonObject;
}

export interface DownloadFileParams extends FileResourceParams {
  chunkSize?: number;
}

export interface RerankParams {
  documents: string[];
  model: string;
  query: string;
  maxTokensPerDoc?: number;
  providerOptions?: JsonObject;
  returnDocuments?: boolean;
  topN?: number;
}

export interface RerankResult {
  index: number;
  relevanceScore: number;
}

export interface RerankMeta {
  billedUnits?: Record<string, number>;
  tokens?: Record<string, number>;
}

export interface RerankUsage {
  totalTokens?: number;
}

export interface RerankResponse {
  results: RerankResult[];
  id?: string;
  /** Model that served the request: the provider-reported one when available, else the requested model. */
  model?: string;
  meta?: RerankMeta;
  usage?: RerankUsage;
  raw?: unknown;
}

export interface MessagesTextBlock {
  text: string;
  type: "text";
  cacheControl?: JsonObject;
  extraContent?: JsonObject;
}

export interface MessagesThinkingBlock {
  thinking: string;
  type: "thinking";
  signature?: string;
}

export interface MessagesToolUseBlock {
  id: string;
  input: JsonValue;
  name: string;
  type: "tool_use";
  extraContent?: JsonObject;
}

export interface MessagesToolResultBlock {
  toolUseId: string;
  type: "tool_result";
  content?: string | MessagesToolResultContent[];
  isError?: boolean;
}

export interface MessagesImageBlock {
  source: {
    type: "base64" | "url";
    data?: string;
    mediaType?: string;
    url?: string;
  };
  type: "image";
}

export interface MessagesDocumentBlock {
  source: {
    type: "base64" | "content" | "text" | "url";
    content?: JsonValue;
    data?: string;
    mediaType?: string;
    url?: string;
  };
  type: "document";
}

export type MessagesToolResultContent =
  | MessagesDocumentBlock
  | MessagesImageBlock
  | MessagesTextBlock
  | ({ type: string } & JsonObject);

export type MessagesInputContentBlock =
  | MessagesDocumentBlock
  | MessagesImageBlock
  | MessagesTextBlock
  | MessagesThinkingBlock
  | MessagesToolResultBlock
  | MessagesToolUseBlock
  | ({ type: string } & JsonObject);

export interface MessagesInputMessage {
  content: MessagesInputContentBlock[] | string;
  role: "assistant" | "user";
}

export interface MessagesFunctionTool {
  inputSchema: JsonObject;
  name: string;
  description?: string;
  cacheControl?: JsonObject;
  /** Anthropic tool-search: skip this tool until the model loads it. */
  deferLoading?: boolean;
  strict?: boolean;
}

/** Anthropic tool, or a provider-native tool such as Gemini `{ google_search: {} }`. */
export type MessagesTool = JsonObject | MessagesFunctionTool;

export interface MessageContainerSkill {
  skillId: string;
  type: "anthropic" | "custom";
  version?: string;
}

export interface MessageContainer {
  id?: string;
  skills?: MessageContainerSkill[];
}

export interface MessagesParams {
  maxTokens: number;
  messages: MessagesInputMessage[];
  model: string;
  betas?: string[];
  cacheControl?: JsonObject;
  /**
   * Container identifier, or an object with optional `id` and `skills`.
   * A string reuses an existing container. An object selects Skills for a
   * fresh container or reuses one while attaching Skills. Anthropic deprecates
   * inferring a skills beta header; `messages.create` accepts the object on
   * the GA path.
   */
  container?: MessageContainer | string;
  contextManagement?: JsonObject;
  metadata?: JsonObject;
  /** Raw Anthropic `output_config`, or a bare `{ type: "json_schema", schema }` format object. */
  outputFormat?: JsonObject;
  promptCacheKey?: string;
  providerOptions?: JsonObject;
  serviceTier?: string;
  /** Native Anthropic tool-use safeguards; unsupported adapters reject rather than silently omit. */
  safeguards?: JsonObject[];
  /**
   * Anthropic's region to run the request in, such as `us`. When omitted, Anthropic uses the
   * workspace's `default_inference_geo`. The response reports where it ran in
   * `usage.inferenceGeo`. Providers without a matching option raise.
   */
  inferenceGeo?: string;
  stopSequences?: string[];
  stream?: boolean;
  system?: MessagesTextBlock[] | string;
  /** Controls randomness. Anthropic deprecates this for current Claude models. */
  temperature?: number;
  thinking?: JsonObject;
  /** Per-request timeout in seconds. */
  timeout?: number;
  toolChoice?: JsonObject;
  tools?: MessagesTool[];
  /** Restricts sampling to the top K options. Anthropic deprecates this for current Claude models. */
  topK?: number;
  /** Controls nucleus sampling. Anthropic deprecates this for current Claude models. */
  topP?: number;
}

export type MessageStopReason =
  | "compaction"
  | "end_turn"
  | "max_tokens"
  | "model_context_window_exceeded"
  | "pause_turn"
  | "refusal"
  | "schema_enforcement_failed"
  | "stop_sequence"
  | "tool_use";

export type MessageContentBlock =
  | MessagesTextBlock
  | MessagesThinkingBlock
  | MessagesToolUseBlock
  | ({ type: string } & JsonObject);

export interface MessageUsage {
  inputTokens: number;
  outputTokens: number;
  cacheCreation?: CacheCreationTokenDetails;
  cacheCreationInputTokens?: number;
  cacheReadInputTokens?: number;
  inferenceGeo?: string;
  serviceTier?: string;
}

export interface MessageResponse {
  content: MessageContentBlock[];
  id: string;
  model: string;
  role: "assistant";
  stopReason: MessageStopReason | null;
  type: "message";
  usage: MessageUsage;
  requestId?: string;
  safeguardResults?: JsonObject[];
  raw?: unknown;
}

export interface ParsedMessageTextBlock<T> extends MessagesTextBlock {
  parsedOutput: T | null;
}

export interface ParsedMessageResponse<T> extends Omit<MessageResponse, "content"> {
  content: (Exclude<MessageContentBlock, MessagesTextBlock> | ParsedMessageTextBlock<T>)[];
}

export type StructuredMessagesParams<T> = Omit<MessagesParams, "outputFormat" | "stream"> & {
  outputFormat: StructuredOutputFormat<T>;
  stream?: false | undefined;
};

export interface MessageStartEvent {
  message: MessageResponse;
  type: "message_start";
}

export interface ContentBlockStartEvent {
  contentBlock: MessageContentBlock;
  index: number;
  type: "content_block_start";
}

export interface ContentBlockDeltaEvent {
  delta:
    | { partialJson: string; type: "input_json_delta" }
    | { text: string; type: "text_delta" }
    | { thinking: string; type: "thinking_delta" }
    | { signature: string; type: "signature_delta" }
    | ({ type: string } & JsonObject);
  index: number;
  type: "content_block_delta";
}

export interface ContentBlockStopEvent {
  index: number;
  type: "content_block_stop";
  contentBlock?: MessageContentBlock;
}

export interface MessageDeltaEvent {
  delta: {
    stopReason: MessageStopReason | null;
    stopSequence?: string | null;
    safeguardResults?: JsonObject[];
  };
  type: "message_delta";
  usage: MessageUsage;
}

export interface MessageStopEvent {
  type: "message_stop";
  message?: MessageResponse;
}

export type MessageStreamEvent =
  | ContentBlockDeltaEvent
  | ContentBlockStartEvent
  | ContentBlockStopEvent
  | MessageDeltaEvent
  | MessageStartEvent
  | MessageStopEvent;

export type MessageResult<T extends boolean | undefined> = T extends true
  ? AsyncIterable<MessageStreamEvent>
  : MessageResponse;

export interface ProviderCapabilities {
  audioSpeech: boolean;
  audioTranscription: boolean;
  batch: boolean;
  completion: boolean;
  embedding: boolean;
  files: boolean;
  imageEdit: boolean;
  imageGeneration: boolean;
  listModels: boolean;
  messages: boolean;
  moderation: boolean;
  pdfInput: boolean;
  reasoning: boolean;
  rerank: boolean;
  responses: boolean;
  streaming: boolean;
  videoGeneration: boolean;
  vision: boolean;
}

export type ProviderAuthenticationKind = "ambient" | "none" | "stored";

export type ProviderConfigurationFieldType =
  | "boolean"
  | "enum"
  | "integer"
  | "multiline"
  | "secret"
  | "secret_document"
  | "string"
  | "url";

export interface ProviderConfigurationChoice {
  label: string;
  value: string;
}

export interface ProviderConfigurationField {
  connectionAffecting: boolean;
  id: string;
  label: string;
  required: boolean;
  secret: boolean;
  type: ProviderConfigurationFieldType;
  allowedSchemes?: string[];
  choices?: ProviderConfigurationChoice[];
  defaultValue?: JsonPrimitive;
  description?: string;
  maximum?: number;
  minimum?: number;
}

export interface ProviderAuthenticationMode {
  fieldIds: string[];
  id: string;
  kind: ProviderAuthenticationKind;
  label: string;
}

export interface SupportedProviderConfiguration {
  additionalProperties: false;
  authenticationModes: ProviderAuthenticationMode[];
  backwardCompatibleVersions: number[];
  fields: ProviderConfigurationField[];
  id: string;
  status: "supported";
  version: number;
}

export interface UnavailableProviderConfiguration {
  reason: "provider_specific_contract_pending";
  status: "unavailable";
}

export type ProviderConfiguration =
  | SupportedProviderConfiguration
  | UnavailableProviderConfiguration;

export interface ProviderAdapterProvenance {
  adapterId: string;
  adapterVersion: string;
  libraryName: "any-llm-ts";
  libraryVersion: string;
}

export interface CompletionGatewayContract {
  abortSignal: "supported" | "unsupported";
  dispatchEvidence: "provider_sdk" | "unsupported";
  normalizedOutput: {
    safeErrors: boolean;
    streaming: boolean;
    text: boolean;
    tools: boolean;
    usage: boolean;
  };
  providerOptions: "normalized_fields_win" | "unbounded";
  retryControl: "per_operation" | "unsupported";
}

export interface ProviderGatewayContract {
  completion: CompletionGatewayContract;
  version: 1;
}

export type PromptCacheKeySupport = "passthrough" | "supported" | "unsupported";
export type ProviderTier = "community" | "verified";

export interface ProviderMetadata {
  apiBase?: string;
  capabilities: ProviderCapabilities;
  /** Optional media modalities accepted within a single embedding input. */
  embeddingInputModalities?: ("image" | "audio" | "video")[];
  configuration: ProviderConfiguration;
  displayName: string;
  documentationUrl: string;
  envApiBase?: string;
  envApiKey?: string;
  fileOperations: FileOperation[];
  gateway: ProviderGatewayContract;
  id: string;
  /**
   * Whether `messages()` talks to a real Anthropic Messages endpoint instead of
   * the Completions compatibility bridge. Bedrock sets this for Claude models
   * and answers per model in `AnyLLM.servesMessagesNatively`.
   */
  messagesNative: boolean;
  name: string;
  promptCacheKeySupport: PromptCacheKeySupport;
  provenance: ProviderAdapterProvenance;
  requiresApiKey: boolean;
  /**
   * Whether the provider can return more than one choice per completion (`n`).
   * `n=1` is OpenAI's default, so it is dropped for every provider before the
   * request. Any other value is forwarded only when this flag is true.
   */
  supportsCompletionN: boolean;
  /**
   * Whether a chat completion may carry `responseFormat`. A provider that
   * clears it rejects one for every model. Bedrock answers per model in
   * `AnyLLM.supportsCompletionResponseFormat`.
   */
  supportsCompletionResponseFormat: boolean;
  tier: ProviderTier;
}

export type ProviderDescriptor = ProviderMetadata;

export interface ProviderOptions {
  apiBase?: string;
  apiKey?: string;
  clientOptions?: object;
  /**
   * How many times the provider's SDK client retries a failed request
   * (`0` disables retries). `undefined` keeps the SDK's own default.
   * Providers whose SDK has no client-level retry count reject this option.
   */
  maxRetries?: number;
  /**
   * Convert provider SDK errors to the unified any-llm-ts hierarchy.
   * Defaults to true. An explicit false keeps the original error for this
   * instance, including errors raised while iterating a stream or downloading
   * a file.
   */
  unifiedExceptions?: boolean;
}

export interface OpenAICompatibleOptions extends ProviderOptions {
  /** Prevent inherited environment credentials from reaching a custom endpoint. */
  allowEnvApiKey?: boolean;
  apiBase: string;
  envApiBase?: string;
  envApiKey?: string;
  metadata?: Partial<Omit<ProviderMetadata, "name">>;
  name: string;
  requiresApiKey?: boolean;
}

export type AsyncResult<T> = Promise<AsyncIterable<T>>;
export type CompletionResult<T extends boolean | undefined> = T extends true
  ? AsyncIterable<ChatCompletionChunk>
  : ChatCompletion;
export type ResponseResult<T extends boolean | undefined> = T extends true
  ? AsyncIterable<ResponseStreamEvent>
  : Response;
