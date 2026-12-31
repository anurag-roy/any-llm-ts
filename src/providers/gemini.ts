import { originBoundFetch } from "../redirects.js";
import { includeWhen } from "../utils.js";
import type { JsonValue } from "../types.js";
import { parseJsonObject } from "../utils.js";
import type { JsonObject } from "../types.js";
import { isBoolean, isJsonObject, isNumber, isObject, isString } from "../utils.js";
import { randomUUID } from "node:crypto";
import { readFile } from "node:fs/promises";

import {
  BlockedReason,
  FinishReason as GeminiFinishReason,
  FunctionCallingConfigMode,
  GoogleGenAI,
  JobState,
  type Content,
  type Candidate,
  type EmbedContentConfig,
  type EmbedContentResponse,
  type BatchJob,
  type GenerateContentConfig,
  type Language,
  type Outcome,
  type GenerateContentParameters,
  type GenerateContentResponse,
  type GoogleGenAIOptions,
  MediaModality,
  type FunctionResponsePart,
  type Part,
  type InlinedRequest,
  type Tool as GeminiTool,
} from "@google/genai";

import { applyEncodingFormat, resolveEncodingFormat } from "../embedding.js";
import {
  ContentFilterError,
  ContextLengthExceededError,
  BatchNotCompleteError,
  InvalidRequestError,
  MissingApiKeyError,
  ProviderError,
  UnsupportedParameterError,
} from "../errors.js";
import type {
  Batch,
  BatchResult,
  BatchStatus,
  ChatCompletion,
  ChatCompletionAudio,
  ChatCompletionChunk,
  ChatCompletionDeltaAudio,
  ChatMessage,
  CompletionParams,
  CompletionUsage,
  CreateBatchParams,
  DownloadFileParams,
  EmbeddingParams,
  EmbeddingResponse,
  FileDeleted,
  FileDownload,
  FileMetadata,
  FileOperation,
  FilePage,
  FileResourceParams,
  FinishReason,
  FunctionTool,
  ImageContent,
  ImageEditParams,
  ImageGenerationParams,
  ImageGenerationResponse,
  ListBatchesParams,
  ListFilesParams,
  Model,
  MessageCitation,
  ProviderCapabilities,
  ProviderMetadata,
  ProviderOptions,
  Response,
  ResponsesParams,
  ResponseStreamEvent,
  SpeechParams,
  Tool,
  ToolCall,
  ToolCallDelta,
  UploadFileParams,
  VideoGenerationParams,
  VideoJob,
} from "../types.js";
import { downloadVideoUrl } from "../video.js";
import {
  compactObject,
  getEnvironmentVariable,
  isAsyncIterable,
  isFunction,
  timeoutMilliseconds,
  unixTimestamp,
  isJsonValue,
  iterateClosing,
  parseJsonValue as validateJsonValue,
  resolveOutputTokenLimit,
  resolvedMaxRetries,
} from "../utils.js";
import { BaseProvider } from "./base.js";
import {
  convertInteractionToResponse,
  convertResponsesParams,
  interactionsApiVersion,
  transportCreateParams,
  type GeminiInteraction,
  type GeminiInteractionCreateParams,
} from "./gemini-interactions.js";
import { convertInteractionStream } from "./gemini-interactions-stream.js";
import { convertSpeechParams, speechBytes } from "./gemini-speech.js";
import { convertInteractionToVideoJob, convertVideoParams } from "./gemini-video.js";
import {
  convertResponsesToImages,
  editRequest,
  generationRequest,
  type GeminiImageRequest,
} from "./gemini-image.js";
import {
  deleteGeminiFile,
  downloadGeminiFile,
  listGeminiFiles,
  retrieveGeminiFile,
  uploadGeminiFile,
  type GeminiFileAuth,
} from "./gemini-files.js";
import { completeProviderMetadata } from "../provider-metadata.js";
import {
  geminiCacheIdentity,
  openStreamWithContextCache,
  prepareContextCache,
  reportCacheWrite,
  sendWithContextCache,
  type ContextCacheUse,
  type GeminiCacheIdentity,
  type GeminiContextCacheRequest,
} from "./gemini-context-cache.js";

const INLINE_DATA_LIMIT_BYTES = 20 * 1024 * 1024;
const SKIP_THOUGHT_SIGNATURE_VALIDATOR = "skip_thought_signature_validator";
const SYNTHETIC_CODE_EXECUTION_ID_PREFIX = "code_exec_";
const SYNTHETIC_TOOL_CALL_ID_PREFIX = "call_anyllm_";
const FUNCTION_RESPONSE_MIME_TYPES = new Set([
  "application/pdf",
  "image/jpeg",
  "image/png",
  "image/webp",
  "text/plain",
]);
const GEMINI_MAJOR_VERSION = /(?:^|\/)gemini-(\d+)/u;
const MODEL_RESOURCE_PREFIX = /^(?:publishers\/google\/)?models\//u;

type GeminiThinkingLevel = "HIGH" | "LOW" | "MEDIUM" | "MINIMAL" | "XHIGH";

const reasoningBudgets = {
  high: 24_576,
  low: 1_024,
  max: 32_768,
  medium: 8_192,
  minimal: 1_024,
  xhigh: 32_768,
} as const;

const reasoningEffortToThinkingLevels = {
  high: "HIGH",
  low: "LOW",
  max: "HIGH",
  medium: "MEDIUM",
  minimal: "MINIMAL",
  xhigh: "HIGH",
} as const satisfies Record<string, GeminiThinkingLevel>;

const allThinkingLevels = new Set<GeminiThinkingLevel>(["HIGH", "LOW", "MEDIUM", "MINIMAL"]);

const thinkingLevelsByModel: [string, ReadonlySet<GeminiThinkingLevel>][] = [
  ["gemini-helium", new Set([...allThinkingLevels, "XHIGH"])],
  ["gemini-4-neon", new Set(["LOW", "MEDIUM", "HIGH", "XHIGH"])],
  ["gemini-4-hydrogen", new Set(["LOW", "MEDIUM", "HIGH", "XHIGH"])],
  ["gemini-4-carbon", new Set(["LOW", "MEDIUM", "HIGH"])],
  ["gemini-4-argon", new Set(["LOW", "MEDIUM", "HIGH"])],
  ["gemini-3.8-flash", new Set(["HIGH", "LOW", "MEDIUM"])],
  ["gemini-3.7-flash", new Set(["HIGH", "LOW", "MEDIUM"])],
  ["gemini-3.6-flash", allThinkingLevels],
  ["gemini-3.5-flash", allThinkingLevels],
  ["gemini-3.5-flash-lite", allThinkingLevels],
  ["gemini-3.1-flash-lite", allThinkingLevels],
  ["gemini-3.1-pro-preview", new Set(["HIGH", "LOW", "MEDIUM"])],
  ["gemini-3.1-flash-image", new Set(["HIGH", "MINIMAL"])],
  ["gemini-3.1-flash-lite-image", new Set(["HIGH", "MINIMAL"])],
  ["gemini-3-flash-preview", allThinkingLevels],
];

const maxThinkingBudgetByModel: [string, number][] = [
  ["gemini-2.5-pro", 32_768],
  ["gemini-2.5-flash", 24_576],
  ["gemini-2.5-flash-lite", 24_576],
];

const geminiCapabilities: ProviderCapabilities = {
  audioSpeech: true,
  audioTranscription: false,
  batch: true,
  completion: true,
  embedding: true,
  files: false,
  imageEdit: true,
  imageGeneration: true,
  listModels: true,
  messages: true,
  moderation: false,
  pdfInput: true,
  reasoning: true,
  rerank: false,
  responses: true,
  streaming: true,
  videoGeneration: true,
  vision: true,
};

const geminiFileOperations: FileOperation[] = ["delete", "list", "retrieve", "upload"];

export interface GeminiProviderConfig {
  documentationUrl?: string;
  envApiBase?: string;
  envApiKey?: string;
  name?: string;
  requiresApiKey?: boolean;
}

interface ConvertedMessages {
  contents: Content[];
  systemInstruction?: string;
}

interface StreamState {
  codeExecution: CodeExecutionState;
  created: number;
  emittedRoles: Set<number>;
  id: string;
  model: string;
  nextToolIndices: Map<number, number>;
}

class CodeExecutionState {
  executableCodeCount = 0;
  lastExecutableCodeId: string | undefined;
  lastOutputOwnerId: string | undefined;

  nextId(): string {
    return `${SYNTHETIC_CODE_EXECUTION_ID_PREFIX}${this.executableCodeCount}`;
  }
}

function asRecord<Value>(value: Value): JsonObject | undefined {
  return isObject(value) ? parseJsonObject(value) : undefined;
}

function isPlainObject<Value>(value: Value): value is Value & JsonObject {
  if (!isObject(value)) return false;
  // SAFETY: The provider contract establishes the asserted representation at this boundary.
  const proto = Object.getPrototypeOf(value) as object | null;
  return proto === Object.prototype || proto === null;
}

function isEncodedJson<Value>(value: Value): value is Value & (string | Uint8Array) {
  return isString(value) || value instanceof Uint8Array;
}

function decodeEncodedJson(value: string | Uint8Array): string {
  return isString(value) ? value : new TextDecoder("utf-8", { fatal: true }).decode(value);
}

function encodedJsonLength(value: string | Uint8Array): number {
  return isString(value) ? value.length : value.byteLength;
}

interface GeminiClientHttpOptions {
  apiVersion?: string;
  api_version?: string;
}

const DEFAULT_GEMINI_API_VERSION = "v1beta";
type GeminiHttpOptions = NonNullable<GoogleGenAIOptions["httpOptions"]>;

function geminiClientOptions(
  clientOptions: ProviderOptions["clientOptions"],
): { httpOptions?: GeminiClientHttpOptions } | undefined {
  if (!isJsonObject(clientOptions)) return undefined;
  const httpOptions = clientOptions.httpOptions;
  if (!isJsonObject(httpOptions)) return {};
  const http: GeminiClientHttpOptions = {};
  if (isString(httpOptions.apiVersion)) http.apiVersion = httpOptions.apiVersion;
  if (isString(httpOptions.api_version)) http.api_version = httpOptions.api_version;
  return { httpOptions: http };
}

function incomingGeminiHttpOptions(options: ProviderOptions): GeminiHttpOptions | undefined {
  // SAFETY: The provider contract establishes the asserted representation at this boundary.
  // oxlint-disable-next-line typescript/no-unnecessary-type-assertion -- TypeScript needs the SDK owner type after spreading generic JSON options.
  return ({ ...options.clientOptions } as GoogleGenAIOptions).httpOptions;
}

function namedGeminiApiVersion(httpOptions: GeminiHttpOptions | undefined): string | undefined {
  if (httpOptions === undefined) return undefined;
  if (isJsonObject(httpOptions)) {
    if (isString(httpOptions.apiVersion)) return httpOptions.apiVersion;
    if (isString(httpOptions.api_version)) return httpOptions.api_version;
    return undefined;
  }
  return isString(httpOptions.apiVersion) ? httpOptions.apiVersion : undefined;
}

function namedGeminiBaseUrl(httpOptions: GeminiHttpOptions | undefined): string | undefined {
  if (httpOptions === undefined) return undefined;
  if (isJsonObject(httpOptions)) {
    if (isString(httpOptions.baseUrl)) return httpOptions.baseUrl;
    if (isString(httpOptions.base_url)) return httpOptions.base_url;
    return undefined;
  }
  return isString(httpOptions.baseUrl) ? httpOptions.baseUrl : undefined;
}

function resolveApiKey(options: ProviderOptions): string {
  const apiKey =
    options.apiKey ??
    getEnvironmentVariable("GEMINI_API_KEY") ??
    getEnvironmentVariable("GOOGLE_API_KEY");
  if (apiKey === undefined) {
    throw new MissingApiKeyError("gemini", "GEMINI_API_KEY or GOOGLE_API_KEY");
  }
  return apiKey;
}

/** Map `maxRetries` onto genai `httpOptions.retryOptions` unless the caller already set one. */
export function geminiHttpOptionsWithRetries(
  httpOptions: GoogleGenAIOptions["httpOptions"] | undefined,
  maxRetries: number | undefined,
): GoogleGenAIOptions["httpOptions"] | undefined {
  if (maxRetries === undefined) return httpOptions;
  const attempts = maxRetries + 1;
  if (httpOptions === undefined) return { retryOptions: { attempts } };
  if (isJsonObject(httpOptions)) {
    if (httpOptions.retryOptions !== undefined || httpOptions.retry_options !== undefined) {
      return httpOptions;
    }
    return { retryOptions: { attempts }, ...httpOptions };
  }
  if (httpOptions.retryOptions === undefined) {
    return { ...httpOptions, retryOptions: { attempts } };
  }
  return httpOptions;
}

/**
 * Copy caller httpOptions, fill `baseUrl` from `apiBase`, and pin `v1beta` unless a version
 * is already named here or through `GOOGLE_GENAI_API_VERSION`.
 *
 * google-genai 3 (and later JS SDK defaults) moved from v1beta to v1, which does not carry
 * preview models. A client that names no version keeps v1beta, as before.
 * https://ai.google.dev/gemini-api/docs/api-versions
 */
export function geminiDeveloperHttpOptions(
  httpOptions: GeminiHttpOptions | undefined,
  apiBase: string | undefined,
  maxRetries: number | undefined,
): GeminiHttpOptions {
  const copied: GeminiHttpOptions = httpOptions === undefined ? {} : { ...httpOptions };
  const withBase: GeminiHttpOptions =
    apiBase !== undefined && namedGeminiBaseUrl(copied) === undefined
      ? { ...copied, baseUrl: apiBase }
      : copied;
  const withVersion: GeminiHttpOptions =
    namedGeminiApiVersion(withBase) === undefined &&
    getEnvironmentVariable("GOOGLE_GENAI_API_VERSION") === undefined
      ? { ...withBase, apiVersion: DEFAULT_GEMINI_API_VERSION }
      : withBase;
  return geminiHttpOptionsWithRetries(withVersion, maxRetries) ?? withVersion;
}

function mergeClientOptions(
  options: ProviderOptions,
  apiBase: string | undefined,
): GoogleGenAIOptions {
  // SAFETY: The provider contract establishes the asserted representation at this boundary.
  // oxlint-disable-next-line typescript/no-unnecessary-type-assertion -- TypeScript needs the SDK owner type after spreading generic JSON options.
  const clientOptions = {
    ...options.clientOptions,
  } as GoogleGenAIOptions;
  const httpOptions = geminiDeveloperHttpOptions(
    clientOptions.httpOptions,
    apiBase,
    resolvedMaxRetries(options),
  );
  return {
    ...clientOptions,
    apiKey: resolveApiKey(options),
    httpOptions: {
      ...httpOptions,
      fetch: originBoundFetch(httpOptions.fetch),
    },
  };
}

function inferMimeType(value: string | undefined, fallback: string): string {
  if (value === undefined) return fallback;
  const path = value.toLowerCase().split(/[?#]/u, 1)[0] ?? "";
  const mappings: [string, string][] = [
    [".apng", "image/apng"],
    [".avif", "image/avif"],
    [".gif", "image/gif"],
    [".heic", "image/heic"],
    [".heif", "image/heif"],
    [".jpeg", "image/jpeg"],
    [".jpg", "image/jpeg"],
    [".png", "image/png"],
    [".svg", "image/svg+xml"],
    [".webp", "image/webp"],
    [".pdf", "application/pdf"],
    [".aac", "audio/aac"],
    [".flac", "audio/flac"],
    [".m4a", "audio/mp4"],
    [".mp3", "audio/mpeg"],
    [".ogg", "audio/ogg"],
    [".wav", "audio/wav"],
    [".mp4", "video/mp4"],
    [".webm", "video/webm"],
  ];
  return mappings.find(([extension]) => path.endsWith(extension))?.[1] ?? fallback;
}

function decodedBase64Size(encoded: string): number {
  const padding = encoded.endsWith("==") ? 2 : encoded.endsWith("=") ? 1 : 0;
  return Math.trunc((encoded.length * 3) / 4) - padding;
}

function decodeBase64(encoded: string, field: string): void {
  if (encoded.length === 0) {
    throw new TypeError(`${field} must contain base64 data.`);
  }
  if (decodedBase64Size(encoded) > INLINE_DATA_LIMIT_BYTES) {
    throw new TypeError(`${field} exceeds Gemini's 20 MB inline-data limit.`);
  }
  if (!/^[A-Za-z\d+/]*={0,2}$/u.test(encoded)) {
    throw new TypeError(`${field} contains invalid base64 data.`);
  }
  const decoded = Buffer.from(encoded, "base64");
  const normalizedInput = encoded.replace(/=+$/u, "");
  const normalizedOutput = decoded.toString("base64").replace(/=+$/u, "");
  if (normalizedInput !== normalizedOutput) {
    throw new TypeError(`${field} contains invalid base64 data.`);
  }
}

function parseDataUrl(value: string, field: string) {
  const match = /^data:([^;,]+);base64,([A-Za-z\d+/]*={0,2})$/u.exec(value);
  if (match?.[1] === undefined || match[2] === undefined) {
    throw new TypeError(`${field} must be a valid base64 data URL.`);
  }
  decodeBase64(match[2], field);
  return { data: match[2], mimeType: match[1] };
}

function inlineData(data: string, mimeType: string, field: string) {
  decodeBase64(data, field);
  return { data, mimeType };
}

function inputAudioPart(audio: JsonValue | undefined, provider: string): Part {
  const record = isObject(audio) && !Array.isArray(audio) ? audio : {};
  const data = "data" in record && isString(record.data) ? record.data : undefined;
  const format = "format" in record && isString(record.format) ? record.format : undefined;
  if (data === undefined || format === undefined || format.length === 0) {
    throw new InvalidRequestError(
      "input_audio.data and input_audio.format are required for audio content",
      { provider },
    );
  }
  if (data.startsWith("data:")) return { inlineData: parseDataUrl(data, "input_audio.data") };
  return { inlineData: inlineData(data, `audio/${format.toLowerCase()}`, "input_audio.data") };
}

function imagePart(value: string): Part {
  if (value.startsWith("data:")) return { inlineData: parseDataUrl(value, "image_url.url") };
  return {
    fileData: { fileUri: value, mimeType: inferMimeType(value, "image/jpeg") },
  };
}

function filePart(file: { file_data?: string; file_id?: string; filename?: string }): Part {
  const value = file.file_data ?? file.file_id;
  if (value === undefined || value.length === 0) {
    throw new TypeError("Gemini file content requires file.file_data or file.file_id.");
  }
  if (value.startsWith("data:")) return { inlineData: parseDataUrl(value, "file.file_data") };
  return {
    fileData: {
      fileUri: value,
      mimeType: inferMimeType(file.filename ?? value, "application/octet-stream"),
    },
  };
}

function contentParts(content: ChatMessage["content"], provider: string): Part[] {
  if (isString(content)) return [{ text: content }];
  if (content === null) return [];

  return content.flatMap((part): Part[] => {
    if (part.type === "text" && "text" in part && isString(part.text)) {
      return [{ text: part.text }];
    }
    if (part.type === "image_url" && "image_url" in part) {
      // SAFETY: The provider contract establishes the asserted representation at this boundary.
      const imageUrl = part.image_url as string | { url: string };
      return [imagePart(isString(imageUrl) ? imageUrl : imageUrl.url)];
    }
    if (part.type === "file" && "file" in part) {
      // SAFETY: The provider contract establishes the asserted representation at this boundary.
      return [
        filePart(
          part.file as {
            file_data?: string;
            file_id?: string;
            filename?: string;
          },
        ),
      ];
    }
    if (part.type === "input_audio" && "input_audio" in part) {
      return [inputAudioPart(part.input_audio, provider)];
    }
    return [];
  });
}

function thoughtSignature(value: JsonValue | undefined): string | undefined {
  const google = asRecord(asRecord(value)?.google);
  const signature = google?.thoughtSignature ?? google?.thought_signature;
  return isString(signature) && signature.length > 0 ? signature : undefined;
}

function enumValue<Value>(value: Value, fallback: string): string {
  if (value === undefined || value === null) return fallback;
  if (isString(value)) return value;
  if (isNumber(value) || isBoolean(value)) return String(value);
  if (isObject(value) && "value" in value) {
    const inner = value.value;
    if (isString(inner) || isNumber(inner) || isBoolean(inner)) return String(inner);
  }
  return fallback;
}

function codeExecutionItem(part: Part, state: CodeExecutionState): JsonObject | undefined {
  if (part.executableCode !== undefined) {
    const executable = part.executableCode;
    const codeId =
      isString(executable.id) && executable.id.length > 0 ? executable.id : state.nextId();
    state.executableCodeCount += 1;
    state.lastExecutableCodeId = codeId;
    state.lastOutputOwnerId = codeId;
    return {
      code: executable.code ?? "",
      id: codeId,
      language: enumValue(executable.language, "LANGUAGE_UNSPECIFIED"),
      type: "executable_code",
    };
  }
  if (part.codeExecutionResult !== undefined) {
    const result = part.codeExecutionResult;
    const resultId =
      isString(result.id) && result.id.length > 0
        ? result.id
        : (state.lastExecutableCodeId ?? state.nextId());
    if (state.executableCodeCount > 0) state.lastOutputOwnerId = resultId;
    return {
      id: resultId,
      outcome: enumValue(result.outcome, "OUTCOME_UNSPECIFIED"),
      output: result.output ?? "",
      type: "code_execution_result",
    };
  }
  const blob = part.inlineData;
  if (state.lastOutputOwnerId === undefined || blob === undefined) return undefined;
  const bytes = inlineDataBytes(blob.data);
  if (bytes === undefined) return undefined;
  return {
    data: bytes.toString("base64"),
    id: state.lastOutputOwnerId,
    mime_type: blob.mimeType ?? "",
    type: "code_execution_output",
  };
}

function mergeCodeExecution(
  extraContent: JsonObject | undefined,
  codeExecution: JsonObject[],
): JsonObject | undefined {
  if (codeExecution.length === 0) return extraContent;
  const google = asRecord(extraContent?.google) ?? {};
  return { ...extraContent, google: { ...google, code_execution: codeExecution } };
}

function replayCodeExecutionId(value: JsonValue | undefined): string | undefined {
  if (
    !isString(value) ||
    value.length === 0 ||
    value.startsWith(SYNTHETIC_CODE_EXECUTION_ID_PREFIX)
  ) {
    return undefined;
  }
  return value;
}

function codeExecutionParts(message: ChatMessage): Part[] {
  const items = asRecord(message.extraContent)?.google;
  const list = asRecord(items)?.code_execution;
  if (!Array.isArray(list)) return [];
  const parts: Part[] = [];
  for (const item of list) {
    if (!isObject(item) || Array.isArray(item)) continue;
    const record = parseJsonObject(item);
    const id = replayCodeExecutionId(record.id);
    if (record.type === "executable_code") {
      const executableCode: NonNullable<Part["executableCode"]> = {};
      if (isString(record.code)) executableCode.code = record.code;
      if (isString(record.language)) {
        // SAFETY: The provider contract establishes the asserted representation at this boundary.
        executableCode.language = record.language as Language;
      }
      if (id !== undefined) executableCode.id = id;
      parts.push({ executableCode });
    } else if (record.type === "code_execution_result") {
      const codeExecutionResult: NonNullable<Part["codeExecutionResult"]> = {};
      if (isString(record.outcome)) {
        // SAFETY: The provider contract establishes the asserted representation at this boundary.
        codeExecutionResult.outcome = record.outcome as Outcome;
      }
      if (isString(record.output)) codeExecutionResult.output = record.output;
      if (id !== undefined) codeExecutionResult.id = id;
      parts.push({ codeExecutionResult });
    }
  }
  return parts;
}

function systemInstructionText(message: ChatMessage): string {
  if (isString(message.content)) return message.content;
  return (message.content ?? [])
    .flatMap((part) => (part.type === "text" && isString(part.text) ? [part.text] : []))
    .join("");
}

function enableServerSideToolInvocations(
  tools: GeminiTool[] | undefined,
  toolConfig: GenerateContentConfig["toolConfig"],
): GenerateContentConfig["toolConfig"] {
  if (tools === undefined) return toolConfig;
  const hasFunctions = tools.some((tool) => (tool.functionDeclarations?.length ?? 0) > 0);
  const hasBuiltIn = tools.some((tool) =>
    Object.entries(tool).some(
      ([key, value]) => key !== "functionDeclarations" && value !== undefined,
    ),
  );
  if (!(hasFunctions && hasBuiltIn)) return toolConfig;
  return { ...toolConfig, includeServerSideToolInvocations: true };
}

function parseJsonValue(value: string | Uint8Array): JsonValue {
  return validateJsonValue(JSON.parse(decodeEncodedJson(value)), "Gemini JSON value");
}

function parseFunctionArguments<Value>(
  value: Value,
  functionName: string,
  provider: string,
): JsonObject {
  if (isEncodedJson(value)) {
    if (encodedJsonLength(value) === 0) return {};
    try {
      const parsed = parseJsonValue(value);
      return isPlainObject(parsed) ? parsed : { value: parsed };
    } catch (error) {
      throw new InvalidRequestError(
        `Tool call arguments for '${functionName}' must be valid JSON`,
        { cause: error, provider },
      );
    }
  }
  return isPlainObject(value) ? value : {};
}

function normalizeToolResponse<Value>(response: Value): JsonObject {
  if (isPlainObject(response)) return response;
  return { result: isJsonValue(response) ? response : JSON.stringify(response) };
}

function decodeToolContent<Value>(content: Value): JsonValue {
  if (!isEncodedJson(content)) return validateJsonValue(content, "Gemini tool result");
  try {
    return parseJsonValue(content);
  } catch {
    return validateJsonValue(content, "Gemini tool result");
  }
}

function geminiToolCallId(
  functionCall: { id?: string },
  responseId: string | undefined,
  index: number,
): string {
  if (isString(functionCall.id) && functionCall.id.length > 0) return functionCall.id;
  if (responseId !== undefined && responseId.length > 0) {
    return `${SYNTHETIC_TOOL_CALL_ID_PREFIX}${responseId}_${String(index)}`;
  }
  return `${SYNTHETIC_TOOL_CALL_ID_PREFIX}${randomUUID().replaceAll("-", "")}`;
}

function shouldSendToolCallId(id: string | undefined, idCounts: Map<string, number>): boolean {
  if (id === undefined || id.length === 0) return false;
  if (id.startsWith(SYNTHETIC_TOOL_CALL_ID_PREFIX)) return false;
  return (idCounts.get(id) ?? 0) === 1;
}

function supportsMultimodalFunctionResponses(model: string | undefined): boolean {
  const match = GEMINI_MAJOR_VERSION.exec(model ?? "");
  const major = match?.[1];
  return major !== undefined && Number.parseInt(major, 10) >= 3;
}

function dataUriMimeType(dataUri: string): string {
  return dataUri.slice("data:".length).split(",", 1)[0]?.split(";", 1)[0]?.toLowerCase() ?? "";
}

function toolBlockDataUri(block: JsonValue): string | undefined {
  if (!isPlainObject(block)) return undefined;
  const record = block;
  if (record.type === "image_url") {
    const source = record.image_url;
    const url = isString(source)
      ? source
      : isObject(source)
        ? parseJsonObject(source).url
        : undefined;
    return isString(url) && url.startsWith("data:") ? url : undefined;
  }
  if (record.type === "file") {
    const source = record.file;
    const data = isObject(source) ? parseJsonObject(source).file_data : undefined;
    return isString(data) && data.startsWith("data:") ? data : undefined;
  }
  return undefined;
}

function extractFunctionResponseMedia(content: JsonValue[]) {
  const response: JsonValue[] = [];
  const media: FunctionResponsePart[] = [];
  for (const block of content) {
    const dataUri = toolBlockDataUri(block);
    if (dataUri === undefined || !FUNCTION_RESPONSE_MIME_TYPES.has(dataUriMimeType(dataUri))) {
      response.push(block);
      continue;
    }
    const fieldName =
      isPlainObject(block) && block.type === "image_url" ? "image_url.url" : "file.file_data";
    const parsed = parseDataUrl(dataUri, fieldName);
    media.push({
      inlineData: {
        data: parsed.data,
        mimeType: parsed.mimeType,
      },
    });
  }
  return { media, response };
}

function functionResponse(
  value: ChatMessage,
  namesById: Map<string, string>,
  sentCallIds: Set<string>,
  multimodal: boolean,
): Part {
  let decoded: JsonValue = decodeToolContent(value.content);
  let media: FunctionResponsePart[] | undefined;
  if (multimodal && Array.isArray(decoded)) {
    const extracted = extractFunctionResponseMedia(decoded);
    decoded = extracted.response;
    media = extracted.media.length === 0 ? undefined : extracted.media;
  }
  const response = normalizeToolResponse(decoded);
  const id = value.toolCallId;
  const name = value.name ?? (id === undefined ? undefined : namesById.get(id)) ?? "unknown";
  return {
    functionResponse: {
      ...includeWhen(id !== undefined && sentCallIds.has(id), { id }),
      name,
      response,
      ...includeWhen(media !== undefined, { parts: media }),
    },
  };
}

function insertByOrder<T>(items: T[], orders: number[], position: number, item: T): void {
  let index = orders.findIndex((order) => order > position);
  if (index === -1) index = items.length;
  items.splice(index, 0, item);
  orders.splice(index, 0, position);
}

function assistantParts(
  message: ChatMessage,
  namesById: Map<string, string>,
  idCounts: Map<string, number>,
  sentCallIds: Set<string>,
  callOrder: Map<string, number>,
  provider: string,
): Part[] {
  const parts: Part[] = [];
  const messageSignature = thoughtSignature(message.extraContent);
  if (isString(message.reasoning) && message.reasoning.length > 0) {
    parts.push({
      text: message.reasoning,
      thought: true,
    });
  }
  const replayedCode = codeExecutionParts(message);
  parts.push(...replayedCode);
  const hasToolCalls = (message.toolCalls ?? []).length > 0;
  const skipEmptyText =
    (replayedCode.length > 0 || hasToolCalls) &&
    (message.content === null || (isString(message.content) && message.content.length === 0));
  const content = skipEmptyText
    ? []
    : Array.isArray(message.content) &&
        !hasToolCalls &&
        message.content.every((part) => part.type === "text" || part.type === "refusal")
      ? [
          {
            text: message.content
              .map((part) =>
                part.type === "text" && "text" in part && isString(part.text)
                  ? part.text
                  : "refusal" in part && isString(part.refusal)
                    ? part.refusal
                    : "",
              )
              .join(""),
          },
        ]
      : contentParts(message.content, provider);
  if (messageSignature !== undefined) {
    const signedPart = [...content].reverse().find((part) => part.text !== undefined);
    if (signedPart !== undefined) signedPart.thoughtSignature = messageSignature;
  }
  parts.push(...content);

  for (const [index, toolCall] of (message.toolCalls ?? []).entries()) {
    namesById.set(toolCall.id, toolCall.function.name);
    callOrder.set(toolCall.id, callOrder.get(toolCall.id) ?? index);
    const sentId = shouldSendToolCallId(toolCall.id, idCounts) ? toolCall.id : undefined;
    if (sentId !== undefined) sentCallIds.add(sentId);
    const signature = thoughtSignature(toolCall.extraContent);
    parts.push({
      functionCall: {
        args: parseFunctionArguments(toolCall.function.arguments, toolCall.function.name, provider),
        ...includeWhen(sentId !== undefined, { id: sentId }),
        name: toolCall.function.name,
      },
      ...includeWhen(!(signature === undefined && index !== 0), {
        thoughtSignature: signature ?? SKIP_THOUGHT_SIGNATURE_VALIDATOR,
      }),
    });
  }
  return parts;
}

function pendingFunctionResponseParts(contents: Content[]): Part[] | undefined {
  const last = contents.at(-1);
  if (last?.role !== "user" || last.parts === undefined || last.parts.length === 0) {
    return undefined;
  }
  if (last.parts.some((part) => part.functionResponse === undefined)) return undefined;
  return last.parts;
}

function convertMessages(
  messages: ChatMessage[],
  provider: string,
  model?: string,
): ConvertedMessages {
  const systemInstruction = messages
    .filter((message) => message.role === "developer" || message.role === "system")
    .map(systemInstructionText)
    .filter((value) => value.length > 0)
    .join("\n");
  const namesById = new Map<string, string>();
  const contents: Content[] = [];
  const idCounts = new Map<string, number>();
  for (const message of messages) {
    if (message.role !== "assistant") continue;
    for (const toolCall of message.toolCalls ?? []) {
      idCounts.set(toolCall.id, (idCounts.get(toolCall.id) ?? 0) + 1);
    }
  }
  const multimodal = supportsMultimodalFunctionResponses(model);
  let callOrder = new Map<string, number>();
  let sentCallIds = new Set<string>();
  let pendingOrder: number[] = [];

  for (const message of messages) {
    if (message.role === "developer" || message.role === "system") continue;
    if (message.role === "assistant") {
      callOrder = new Map();
      sentCallIds = new Set();
      contents.push({
        parts: assistantParts(message, namesById, idCounts, sentCallIds, callOrder, provider),
        role: "model",
      });
      continue;
    }
    if (message.role === "tool") {
      const part = functionResponse(message, namesById, sentCallIds, multimodal);
      const pending = pendingFunctionResponseParts(contents);
      const position = callOrder.get(message.toolCallId ?? "") ?? callOrder.size;
      if (pending !== undefined) insertByOrder(pending, pendingOrder, position, part);
      else {
        contents.push({ parts: [part], role: "user" });
        pendingOrder = [position];
      }
      continue;
    }
    contents.push({ parts: contentParts(message.content, provider), role: "user" });
  }

  if (contents.length === 0 && systemInstruction.length > 0) {
    return { contents: [{ parts: [{ text: systemInstruction }], role: "user" }] };
  }

  return systemInstruction.length === 0 ? { contents } : { contents, systemInstruction };
}

function convertFunctionTools(
  tools: Tool[] | undefined,
  provider: string,
): GeminiTool[] | undefined {
  if (tools === undefined) return undefined;
  const declarations = tools.flatMap((tool): NonNullable<GeminiTool["functionDeclarations"]> => {
    if (tool.type !== "function" || !("function" in tool)) return [];
    // SAFETY: The provider contract establishes the asserted representation at this boundary.
    const functionTool = tool as FunctionTool;
    return [
      {
        name: functionTool.function.name,
        parametersJsonSchema: functionTool.function.parameters ?? {
          additionalProperties: true,
          type: "object",
        },
        ...includeWhen(!(functionTool.function.description === undefined), {
          description: functionTool.function.description,
        }),
      },
    ];
  });
  const converted: GeminiTool[] =
    declarations.length === 0 ? [] : [{ functionDeclarations: declarations }];

  for (const tool of tools) {
    if (tool.type === "function") continue;
    const nativeAlias = (key: string): string => {
      if (key === "code_execution") return "codeExecution";
      if (key === "computer_use") return "computerUse";
      if (key === "enterprise_web_search") return "enterpriseWebSearch";
      if (key === "google_search") return "googleSearch";
      if (key === "google_search_retrieval") return "googleSearchRetrieval";
      if (key === "url_context") return "urlContext";
      return key;
    };
    const nativeTool: GeminiTool = {};
    for (const [key, value] of Object.entries(tool)) {
      const aliasedValue = isString(value) ? nativeAlias(value) : "";
      if (key === "type" && aliasedValue !== value) {
        Object.assign(nativeTool, { [aliasedValue]: {} });
        continue;
      }
      const nativeKey = nativeAlias(key);
      if (
        nativeKey === "codeExecution" ||
        nativeKey === "computerUse" ||
        nativeKey === "enterpriseWebSearch" ||
        nativeKey === "googleSearch" ||
        nativeKey === "googleSearchRetrieval" ||
        nativeKey === "retrieval" ||
        nativeKey === "urlContext"
      ) {
        Object.assign(nativeTool, { [nativeKey]: value });
      }
    }
    if (Object.keys(nativeTool).length === 0) {
      throw new InvalidRequestError(`Unsupported Gemini tool: ${JSON.stringify(tool)}`, {
        provider,
      });
    }
    converted.push(nativeTool);
  }
  return converted.length === 0 ? undefined : converted;
}

function toolFunctionName(value: JsonObject | undefined): string | undefined {
  const name = value?.name;
  return isString(name) && name.length > 0 ? name : undefined;
}

function allowedFunctionNames(value: JsonObject): string[] | undefined {
  if (value.type === "allowed_tools") {
    const allowed = asRecord(value.allowed_tools);
    if (allowed === undefined || allowed.mode !== "required" || !Array.isArray(allowed.tools)) {
      return undefined;
    }
    const names: string[] = [];
    for (const tool of allowed.tools) {
      const record = asRecord(tool);
      if (record === undefined || record.type !== "function") return undefined;
      const name = toolFunctionName(asRecord(record.function));
      if (name === undefined) return undefined;
      names.push(name);
    }
    return names.length === 0 ? undefined : names;
  }
  if (value.type === "function") {
    const name = toolFunctionName(asRecord(value.function));
    return name === undefined ? undefined : [name];
  }
  return undefined;
}

function convertToolChoice(
  value: CompletionParams["toolChoice"],
  provider: string,
): GenerateContentConfig["toolConfig"] {
  if (value === undefined) return undefined;
  if (value === "auto") {
    return { functionCallingConfig: { mode: FunctionCallingConfigMode.AUTO } };
  }
  if (value === "required") {
    return { functionCallingConfig: { mode: FunctionCallingConfigMode.ANY } };
  }
  if (value === "none") {
    return { functionCallingConfig: { mode: FunctionCallingConfigMode.NONE } };
  }
  if (value === "validated") {
    return {
      functionCallingConfig: { mode: FunctionCallingConfigMode.VALIDATED },
    };
  }
  if (isObject(value)) {
    const names = allowedFunctionNames(value);
    if (names !== undefined) {
      return {
        functionCallingConfig: {
          allowedFunctionNames: names,
          mode: FunctionCallingConfigMode.ANY,
        },
      };
    }
  }
  const description = isString(value) ? value : JSON.stringify(value);
  throw new UnsupportedParameterError(
    "toolChoice",
    provider,
    `Unsupported toolChoice: ${description}`,
  );
}

function structuredOutput(
  responseFormat: CompletionParams["responseFormat"],
): Partial<GenerateContentConfig> {
  if (
    responseFormat === undefined ||
    responseFormat.type === undefined ||
    responseFormat.type === null ||
    responseFormat.type === "text"
  ) {
    return {};
  }
  if (responseFormat.type === "json_object") return { responseMimeType: "application/json" };
  if (responseFormat.type !== "json_schema") {
    const type = isString(responseFormat.type) ? responseFormat.type : "unknown";
    throw new TypeError(`Unsupported Gemini responseFormat type: ${type}.`);
  }
  const jsonSchema = asRecord(responseFormat.json_schema);
  const schema = asRecord(jsonSchema?.schema);
  if (schema === undefined) {
    throw new TypeError("Gemini responseFormat.json_schema.schema must be an object.");
  }
  return { responseJsonSchema: schema, responseMimeType: "application/json" };
}

const GEMINI_CONTENT_FILTER_REFUSAL = "Response blocked by Gemini content filtering.";

function usesThinkingLevel(model: string): boolean {
  const match = /(?:^|\/)gemini-(\d+)(?:\.(\d+))?/iu.exec(model);
  return match?.[1] !== undefined && Number(match[1]) >= 3;
}

function matchesKnownModel(modelName: string, knownModel: string): boolean {
  if (modelName === knownModel) return true;
  if (!modelName.startsWith(knownModel)) return false;
  return /^(?:-\d+)+$/u.test(modelName.slice(knownModel.length));
}

function knownThinkingLevels(modelName: string): ReadonlySet<GeminiThinkingLevel> | undefined {
  for (const [knownModel, supportedLevels] of thinkingLevelsByModel) {
    if (matchesKnownModel(modelName, knownModel)) return supportedLevels;
  }
  return undefined;
}

function knownMaxThinkingBudget(modelName: string): number | undefined {
  for (const [knownModel, maxBudget] of maxThinkingBudgetByModel) {
    if (matchesKnownModel(modelName, knownModel)) return maxBudget;
  }
  return undefined;
}

function lookupNamedValue<Value>(table: Record<string, Value>, key: string): Value | undefined {
  for (const [name, value] of Object.entries(table)) {
    if (name === key) return value;
  }
  return undefined;
}

function thinkingLevelForEffort(
  effort: string,
  modelName: string,
): GeminiThinkingLevel | undefined {
  if (matchesKnownModel(modelName, "gemini-3.1-pro-preview") && effort === "minimal") return "LOW";
  return lookupNamedValue(reasoningEffortToThinkingLevels, effort);
}

function thinkingConfiguration(
  value: CompletionParams["reasoningEffort"],
  model: string,
  provider: string,
): GenerateContentConfig["thinkingConfig"] {
  if (value === undefined || value === "auto") return undefined;
  const modelName = model.split("/").at(-1)?.toLowerCase() ?? model.toLowerCase();
  const additionalMessage = `'${value}' is not available for model '${model}'.`;
  const supportedLevels = knownThinkingLevels(modelName);
  if (value === "none") {
    if (
      supportedLevels !== undefined ||
      usesThinkingLevel(model) ||
      matchesKnownModel(modelName, "gemini-2.5-pro")
    ) {
      throw new UnsupportedParameterError("reasoningEffort", provider, additionalMessage);
    }
    return { thinkingBudget: 0 };
  }
  if (supportedLevels !== undefined || usesThinkingLevel(model)) {
    const thinkingLevel =
      (value === "xhigh" || value === "max") && supportedLevels?.has("XHIGH") === true
        ? "XHIGH"
        : thinkingLevelForEffort(value, modelName);
    if (
      thinkingLevel === undefined ||
      (supportedLevels !== undefined && !supportedLevels.has(thinkingLevel))
    ) {
      throw new UnsupportedParameterError("reasoningEffort", provider, additionalMessage);
    }
    // SAFETY: The provider contract establishes the asserted representation at this boundary.
    return {
      includeThoughts: true,
      thinkingLevel,
    } as GenerateContentConfig["thinkingConfig"];
  }
  const mappedBudget = lookupNamedValue(reasoningBudgets, value);
  if (mappedBudget === undefined) {
    throw new UnsupportedParameterError("reasoningEffort", provider, additionalMessage);
  }
  const maxBudget = knownMaxThinkingBudget(modelName);
  return {
    includeThoughts: true,
    thinkingBudget: maxBudget === undefined ? mappedBudget : Math.min(mappedBudget, maxBudget),
  };
}

function promptWasBlocked(response: GenerateContentResponse): boolean {
  const reason = response.promptFeedback?.blockReason;
  return (
    reason !== undefined &&
    Object.values(BlockedReason).some((value) => value === reason) &&
    reason !== BlockedReason.BLOCKED_REASON_UNSPECIFIED
  );
}

function normalizeFinishReason(value: JsonValue | undefined, hasToolCalls: boolean): FinishReason {
  let normalized: FinishReason = null;
  if (value === GeminiFinishReason.STOP) normalized = "stop";
  else if (value === GeminiFinishReason.MAX_TOKENS) normalized = "length";
  else if (
    value === GeminiFinishReason.SAFETY ||
    value === GeminiFinishReason.RECITATION ||
    value === GeminiFinishReason.BLOCKLIST ||
    value === GeminiFinishReason.PROHIBITED_CONTENT ||
    value === GeminiFinishReason.SPII ||
    value === GeminiFinishReason.IMAGE_SAFETY ||
    value === GeminiFinishReason.IMAGE_PROHIBITED_CONTENT ||
    value === GeminiFinishReason.IMAGE_RECITATION
  ) {
    normalized = "content_filter";
  }
  // Only a terminal chunk (one that already mapped a Gemini finish reason) reports tool_calls.
  // Gemini can send the function call and STOP in separate chunks; a client that runs tools on
  // every "tool_calls" chunk would otherwise run them twice.
  if (
    hasToolCalls &&
    normalized !== null &&
    normalized !== "length" &&
    normalized !== "content_filter"
  ) {
    return "tool_calls";
  }
  return normalized;
}

function tokensByModality(
  ...lists: ({ modality?: string; tokenCount?: number }[] | undefined)[]
): Map<string, number> {
  const totals = new Map<string, number>();
  for (const list of lists) {
    for (const count of list ?? []) {
      if (count.modality === undefined || !count.tokenCount) continue;
      const key = count.modality;
      totals.set(key, (totals.get(key) ?? 0) + count.tokenCount);
    }
  }
  return totals;
}

function groundingCitations(candidate: Candidate): MessageCitation[] {
  return (candidate.groundingMetadata?.groundingChunks ?? []).flatMap((chunk) => {
    const uri = chunk.web?.uri;
    return isString(uri) && uri.length > 0
      ? [
          {
            url: uri,
            title: isString(chunk.web?.title) && chunk.web.title.length > 0 ? chunk.web.title : uri,
          },
        ]
      : [];
  });
}

function embedContents(
  input: EmbeddingParams["input"],
  provider: string,
): string | string[] | Content[] {
  if (isString(input)) return input;
  if (!Array.isArray(input))
    throw new InvalidRequestError("Embedding input must be a string or a list", { provider });
  if (provider !== "gemini") {
    if (input.every(isString)) return input;
    throw new UnsupportedParameterError("multimodal embedding input", provider);
  }
  return input.map((item, index) => {
    if (isString(item)) return { parts: [{ text: item }] };
    if (!Array.isArray(item) || item.length === 0)
      throw new InvalidRequestError(
        `Gemini embedding input ${index} must be a string or an array of strings or a nonempty content-part list.`,
        { provider },
      );
    const parts: Part[] = [];
    for (const part of item) {
      if (!isJsonObject(part))
        throw new InvalidRequestError(
          `Gemini embedding input ${index} contains an invalid content part; expected string or an array of strings or content parts.`,
          { provider },
        );
      if (part.type === "text" && isString(part.text)) parts.push({ text: part.text });
      else if (part.type === "image_url") {
        const uri = isString(part.image_url) ? part.image_url : asRecord(part.image_url)?.url;
        if (!isString(uri) || uri.length === 0)
          throw new InvalidRequestError("image_url.url is required", { provider });
        parts.push(imagePart(uri));
      } else if (part.type === "input_audio")
        parts.push(inputAudioPart(part.input_audio, provider));
      else if (part.type === "file") {
        const file = asRecord(part.file);
        if (file === undefined || !(isString(file.file_data) || isString(file.file_id)))
          throw new InvalidRequestError("file.file_data or file.file_id is required", { provider });
        parts.push(
          filePart(
            compactObject({
              file_data: isString(file.file_data) ? file.file_data : undefined,
              file_id: isString(file.file_id) ? file.file_id : undefined,
              filename: isString(file.filename) ? file.filename : undefined,
            }),
          ),
        );
      } else if (part.type === "video_url") {
        const uri = isString(part.video_url) ? part.video_url : asRecord(part.video_url)?.url;
        if (!isString(uri) || uri.length === 0)
          throw new InvalidRequestError("video_url.url is required", { provider });
        parts.push(
          uri.startsWith("data:")
            ? { inlineData: parseDataUrl(uri, "video_url.url") }
            : { fileData: { fileUri: uri, mimeType: inferMimeType(uri, "video/mp4") } },
        );
      } else
        throw new InvalidRequestError(
          `Unsupported embedding content part ${JSON.stringify(part.type)}`,
          {
            provider,
          },
        );
    }
    return { parts };
  });
}

/** Current SDK may omit top-level usage; preserve it when available and otherwise sum statistics. */
function embeddingPromptTokens(response: EmbedContentResponse): number | undefined {
  const usage =
    "usageMetadata" in response && isJsonObject(response.usageMetadata)
      ? response.usageMetadata
      : undefined;
  const reported = usage?.promptTokenCount ?? usage?.prompt_token_count;
  if (isNumber(reported)) return reported;
  const counts = (response.embeddings ?? []).flatMap((item) =>
    isNumber(item.statistics?.tokenCount) ? [item.statistics.tokenCount] : [],
  );
  return counts.length === 0 ? undefined : counts.reduce((sum, count) => sum + count, 0);
}

function webSearchQueryCount(response: GenerateContentResponse): number {
  let total = 0;
  for (const candidate of response.candidates ?? []) {
    const queries = candidate.groundingMetadata?.webSearchQueries;
    if (Array.isArray(queries)) total += queries.length;
  }
  return total;
}

function normalizeUsage(response: GenerateContentResponse): CompletionUsage | undefined {
  const value = response.usageMetadata;
  if (value === undefined) return undefined;
  // Gemini excludes tool-use prompt tokens from promptTokenCount but includes
  // them in totalTokenCount. OpenAI-shaped usage folds that category into promptTokens.
  const promptTokens = (value.promptTokenCount ?? 0) + (value.toolUsePromptTokenCount ?? 0);
  const completionTokens = (value.candidatesTokenCount ?? 0) + (value.thoughtsTokenCount ?? 0);
  const totalTokens = value.totalTokenCount ?? promptTokens + completionTokens;
  const outputModalities = tokensByModality(value.candidatesTokensDetails);
  const audioTokens = outputModalities.get(MediaModality.AUDIO) ?? outputModalities.get("AUDIO");
  const imageTokens = outputModalities.get(MediaModality.IMAGE) ?? outputModalities.get("IMAGE");
  const completionTokensDetails =
    value.thoughtsTokenCount === undefined && audioTokens === undefined && imageTokens === undefined
      ? undefined
      : {
          ...includeWhen(value.thoughtsTokenCount !== undefined, {
            reasoningTokens: value.thoughtsTokenCount,
          }),
          ...includeWhen(audioTokens !== undefined, { audioTokens }),
          ...includeWhen(imageTokens !== undefined, { imageTokens }),
        };
  const inputAudioTokens = tokensByModality(
    value.promptTokensDetails,
    value.toolUsePromptTokensDetails,
  );
  const promptAudio = inputAudioTokens.get(MediaModality.AUDIO) ?? inputAudioTokens.get("AUDIO");
  const cachedAudio = tokensByModality(value.cacheTokensDetails).get(MediaModality.AUDIO);
  const promptTokensDetails =
    value.cachedContentTokenCount === undefined &&
    promptAudio === undefined &&
    cachedAudio === undefined
      ? undefined
      : {
          ...includeWhen(value.cachedContentTokenCount !== undefined, {
            cachedTokens: value.cachedContentTokenCount,
          }),
          ...includeWhen(promptAudio !== undefined, { audioTokens: promptAudio }),
          ...includeWhen(cachedAudio !== undefined, { cachedAudioTokens: cachedAudio }),
        };
  const webSearchRequests = webSearchQueryCount(response);
  return {
    completionTokens,
    promptTokens,
    totalTokens,
    ...includeWhen(!(completionTokensDetails === undefined), { completionTokensDetails }),
    ...includeWhen(!(promptTokensDetails === undefined), { promptTokensDetails }),
    ...includeWhen(webSearchRequests > 0, { serverToolUse: { webSearchRequests } }),
  };
}

function createdAt(value: string | undefined): number {
  if (value === undefined) return unixTimestamp();
  const parsed = Date.parse(value);
  return Number.isNaN(parsed) ? unixTimestamp() : Math.floor(parsed / 1_000);
}

type GeminiInlinePayload = string | Uint8Array | undefined;

function inlineDataBytes(data: GeminiInlinePayload): Buffer | undefined {
  if (data instanceof Uint8Array) {
    return data.byteLength === 0 ? undefined : Buffer.from(data);
  }
  if (!isString(data) || data.length === 0) return undefined;
  const decoded = Buffer.from(data, "base64");
  const normalizedInput = data.replace(/=+$/u, "");
  const normalizedOutput = decoded.toString("base64").replace(/=+$/u, "");
  if (normalizedInput !== normalizedOutput || decoded.byteLength === 0) return undefined;
  return decoded;
}

function wavFromPcm(pcm: Buffer, mimeType: string): Buffer {
  let rate = 24_000;
  for (const parameter of mimeType.split(";")) {
    const trimmed = parameter.trim();
    if (trimmed.startsWith("rate=")) {
      const parsed = Number.parseInt(trimmed.slice("rate=".length), 10);
      if (Number.isFinite(parsed) && parsed > 0) rate = parsed;
      break;
    }
  }
  const header = Buffer.alloc(44);
  header.write("RIFF", 0);
  header.writeUInt32LE(36 + pcm.length, 4);
  header.write("WAVE", 8);
  header.write("fmt ", 12);
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(1, 20);
  header.writeUInt16LE(1, 22);
  header.writeUInt32LE(rate, 24);
  header.writeUInt32LE(rate * 2, 28);
  header.writeUInt16LE(2, 32);
  header.writeUInt16LE(16, 34);
  header.write("data", 36);
  header.writeUInt32LE(pcm.length, 40);
  return Buffer.concat([header, pcm]);
}

function inlineDataImage(part: Part): ImageContent | undefined {
  const blob = part.inlineData;
  if (blob === undefined || !isString(blob.mimeType) || !blob.mimeType.startsWith("image/")) {
    return undefined;
  }
  const bytes = inlineDataBytes(blob.data);
  if (bytes === undefined) return undefined;
  return {
    type: "image_url",
    image_url: { url: `data:${blob.mimeType};base64,${bytes.toString("base64")}` },
  };
}

function inlineAudioBlob(part: Part): { data: Buffer; mimeType: string } | undefined {
  const blob = part.inlineData;
  if (blob === undefined || !isString(blob.mimeType) || !blob.mimeType.startsWith("audio/")) {
    return undefined;
  }
  const bytes = inlineDataBytes(blob.data);
  if (bytes === undefined) return undefined;
  return { data: bytes, mimeType: blob.mimeType };
}

function inlineDataAudio(
  blobs: { data: Buffer; mimeType: string }[],
  transcript: string,
  playable: boolean,
): ChatCompletionAudio | undefined {
  if (blobs.length === 0) return undefined;
  const combined = Buffer.concat(blobs.map((blob) => blob.data));
  const mimeType = blobs[0]?.mimeType ?? "";
  const data =
    playable && mimeType.startsWith("audio/L16") ? wavFromPcm(combined, mimeType) : combined;
  return {
    data: data.toString("base64"),
    expiresAt: 0,
    id: "google_genai_audio",
    transcript,
  };
}

function streamAudioDelta(audio: ChatCompletionAudio): ChatCompletionDeltaAudio {
  return {
    data: audio.data,
    ...includeWhen(audio.transcript.length > 0, { transcript: audio.transcript }),
  };
}

function completionParts(
  parts: Part[] | undefined,
  candidateIndex: number,
  codeExecutionState = new CodeExecutionState(),
  responseId?: string,
) {
  // An empty text part is still an answer: Gemini 3 answers a conversation
  // that ends on an assistant turn with "" and STOP.
  let content: string | null = null;
  let reasoning = "";
  let messageSignature: string | undefined;
  const audioBlobs: { data: Buffer; mimeType: string }[] = [];
  const images: ImageContent[] = [];
  const toolCalls: ToolCall[] = [];
  const codeExecution: JsonObject[] = [];

  for (const part of parts ?? []) {
    if (part.thought === true) {
      reasoning += part.text ?? "";
      continue;
    }
    if (part.functionCall !== undefined) {
      const index = toolCalls.length;
      const name = part.functionCall.name ?? "unknown";
      const signature = part.thoughtSignature;
      toolCalls.push({
        function: {
          arguments: JSON.stringify(part.functionCall.args ?? {}),
          name,
        },
        id: geminiToolCallId(part.functionCall, responseId, index),
        type: "function",
        ...includeWhen(!(signature === undefined), {
          extraContent: { google: { thoughtSignature: signature } },
        }),
      });
      continue;
    }
    const image = inlineDataImage(part);
    if (image !== undefined) images.push(image);
    const audioBlob = inlineAudioBlob(part);
    if (audioBlob !== undefined) audioBlobs.push(audioBlob);
    const codeItem = codeExecutionItem(part, codeExecutionState);
    if (codeItem !== undefined) codeExecution.push(codeItem);
    if (isString(part.text)) content = (content ?? "") + part.text;
    messageSignature = part.thoughtSignature ?? messageSignature;
  }

  const messageExtraContent = mergeCodeExecution(
    messageSignature === undefined ? undefined : { google: { thoughtSignature: messageSignature } },
    codeExecution,
  );

  return {
    audio: inlineDataAudio(audioBlobs, content ?? "", true),
    content,
    ...includeWhen(images.length > 0, { images }),
    ...includeWhen(!(messageExtraContent === undefined), { messageExtraContent }),
    ...includeWhen(!(reasoning.length === 0), { reasoning }),
    ...includeWhen(!(toolCalls.length === 0), { toolCalls }),
  };
}

function assertStructuredOutputCompleted(
  params: CompletionParams,
  result: ChatCompletion,
  provider: string,
): void {
  if (params.responseFormat === undefined || params.responseFormat.type === "text") return;
  const finishReason = result.choices[0]?.finishReason;
  if (finishReason === "length") {
    throw new ContextLengthExceededError(
      "Gemini truncated the structured output before it completed.",
      {
        provider,
      },
    );
  }
  if (finishReason === "content_filter") {
    throw new ContentFilterError("Gemini filtered the structured output before it completed.", {
      provider,
    });
  }
}

function geminiBatchStatus(state: JsonValue | undefined): BatchStatus {
  if (state === "JOB_STATE_SUCCEEDED" || state === "JOB_STATE_PARTIALLY_SUCCEEDED")
    return "completed";
  if (state === "JOB_STATE_FAILED") return "failed";
  if (state === "JOB_STATE_CANCELLING") return "cancelling";
  if (state === "JOB_STATE_CANCELLED") return "cancelled";
  if (state === "JOB_STATE_EXPIRED") return "expired";
  if (state === "JOB_STATE_QUEUED" || state === "JOB_STATE_PENDING") return "validating";
  return "in_progress";
}

function geminiBatchTimestamp(value: string | undefined): number {
  if (value === undefined) return 0;
  const parsed = Date.parse(value);
  return Number.isNaN(parsed) ? 0 : Math.floor(parsed / 1_000);
}

function normalizeGeminiBatch(job: BatchJob, provider: string): Batch {
  const successful = Number(job.completionStats?.successfulCount ?? 0);
  const failed = Number(job.completionStats?.failedCount ?? 0);
  const incomplete = Number(job.completionStats?.incompleteCount ?? 0);
  const outputFileId =
    job.outputInfo?.gcsOutputDirectory ??
    job.outputInfo?.bigqueryOutputTable ??
    job.dest?.gcsUri ??
    job.dest?.bigqueryUri ??
    job.dest?.fileName;
  const completedAt = geminiBatchTimestamp(job.endTime);
  const normalized: Batch = {
    completionWindow: "24h",
    createdAt: geminiBatchTimestamp(job.createTime),
    endpoint: "/v1/chat/completions",
    id: job.name ?? "",
    object: "batch",
    provider,
    status: geminiBatchStatus(job.state),
    raw: job,
    ...(outputFileId === undefined ? { outputFileId: null } : { outputFileId }),
    requestCounts: {
      completed: successful,
      failed,
      total: successful + failed + incomplete,
    },
  };
  if (completedAt !== 0) normalized.completedAt = completedAt;
  if (job.displayName !== undefined) normalized.metadata = { displayName: job.displayName };
  if (job.model !== undefined) normalized.model = job.model;
  return normalized;
}

function inlinedBatchRequest(entry: JsonObject, provider: string): InlinedRequest {
  const body = parseJsonObject(entry.body ?? {});
  // SAFETY: The provider contract establishes the asserted representation at this boundary.
  const messages = Array.isArray(body.messages)
    ? // SAFETY: Batch JSONL messages are validated by convertMessages before SDK submission.
      (body.messages as (ChatMessage & JsonObject)[])
    : [];
  const converted = convertMessages(messages, provider, isString(body.model) ? body.model : "");
  const stop = body.stop;
  const tools = convertFunctionTools(
    Array.isArray(body.tools) ? body.tools.map((tool) => parseJsonObject(tool)) : undefined,
    provider,
  );
  const rawChoice = body.tool_choice;
  const toolConfig = enableServerSideToolInvocations(
    tools,
    convertToolChoice(
      isString(rawChoice) || isJsonObject(rawChoice) ? rawChoice : undefined,
      provider,
    ),
  );
  const output = structuredOutput(
    isJsonObject(body.response_format) ? body.response_format : undefined,
  );
  // SAFETY: The provider contract establishes the asserted representation at this boundary.
  const config = compactObject({
    maxOutputTokens: body.max_tokens,
    stopSequences: isString(stop) ? [stop] : stop,
    systemInstruction: converted.systemInstruction,
    temperature: body.temperature,
    topP: body.top_p,
    tools,
    toolConfig,
    ...output,
  }) as GenerateContentConfig;
  const request: InlinedRequest = {
    contents: converted.contents,
    model: isString(body.model) ? body.model : "",
  };
  if (Object.keys(config).length > 0) request.config = config;
  if (isString(entry.custom_id)) request.metadata = { custom_id: entry.custom_id };
  return request;
}

export class GeminiProvider extends BaseProvider {
  readonly metadata: ProviderMetadata;
  protected override readonly readsCacheControlSideChannel = true;
  private readonly cacheIdentity: GeminiCacheIdentity;
  private readonly client: GoogleGenAI;
  private readonly fileAuth: GeminiFileAuth;
  private readonly interactionsVersion: string | undefined;
  private readonly providerName: string;

  constructor(
    options: ProviderOptions = {},
    client?: GoogleGenAI,
    config: GeminiProviderConfig = {},
  ) {
    super(options);
    this.providerName = config.name ?? "gemini";
    const apiBase =
      options.apiBase ?? getEnvironmentVariable(config.envApiBase ?? "GOOGLE_GEMINI_BASE_URL");
    const apiKey =
      options.apiKey ??
      getEnvironmentVariable("GEMINI_API_KEY") ??
      getEnvironmentVariable("GOOGLE_API_KEY");
    this.client = client ?? new GoogleGenAI(mergeClientOptions(options, apiBase));
    const fileApiBase = namedGeminiBaseUrl(incomingGeminiHttpOptions(options)) ?? apiBase;
    this.fileAuth = {
      ...includeWhen(fileApiBase !== undefined, { apiBase: fileApiBase }),
      ...includeWhen(!(apiKey === undefined), { apiKey }),
    };
    const clientOptions = isJsonObject(options.clientOptions) ? options.clientOptions : undefined;
    const clientBaseUrl = asRecord(clientOptions?.httpOptions)?.baseUrl;
    this.cacheIdentity = geminiCacheIdentity({
      apiKey,
      baseUrl: apiBase ?? (isString(clientBaseUrl) ? clientBaseUrl : undefined),
      location: isString(clientOptions?.location) ? clientOptions.location : undefined,
      project: isString(clientOptions?.project) ? clientOptions.project : undefined,
    });
    this.interactionsVersion =
      this.providerName === "gemini"
        ? interactionsApiVersion({
            httpOptions: geminiDeveloperHttpOptions(
              incomingGeminiHttpOptions(options),
              apiBase,
              resolvedMaxRetries(options),
            ),
          })
        : interactionsApiVersion(geminiClientOptions(options.clientOptions));
    const embeddingInputModalities: NonNullable<ProviderMetadata["embeddingInputModalities"]> = [
      "image",
      "audio",
      "video",
    ];
    this.metadata = completeProviderMetadata({
      capabilities: {
        ...geminiCapabilities,
        audioSpeech: this.providerName === "gemini",
        imageEdit: this.providerName === "gemini",
        imageGeneration: this.providerName === "gemini",
        responses: this.providerName === "gemini",
        videoGeneration: this.providerName === "gemini",
      },
      ...includeWhen(this.providerName === "gemini", {
        embeddingInputModalities,
      }),
      documentationUrl: config.documentationUrl ?? "https://ai.google.dev/gemini-api/docs",
      envApiBase: config.envApiBase ?? "GOOGLE_GEMINI_BASE_URL",
      envApiKey: config.envApiKey ?? "GEMINI_API_KEY or GOOGLE_API_KEY",
      fileOperations: this.providerName === "gemini" ? geminiFileOperations : [],
      name: this.providerName,
      requiresApiKey: config.requiresApiKey ?? true,
      supportsCompletionN: true,
      ...includeWhen(!(apiBase === undefined), { apiBase }),
    });
  }

  override completion(
    params: CompletionParams,
  ): Promise<AsyncIterable<ChatCompletionChunk> | ChatCompletion> {
    if (params.messages.length === 0) {
      return Promise.reject(new TypeError("The messages array cannot be empty."));
    }
    if (params.parallelToolCalls !== undefined) {
      return Promise.reject(new UnsupportedParameterError("parallelToolCalls", this.providerName));
    }
    const request = this.completionRequest(params);
    if (!Array.isArray(request.contents)) {
      return Promise.reject(new TypeError("Gemini completion contents must be an array."));
    }
    // SAFETY: convertMessages always produces Content[]; completionRequest forwards that array.
    const converted: GeminiContextCacheRequest = {
      config: request.config ?? {},
      contents: request.contents as Content[],
      model: request.model,
    };

    return this.execute(async () => {
      const cacheUse = await prepareContextCache({
        client: this.client,
        converted,
        convertMessages: (messages) => convertMessages(messages, this.providerName, params.model),
        identity: this.cacheIdentity,
        messages: params.messages,
        providerName: this.providerName,
      });
      if (params.stream === true) {
        const stream = await openStreamWithContextCache(
          (cached) => this.client.models.generateContentStream(cached),
          cacheUse,
        );
        return this.protectStream(this.normalizeStream(stream, cacheUse));
      }
      const response = await sendWithContextCache(
        (cached) => this.client.models.generateContent(cached),
        cacheUse,
      );
      const result = this.normalizeCompletion(response, params.model);
      reportCacheWrite(result.usage, cacheUse);
      assertStructuredOutputCompleted(params, result, this.providerName);
      return result;
    });
  }

  override responses(
    params: ResponsesParams,
  ): Promise<AsyncIterable<ResponseStreamEvent> | Response> {
    if (!this.metadata.capabilities.responses) return super.responses(params);
    return this.execute(async () => {
      const extras = transportCreateParams(params.providerOptions);
      const createParams: GeminiInteractionCreateParams = {
        ...convertResponsesParams(params, this.providerName, this.interactionsVersion),
        ...extras,
        ...includeWhen(params.timeout !== undefined, { timeout: params.timeout }),
      };
      const created = await this.interactionsCreate(createParams);
      if (params.stream === true) {
        if (!isAsyncIterable(created)) {
          throw new TypeError("Gemini Interactions streaming did not return a stream.");
        }
        return this.protectStream(convertInteractionStream(created, params.model));
      }
      if (isAsyncIterable(created)) {
        throw new TypeError("Gemini Interactions returned a stream for a non-streaming request.");
      }
      return convertInteractionToResponse(created, params.model);
    });
  }

  override async embedding(params: EmbeddingParams): Promise<EmbeddingResponse> {
    const contents = embedContents(params.input, this.providerName);
    const { encodingFormat, providerOptions } = resolveEncodingFormat(
      params.encodingFormat,
      params.providerOptions,
      this.providerName,
    );
    return this.execute(async () => {
      // SAFETY: The provider SDK defines the request configuration; preserve explicitly supplied SDK options.
      const config = {
        ...includeWhen(params.dimensions !== undefined, {
          outputDimensionality: params.dimensions,
        }),
        ...providerOptions,
      } as EmbedContentConfig;
      const response = await this.client.models.embedContent({
        contents,
        model: params.model,
        config,
      });
      let promptTokens = embeddingPromptTokens(response);
      if (promptTokens === undefined) {
        const counted = await this.client.models.countTokens({
          model: params.model,
          contents,
          ...includeWhen(config.httpOptions !== undefined || config.abortSignal !== undefined, {
            config: compactObject({
              httpOptions: config.httpOptions,
              abortSignal: config.abortSignal,
            }),
          }),
        });
        promptTokens = counted.totalTokens ?? 0;
      }
      return applyEncodingFormat(
        {
          data: (response.embeddings ?? []).flatMap((embedding, index) =>
            embedding.values === undefined
              ? []
              : [{ embedding: embedding.values, index, object: "embedding" as const }],
          ),
          model: params.model,
          object: "list",
          provider: this.providerName,
          raw: response,
          usage: { promptTokens, totalTokens: promptTokens },
        },
        encodingFormat,
      );
    });
  }

  override listModels(providerOptions: JsonObject = {}): Promise<Model[]> {
    return this.execute(async () => {
      const page = await this.client.models.list({ config: providerOptions });
      const models: Model[] = [];
      // The SDK async iterator yields undefined on an empty page with a nextPageToken.
      // Iterate pages explicitly to retain later models without inventing an empty entry.
      for (let more = true; more;) {
        for (const model of page.page) {
          models.push({
            created: 0,
            id:
              model.name === undefined || model.name.length === 0
                ? "unknown"
                : model.name.replace(MODEL_RESOURCE_PREFIX, ""),
            object: "model",
            ownedBy: "google",
            raw: model,
          });
        }
        more = page.hasNextPage();
        if (more) await page.nextPage();
      }
      return models;
    });
  }

  override createBatch(params: CreateBatchParams): Promise<Batch> {
    if (params.endpoint !== "/v1/chat/completions") {
      return Promise.reject(
        new InvalidRequestError(
          `Google batch API only supports /v1/chat/completions, received "${params.endpoint}".`,
          { provider: this.providerName },
        ),
      );
    }
    return this.execute(async () => {
      const options = params.providerOptions ?? {};
      const modelOverride = isString(options.model) ? options.model : undefined;
      const requests: InlinedRequest[] = [];
      for (const line of (await readFile(params.inputFilePath, "utf8")).split("\n")) {
        if (line.trim().length === 0) continue;
        const request = inlinedBatchRequest(parseJsonObject(JSON.parse(line)), this.providerName);
        requests.push(modelOverride === undefined ? request : { ...request, model: modelOverride });
      }
      const model = modelOverride ?? requests.find((request) => request.model !== undefined)?.model;
      if (model === undefined || model.length === 0) {
        throw new TypeError(
          "No model was provided in providerOptions or the JSONL request bodies.",
        );
      }
      const config = compactObject({
        dest: isString(options.dest) ? options.dest : undefined,
        displayName: isString(options.displayName) ? options.displayName : undefined,
      });
      const response = await this.client.batches.create({
        model,
        src: requests,
        ...includeWhen(!(Object.keys(config).length === 0), { config }),
      });
      return normalizeGeminiBatch(response, this.providerName);
    });
  }

  override retrieveBatch(batchId: string, providerOptions: JsonObject = {}): Promise<Batch> {
    return this.execute(async () => {
      const response = await this.client.batches.get({
        name: batchId,
        ...providerOptions,
      });
      return normalizeGeminiBatch(response, this.providerName);
    });
  }

  override cancelBatch(batchId: string, providerOptions: JsonObject = {}): Promise<Batch> {
    return this.execute(async () => {
      await this.client.batches.cancel({ name: batchId, ...providerOptions });
      const response = await this.client.batches.get({ name: batchId });
      return normalizeGeminiBatch(response, this.providerName);
    });
  }

  override listBatches(params: ListBatchesParams = {}): Promise<Batch[]> {
    if (params.limit !== undefined && params.limit <= 0) return Promise.resolve([]);
    return this.execute(async () => {
      const page = await this.client.batches.list({
        config: compactObject({
          pageSize: params.limit,
          pageToken: params.after,
          ...params.providerOptions,
        }),
      });
      const batches: Batch[] = [];
      for await (const job of page) {
        batches.push(normalizeGeminiBatch(job, this.providerName));
        if (params.limit !== undefined && batches.length >= params.limit) break;
      }
      return batches;
    });
  }

  override uploadFile(params: UploadFileParams): Promise<FileMetadata> {
    if (!this.metadata.fileOperations.includes("upload")) return super.uploadFile(params);
    return this.execute(() => uploadGeminiFile(this.client, params));
  }

  override listFiles(params: ListFilesParams = {}): Promise<FilePage> {
    if (!this.metadata.fileOperations.includes("list")) return super.listFiles(params);
    return this.execute(() => listGeminiFiles(this.client, params));
  }

  override retrieveFile(params: FileResourceParams): Promise<FileMetadata> {
    if (!this.metadata.fileOperations.includes("retrieve")) return super.retrieveFile(params);
    return this.execute(() => retrieveGeminiFile(this.client, params), { fileOperation: true });
  }

  override deleteFile(params: FileResourceParams): Promise<FileDeleted> {
    if (!this.metadata.fileOperations.includes("delete")) return super.deleteFile(params);
    return this.execute(() => deleteGeminiFile(this.client, params), { fileOperation: true });
  }

  override downloadFile(params: DownloadFileParams): Promise<FileDownload> {
    if (this.providerName !== "gemini") return super.downloadFile(params);
    return this.execute(
      () =>
        downloadGeminiFile(this.client, params, this.fileAuth, {
          unifiedExceptions: this.unifiedExceptions,
        }),
      { fileOperation: true },
    );
  }

  override async imageGeneration(params: ImageGenerationParams): Promise<ImageGenerationResponse> {
    if (!this.metadata.capabilities.imageGeneration) return super.imageGeneration(params);
    return this.execute(async () => {
      const { count, request } = generationRequest(params, this.providerName);
      return await this.generateImages(request, count);
    });
  }

  override async imageEdit(params: ImageEditParams): Promise<ImageGenerationResponse> {
    if (!this.metadata.capabilities.imageEdit) return super.imageEdit(params);
    return this.execute(async () => {
      const { count, request } = await editRequest(params, this.providerName);
      return await this.generateImages(request, count);
    });
  }

  private async generateImages(
    request: GeminiImageRequest,
    count: number,
  ): Promise<ImageGenerationResponse> {
    const controller = new AbortController();
    const config = { ...request.config, abortSignal: controller.signal };
    try {
      const responses = await Promise.all(
        Array.from({ length: count }, () =>
          this.client.models.generateContent({
            config,
            contents: request.contents,
            model: request.model,
          }),
        ),
      );
      return convertResponsesToImages(responses, this.providerName);
    } catch (error) {
      controller.abort();
      throw error;
    }
  }

  override speech(params: SpeechParams): Promise<Uint8Array> {
    if (!this.metadata.capabilities.audioSpeech) return super.speech(params);
    return this.execute(async () => {
      const request = convertSpeechParams(params, this.providerName);
      const response = await this.client.models.generateContent({
        config: request.config,
        contents: request.contents,
        model: request.model,
      });
      return speechBytes(response, request, this.providerName);
    });
  }

  override videoGeneration(params: VideoGenerationParams): Promise<VideoJob> {
    if (!this.metadata.capabilities.videoGeneration) return super.videoGeneration(params);
    return this.execute(async () => {
      const created = await this.interactionsCreate(
        convertVideoParams(
          params,
          this.providerName,
          this.interactionsVersion,
          params.providerOptions,
        ),
      );
      if (isAsyncIterable(created)) {
        throw new TypeError("Gemini video generation returned a stream.");
      }
      return convertInteractionToVideoJob(created, params.model);
    });
  }

  override retrieveVideo(
    videoId: string,
    providerOptions: JsonObject = {},
    signal?: AbortSignal,
  ): Promise<VideoJob> {
    if (!this.metadata.capabilities.videoGeneration)
      return super.retrieveVideo(videoId, providerOptions);
    return this.execute(async () => {
      const request = {
        ...providerOptions,
        ...includeWhen(this.interactionsVersion !== undefined, {
          api_version: this.interactionsVersion,
        }),
      };
      return convertInteractionToVideoJob(await this.interactionsGet(videoId, request, signal), "");
    });
  }

  override downloadVideo(url: string, providerOptions: JsonObject = {}): Promise<Uint8Array> {
    if (this.providerName !== "gemini") return super.downloadVideo(url, providerOptions);
    let origin: string | undefined;
    try {
      const parsed = new URL(url);
      if (parsed.username === "" && parsed.password === "") origin = parsed.origin;
    } catch {
      origin = undefined;
    }
    if (origin !== "https://generativelanguage.googleapis.com") {
      return super.downloadVideo(url, providerOptions);
    }
    return this.execute(async () => {
      // The JS SDK's files.download writes to a destination file (Promise<void>),
      // and its core transport has no redirect option. Use direct HTTPS for bytes.
      const timeout = isNumber(providerOptions.timeout) ? providerOptions.timeout : undefined;
      return downloadVideoUrl(url, {
        redirect: "error",
        ...includeWhen(timeout !== undefined, {
          signal: timeout === undefined ? undefined : AbortSignal.timeout(timeout * 1000),
        }),
        headers: {
          ...includeWhen(isString(this.fileAuth.apiKey), {
            "x-goog-api-key": this.fileAuth.apiKey,
          }),
        },
      });
    });
  }

  override retrieveBatchResults(
    batchId: string,
    providerOptions: JsonObject = {},
  ): Promise<BatchResult> {
    return this.execute(async () => {
      const job = await this.client.batches.get({
        name: batchId,
        ...providerOptions,
      });
      if (
        job.state !== JobState.JOB_STATE_SUCCEEDED &&
        job.state !== JobState.JOB_STATE_PARTIALLY_SUCCEEDED
      ) {
        throw new BatchNotCompleteError(batchId, geminiBatchStatus(job.state), this.providerName);
      }
      if (job.dest?.inlinedResponses === undefined) {
        throw new TypeError(
          `Batch "${batchId}" does not contain inline results. Read the provider output from its configured destination.`,
        );
      }
      const results: BatchResult["results"] = job.dest.inlinedResponses.map((entry) => {
        const customId = entry.metadata?.custom_id ?? "";
        if (entry.response !== undefined) {
          return {
            customId,
            result: this.normalizeCompletion(entry.response, job.model ?? ""),
          };
        }
        return {
          customId,
          error: {
            code: entry.error?.code === undefined ? "unknown" : String(entry.error.code),
            message: entry.error?.message ?? "Record contains neither response nor error",
          },
        };
      });
      return { results };
    });
  }

  private interactionsGet(
    videoId: string,
    params: JsonObject = {},
    signal?: AbortSignal,
  ): Promise<GeminiInteraction> {
    // SAFETY: The GenAI client optionally exposes interactions.get; tests inject the same surface.
    const client = this.client as { interactions?: { get?: unknown } };
    const interactions = client.interactions;
    if (!isObject(interactions) || !isFunction(interactions.get)) {
      throw new TypeError("Gemini Interactions API is not available on this client.");
    }
    // SAFETY: isFunction established callability; tests and the GenAI SDK share this get contract.
    const get = interactions.get as (
      id: string,
      request?: JsonObject,
      options?: { fetchOptions: RequestInit },
    ) => Promise<GeminiInteraction>;
    return get.call(interactions, videoId, params, {
      fetchOptions: { redirect: "error", ...includeWhen(signal !== undefined, { signal }) },
    });
  }

  private interactionsCreate(
    params: GeminiInteractionCreateParams,
  ): Promise<AsyncIterable<unknown> | GeminiInteraction> {
    // SAFETY: The GenAI client optionally exposes interactions.create; tests inject the same surface.
    const client = this.client as { interactions?: { create?: unknown } };
    const interactions = client.interactions;
    if (!isObject(interactions) || !isFunction(interactions.create)) {
      throw new TypeError("Gemini Interactions API is not available on this client.");
    }
    // SAFETY: isFunction established callability; tests and the GenAI SDK share this create contract.
    const create = interactions.create as (
      request: GeminiInteractionCreateParams,
      options?: { fetchOptions: RequestInit },
    ) => Promise<AsyncIterable<unknown> | GeminiInteraction>;
    return create.call(interactions, params, { fetchOptions: { redirect: "error" } });
  }

  private completionRequest(params: CompletionParams): GenerateContentParameters {
    const converted = convertMessages(params.messages, this.providerName, params.model);
    const tools = convertFunctionTools(params.tools, this.providerName);
    const toolConfig = enableServerSideToolInvocations(
      tools,
      convertToolChoice(params.toolChoice, this.providerName),
    );
    const thinkingConfig = thinkingConfiguration(
      params.reasoningEffort,
      params.model,
      this.providerName,
    );
    const output = structuredOutput(params.responseFormat);
    // SAFETY: The provider contract establishes the asserted representation at this boundary.
    const config = compactObject({
      candidateCount: params.n,
      frequencyPenalty: params.frequencyPenalty,
      logprobs: params.topLogprobs,
      maxOutputTokens: resolveOutputTokenLimit(params),
      presencePenalty: params.presencePenalty,
      responseLogprobs: params.logprobs,
      seed: params.seed,
      serviceTier: params.serviceTier,
      stopSequences: isString(params.stop) ? [params.stop] : params.stop,
      systemInstruction: converted.systemInstruction,
      temperature: params.temperature,
      thinkingConfig,
      toolConfig,
      tools,
      topP: params.topP,
      ...output,
      ...params.providerOptions,
    }) as GenerateContentConfig;
    const timeout = timeoutMilliseconds(params.timeout);
    if (timeout !== undefined) {
      config.httpOptions = {
        ...config.httpOptions,
        timeout: config.httpOptions?.timeout ?? timeout,
      };
    }

    return { config, contents: converted.contents, model: params.model };
  }

  private normalizeCompletion(
    response: GenerateContentResponse,
    requestedModel: string,
  ): ChatCompletion {
    const choices: ChatCompletion["choices"] = (response.candidates ?? []).map(
      (candidate, candidateIndex) => {
        const normalized = completionParts(
          candidate.content?.parts,
          candidateIndex,
          new CodeExecutionState(),
          response.responseId,
        );
        const finishReason = normalizeFinishReason(
          candidate.finishReason,
          normalized.toolCalls !== undefined,
        );
        return {
          finishReason,
          index: candidate.index ?? candidateIndex,
          message: {
            content: normalized.content,
            role: "assistant" as const,
            ...includeWhen(groundingCitations(candidate).length > 0, {
              citations: groundingCitations(candidate),
            }),
            ...includeWhen(!(normalized.audio === undefined), {
              audio: normalized.audio,
            }),
            ...includeWhen(finishReason === "content_filter", {
              refusal: GEMINI_CONTENT_FILTER_REFUSAL,
            }),
            ...includeWhen(!(normalized.messageExtraContent === undefined), {
              extraContent: normalized.messageExtraContent,
            }),
            ...includeWhen(!(normalized.images === undefined), {
              images: normalized.images,
            }),
            ...includeWhen(!(normalized.reasoning === undefined), {
              reasoning: normalized.reasoning,
            }),
            ...includeWhen(!(normalized.toolCalls === undefined), {
              toolCalls: normalized.toolCalls,
            }),
          },
          ...includeWhen(!(candidate.logprobsResult === undefined), {
            logprobs: candidate.logprobsResult,
          }),
        };
      },
    );
    if (choices.length === 0) {
      if (promptWasBlocked(response)) {
        choices.push({
          finishReason: "content_filter",
          index: 0,
          message: {
            content: null,
            refusal: GEMINI_CONTENT_FILTER_REFUSAL,
            role: "assistant",
          },
        });
      } else {
        throw new ProviderError(
          "generateContent returned no candidates and the prompt was not blocked",
          { provider: this.providerName },
        );
      }
    }

    const usage = normalizeUsage(response);

    return {
      choices,
      created: createdAt(response.createTime),
      id: response.responseId ?? "gemini-response",
      model: response.modelVersion ?? requestedModel,
      object: "chat.completion",
      provider: this.providerName,
      raw: response,
      ...includeWhen(!(usage === undefined), { usage }),
    };
  }

  private async *normalizeStream(
    stream: AsyncIterable<GenerateContentResponse>,
    cacheUse?: ContextCacheUse,
  ): AsyncIterable<ChatCompletionChunk> {
    const state: StreamState = {
      codeExecution: new CodeExecutionState(),
      created: unixTimestamp(),
      emittedRoles: new Set(),
      id: "gemini-stream",
      model: this.providerName,
      nextToolIndices: new Map(),
    };

    let blocked = false;
    const started = new Set<number>();
    const finished = new Set<number>();
    for await (const response of iterateClosing(stream)) {
      state.id = response.responseId ?? state.id;
      state.model = response.modelVersion ?? state.model;
      state.created =
        response.createTime === undefined ? state.created : createdAt(response.createTime);
      const promptBlocked = promptWasBlocked(response);
      const candidates = response.candidates ?? [];
      blocked ||= promptBlocked;
      for (const [index, candidate] of candidates.entries()) {
        const choice = candidate.index ?? index;
        started.add(choice);
        if (
          isString(candidate.finishReason) &&
          candidate.finishReason.length > 0 &&
          candidate.finishReason !== GeminiFinishReason.FINISH_REASON_UNSPECIFIED
        )
          finished.add(choice);
      }
      const choices: ChatCompletionChunk["choices"] = [];
      if (candidates.length === 0) {
        const delta: ChatCompletionChunk["choices"][number]["delta"] = {};
        if (!state.emittedRoles.has(0)) delta.role = "assistant";
        if (promptBlocked) delta.refusal = GEMINI_CONTENT_FILTER_REFUSAL;
        choices.push({
          delta,
          finishReason: promptBlocked ? "content_filter" : null,
          index: 0,
        });
        state.emittedRoles.add(0);
      } else {
        for (const [candidateIndex, candidate] of candidates.entries()) {
          const choiceIndex = candidate.index ?? candidateIndex;
          const delta: ChatCompletionChunk["choices"][number]["delta"] = {};
          if (!state.emittedRoles.has(choiceIndex)) {
            delta.role = "assistant";
            state.emittedRoles.add(choiceIndex);
          }
          let content = "";
          let reasoning = "";
          let messageSignature: string | undefined;
          const audioBlobs: { data: Buffer; mimeType: string }[] = [];
          const images: ImageContent[] = [];
          const toolCalls: ToolCallDelta[] = [];
          const codeExecution: JsonObject[] = [];

          for (const part of candidate.content?.parts ?? []) {
            if (part.thought === true) {
              reasoning += part.text ?? "";
              continue;
            }
            if (part.functionCall !== undefined) {
              const toolIndex = state.nextToolIndices.get(choiceIndex) ?? 0;
              state.nextToolIndices.set(choiceIndex, toolIndex + 1);
              const signature = part.thoughtSignature;
              toolCalls.push({
                function: {
                  arguments: JSON.stringify(part.functionCall.args ?? {}),
                  name: part.functionCall.name ?? "unknown",
                },
                id: geminiToolCallId(part.functionCall, response.responseId ?? state.id, toolIndex),
                index: toolIndex,
                type: "function",
                ...includeWhen(!(signature === undefined), {
                  extraContent: { google: { thoughtSignature: signature } },
                }),
              });
              continue;
            }
            const image = inlineDataImage(part);
            if (image !== undefined) images.push(image);
            const audioBlob = inlineAudioBlob(part);
            if (audioBlob !== undefined) audioBlobs.push(audioBlob);
            const codeItem = codeExecutionItem(part, state.codeExecution);
            if (codeItem !== undefined) codeExecution.push(codeItem);
            if (isString(part.text)) content += part.text;
            messageSignature = part.thoughtSignature ?? messageSignature;
          }

          if (content.length > 0) delta.content = content;
          if (reasoning.length > 0) delta.reasoning = reasoning;
          const extraContent = mergeCodeExecution(
            messageSignature === undefined
              ? undefined
              : { google: { thoughtSignature: messageSignature } },
            codeExecution,
          );
          if (extraContent !== undefined) delta.extraContent = extraContent;
          if (images.length > 0) delta.images = images;
          const audio = inlineDataAudio(audioBlobs, content, false);
          if (audio !== undefined) delta.audio = streamAudioDelta(audio);
          if (toolCalls.length > 0) delta.toolCalls = toolCalls;
          const streamHasToolCalls = (state.nextToolIndices.get(choiceIndex) ?? 0) > 0;
          const mappedFinishReason = promptBlocked
            ? "content_filter"
            : normalizeFinishReason(candidate.finishReason, streamHasToolCalls);
          const citations = groundingCitations(candidate);
          if (citations.length > 0) delta.citations = citations;
          if (mappedFinishReason === "content_filter") {
            delta.refusal = GEMINI_CONTENT_FILTER_REFUSAL;
          }
          choices.push({
            delta,
            finishReason: mappedFinishReason,
            index: choiceIndex,
            ...includeWhen(!(candidate.logprobsResult === undefined), {
              logprobs: candidate.logprobsResult,
            }),
          });
        }
      }

      const usage = normalizeUsage(response);
      if (cacheUse !== undefined) reportCacheWrite(usage, cacheUse);
      yield {
        choices,
        created: state.created,
        id: state.id,
        model: state.model,
        object: "chat.completion.chunk",
        provider: this.providerName,
        raw: response,
        ...includeWhen(!(usage === undefined), { usage }),
      };
    }
    if (!blocked && (finished.size === 0 || [...started].some((index) => !finished.has(index))))
      throw new ProviderError(
        "The stream ended before the provider sent a finish reason; the response is incomplete.",
        { provider: this.providerName },
      );
  }
}
