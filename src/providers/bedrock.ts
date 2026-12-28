import { cutAtStop, cutStreamAtStop } from "./bedrock-stop.js";
import { applyEncodingFormat, resolveEncodingFormat } from "../embedding.js";
import { requireFinishedChoices } from "../streaming.js";
import { randomUUID } from "node:crypto";

import { includeWhen } from "../utils.js";
import type { JsonValue } from "../types.js";
import { parseJsonObject, parseJsonValue, parseOptionalJsonObject } from "../utils.js";
import type { JsonObject } from "../types.js";
import { isJsonObject, isJsonValue, isNumber, isObject, isString } from "../utils.js";
import {
  BedrockClient,
  CreateModelInvocationJobCommand,
  GetInferenceProfileCommand,
  GetModelInvocationJobCommand,
  ListFoundationModelsCommand,
  ListInferenceProfilesCommand,
  ListModelInvocationJobsCommand,
  StopModelInvocationJobCommand,
  type BedrockClientConfig,
} from "@aws-sdk/client-bedrock";
import {
  BedrockRuntimeClient,
  ConverseCommand,
  ConverseStreamCommand,
  InvokeModelCommand,
  InvokeModelWithResponseStreamCommand,
  type BedrockRuntimeClientConfig,
} from "@aws-sdk/client-bedrock-runtime";
import { GetObjectCommand, S3Client, type S3ClientConfig } from "@aws-sdk/client-s3";

import {
  BatchNotCompleteError,
  InvalidRequestError,
  UnsupportedParameterError,
} from "../errors.js";
import type {
  Batch,
  BatchResult,
  BatchStatus,
  ChatCompletion,
  ChatCompletionChunk,
  ChatMessage,
  CompletionOperationOptions,
  CompletionParams,
  CompletionUsage,
  CreateBatchParams,
  EmbeddingParams,
  EmbeddingResponse,
  FinishReason,
  FunctionTool,
  ImageEditParams,
  ImageGenerationResponse,
  ListBatchesParams,
  MessageResponse,
  MessageStreamEvent,
  MessagesParams,
  Model,
  ProviderCapabilities,
  ProviderMetadata,
  ProviderOptions,
  ReasoningEffort,
  Tool,
  ToolCall,
  ToolCallDelta,
} from "../types.js";
import {
  compactObject,
  getEnvironmentVariable,
  isAsyncIterable,
  iterateClosing,
  abortOnStreamReturn,
  produceClosingAsyncIterable,
  rejectMaxRetries,
  resolveOutputTokenLimit,
  timeoutAbortOptions,
  unixTimestamp,
} from "../utils.js";
import { BaseProvider } from "./base.js";
import {
  convertPegasusResponse,
  convertPegasusStreamEvent,
  isPegasusBedrockModel,
  pegasusBody,
} from "./bedrock-pegasus.js";
import { convertStabilityResponse, stabilityEditBody } from "./bedrock-stability.js";
import { completeProviderMetadata } from "../provider-metadata.js";
import { isStructuredOutputFormat, normalizeOutputConfig } from "../structured-output.js";
import {
  messagesBetas,
  nativeMessage,
  nativeMessageEvent,
  nativeMessagesRequest,
} from "./anthropic.js";

export type BedrockClientLike = Pick<BedrockRuntimeClient, "send">;
export type BedrockControlClientLike = Pick<BedrockClient, "send">;
export type BedrockS3ClientLike = Pick<S3Client, "send">;

export interface BedrockProviderClients {
  control?: BedrockControlClientLike;
  runtime?: BedrockClientLike;
  s3?: BedrockS3ClientLike;
}

export interface BedrockProviderClientOptions {
  control?: BedrockClientConfig;
  runtime?: BedrockRuntimeClientConfig;
  s3?: S3ClientConfig;
}

const bedrockCapabilities: ProviderCapabilities = {
  audioSpeech: false,
  audioTranscription: false,
  batch: true,
  completion: true,
  embedding: true,
  files: false,
  imageEdit: true,
  imageGeneration: false,
  listModels: true,
  messages: true,
  moderation: false,
  pdfInput: false,
  reasoning: true,
  rerank: false,
  responses: false,
  streaming: true,
  videoGeneration: false,
  vision: true,
};

const reasoningBudgets = {
  high: 24_576,
  low: 2_048,
  max: 32_768,
  medium: 8_192,
  minimal: 1_024,
  xhigh: 32_768,
} as const;

const structuredOutputToolName = "any_llm_structured_output";

function createClients(
  options: ProviderOptions,
  injected: BedrockProviderClients,
): Required<BedrockProviderClients> {
  const raw: BedrockProviderClientOptions = { ...options.clientOptions };
  const { control, runtime, s3 } = raw;
  const shared = Object.fromEntries(
    Object.entries(raw).filter(
      ([key]) =>
        !["authSchemePreference", "control", "endpoint", "runtime", "s3", "token"].includes(key),
    ),
  );
  const apiKey = options.apiKey ?? getEnvironmentVariable("AWS_BEARER_TOKEN_BEDROCK");
  const bearer =
    apiKey === undefined
      ? {}
      : {
          authSchemePreference: ["smithy.api#httpBearerAuth"],
          token: { token: apiKey },
        };
  const endpoint = options.apiBase ?? getEnvironmentVariable("AWS_ENDPOINT_URL_BEDROCK_RUNTIME");

  // SAFETY: The provider contract establishes the asserted representation at this boundary.
  return {
    control:
      injected.control ??
      new BedrockClient({
        ...(shared as BedrockClientConfig),
        ...control,
        ...bearer,
      }),
    runtime:
      injected.runtime ??
      new BedrockRuntimeClient({
        ...(shared as BedrockRuntimeClientConfig),
        ...runtime,
        ...bearer,
        ...includeWhen(!(endpoint === undefined), { endpoint }),
      }),
    s3:
      injected.s3 ??
      new S3Client({
        ...(shared as S3ClientConfig),
        ...s3,
      }),
  };
}

function invalidRequest(message: string): InvalidRequestError {
  return new InvalidRequestError(message, { provider: "bedrock" });
}

function supportsOnDemand(model: JsonObject): boolean {
  const types = model.inferenceTypesSupported;
  return Array.isArray(types) && types.includes("ON_DEMAND");
}

function foundationModelId(arn: string): string {
  const marker = "foundation-model/";
  const index = arn.indexOf(marker);
  return index === -1 ? "" : arn.slice(index + marker.length);
}

function routesOnlyTo(profile: JsonObject, modelIds: Set<string>): boolean {
  const models = Array.isArray(profile.models) ? profile.models : [];
  return models.every((entry) => {
    const model = parseJsonObject(entry);
    return isString(model.modelArn) && modelIds.has(foundationModelId(model.modelArn));
  });
}

function isAccessDenied(error: Error): boolean {
  return error.name === "AccessDeniedException";
}

const ANTHROPIC_BEDROCK_VERSION = "bedrock-2023-05-31";

const nativeMessageStreamTypes = new Set([
  "content_block_delta",
  "content_block_start",
  "content_block_stop",
  "message_delta",
  "message_start",
  "message_stop",
]);

/** Claude model ids, including cross-region and inference-profile forms that name Anthropic. */
export function isAnthropicBedrockModel(model: string): boolean {
  return model.includes("anthropic.");
}

export function isGptOssBedrockModel(model: string): boolean {
  return model.includes("openai.gpt-oss");
}

/** Meta Llama ids, including cross-region and inference-profile forms that name Llama. */
export function isLlamaBedrockModel(model: string): boolean {
  return model.includes("meta.llama");
}

export { isPegasusBedrockModel } from "./bedrock-pegasus.js";

const APPLICATION_INFERENCE_PROFILE = ":application-inference-profile/";
const INVOKE_MODEL_OPTIONS = new Set([
  "guardrailIdentifier",
  "guardrailVersion",
  "performanceConfigLatency",
  "requestMetadata",
  "serviceTier",
  "trace",
]);

export function isErgoModel(model: string) {
  return model.includes("amazon.ergo");
}
function isNova2LiteModel(model: string) {
  return model.includes("amazon.nova-2-lite");
}
function isGrokReasoningModel(model: string) {
  return model.includes("xai.grok-4.6") || model.includes("xai.grok-4.7");
}
const ergoReasoningEfforts = new Set<ReasoningEffort>(["low", "medium", "high", "xhigh", "max"]);
const grokReasoningEfforts = new Set<ReasoningEffort>(["low", "medium", "high", "xhigh"]);
const gptOssReasoningEfforts = new Set<ReasoningEffort>(["high", "low", "medium"]);

interface BedrockNativeStreamEvent {
  chunk?: {
    bytes?: Uint8Array | string | undefined;
  };
}

function messagesParamsWithoutProviderOptions(params: MessagesParams): MessagesParams {
  const request = { ...params };
  delete request.providerOptions;
  return request;
}

const BEDROCK_BETAS = new Set([
  "compact-2026-01-12",
  "compact-2026-09-04",
  "computer-use-2024-10-22",
  "computer-use-2025-01-24",
  "computer-use-2025-11-24",
  "context-1m-2025-08-07",
  "context-management-2025-06-27",
  "dev-full-thinking-2025-05-14",
  "effort-2025-11-24",
  "fallback-credit-2026-06-01",
  "fine-grained-tool-streaming-2025-05-14",
  "inline-tools-2026-09-15",
  "interleaved-thinking-2025-05-14",
  "mid-conversation-effort-2026-08-01",
  "mid-conversation-output-config-2026-07-01",
  "mid-conversation-tool-changes-2026-07-01",
  "output-128k-2025-02-19",
  "per-message-effort-2026-07-01",
  "per-turn-control-2026-07-01",
  "thinking-binding-controls-2026-08-01",
  "thinking-display-updates-2026-08-18",
  "token-efficient-tools-2025-02-19",
  "tool-examples-2025-10-29",
  "tool-search-tool-2025-10-19",
]);

const THINKING_DISPLAY_UPDATES_BETA = "thinking-display-updates-2026-08-18";
const BEDROCK_THINKING_DISPLAYS = new Set(["summarized", "omitted", "updates"]);

function omitInvokeModelMessageFields(request: ReturnType<typeof nativeMessagesRequest>) {
  return Object.fromEntries(
    Object.entries(request).filter(
      ([key]) =>
        key !== "betas" &&
        key !== "cache_control" &&
        key !== "container" &&
        key !== "model" &&
        key !== "output_config" &&
        key !== "service_tier" &&
        key !== "stream",
    ),
  );
}

function isCacheableBlock(block: JsonValue): block is JsonObject {
  if (!isJsonObject(block)) return false;
  if (block.type === "thinking" || block.type === "redacted_thinking") return false;
  if (block.type === "text" && (block.text === undefined || block.text === "")) return false;
  return block.defer_loading !== true;
}

function markLastCacheable(holder: JsonObject, key: string, cacheControl: JsonObject): boolean {
  const content = holder[key];
  if (isString(content)) {
    if (content.length === 0) return false;
    holder[key] = [{ cache_control: cacheControl, text: content, type: "text" }];
    return true;
  }
  if (!Array.isArray(content)) return false;
  for (let index = content.length - 1; index >= 0; index -= 1) {
    const block = content[index];
    if (isJsonValue(block) && isCacheableBlock(block)) {
      if (block.cache_control === undefined) block.cache_control = cacheControl;
      return true;
    }
  }
  return false;
}

function placeCacheBreakpoint(body: JsonObject, cacheControl: JsonObject): void {
  const messages = Array.isArray(body.messages) ? body.messages : [];
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index];
    if (isJsonObject(message) && markLastCacheable(message, "content", cacheControl)) return;
  }
  if (markLastCacheable(body, "system", cacheControl)) return;
  markLastCacheable(body, "tools", cacheControl);
}

function thinkingDisplay(thinking: JsonValue | undefined): string | undefined {
  if (!isJsonObject(thinking) || !isString(thinking.display)) return undefined;
  return thinking.display;
}

function formatlessOutputConfig(params: MessagesParams): JsonObject | undefined {
  if (
    params.outputFormat === undefined ||
    !isObject(params.outputFormat) ||
    isStructuredOutputFormat(params.outputFormat)
  ) {
    return undefined;
  }
  const outputConfig = normalizeOutputConfig(params.outputFormat);
  return "format" in outputConfig ? undefined : outputConfig;
}

function withoutEffortBesideAFormat(params: MessagesParams): MessagesParams {
  if (
    params.outputFormat === undefined ||
    !isObject(params.outputFormat) ||
    isStructuredOutputFormat(params.outputFormat) ||
    !("effort" in params.outputFormat)
  ) {
    return params;
  }
  const outputConfig = normalizeOutputConfig(params.outputFormat);
  if (!("format" in outputConfig)) return params;
  return {
    ...params,
    outputFormat: Object.fromEntries(
      Object.entries(outputConfig).filter(([key]) => key !== "effort"),
    ),
  };
}

function bedrockNativeMessagesBody(params: MessagesParams) {
  if (params.container !== undefined) {
    throw new UnsupportedParameterError(
      "container",
      "bedrock",
      "Bedrock does not support code execution or Agent Skills.",
    );
  }

  const body: JsonObject = compactObject({
    ...omitInvokeModelMessageFields(
      nativeMessagesRequest(messagesParamsWithoutProviderOptions(params)),
    ),
    anthropic_version: ANTHROPIC_BEDROCK_VERSION,
  });
  if (params.cacheControl !== undefined) {
    placeCacheBreakpoint(body, params.cacheControl);
  }

  const requestedBetas = messagesBetas(params);
  const display = thinkingDisplay(params.thinking);
  if (display === "updates" && !requestedBetas.includes(THINKING_DISPLAY_UPDATES_BETA)) {
    requestedBetas.push(THINKING_DISPLAY_UPDATES_BETA);
  } else if (display !== undefined && !BEDROCK_THINKING_DISPLAYS.has(display)) {
    console.debug(
      `Sending thinking display ${JSON.stringify(display)} as 'summarized', which Bedrock accepts`,
    );
    const thinking: JsonObject = parseJsonObject(body.thinking ?? {}, "Bedrock thinking");
    body.thinking = { ...thinking, display: "summarized" };
  }

  const betas = requestedBetas.filter((beta) => {
    if (BEDROCK_BETAS.has(beta)) return true;
    console.debug(
      `Dropping Anthropic beta ${JSON.stringify(beta)}, which Bedrock does not support`,
    );
    return false;
  });
  if (betas.length > 0) body.anthropic_beta = betas;
  return body;
}

function bedrockStreamPayload(event: BedrockNativeStreamEvent): JsonObject | undefined {
  const bytes = event.chunk?.bytes;
  if (bytes instanceof Uint8Array) {
    return parseJsonObject(JSON.parse(new TextDecoder().decode(bytes)));
  }
  if (isString(bytes)) {
    return parseJsonObject(JSON.parse(bytes));
  }
  return undefined;
}

async function* nativeMessagesStream(
  stream: AsyncIterable<BedrockNativeStreamEvent>,
): AsyncIterable<MessageStreamEvent> {
  for await (const event of iterateClosing(stream)) {
    const payload = bedrockStreamPayload(event);
    if (payload === undefined || !isString(payload.type)) continue;
    if (!nativeMessageStreamTypes.has(payload.type)) continue;
    yield nativeMessageEvent(payload);
  }
}

function asModel(id: string, raw: JsonValue): Model {
  return {
    created: 0,
    id,
    object: "model",
    ownedBy: "aws",
    raw,
  };
}

function convertBedrockListModels(summaries: readonly unknown[], profiles: JsonObject[]): Model[] {
  const models: Model[] = [];
  for (const entry of summaries) {
    if (!isJsonValue(entry)) continue;
    const model = parseJsonObject(entry);
    if (isString(model.modelId) && supportsOnDemand(model)) {
      models.push(asModel(model.modelId, entry));
    }
  }
  for (const profile of profiles) {
    if (isString(profile.inferenceProfileId)) {
      models.push(asModel(profile.inferenceProfileId, profile));
    }
  }
  return models;
}

async function listSystemInferenceProfiles(
  control: BedrockControlClientLike,
): Promise<JsonObject[]> {
  const profiles: JsonObject[] = [];
  let nextToken: string | undefined;
  try {
    do {
      const response = parseJsonObject(
        await control.send(
          new ListInferenceProfilesCommand({
            typeEquals: "SYSTEM_DEFINED",
            ...includeWhen(!(nextToken === undefined), { nextToken }),
          }),
        ),
      );
      const summaries = Array.isArray(response.inferenceProfileSummaries)
        ? response.inferenceProfileSummaries
        : [];
      for (const entry of summaries) {
        if (isObject(entry) && !Array.isArray(entry)) profiles.push(parseJsonObject(entry));
      }
      nextToken = isString(response.nextToken) ? response.nextToken : undefined;
    } while (nextToken !== undefined);
  } catch (error) {
    if (!(error instanceof Error) || !isAccessDenied(error)) throw error;
    console.warn(
      "Listing Bedrock inference profiles was denied, so models that can only be invoked through an inference profile are left out. Grant bedrock:ListInferenceProfiles to include them.",
    );
    return [];
  }
  return profiles;
}

function dataImage(value: string) {
  const match = /^data:image\/(gif|jpeg|jpg|png|webp);base64,([A-Za-z0-9+/]+={0,2})$/u.exec(value);
  if (match === null) {
    if (!value.startsWith("data:")) {
      throw invalidRequest(
        `URL-based images are not supported by Bedrock. Provide a base64 data URI instead: ${value.slice(0, 100)}`,
      );
    }
    throw invalidRequest(`Malformed or unsupported Bedrock image data URI: ${value.slice(0, 100)}`);
  }
  const rawFormat = match[1];
  const encoded = match[2];
  if (rawFormat === undefined || encoded === undefined) {
    throw invalidRequest("Invalid base64 image data.");
  }
  if (encoded.length % 4 !== 0) {
    throw invalidRequest("Invalid base64 image data.");
  }
  let format: "gif" | "jpeg" | "png" | "webp";
  if (rawFormat === "jpg" || rawFormat === "jpeg") format = "jpeg";
  else if (rawFormat === "gif" || rawFormat === "png" || rawFormat === "webp") {
    format = rawFormat;
  } else {
    throw invalidRequest(`Unsupported Bedrock image format: ${rawFormat}`);
  }
  return {
    format,
    source: { bytes: new Uint8Array(Buffer.from(encoded, "base64")) },
  };
}

type BedrockToolResultBlock =
  | { image: ReturnType<typeof dataImage> }
  | { json: JsonObject }
  | { text: string };

interface CachePointBlock {
  cachePoint: { type: "default"; ttl?: "1h" | "5m" };
}

type BedrockContentBlock =
  | CachePointBlock
  | { image: ReturnType<typeof dataImage> }
  | { text: string }
  | { toolResult: { content: BedrockToolResultBlock[]; toolUseId: string } }
  | { toolUse: { input: JsonValue; name: string; toolUseId: string } };

interface BedrockMessage {
  content: BedrockContentBlock[];
  role: "assistant" | "user";
}

function userContent(content: ChatMessage["content"]): BedrockContentBlock[] {
  if (isString(content)) return [{ text: content }];
  if (content === null) return [{ text: "" }];
  return content.flatMap((part): BedrockContentBlock[] => {
    if (part.type === "text" && "text" in part && isString(part.text)) {
      return [{ text: part.text }];
    }
    if (part.type === "image_url" && "image_url" in part) {
      // SAFETY: The provider contract establishes the asserted representation at this boundary.
      const image = part.image_url as string | { url: string };
      return [{ image: dataImage(isString(image) ? image : image.url) }];
    }
    return [];
  });
}

function assistantMessage(message: ChatMessage): BedrockMessage | undefined {
  const content: BedrockContentBlock[] = [];
  if (isString(message.content) && message.content.length > 0) {
    content.push({ text: message.content });
  } else if (Array.isArray(message.content)) {
    for (const part of message.content) {
      if (!isJsonObject(part))
        throw invalidRequest("Assistant message content parts must be objects.");
      if (part.type !== "text" && part.type !== "refusal")
        throw new UnsupportedParameterError(
          "assistant content",
          "bedrock",
          "Assistant messages only accept text and refusal parts.",
        );
      const value = part[part.type];
      if (!isString(value))
        throw invalidRequest("Assistant message text or refusal must be a string.");
      if (value.length > 0) content.push({ text: value });
    }
  }
  if (message.refusal !== undefined && message.refusal !== null) {
    if (!isString(message.refusal))
      throw invalidRequest("Assistant message refusal must be a string.");
    if (message.refusal.length > 0) content.push({ text: message.refusal });
  }
  for (const toolCall of message.toolCalls ?? []) {
    let input: JsonValue;
    try {
      input = parseJsonValue(JSON.parse(toolCall.function.arguments), "Bedrock tool input");
    } catch {
      input = toolCall.function.arguments;
    }
    content.push({
      toolUse: {
        input,
        name: toolCall.function.name,
        toolUseId: toolCall.id,
      },
    });
  }
  return content.length === 0 ? undefined : { content, role: "assistant" };
}

function toolResult(message: ChatMessage) {
  if (message.toolCallId === undefined) {
    throw invalidRequest("Tool result messages must include toolCallId.");
  }
  if (Array.isArray(message.content)) {
    return {
      toolResult: {
        content: userContent(message.content).flatMap((block): BedrockToolResultBlock[] => {
          if ("text" in block) return [{ text: block.text }];
          if ("image" in block) return [{ image: block.image }];
          return [];
        }),
        toolUseId: message.toolCallId,
      },
    };
  }
  const text = isString(message.content) ? message.content : JSON.stringify(message.content);
  let parsed: JsonValue | undefined;
  try {
    parsed = parseJsonValue(JSON.parse(text), "Bedrock tool result");
  } catch {
    parsed = undefined;
  }
  // A json block holds an object only; Converse refuses an array, a string or a number there.
  const content: BedrockToolResultBlock = isJsonObject(parsed) ? { json: parsed } : { text };
  return {
    toolResult: { content: [content], toolUseId: message.toolCallId },
  };
}

function convertSystemContent(content: ChatMessage["content"]): { text: string }[] {
  const blocks = isString(content) ? [{ text: content, type: "text" as const }] : content;
  if (!Array.isArray(blocks) || blocks.length === 0) {
    throw invalidRequest(
      "System message content must be a nonempty string or a nonempty list of text parts.",
    );
  }
  return blocks.map((block) => {
    if (!isObject(block) || Array.isArray(block)) {
      throw invalidRequest("System message content parts must be text objects.");
    }
    const record = parseJsonObject(block);
    if (record.type !== "text") {
      throw new UnsupportedParameterError(
        "system content",
        "bedrock",
        "Converse system messages only accept text parts.",
      );
    }
    if (!isString(record.text) || record.text.length === 0) {
      throw invalidRequest("System message content text must be a nonempty string.");
    }
    return { text: record.text };
  });
}

function messageCachePoint(message: ChatMessage, model: string): CachePointBlock | undefined {
  if (!isAnthropicBedrockModel(model) && !model.includes("amazon.nova") && !isErgoModel(model))
    return undefined;
  const marks = [
    message.cacheControl,
    message.extraContent?.cache_control,
    message.extraContent?.cacheControl,
    ...(Array.isArray(message.content)
      ? message.content.flatMap((part) => [
          "cacheControl" in part ? part.cacheControl : undefined,
          "cache_control" in part ? part.cache_control : undefined,
        ])
      : []),
  ].filter((mark) => isJsonObject(mark) && mark.type === "ephemeral");
  if (marks.length === 0) return undefined;
  const long = marks.some((mark) => isJsonObject(mark) && mark.ttl === "1h");
  const short = marks.some((mark) => isJsonObject(mark) && mark.ttl === "5m");
  const ttl: "1h" | "5m" | undefined = isAnthropicBedrockModel(model)
    ? long
      ? "1h"
      : short
        ? "5m"
        : undefined
    : undefined;
  return { cachePoint: { type: "default", ...includeWhen(ttl !== undefined, { ttl }) } };
}

function settleCachePoints(
  system: ({ text: string } | CachePointBlock)[],
  messages: BedrockMessage[],
  model: string,
) {
  if (isErgoModel(model))
    for (const message of messages) {
      message.content = message.content.filter(
        (block, index) =>
          !("cachePoint" in block) ||
          (message.role === "user" && index > 0 && "text" in (message.content[index - 1] ?? {})),
      );
    }
  const contents = [system, ...messages.map((message) => message.content)];
  let excess = contents.flat().filter((block) => "cachePoint" in block).length - 4;
  let shorter = false;
  for (const content of contents) {
    for (let i = 0; i < content.length;) {
      const block = content[i];
      if (block !== undefined && "cachePoint" in block) {
        if (excess > 0) {
          content.splice(i, 1);
          excess--;
          continue;
        }
        if (block.cachePoint.ttl !== "1h") shorter = true;
        else if (shorter) delete block.cachePoint.ttl;
      }
      i++;
    }
  }
}

function convertMessages(messages: ChatMessage[], model: string) {
  const system: ({ text: string } | CachePointBlock)[] = [];
  const converted: BedrockMessage[] = [];
  let pendingToolResults: BedrockContentBlock[] = [];
  const flushTools = (): void => {
    if (pendingToolResults.length === 0) return;
    converted.push({ content: pendingToolResults, role: "user" });
    pendingToolResults = [];
  };

  for (const message of messages) {
    const cache = messageCachePoint(message, model);
    if (message.role === "system" || message.role === "developer") {
      system.push(...convertSystemContent(message.content));
      if (cache !== undefined) system.push(cache);
      continue;
    }
    if (message.role === "tool") {
      pendingToolResults.push(toolResult(message));
      if (cache !== undefined) pendingToolResults.push(cache);
      continue;
    }
    flushTools();
    if (message.role === "assistant") {
      const assistant = assistantMessage(message);
      if (assistant !== undefined) {
        if (cache !== undefined) assistant.content.push(cache);
        converted.push(assistant);
      }
      continue;
    }
    const user = userContent(message.content);
    if (cache !== undefined) user.push(cache);
    const last = converted.at(-1);
    if (last?.role === "user") {
      last.content.push(...user);
    } else {
      converted.push({ content: user, role: "user" });
    }
  }
  flushTools();
  settleCachePoints(system, converted, model);
  return {
    messages: converted,
    ...includeWhen(!(system.length === 0), { system }),
  };
}

function configuredTools(params: CompletionParams) {
  return (params.tools ?? []).flatMap((tool) => {
    if (tool.type !== "function" || !("function" in tool)) return [];
    // SAFETY: The provider contract establishes the asserted representation at this boundary.
    const functionTool = tool as FunctionTool;
    if (functionTool.function.name === structuredOutputToolName) {
      throw invalidRequest(
        `Tool name "${structuredOutputToolName}" is reserved for Bedrock structured output.`,
      );
    }
    return [
      {
        toolSpec: {
          description: functionTool.function.description ?? " ",
          inputSchema: {
            json: functionTool.function.parameters ?? {
              properties: {},
              type: "object",
            },
          },
          name: functionTool.function.name,
        },
      },
    ];
  });
}

function objectRecord(value: JsonValue | undefined) {
  return isObject(value) && !Array.isArray(value) ? parseJsonObject(value) : undefined;
}

function structuredOutputTool(responseFormat: JsonObject) {
  if (responseFormat.type === "json_object") {
    throw new UnsupportedParameterError(
      "responseFormat with type json_object",
      "bedrock",
      "Use a json_schema response format instead.",
    );
  }
  if (responseFormat.type !== "json_schema") {
    const type = isString(responseFormat.type) ? responseFormat.type : "unknown";
    throw new TypeError(`Unsupported Bedrock responseFormat type: ${type}.`);
  }
  const schema = objectRecord(objectRecord(responseFormat.json_schema)?.schema);
  if (schema === undefined) {
    throw new TypeError("Bedrock responseFormat.json_schema.schema must be an object.");
  }
  return {
    toolSpec: {
      description: "Provide the response matching the required schema.",
      inputSchema: {
        json: schema,
      },
      name: structuredOutputToolName,
    },
  };
}

function requireClosedObjects(schema: JsonObject): void {
  const declaration = schema.type;
  if (
    declaration === "object" ||
    (Array.isArray(declaration) && declaration.includes("object")) ||
    "properties" in schema ||
    "additionalProperties" in schema
  ) {
    if (schema.additionalProperties !== undefined && schema.additionalProperties !== false)
      throw new UnsupportedParameterError(
        "responseFormat schema",
        "bedrock",
        "Bedrock native output requires additionalProperties: false on every object.",
      );
    schema.additionalProperties = false;
  }
  for (const key of [
    "properties",
    "patternProperties",
    "$defs",
    "definitions",
    "dependentSchemas",
  ]) {
    const map = schema[key];
    if (isJsonObject(map))
      for (const child of Object.values(map)) if (isJsonObject(child)) requireClosedObjects(child);
  }
  for (const key of [
    "items",
    "additionalItems",
    "contains",
    "propertyNames",
    "not",
    "if",
    "then",
    "else",
    "unevaluatedItems",
    "unevaluatedProperties",
    "allOf",
    "anyOf",
    "oneOf",
    "prefixItems",
  ]) {
    const child = schema[key];
    if (isJsonObject(child)) requireClosedObjects(child);
    else if (Array.isArray(child))
      for (const nested of child) if (isJsonObject(nested)) requireClosedObjects(nested);
  }
}

function ergoOutputConfig(responseFormat: JsonObject) {
  const schema = structuredClone(structuredOutputTool(responseFormat).toolSpec.inputSchema.json);
  requireClosedObjects(schema);
  const named = objectRecord(responseFormat.json_schema);
  return {
    textFormat: {
      type: "json_schema",
      structure: {
        jsonSchema: {
          schema: JSON.stringify(schema),
          name: isString(named?.name) && named.name.length > 0 ? named.name : "structured_output",
          ...includeWhen(isString(named?.description) && named.description.length > 0, {
            description: named?.description,
          }),
        },
      },
    },
  };
}

function replayedToolConfig(messages: BedrockMessage[]) {
  const names = new Set<string>();
  for (const message of messages) {
    for (const block of message.content) {
      if ("toolUse" in block) names.add(block.toolUse.name);
    }
  }
  if (names.size === 0) return undefined;
  return {
    tools: [...names].map((name) => ({
      toolSpec: {
        description: " ",
        inputSchema: {
          json: {
            properties: {},
            type: "object",
          },
        },
        name,
      },
    })),
  };
}

function convertToolChoice(
  toolChoice: CompletionParams["toolChoice"],
  toolNames: Set<string>,
): { any: JsonObject } | { tool: { name: string } } | undefined {
  if (toolChoice === undefined || toolChoice === "auto") return undefined;
  if (toolChoice === "none") {
    throw new UnsupportedParameterError(
      "toolChoice",
      "bedrock",
      "Use 'auto', 'none', 'required', or a named function choice.",
    );
  }
  if (toolChoice === "required") {
    if (toolNames.size === 0) {
      throw invalidRequest("toolChoice 'required' requires at least one tool.");
    }
    return { any: {} };
  }
  if (isObject(toolChoice)) {
    const keys = Object.keys(toolChoice).toSorted();
    const functionChoice = "function" in toolChoice ? toolChoice.function : undefined;
    if (
      keys.join(",") !== "function,type" ||
      toolChoice.type !== "function" ||
      !isObject(functionChoice) ||
      Array.isArray(functionChoice) ||
      Object.keys(functionChoice).join(",") !== "name" ||
      !isString(functionChoice.name) ||
      functionChoice.name.length === 0
    ) {
      throw invalidRequest(
        "toolChoice must be a function choice containing only a nonempty function name.",
      );
    }
    if (!toolNames.has(functionChoice.name)) {
      throw invalidRequest(
        `toolChoice names '${functionChoice.name}', which is not present in tools.`,
      );
    }
    return { tool: { name: functionChoice.name } };
  }
  throw new UnsupportedParameterError(
    "toolChoice",
    "bedrock",
    "Use 'auto', 'none', 'required', or a named function choice.",
  );
}

function toolConfiguration(params: CompletionParams, messages: BedrockMessage[]) {
  const tools = configuredTools(params);
  if (params.responseFormat !== undefined && !isErgoModel(params.model)) {
    if (isGptOssBedrockModel(params.model)) {
      throw new UnsupportedParameterError(
        "responseFormat",
        "bedrock",
        "Bedrock does not constrain gpt-oss output to a schema, so the answer may not be JSON.",
      );
    }
    if (!params.model.includes("anthropic.")) {
      throw new UnsupportedParameterError(
        "responseFormat",
        "bedrock",
        "Structured output is supported only for Anthropic Claude models on Bedrock.",
      );
    }
    if (params.stream === true) {
      throw new UnsupportedParameterError(
        "responseFormat with stream",
        "bedrock",
        "Bedrock exposes the forced structured-output tool as streaming tool-call deltas. Use stream: false.",
      );
    }
    if (
      params.reasoningEffort !== undefined &&
      params.reasoningEffort !== "auto" &&
      params.reasoningEffort !== "none"
    ) {
      throw new UnsupportedParameterError(
        "responseFormat with reasoningEffort",
        "bedrock",
        "Claude rejects forced tool use while extended thinking is enabled. Omit reasoningEffort or use none.",
      );
    }
    if (params.toolChoice === "none") {
      throw new UnsupportedParameterError(
        "toolChoice='none' with responseFormat",
        "bedrock",
        "responseFormat is emulated via a forced tool call, which toolChoice 'none' forbids.",
      );
    }
    tools.push(structuredOutputTool(params.responseFormat));
    const forcedChoice = { tool: { name: structuredOutputToolName } };
    const names = new Set(tools.map((tool) => tool.toolSpec.name));
    const requestedChoice = convertToolChoice(params.toolChoice, names);
    if (
      requestedChoice !== undefined &&
      JSON.stringify(requestedChoice) !== JSON.stringify({ any: {} }) &&
      JSON.stringify(requestedChoice) !== JSON.stringify(forcedChoice)
    ) {
      throw new UnsupportedParameterError(
        "toolChoice with responseFormat",
        "bedrock",
        "responseFormat requires the reserved structured-output tool. Drop the named toolChoice or omit responseFormat to force a different tool.",
      );
    }
    return {
      toolChoice: forcedChoice,
      tools,
    };
  }
  if (params.toolChoice === "none") return replayedToolConfig(messages);
  const names = new Set(tools.map((tool) => tool.toolSpec.name));
  const toolChoice = convertToolChoice(params.toolChoice, names);
  if (
    toolChoice !== undefined &&
    params.reasoningEffort !== undefined &&
    params.reasoningEffort !== "auto" &&
    params.reasoningEffort !== "none" &&
    !isGptOssBedrockModel(params.model) &&
    !isErgoModel(params.model) &&
    !isNova2LiteModel(params.model) &&
    !isGrokReasoningModel(params.model)
  ) {
    throw new UnsupportedParameterError(
      "toolChoice with reasoningEffort",
      "bedrock",
      "Claude rejects forced tool use with manual extended thinking. Use toolChoice 'auto' or disable reasoningEffort to force a tool.",
    );
  }
  if (tools.length === 0) return replayedToolConfig(messages);
  return { tools, ...includeWhen(!(toolChoice === undefined), { toolChoice }) };
}

function completionRequest(params: CompletionParams) {
  const converted = convertMessages(params.messages, params.model);
  const stop = params.stop;
  const ergo = isErgoModel(params.model);
  const nova = isNova2LiteModel(params.model);
  const grok = isGrokReasoningModel(params.model);
  const highNova = nova && params.reasoningEffort === "high";
  const inferenceConfig = compactObject({
    maxTokens: highNova ? undefined : resolveOutputTokenLimit(params),
    stopSequences:
      ergo || stop === undefined || stop === "" || (Array.isArray(stop) && stop.length === 0)
        ? undefined
        : isString(stop)
          ? [stop]
          : stop,
    temperature: highNova ? undefined : params.temperature,
    topP: highNova ? undefined : params.topP,
  });
  const configuredFields = params.providerOptions?.additionalModelRequestFields;
  const configuredFieldsObject: JsonObject = isObject(configuredFields)
    ? parseJsonObject(configuredFields)
    : {};
  const additionalModelRequestFields = { ...configuredFieldsObject };
  if (
    params.reasoningEffort !== undefined &&
    params.reasoningEffort !== "auto" &&
    params.reasoningEffort !== "none"
  ) {
    const gptOss = isGptOssBedrockModel(params.model);
    if (gptOss && !gptOssReasoningEfforts.has(params.reasoningEffort)) {
      throw new UnsupportedParameterError(
        `reasoning_effort '${params.reasoningEffort}'`,
        "bedrock",
        "gpt-oss on Bedrock takes one of: low, medium, high.",
      );
    }
    const allowedEfforts = ergo
      ? ergoReasoningEfforts
      : nova
        ? gptOssReasoningEfforts
        : grok
          ? grokReasoningEfforts
          : undefined;
    if (allowedEfforts !== undefined && !allowedEfforts.has(params.reasoningEffort)) {
      throw new UnsupportedParameterError(
        "reasoningEffort",
        "bedrock",
        "Supported reasoning efforts: " + [...allowedEfforts].join(", "),
      );
    }
    if (
      !gptOss &&
      !ergo &&
      !nova &&
      !grok &&
      !isAnthropicBedrockModel(params.model) &&
      !params.model.startsWith("arn:")
    ) {
      throw new UnsupportedParameterError(
        "reasoningEffort",
        "bedrock",
        "reasoningEffort is only translated for Anthropic Claude models on Bedrock. For other models, pass the model's own reasoning field in additionalModelRequestFields.",
      );
    }
    if (gptOss) {
      additionalModelRequestFields.reasoning_effort = params.reasoningEffort;
    } else if (ergo || grok) {
      const reasoning: JsonObject = isJsonObject(additionalModelRequestFields.reasoning)
        ? parseJsonObject(additionalModelRequestFields.reasoning)
        : {};
      const merged: JsonObject = { ...reasoning, effort: params.reasoningEffort };
      if (ergo && !("summary" in merged)) merged.summary = "auto";
      additionalModelRequestFields.reasoning = merged;
    } else if (nova) {
      additionalModelRequestFields.reasoningConfig = {
        type: "enabled",
        maxReasoningEffort: params.reasoningEffort,
      };
    } else {
      additionalModelRequestFields.reasoning_config = {
        budget_tokens: reasoningBudgets[params.reasoningEffort],
        type: "enabled",
      };
    }
  }
  const toolConfig = toolConfiguration(params, converted.messages);
  return compactObject({
    ...params.providerOptions,
    ...converted,
    additionalModelRequestFields:
      Object.keys(additionalModelRequestFields).length === 0
        ? undefined
        : additionalModelRequestFields,
    inferenceConfig: Object.keys(inferenceConfig).length === 0 ? undefined : inferenceConfig,
    modelId: params.model,
    ...includeWhen(ergo && params.responseFormat !== undefined, {
      outputConfig:
        ergo && params.responseFormat !== undefined
          ? ergoOutputConfig(params.responseFormat)
          : undefined,
    }),
    toolConfig,
  });
}

function normalizedUsage(value: JsonValue | undefined): CompletionUsage | undefined {
  if (!isObject(value)) return undefined;
  const usage = parseJsonObject(value);
  const cacheRead = Number(usage.cacheReadInputTokens ?? 0);
  const cacheWrite = Number(usage.cacheWriteInputTokens ?? 0);
  const input = Number(usage.inputTokens ?? 0);
  const output = Number(usage.outputTokens ?? 0);
  const prompt = input + cacheRead + cacheWrite;
  return {
    completionTokens: output,
    promptTokens: prompt,
    totalTokens: prompt + output,
    ...includeWhen(isNumber(usage.cacheReadInputTokens), {
      promptTokensDetails: { cachedTokens: cacheRead },
    }),
  };
}

function bedrockFinishReason(value: JsonValue | undefined): Exclude<FinishReason, null> {
  if (!isString(value)) return "stop";
  switch (value) {
    case "content_filtered":
    case "guardrail_intervened":
      return "content_filter";
    case "max_tokens":
    case "model_context_window_exceeded":
      return "length";
    case "tool_use":
      return "tool_calls";
    default:
      return "stop";
  }
}

function normalizeCompletion<Value>(value: Value, model: string): ChatCompletion {
  const response = parseJsonObject(value);
  const output = parseJsonObject(response.output ?? {});
  const message = parseJsonObject(output.message ?? {});
  const blocks = Array.isArray(message.content) ? message.content : [];
  let content = "";
  let reasoning = "";
  const toolCalls: ToolCall[] = [];
  for (const entry of blocks) {
    const block = parseJsonObject(entry);
    if (isString(block.text)) content += block.text;
    const reasoningContent = parseOptionalJsonObject(block.reasoningContent);
    const reasoningText = parseOptionalJsonObject(reasoningContent?.reasoningText);
    if (isString(reasoningText?.text)) {
      reasoning += reasoningText.text;
    }
    const toolUse = parseOptionalJsonObject(block.toolUse);
    if (toolUse !== undefined) {
      toolCalls.push({
        function: {
          arguments: JSON.stringify(toolUse.input ?? {}),
          name: isString(toolUse.name) ? toolUse.name : "",
        },
        id: isString(toolUse.toolUseId) ? toolUse.toolUseId : "",
        type: "function",
      });
    }
  }
  const usage = normalizedUsage(response.usage);
  const structuredOutput =
    response.stopReason === "tool_use" &&
    toolCalls.length === 1 &&
    toolCalls[0]?.function.name === structuredOutputToolName
      ? toolCalls[0]
      : undefined;
  return {
    choices: [
      {
        finishReason:
          structuredOutput === undefined ? bedrockFinishReason(response.stopReason) : "stop",
        index: 0,
        message: {
          content: structuredOutput?.function.arguments ?? (content.length === 0 ? null : content),
          role: "assistant",
          ...includeWhen(!(reasoning.length === 0), { reasoning }),
          ...includeWhen(!(toolCalls.length === 0 || structuredOutput !== undefined), {
            toolCalls,
          }),
        },
      },
    ],
    created: unixTimestamp(),
    id: requestIdOf(isObject(value) && !Array.isArray(value) ? value : {}),
    model: isString(response.model) ? response.model : model,
    object: "chat.completion",
    provider: "bedrock",
    raw: value,
    ...includeWhen(!(usage === undefined), { usage }),
  };
}

function jsonHasNonFinite(value: JsonValue): boolean {
  if (isNumber(value)) return !Number.isFinite(value);
  if (Array.isArray(value)) return value.some(jsonHasNonFinite);
  if (!isJsonObject(value)) return false;
  return Object.values(value).some((entry) => entry !== undefined && jsonHasNonFinite(entry));
}

function declaredToolNames(tools: Tool[]): Set<string> {
  return new Set(
    tools.flatMap((tool) => {
      if (tool.type !== "function" || !("function" in tool)) return [];
      // SAFETY: Function tools carry a name on the nested function object.
      const functionTool = tool as FunctionTool;
      return [functionTool.function.name];
    }),
  );
}

function recoverTextToolCall(completion: ChatCompletion, toolNames: Set<string>): ChatCompletion {
  const choice = completion.choices[0];
  if (choice === undefined) return completion;
  const message = choice.message;
  if (
    choice.finishReason !== "stop" ||
    message.toolCalls !== undefined ||
    !isString(message.content) ||
    message.content.length === 0
  ) {
    return completion;
  }
  let call: JsonObject;
  try {
    call = parseJsonObject(JSON.parse(message.content));
  } catch {
    return completion;
  }
  const keys = Object.keys(call);
  if (
    !keys.every((key) => key === "name" || key === "parameters" || key === "type") ||
    (call.type ?? "function") !== "function" ||
    !isString(call.name) ||
    !toolNames.has(call.name) ||
    !isJsonObject(call.parameters) ||
    jsonHasNonFinite(call.parameters)
  ) {
    return completion;
  }
  return {
    ...completion,
    choices: [
      {
        ...choice,
        finishReason: "tool_calls",
        message: {
          ...message,
          content: null,
          toolCalls: [
            {
              function: {
                arguments: JSON.stringify(call.parameters),
                name: call.name,
              },
              id: `call_${randomUUID().replaceAll("-", "")}`,
              type: "function",
            },
          ],
        },
      },
    ],
  };
}

function streamChunk<Value>(
  value: Value,
  state: {
    created: number;
    id: string;
    model: string;
    toolIndices: Map<number, number>;
  },
): ChatCompletionChunk | undefined {
  const event = parseJsonObject(value);
  const delta: ChatCompletionChunk["choices"][number]["delta"] = {
    role: "assistant",
  };
  let finishReason: FinishReason = null;

  if (event.messageStart !== undefined) {
    delta.content = "";
  } else if (event.contentBlockStart !== undefined) {
    const block = parseJsonObject(event.contentBlockStart);
    const start = parseJsonObject(block.start ?? {});
    const blockIndex = Number(block.contentBlockIndex ?? 0);
    if (start.reasoningContent !== undefined) {
      delta.reasoning = "";
    } else if (start.toolUse !== undefined) {
      const tool = parseJsonObject(start.toolUse);
      const toolIndex = state.toolIndices.size;
      state.toolIndices.set(blockIndex, toolIndex);
      delta.toolCalls = [
        {
          function: {
            arguments: "",
            name: isString(tool.name) ? tool.name : "",
          },
          id: isString(tool.toolUseId) ? tool.toolUseId : "",
          index: toolIndex,
          type: "function",
        },
      ];
    } else {
      delta.content = "";
    }
  } else if (event.contentBlockDelta !== undefined) {
    const block = parseJsonObject(event.contentBlockDelta);
    const rawDelta = parseJsonObject(block.delta ?? {});
    if (isString(rawDelta.text)) {
      delta.content = rawDelta.text;
    } else if (rawDelta.reasoningContent !== undefined) {
      const reasoning = parseJsonObject(rawDelta.reasoningContent);
      delta.reasoning = isString(reasoning.text) ? reasoning.text : "";
    } else if (rawDelta.toolUse !== undefined) {
      const tool = parseJsonObject(rawDelta.toolUse);
      const toolCall: ToolCallDelta = {
        function: {
          arguments: isString(tool.input) ? tool.input : "",
        },
        index: state.toolIndices.get(Number(block.contentBlockIndex ?? 0)) ?? 0,
      };
      delta.toolCalls = [toolCall];
    }
  } else if (event.messageStop !== undefined) {
    const stop = parseJsonObject(event.messageStop);
    finishReason = bedrockFinishReason(stop.stopReason);
  } else if (event.metadata !== undefined) {
    const metadata = parseJsonObject(event.metadata);
    const usage = normalizedUsage(metadata.usage);
    return {
      choices: [],
      created: state.created,
      id: state.id,
      model: state.model,
      object: "chat.completion.chunk",
      provider: "bedrock",
      raw: value,
      ...includeWhen(!(usage === undefined), { usage }),
    };
  } else {
    return undefined;
  }

  return {
    choices: [{ delta, finishReason, index: 0 }],
    created: state.created,
    id: state.id,
    model: state.model,
    object: "chat.completion.chunk",
    provider: "bedrock",
    raw: value,
  };
}

function normalizeStream<Event>(
  stream: AsyncIterable<Event>,
  model: string,
  responseId: string,
): AsyncIterable<ChatCompletionChunk> {
  const state = {
    created: unixTimestamp(),
    id: responseId,
    model,
    toolIndices: new Map<number, number>(),
  };
  return produceClosingAsyncIterable(stream, async function* (source) {
    for await (const event of source) {
      const chunk = streamChunk(event, state);
      if (chunk !== undefined) yield chunk;
    }
  });
}

const batchStatuses = {
  Completed: "completed",
  Expired: "expired",
  Failed: "failed",
  InProgress: "in_progress",
  PartiallyCompleted: "completed",
  Scheduled: "validating",
  Stopped: "cancelled",
  Stopping: "cancelling",
  Submitted: "validating",
  Validating: "validating",
} satisfies Record<string, BatchStatus>;

function timestamp<Value>(value: Value): number {
  if (value instanceof Date) return Math.floor(value.getTime() / 1_000);
  if (isString(value)) {
    const parsed = Date.parse(value);
    return Number.isNaN(parsed) ? 0 : Math.floor(parsed / 1_000);
  }
  return 0;
}

function nestedString<Value>(value: Value, ...path: string[]): string | undefined {
  let current: unknown = value;
  for (const key of path) {
    if (!isObject(current) || !(key in current)) return undefined;
    // SAFETY: The key-in check establishes that this object contains the requested path segment.
    current = (current as JsonObject)[key];
  }
  return isString(current) ? current : undefined;
}

function normalizeBatch<Value>(value: Value): Batch {
  const job = parseJsonObject(value);
  const status =
    job.status === "Completed" ||
    job.status === "Expired" ||
    job.status === "Failed" ||
    job.status === "InProgress" ||
    job.status === "PartiallyCompleted" ||
    job.status === "Scheduled" ||
    job.status === "Stopped" ||
    job.status === "Stopping" ||
    job.status === "Submitted" ||
    job.status === "Validating"
      ? batchStatuses[job.status]
      : "in_progress";
  const batch: Batch = {
    completionWindow: "24h",
    createdAt: timestamp(job.submitTime),
    endpoint: "/v1/chat/completions",
    id: isString(job.jobArn) ? job.jobArn : "",
    object: "batch",
    provider: "bedrock",
    status,
    raw: value,
    inputFileId: nestedString(job.inputDataConfig, "s3InputDataConfig", "s3Uri") ?? "",
    outputFileId: nestedString(job.outputDataConfig, "s3OutputDataConfig", "s3Uri") ?? null,
    requestCounts: {
      completed: Number(job.successRecordCount ?? 0),
      failed: Number(job.errorRecordCount ?? 0),
      total: Number(job.totalRecordCount ?? 0),
    },
  };
  if (isString(job.jobName) && job.jobName.length > 0) {
    batch.metadata = { jobName: job.jobName };
  }
  if (isString(job.modelId)) batch.model = job.modelId;
  return batch;
}

function parseS3Uri(value: string) {
  if (!value.startsWith("s3://")) {
    throw invalidRequest(`Expected an S3 URI starting with "s3://", got: ${value}`);
  }
  const path = value.slice(5);
  const slash = path.indexOf("/");
  if (slash < 0) {
    throw invalidRequest(`S3 URI must include a key after the bucket name: ${value}`);
  }
  const bucket = path.slice(0, slash);
  const key = path.slice(slash + 1);
  if (bucket.length === 0 || key.length === 0) {
    throw invalidRequest(`S3 URI has an empty bucket or key: ${value}`);
  }
  return { bucket, key };
}

function optionString(options: JsonObject, camel: string, snake: string): string | undefined {
  const value = options[camel] ?? options[snake];
  return isString(value) && value.length > 0 ? value : undefined;
}

async function bodyText<Value>(value: Value): Promise<string> {
  if (isString(value)) return value;
  if (value instanceof Uint8Array) return new TextDecoder().decode(value);
  if (isObject(value)) {
    // SAFETY: The provider contract establishes the asserted representation at this boundary.
    const transform = (value as { transformToString?: () => Promise<string> }).transformToString;
    if (transform !== undefined) return transform.call(value);
  }
  throw new TypeError("AWS returned an unreadable response body.");
}

async function invokeModelJson(
  runtime: BedrockClientLike,
  request: ConstructorParameters<typeof InvokeModelCommand>[0],
  requestOptions: { abortSignal: AbortSignal } | undefined,
): Promise<{ payload: JsonObject; requestId: string }> {
  const command = new InvokeModelCommand(request);
  const response =
    requestOptions === undefined
      ? await runtime.send(command)
      : await runtime.send(command, requestOptions);
  return {
    payload: parseJsonObject(
      JSON.parse(await bodyText(response.body)),
      "Bedrock InvokeModel response",
    ),
    requestId: requestIdOf(response),
  };
}

function mintedCompletionId(): string {
  return `chatcmpl-${randomUUID().replaceAll("-", "")}`;
}

function requestIdOf(response: { $metadata?: { requestId?: string } }): string {
  return isString(response.$metadata?.requestId) && response.$metadata.requestId.length > 0
    ? response.$metadata.requestId
    : mintedCompletionId();
}

function pegasusResponseStream(
  stream: AsyncIterable<BedrockNativeStreamEvent>,
  modelId: string,
  requestId: string,
): AsyncIterable<ChatCompletionChunk> {
  const created = unixTimestamp();
  return produceClosingAsyncIterable(stream, async function* (source) {
    for await (const event of source) {
      const payload = bedrockStreamPayload(event);
      if (payload === undefined) continue;
      yield* convertPegasusStreamEvent(payload, modelId, requestId, created);
    }
  });
}

function batchResults(text: string, model: string): BatchResult {
  const results: BatchResult["results"] = [];
  for (const line of text.split("\n")) {
    if (line.trim().length === 0) continue;
    let record: JsonObject;
    try {
      record = parseJsonObject(JSON.parse(line));
    } catch {
      continue;
    }
    const customId = isString(record.recordId) ? record.recordId : "";
    if (isObject(record.error)) {
      const error = parseJsonObject(record.error);
      results.push({
        customId,
        error: {
          code: isString(error.errorCode) ? error.errorCode : "unknown",
          message: isString(error.errorMessage) ? error.errorMessage : "Unknown error",
        },
      });
    } else if (record.modelOutput !== undefined) {
      try {
        results.push({
          customId,
          result: normalizeCompletion(record.modelOutput, model),
        });
      } catch (error) {
        results.push({
          customId,
          error: {
            code: "parse_error",
            message: `Failed to parse model output: ${error instanceof Error ? error.message : String(error)}`,
          },
        });
      }
    } else {
      results.push({
        customId,
        error: {
          code: "unknown",
          message: "Record contains neither modelOutput nor error",
        },
      });
    }
  }
  return { results };
}

/** AWS Bedrock adapter using Converse, model invocation, control-plane, and S3 APIs. */
export class BedrockProvider extends BaseProvider {
  readonly metadata: ProviderMetadata;
  protected override readonly readsCacheControlSideChannel: boolean = true;
  private readonly control: BedrockControlClientLike;
  private readonly runtime: BedrockClientLike;
  private readonly s3: BedrockS3ClientLike;
  private readonly profileModelIds = new Map<string, Promise<string>>();

  constructor(options: ProviderOptions = {}, clients: BedrockProviderClients = {}) {
    if (options.maxRetries !== undefined) rejectMaxRetries("bedrock");
    super(options);
    const resolved = createClients(options, clients);
    this.control = resolved.control;
    this.runtime = resolved.runtime;
    this.s3 = resolved.s3;
    if (clients.control === undefined && resolved.control instanceof BedrockClient)
      this.ownResource(resolved.control, () => {
        if (resolved.control instanceof BedrockClient) resolved.control.destroy();
      });
    if (clients.runtime === undefined && resolved.runtime instanceof BedrockRuntimeClient)
      this.ownResource(resolved.runtime, () => {
        if (resolved.runtime instanceof BedrockRuntimeClient) resolved.runtime.destroy();
      });
    if (clients.s3 === undefined && resolved.s3 instanceof S3Client)
      this.ownResource(resolved.s3, () => {
        if (resolved.s3 instanceof S3Client) resolved.s3.destroy();
      });
    const apiBase = options.apiBase ?? getEnvironmentVariable("AWS_ENDPOINT_URL_BEDROCK_RUNTIME");
    this.metadata = completeProviderMetadata({
      capabilities: { ...bedrockCapabilities },
      documentationUrl: "https://aws.amazon.com/bedrock/",
      envApiBase: "AWS_ENDPOINT_URL_BEDROCK_RUNTIME",
      envApiKey: "AWS_BEARER_TOKEN_BEDROCK",
      messagesNative: true,
      name: "bedrock",
      requiresApiKey: false,
      ...includeWhen(!(apiBase === undefined), { apiBase }),
    });
  }

  override servesMessagesNatively(model: string): boolean {
    return isAnthropicBedrockModel(model);
  }

  override supportsCompletionResponseFormat(model: string): boolean {
    return isAnthropicBedrockModel(model) || isPegasusBedrockModel(model) || isErgoModel(model);
  }

  override messages(
    params: MessagesParams,
    options?: CompletionOperationOptions,
  ): Promise<AsyncIterable<MessageStreamEvent> | MessageResponse> {
    if (params.safeguards !== undefined)
      return Promise.reject(new UnsupportedParameterError("safeguards", "bedrock"));
    const outputConfig = formatlessOutputConfig(params);
    if (
      (params.outputFormat !== undefined && outputConfig === undefined) ||
      !this.servesMessagesNatively(params.model)
    ) {
      return super.messages(
        isErgoModel(params.model) ? params : withoutEffortBesideAFormat(params),
        options,
      );
    }
    return this.execute(async () => {
      const body = bedrockNativeMessagesBody(params);
      if (outputConfig !== undefined) body.output_config = outputConfig;
      // SAFETY: Provider options are extra InvokeModel fields such as guardrailIdentifier.
      const request = {
        accept: "application/json",
        body: JSON.stringify(body),
        contentType: "application/json",
        modelId: params.model,
        ...params.providerOptions,
      } as never;
      const requestOptions = timeoutAbortOptions(params.timeout);
      if (params.stream === true) {
        const command = new InvokeModelWithResponseStreamCommand(request);
        const response = await (requestOptions === undefined
          ? this.runtime.send(command)
          : this.runtime.send(command, requestOptions));
        if (!isAsyncIterable(response.body)) {
          throw new TypeError("Bedrock returned an empty Messages stream.");
        }
        return this.protectStream(nativeMessagesStream(response.body));
      }
      const { payload } = await invokeModelJson(this.runtime, request, requestOptions);
      return nativeMessage(payload);
    });
  }

  override completion(
    params: CompletionParams,
  ): Promise<AsyncIterable<ChatCompletionChunk> | ChatCompletion> {
    if (params.messages.length === 0) {
      return Promise.reject(new TypeError("The messages array cannot be empty."));
    }
    if (!params.model.startsWith("arn:") || !params.model.includes(APPLICATION_INFERENCE_PROFILE)) {
      if (isPegasusBedrockModel(params.model)) {
        return this.execute(async () => await this.pegasusCompletion(params, params.model));
      }
      const request = completionRequest(params);
      return this.execute(async () => await this.converseCompletion(params, request, params.model));
    }
    return this.execute(async () => {
      const modelId = await this.profileModelId(params.model, params.timeout);
      if (isPegasusBedrockModel(modelId)) {
        return await this.pegasusCompletion(params, modelId);
      }
      return await this.converseCompletion(params, completionRequest(params), modelId);
    });
  }

  override imageEdit(params: ImageEditParams): Promise<ImageGenerationResponse> {
    return this.execute(async () => {
      const options = { ...params.providerOptions };
      const timeout = isNumber(options.timeout) ? options.timeout : undefined;
      const invokeOptions: JsonObject = {};
      const bodyFields: JsonObject = {};
      for (const [key, value] of Object.entries(options)) {
        if (key === "timeout") continue;
        if (INVOKE_MODEL_OPTIONS.has(key)) invokeOptions[key] = value;
        else bodyFields[key] = value;
      }
      const body = await stabilityEditBody(params, bodyFields);
      const { payload } = await invokeModelJson(
        this.runtime,
        {
          ...invokeOptions,
          accept: "application/json",
          body: JSON.stringify(body),
          contentType: "application/json",
          modelId: params.model,
        },
        timeoutAbortOptions(timeout),
      );
      return convertStabilityResponse(payload, body.output_format);
    });
  }

  private async converseCompletion(
    params: CompletionParams,
    request: ReturnType<typeof completionRequest>,
    modelId: string,
  ): Promise<AsyncIterable<ChatCompletionChunk> | ChatCompletion> {
    const requestOptions = timeoutAbortOptions(params.timeout);
    const stops = isErgoModel(modelId)
      ? (isString(params.stop) ? [params.stop] : (params.stop ?? [])).filter(
          (stop) => stop.length > 0,
        )
      : [];
    if (params.stream === true) {
      // SAFETY: The provider contract establishes the asserted representation at this boundary.
      const command = new ConverseStreamCommand(request as never);
      const controller = new AbortController();
      const signal =
        requestOptions === undefined
          ? controller.signal
          : AbortSignal.any([controller.signal, requestOptions.abortSignal]);
      const response = await this.runtime.send(command, { abortSignal: signal });
      if (!isAsyncIterable(response.stream)) {
        throw new TypeError("Bedrock returned an empty Converse stream.");
      }
      const normalized = requireFinishedChoices(
        normalizeStream(
          iterateClosing(abortOnStreamReturn(response.stream, controller)),
          params.model,
          requestIdOf(response),
        ),
        "bedrock",
      );
      return abortOnStreamReturn(
        this.protectStream(stops.length > 0 ? cutStreamAtStop(normalized, stops) : normalized),
        controller,
      );
    }
    // SAFETY: The provider contract establishes the asserted representation at this boundary.
    const command = new ConverseCommand(request as never);
    const response =
      requestOptions === undefined
        ? await this.runtime.send(command)
        : await this.runtime.send(command, requestOptions);
    const completion = normalizeCompletion(response, params.model);
    if (
      params.tools !== undefined &&
      params.tools.length > 0 &&
      params.toolChoice !== "none" &&
      isLlamaBedrockModel(modelId)
    ) {
      return recoverTextToolCall(completion, declaredToolNames(params.tools));
    }
    return stops.length > 0 ? cutAtStop(completion, stops) : completion;
  }

  private async pegasusCompletion(
    params: CompletionParams,
    pegasusModelId: string,
  ): Promise<AsyncIterable<ChatCompletionChunk> | ChatCompletion> {
    const options = { ...params.providerOptions };
    const extraFields = isJsonObject(options.additionalModelRequestFields)
      ? parseJsonObject(options.additionalModelRequestFields)
      : {};
    delete options.additionalModelRequestFields;
    const body = pegasusBody(params, pegasusModelId, extraFields);
    // SAFETY: Remaining provider options are extra InvokeModel fields such as guardrailIdentifier.
    const request = {
      ...options,
      accept: "application/json",
      body: JSON.stringify(body),
      contentType: "application/json",
      modelId: params.model,
    } as never;
    const requestOptions = timeoutAbortOptions(params.timeout);
    if (params.stream === true) {
      const command = new InvokeModelWithResponseStreamCommand(request);
      const response =
        requestOptions === undefined
          ? await this.runtime.send(command)
          : await this.runtime.send(command, requestOptions);
      if (!isAsyncIterable(response.body)) {
        throw new TypeError("Bedrock returned an empty Pegasus stream.");
      }
      return this.protectStream(
        requireFinishedChoices(
          pegasusResponseStream(response.body, params.model, requestIdOf(response)),
          "bedrock",
        ),
      );
    }
    const { payload, requestId } = await invokeModelJson(this.runtime, request, requestOptions);
    return convertPegasusResponse(payload, params.model, requestId);
  }

  private async profileModelId(modelId: string, timeout: number | undefined): Promise<string> {
    if (!modelId.startsWith("arn:") || !modelId.includes(APPLICATION_INFERENCE_PROFILE)) {
      return modelId;
    }
    const cached = this.profileModelIds.get(modelId);
    if (cached !== undefined) return cached;
    const lookup = this.lookUpProfileModelId(modelId, timeout);
    this.profileModelIds.set(modelId, lookup);
    try {
      return await lookup;
    } catch (error) {
      if (this.profileModelIds.get(modelId) === lookup) this.profileModelIds.delete(modelId);
      throw error;
    }
  }

  private async lookUpProfileModelId(
    profileArn: string,
    timeout: number | undefined,
  ): Promise<string> {
    const requestOptions = timeoutAbortOptions(timeout);
    try {
      const command = new GetInferenceProfileCommand({
        inferenceProfileIdentifier: profileArn,
      });
      const profile =
        requestOptions === undefined
          ? await this.control.send(command)
          : await this.control.send(command, requestOptions);
      const models = Array.isArray(profile.models) ? profile.models : [];
      const first = models[0];
      const modelArn = isObject(first) && isString(first.modelArn) ? first.modelArn : undefined;
      if (modelArn === undefined) {
        throw new TypeError("Bedrock inference profile did not name a foundation model.");
      }
      return foundationModelId(modelArn);
    } catch (error) {
      if (!(error instanceof Error) || !isAccessDenied(error)) throw error;
      console.warn(
        `Reading Bedrock inference profile ${profileArn} was denied, so its requests go to Converse, which rejects the TwelveLabs Pegasus models. Grant bedrock:GetInferenceProfile to send Pegasus requests to InvokeModel.`,
      );
      return profileArn;
    }
  }

  override embedding(params: EmbeddingParams): Promise<EmbeddingResponse> {
    const input = params.input;
    if (!isString(input) && !(Array.isArray(input) && input.every((value) => isString(value)))) {
      return Promise.reject(
        new TypeError("Bedrock embeddings require a string or an array of strings."),
      );
    }
    const texts = isString(input) ? [input] : input;
    return this.execute(async () => {
      const { encodingFormat, providerOptions } = resolveEncodingFormat(
        params.encodingFormat,
        params.providerOptions,
        "bedrock",
      );
      const data: EmbeddingResponse["data"] = [];
      let totalTokens = 0;
      for (const [index, text] of texts.entries()) {
        const response = await this.runtime.send(
          new InvokeModelCommand({
            body: JSON.stringify(
              compactObject({
                dimensions: params.dimensions,
                inputText: text,
                ...providerOptions,
              }),
            ),
            contentType: "application/json",
            modelId: params.model,
          }),
        );
        const decoded: JsonValue = parseJsonValue(
          JSON.parse(await bodyText(response.body)),
          "Bedrock embedding response",
        );
        const parsed = parseJsonObject(decoded);
        data.push({
          embedding: Array.isArray(parsed.embedding)
            ? parsed.embedding.filter((value): value is number => isNumber(value))
            : [],
          index,
          object: "embedding",
        });
        totalTokens += Number(parsed.inputTextTokenCount ?? 0);
      }
      return applyEncodingFormat(
        {
          data,
          model: params.model,
          object: "list",
          provider: "bedrock",
          usage: { promptTokens: totalTokens, totalTokens },
        },
        encodingFormat,
      );
    });
  }

  override listModels(providerOptions: JsonObject = {}): Promise<Model[]> {
    return this.execute(async () => {
      const response = parseJsonObject(
        await this.control.send(new ListFoundationModelsCommand(providerOptions)),
      );
      const summaries = Array.isArray(response.modelSummaries) ? response.modelSummaries : [];
      let profiles = await listSystemInferenceProfiles(this.control);
      if (Object.keys(providerOptions).length > 0) {
        const matchingIds = new Set(
          summaries.flatMap((entry) => {
            const model = parseJsonObject(entry);
            return isString(model.modelId) ? [model.modelId] : [];
          }),
        );
        profiles = profiles.filter((profile) => routesOnlyTo(profile, matchingIds));
      }
      return convertBedrockListModels(summaries, profiles);
    });
  }

  override createBatch(params: CreateBatchParams): Promise<Batch> {
    const options = { ...params.providerOptions };
    const roleArn = optionString(options, "roleArn", "role_arn");
    const outputS3Uri = optionString(options, "outputS3Uri", "output_s3_uri");
    const modelId = optionString(options, "modelId", "model_id");
    const jobName =
      optionString(options, "jobName", "job_name") ??
      `any-llm-batch-${crypto.randomUUID().replaceAll("-", "").slice(0, 8)}`;
    if (roleArn === undefined) {
      return Promise.reject(invalidRequest("Bedrock batch requires providerOptions.roleArn."));
    }
    if (outputS3Uri === undefined) {
      return Promise.reject(invalidRequest("Bedrock batch requires providerOptions.outputS3Uri."));
    }
    if (modelId === undefined) {
      return Promise.reject(invalidRequest("Bedrock batch requires providerOptions.modelId."));
    }
    parseS3Uri(params.inputFilePath);
    parseS3Uri(outputS3Uri);
    return this.execute(async () => {
      const created = await this.control.send(
        new CreateModelInvocationJobCommand({
          inputDataConfig: {
            s3InputDataConfig: { s3Uri: params.inputFilePath },
          },
          jobName,
          modelId,
          modelInvocationType: "Converse",
          outputDataConfig: {
            s3OutputDataConfig: { s3Uri: outputS3Uri },
          },
          roleArn,
          ...includeWhen(!(params.metadata === undefined), {
            tags: Object.entries(params.metadata ?? {}).map(([key, value]) => ({
              key,
              value,
            })),
          }),
        }),
      );
      if (!isString(created.jobArn)) {
        throw new TypeError("Bedrock did not return a batch job ARN.");
      }
      const job = await this.control.send(
        new GetModelInvocationJobCommand({ jobIdentifier: created.jobArn }),
      );
      return normalizeBatch(job);
    });
  }

  override retrieveBatch(batchId: string): Promise<Batch> {
    return this.execute(async () =>
      normalizeBatch(
        await this.control.send(new GetModelInvocationJobCommand({ jobIdentifier: batchId })),
      ),
    );
  }

  override cancelBatch(batchId: string): Promise<Batch> {
    return this.execute(async () => {
      await this.control.send(new StopModelInvocationJobCommand({ jobIdentifier: batchId }));
      return normalizeBatch(
        await this.control.send(new GetModelInvocationJobCommand({ jobIdentifier: batchId })),
      );
    });
  }

  override listBatches(params: ListBatchesParams = {}): Promise<Batch[]> {
    return this.execute(async () => {
      const response = await this.control.send(
        new ListModelInvocationJobsCommand({
          maxResults: params.limit,
          nextToken: params.after,
          ...params.providerOptions,
        }),
      );
      return Array.isArray(response.invocationJobSummaries)
        ? response.invocationJobSummaries.map(normalizeBatch)
        : [];
    });
  }

  override retrieveBatchResults(batchId: string): Promise<BatchResult> {
    return this.execute(async () => {
      const job = await this.control.send(
        new GetModelInvocationJobCommand({ jobIdentifier: batchId }),
      );
      if (job.status !== "Completed" && job.status !== "PartiallyCompleted") {
        throw new BatchNotCompleteError(batchId, normalizeBatch(job).status, "bedrock");
      }
      const outputUri = nestedString(job.outputDataConfig, "s3OutputDataConfig", "s3Uri");
      const inputUri = nestedString(job.inputDataConfig, "s3InputDataConfig", "s3Uri");
      if (outputUri === undefined || inputUri === undefined) {
        throw invalidRequest("Bedrock batch job is missing its S3 input or output URI.");
      }
      const input = parseS3Uri(inputUri);
      const output = parseS3Uri(outputUri);
      const filename = input.key.split("/").at(-1) ?? input.key;
      const jobArn = isString(job.jobArn) ? job.jobArn : batchId;
      const jobId = jobArn.split("/").at(-1) ?? jobArn;
      const prefix = output.key.endsWith("/") ? output.key : `${output.key}/`;
      const object = await this.s3.send(
        new GetObjectCommand({
          Bucket: output.bucket,
          Key: `${prefix}${jobId}/${filename}.out`,
        }),
      );
      return batchResults(await bodyText(object.Body), isString(job.modelId) ? job.modelId : "");
    });
  }
}
