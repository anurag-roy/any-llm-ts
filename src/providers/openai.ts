import {
  applyEncodingFormat,
  resolveEncodingFormat,
  hasEmbeddingContentParts,
} from "../embedding.js";
import { withUsageDetails } from "../usage.js";
import { includeWhen } from "../utils.js";
import type { JsonValue } from "../types.js";
import { parseJsonObject, parseJsonObjectArray, parseOptionalJsonObject } from "../utils.js";
import type { JsonObject } from "../types.js";
import { isBoolean, isNumber, isObject, isString } from "../utils.js";
import { basename } from "node:path";
import { readFile } from "node:fs/promises";

import OpenAI, { toFile } from "openai";
import type { ClientOptions } from "openai";

import {
  BatchNotCompleteError,
  InvalidRequestError,
  MissingApiKeyError,
  normalizeProviderError,
  ProviderError,
  UnsupportedOperationError,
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
  ReasoningEffort,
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
  ImageEditParams,
  ImageGenerationParams,
  ImageGenerationResponse,
  ListBatchesParams,
  ListFilesParams,
  MessageResponse,
  MessageStreamEvent,
  MessagesParams,
  Model,
  ModerationParams,
  ModerationResponse,
  ProviderCapabilities,
  ProviderMetadata,
  ProviderOptions,
  ResponsesParams,
  Response,
  ResponseStreamEvent,
  SpeechParams,
  Tool,
  ToolCall,
  Transcription,
  TranscriptionParams,
  UploadFileParams,
} from "../types.js";
import { requireFinishedChoices } from "../streaming.js";
import { listedModel } from "../model.js";
import { completeProviderMetadata, completionParamsWithValidatedN } from "../provider-metadata.js";
import { resolveTranscriptionFile } from "../audio.js";
import { resolveImages } from "../image.js";
import { normalizeMessagesContainer } from "../messages-compat.js";
import {
  convertResponsesStream,
  messagesNeedsResponses,
  messagesParamsToResponsesParams,
  responseToMessageResponse,
} from "./openai-messages-responses.js";
import {
  compactObject,
  completionRequestOptions,
  flattenResponsesTools,
  getEnvironmentVariable,
  iterateClosing,
  isAsyncIterable,
  isFunction,
  mapAsyncIterable,
  notifyCompletionDispatch,
  produceClosingAsyncIterable,
  resolvedMaxRetries,
  timeoutRequestOptions,
} from "../utils.js";
import { BaseProvider } from "./base.js";
import {
  deleteOpenAIFile,
  downloadOpenAIFile,
  listOpenAIFiles,
  retrieveOpenAIFile,
  uploadOpenAIFile,
} from "./openai-files.js";

export const openAICapabilities: ProviderCapabilities = {
  audioSpeech: true,
  audioTranscription: true,
  batch: true,
  completion: true,
  embedding: true,
  files: false,
  imageEdit: true,
  imageGeneration: true,
  listModels: true,
  messages: true,
  moderation: true,
  pdfInput: true,
  reasoning: false,
  rerank: false,
  responses: true,
  streaming: true,
  videoGeneration: false,
  vision: true,
};

const baseOpenAICompatibleCapabilities: ProviderCapabilities = {
  ...openAICapabilities,
  audioSpeech: false,
  audioTranscription: false,
  batch: false,
  imageEdit: false,
  imageGeneration: false,
  responses: false,
};

interface OpenAIProviderConfig {
  apiBase?: string;
  capabilities?: Partial<ProviderCapabilities>;
  documentationUrl: string;
  envApiBase?: string;
  envApiKey?: string;
  gatewayControls?: boolean;
  name: string;
  fileOperations?: FileOperation[];
  messagesNative?: boolean;
  messagesToolsThinkingViaResponses?: boolean;
  promptCacheKeySupport?: ProviderMetadata["promptCacheKeySupport"];
  quirks?: OpenAIProviderQuirks;
  requiresApiKey?: boolean;
  supportsCompletionN?: boolean;
  supportsCompletionResponseFormat?: boolean;
}

interface OpenAIProviderQuirks {
  defaultModelOwner?: string;
  defaultSpeechResponseFormat?: SpeechParams["responseFormat"];
  stopStringAsArray?: boolean;
  flattenTextContentParts?: boolean;
  emptyToolResultAsString?: boolean;
  localEmbeddingEncoding?: boolean;
  filterEmptyStreamingChunks?: boolean;
  finishReasonMap?: Record<string, Exclude<FinishReason, null>>;
  maxCompletionTokensAsMaxTokens?: boolean;
  patchLlamaToolSchemas?: boolean;
  repairAdjacentToolCallIndexes?: boolean;
  rejectResponsesMaxToolCalls?: boolean;
  reasoningDirective?: "deepseek" | "openrouter" | "requesty";
  reasoningField?: "reasoning" | "reasoning_content";
  rejectSpeechInstructions?: boolean;
  rejectSpeechSpeed?: boolean;
  responseFormatMode?: "cerebras" | "together";
  rejectResponseFormat?: boolean;
  rejectStreamingResponseFormat?: boolean;
  speechInstructionsHint?: string;
  speechResponseFormats?: SpeechParams["responseFormat"][];
  xmlReasoning?: boolean;
  trimReasoningAtResponseTag?: boolean;
}

interface AzureProviderOptions extends ProviderOptions {
  apiVersion?: string;
}

interface AzureOpenAIClientOptions {
  azureADToken?: string;
  azureADTokenProvider?: () => Promise<string>;
  azureDeployment?: string;
  azureEndpoint?: string;
}

interface OpenAIMessageRequest {
  content: ChatMessage["content"];
  extra_content?: JsonObject;
  name?: string;
  reasoning?: string;
  reasoning_content?: string;
  refusal?: string | null;
  role: ChatMessage["role"];
  tool_call_id?: string;
  tool_calls?: {
    extra_content?: JsonObject;
    function: ToolCall["function"];
    id: string;
    type: "function";
  }[];
}

const openAIFileOperations: FileOperation[] = ["delete", "download", "list", "retrieve", "upload"];

function keptExtraContent(
  extraContent: JsonObject | undefined,
  keepNamespaces: readonly string[],
): JsonObject | undefined {
  if (extraContent === undefined || keepNamespaces.length === 0) return undefined;
  const kept: JsonObject = {};
  for (const namespace of keepNamespaces) {
    const value = extraContent[namespace];
    if (value !== undefined) kept[namespace] = value;
  }
  return Object.keys(kept).length === 0 ? undefined : kept;
}

interface ResponseTagResult<Content, Reasoning> {
  content: Content | string;
  reasoning: Reasoning | string | undefined;
}

function splitResponseTagFromReasoning<Content, Reasoning>(
  content: Content,
  reasoning: Reasoning,
): ResponseTagResult<Content, Reasoning> {
  if (content !== null && content !== undefined) return { content, reasoning };
  if (!isString(reasoning)) return { content, reasoning };
  const match = /<response>([\s\S]*?)<\/response>/u.exec(reasoning);
  if (match?.[1] === undefined) return { content, reasoning };
  return {
    content: match[1],
    reasoning: reasoning.slice(0, match.index) || undefined,
  };
}

function withoutExtraQuery(providerOptions: JsonObject | undefined): JsonObject {
  if (providerOptions === undefined) return {};
  return Object.fromEntries(
    Object.entries(providerOptions).filter(
      ([key]) => key !== "extra_query" && key !== "extraQuery",
    ),
  );
}

function extraQuery(providerOptions: JsonObject | undefined) {
  if (providerOptions === undefined) return {};
  const raw = providerOptions.extra_query ?? providerOptions.extraQuery;
  if (!isObject(raw) || Array.isArray(raw)) return {};
  return Object.fromEntries(
    Object.entries(parseJsonObject(raw)).flatMap(([key, value]) =>
      isString(value) ? [[key, value] as const] : [],
    ),
  );
}

function azureOpenAIBaseUrl(endpoint: string): string {
  const trimmed = endpoint.replace(/\/+$/u, "");
  return trimmed.endsWith("/openai/v1") ? `${trimmed}/` : `${trimmed}/openai/v1/`;
}

function azureOpenAICredential(
  apiKey: string | undefined,
  azureADToken: string | undefined,
  azureADTokenProvider: (() => PromiseLike<string> | string) | undefined,
): string | (() => Promise<string>) {
  if (azureADTokenProvider !== undefined) {
    return async () => {
      const token = await azureADTokenProvider();
      if (!isString(token) || token.length === 0) {
        throw new TypeError("Expected azureADTokenProvider to return a non-empty string.");
      }
      return token;
    };
  }
  const credential = apiKey ?? azureADToken;
  if (credential === undefined) {
    throw new MissingApiKeyError("azureopenai", "AZURE_OPENAI_API_KEY or AZURE_OPENAI_AD_TOKEN");
  }
  return credential;
}

function resolveApiKey(config: OpenAIProviderConfig, value: string | undefined): string {
  const apiKey = value ?? getEnvironmentVariable(config.envApiKey);
  if (apiKey !== undefined) return apiKey;
  if (config.requiresApiKey === false) return "not-required";
  throw new MissingApiKeyError(config.name, config.envApiKey ?? "provider-specific API key");
}

function toOpenAIMessage(
  message: ChatMessage,
  provider: string,
  options: {
    keepExtraContentNamespaces?: readonly string[];
    reasoningField?: "reasoning" | "reasoning_content";
    replayDeepSeekReasoning?: boolean;
    flattenTextContentParts?: boolean;
    emptyToolResultAsString?: boolean;
  } = {},
) {
  const keepNamespaces = options.keepExtraContentNamespaces ?? ["google"];
  const reasoningField = options.reasoningField ?? "reasoning_content";
  let content = message.content;
  if (options.flattenTextContentParts === true && Array.isArray(content)) {
    const texts = content.flatMap((part) =>
      part.type === "text" && "text" in part && isString(part.text) ? [part.text] : [],
    );
    // Mixed media still uses the OpenAI-compatible transport's content part format.
    if (texts.length === content.length) content = texts.join(" ");
  }
  if (options.emptyToolResultAsString === true && message.role === "tool" && content === null) {
    content = "";
  }
  const converted: OpenAIMessageRequest = {
    content,
    role: message.role,
  };
  if (message.name !== undefined) converted.name = message.name;
  if (message.refusal !== undefined) converted.refusal = message.refusal;
  if (message.toolCallId !== undefined) converted.tool_call_id = message.toolCallId;
  if (message.toolCalls !== undefined) {
    converted.tool_calls = message.toolCalls.map((toolCall) =>
      compactObject({
        extra_content: keptExtraContent(toolCall.extraContent, keepNamespaces),
        function: toolCall.function,
        id: toolCall.id,
        type: toolCall.type,
      }),
    );
  }
  if (isString(message.reasoning) && message.reasoning.length > 0) {
    if (reasoningField === "reasoning") converted.reasoning = message.reasoning;
    else converted.reasoning_content = message.reasoning;
  }
  if (provider === "deepseek") {
    if (options.replayDeepSeekReasoning === true && message.role === "assistant") {
      const deepseek = message.extraContent?.deepseek;
      if (isObject(deepseek)) {
        const reasoningContent = parseJsonObject(deepseek).reasoning_content;
        if (isString(reasoningContent)) {
          converted.reasoning_content = reasoningContent;
        }
      }
    }
  } else {
    const extraContent = keptExtraContent(message.extraContent, keepNamespaces);
    if (extraContent !== undefined) converted.extra_content = extraContent;
  }
  return compactObject(converted);
}

interface DeepSeekReasoningControls {
  reasoningEffort?: "high" | "low" | "max";
  thinkingType?: "disabled" | "enabled";
}

interface DeepSeekChatRequest {
  frequency_penalty?: number;
  logit_bias?: JsonValue;
  n?: number;
  parallel_tool_calls?: boolean;
  presence_penalty?: number;
  reasoning_effort?: string;
  seed?: number;
  service_tier?: string;
  thinking?: JsonValue;
  tool_choice?: CompletionParams["toolChoice"];
  user?: string;
  user_id?: JsonValue;
}

function deepSeekReasoningControls(
  effort: ReasoningEffort | undefined,
): DeepSeekReasoningControls | undefined {
  switch (effort) {
    case undefined:
    case "auto":
      return {};
    case "none":
      return { thinkingType: "disabled" };
    case "low":
      return { reasoningEffort: "low", thinkingType: "enabled" };
    case "medium":
    case "high":
    case "xhigh":
      return { reasoningEffort: "high", thinkingType: "enabled" };
    case "max":
      return { reasoningEffort: "max", thinkingType: "enabled" };
    default:
      return undefined;
  }
}

interface DeepSeekJsonModeRequest {
  messages?: OpenAIMessageRequest[];
  response_format?: JsonValue;
}

function isJsonRecord(value: JsonValue | undefined): value is JsonObject {
  return isObject(value) && !Array.isArray(value);
}

function applyDeepSeekJsonMode(request: DeepSeekJsonModeRequest): void {
  if (request.response_format === undefined) return;
  const responseFormat = parseJsonObject(request.response_format);
  if (responseFormat.type !== "json_schema") return;
  const jsonSchema = responseFormat.json_schema;
  if (!isJsonRecord(jsonSchema)) {
    throw new InvalidRequestError(
      "response_format of type 'json_schema' must include a 'json_schema' object",
      { provider: "deepseek" },
    );
  }
  const definition = parseJsonObject(jsonSchema);
  let schema: JsonObject | undefined;
  if ("schema" in definition) {
    if (!isJsonRecord(definition.schema)) {
      throw new InvalidRequestError(
        "response_format 'json_schema.schema' must be a JSON schema object",
        { provider: "deepseek" },
      );
    }
    schema = parseJsonObject(definition.schema);
  }
  const messages = request.messages;
  if (messages === undefined) {
    throw new TypeError("DeepSeek structured output requires messages.");
  }
  const last = messages.at(-1);
  if (last?.role !== "user") {
    throw new TypeError(
      "DeepSeek structured output requires the last message to be a user message.",
    );
  }
  const original = last.content;
  const jsonPrompt =
    schema === undefined
      ? "Please respond with a JSON object."
      : [
          "Please respond with a JSON object that matches the following schema:",
          "",
          JSON.stringify(schema, null, 2),
        ].join("\n");
  const instruction = [
    jsonPrompt,
    "",
    "Return the JSON object only, with no other text and no Markdown code fence.",
    "",
  ].join("\n");
  const content = Array.isArray(original)
    ? [{ text: instruction, type: "text" as const }, ...original]
    : isString(original)
      ? `${instruction}\n${original}\n`
      : original;
  const modified = messages.slice();
  modified[modified.length - 1] = { ...last, content };
  request.messages = modified;
  request.response_format = { type: "json_object" };
}

function applyDeepSeekV4ChatRequest(request: DeepSeekChatRequest, params: CompletionParams): void {
  delete request.frequency_penalty;
  delete request.logit_bias;
  delete request.n;
  delete request.parallel_tool_calls;
  delete request.presence_penalty;
  delete request.seed;
  delete request.service_tier;
  delete request.user;
  delete request.reasoning_effort;

  const controls = deepSeekReasoningControls(params.reasoningEffort);
  if (controls === undefined) {
    throw new InvalidRequestError(
      `reasoning_effort ${JSON.stringify(params.reasoningEffort)} is not supported by DeepSeek Chat`,
      { provider: "deepseek" },
    );
  }
  if (controls.reasoningEffort !== undefined) {
    request.reasoning_effort = controls.reasoningEffort;
  }

  const userId = params.user;
  if (userId !== undefined && request.user_id === undefined) {
    if (/^[a-zA-Z0-9_-]{1,512}$/u.exec(userId) === null) {
      throw new InvalidRequestError(
        "DeepSeek user_id must contain only ASCII letters, digits, underscores, or hyphens and be between 1 and 512 characters",
        { provider: "deepseek" },
      );
    }
    request.user_id = userId;
  }
  if (controls.thinkingType !== undefined && request.thinking === undefined) {
    request.thinking = { type: controls.thinkingType };
  }

  if (request.tool_choice === undefined) return;
  const thinking = isObject(request.thinking) ? parseJsonObject(request.thinking) : undefined;
  const thinkingEnabled = thinking?.type !== "disabled";
  const forcedToolChoice = request.tool_choice === "required" || isObject(request.tool_choice);
  if (thinkingEnabled && forcedToolChoice) {
    throw new InvalidRequestError(
      `tool_choice=${JSON.stringify(request.tool_choice)} is not supported while DeepSeek thinking is enabled; ` +
        "DeepSeek does not force required or named-function tool choices in thinking mode. " +
        'Disable thinking (providerOptions: { thinking: { type: "disabled" } }) or use ' +
        "tool_choice='auto' or 'none'.",
      { provider: "deepseek" },
    );
  }
}

function normalizeToolCalls(value: JsonValue | undefined): ToolCall[] | undefined {
  if (!Array.isArray(value)) return undefined;
  const toolCalls: ToolCall[] = [];
  for (const entry of value) {
    if (!isObject(entry)) continue;
    const record = parseJsonObject(entry);
    const fn = record.function;
    if (record.type !== "function" || !isString(record.id) || !isObject(fn)) {
      continue;
    }
    const functionRecord = parseJsonObject(fn);
    if (!isString(functionRecord.name) || !isString(functionRecord.arguments)) continue;
    const extraContent = record.extra_content ?? record.extraContent;
    const normalizedExtraContent = isObject(extraContent)
      ? parseJsonObject(extraContent)
      : undefined;
    toolCalls.push({
      function: {
        arguments: functionRecord.arguments,
        name: functionRecord.name,
      },
      id: record.id,
      type: "function",
      ...includeWhen(!(normalizedExtraContent === undefined), {
        extraContent: normalizedExtraContent,
      }),
    });
  }
  return toolCalls.length === 0 ? undefined : toolCalls;
}

function normalizeUsage(value: JsonValue | undefined): CompletionUsage | undefined {
  if (!isObject(value)) return undefined;
  const usage = parseJsonObject(value);
  const completionTokens = usage.completion_tokens ?? usage.completionTokens;
  const promptTokens = usage.prompt_tokens ?? usage.promptTokens;
  const totalTokens = usage.total_tokens ?? usage.totalTokens;
  if (!isNumber(completionTokens) || !isNumber(promptTokens) || !isNumber(totalTokens)) {
    return undefined;
  }
  const normalized: CompletionUsage = {
    completionTokens,
    promptTokens,
    totalTokens,
  };
  const timingFields = {
    completionTime: usage.completion_time ?? usage.completionTime,
    evalDuration: usage.eval_duration ?? usage.evalDuration,
    loadDuration: usage.load_duration ?? usage.loadDuration,
    promptEvalDuration: usage.prompt_eval_duration ?? usage.promptEvalDuration,
    promptTime: usage.prompt_time ?? usage.promptTime,
    queueTime: usage.queue_time ?? usage.queueTime,
    totalDuration: usage.total_duration ?? usage.totalDuration,
    totalTime: usage.total_time ?? usage.totalTime,
  };
  for (const [field, timing] of Object.entries(timingFields)) {
    if (isNumber(timing)) {
      parseJsonObject(normalized)[field] = timing;
    }
  }
  return withUsageDetails(normalized, usage);
}

function normalizeFinishReason(
  value: JsonValue | undefined,
  mapping: Record<string, Exclude<FinishReason, null>> = {},
): FinishReason {
  if (isString(value) && mapping[value] !== undefined) {
    return mapping[value];
  }
  return isString(value) ? value : null;
}

const reasoningTags = ["reasoning_content", "thinking", "think", "chain_of_thought"] as const;

function extractXmlReasoning(content: string) {
  const tagNames = reasoningTags
    .map((tag) => tag.replace(/[.*+?^${}()|[\]\\]/gu, "\\$&"))
    .join("|");
  const pattern = new RegExp(`<(${tagNames})>([\\s\\S]*?)</\\1>`, "gu");
  const reasoning: string[] = [];
  let remaining = content.replace(pattern, (_match, _tag: string, value: string) => {
    if (value.length > 0) reasoning.push(value);
    return "";
  });
  // A completed message can end inside an open reasoning tag. A mismatched closer
  // is not a truncation marker for an earlier opener, so preserve that literal content.
  const closerPattern = new RegExp(`</(?:${tagNames})>`, "gu");
  const lastCloser = [...remaining.matchAll(closerPattern)].at(-1);
  const from = lastCloser === undefined ? 0 : lastCloser.index + lastCloser[0].length;
  const openerPattern = new RegExp(`<(?:${tagNames})>`, "gu");
  openerPattern.lastIndex = from;
  const opener = openerPattern.exec(remaining);
  if (opener !== null) {
    const truncated = remaining.slice(opener.index + opener[0].length);
    if (truncated.length > 0) reasoning.push(truncated);
    remaining = remaining.slice(0, opener.index);
  }
  const joined = reasoning.join("\n");
  return {
    content: remaining.trim(),
    ...includeWhen(!(joined.length === 0), { reasoning: joined }),
  };
}

interface XmlStreamState {
  buffer: string;
  mode: "content" | "reasoning";
  tag?: string;
}

function partialTagLength(value: string, tags: string[]): number {
  let longest = 0;
  for (const tag of tags) {
    const limit = Math.min(value.length, tag.length - 1);
    for (let length = limit; length > 0; length -= 1) {
      if (value.endsWith(tag.slice(0, length))) {
        longest = Math.max(longest, length);
        break;
      }
    }
  }
  return longest;
}

function feedXmlReasoning(state: XmlStreamState, value: string, flush: boolean) {
  state.buffer += value;
  const content: string[] = [];
  const reasoning: string[] = [];
  while (state.buffer.length > 0) {
    if (state.mode === "content") {
      const matches = reasoningTags
        .flatMap((tag) => {
          const opening = `<${tag}>`;
          const position = state.buffer.indexOf(opening);
          return position < 0 ? [] : [{ opening, position, tag }];
        })
        .sort((left, right) => left.position - right.position);
      const match = matches[0];
      if (match !== undefined) {
        content.push(state.buffer.slice(0, match.position));
        state.buffer = state.buffer.slice(match.position + match.opening.length);
        state.mode = "reasoning";
        state.tag = match.tag;
        continue;
      }
      if (flush) {
        content.push(state.buffer);
        state.buffer = "";
        continue;
      }
      const partial = partialTagLength(
        state.buffer,
        reasoningTags.map((tag) => `<${tag}>`),
      );
      content.push(state.buffer.slice(0, state.buffer.length - partial));
      state.buffer = state.buffer.slice(state.buffer.length - partial);
      break;
    }

    const closing = `</${state.tag ?? "think"}>`;
    const position = state.buffer.indexOf(closing);
    if (position >= 0) {
      reasoning.push(state.buffer.slice(0, position));
      state.buffer = state.buffer.slice(position + closing.length);
      state.mode = "content";
      delete state.tag;
      continue;
    }
    if (flush) {
      reasoning.push(state.buffer);
      state.buffer = "";
      continue;
    }
    const partial = partialTagLength(state.buffer, [closing]);
    reasoning.push(state.buffer.slice(0, state.buffer.length - partial));
    state.buffer = state.buffer.slice(state.buffer.length - partial);
    break;
  }
  return { content: content.join(""), reasoning: reasoning.join("") };
}

function withoutChunkUsage(chunk: ChatCompletionChunk): ChatCompletionChunk {
  const clone = { ...chunk };
  delete clone.usage;
  return clone;
}

async function* xmlReasoningChunks(
  stream: AsyncIterable<ChatCompletionChunk>,
): AsyncIterable<ChatCompletionChunk> {
  const states = new Map<number, XmlStreamState>();
  const finished = new Set<number>();
  const templates = new Map<
    number,
    {
      choice: ChatCompletionChunk["choices"][number];
      chunk: ChatCompletionChunk;
      emitted: boolean;
    }
  >();
  for await (const chunk of iterateClosing(stream)) {
    const choices = chunk.choices.flatMap((choice) => {
      if (finished.has(choice.index)) return [choice];
      if (choice.finishReason !== null) finished.add(choice.index);
      const value = choice.delta.content;
      const state = states.get(choice.index) ?? { buffer: "", mode: "content" };
      states.set(choice.index, state);
      if (!isString(value) || value.length === 0) {
        if (choice.finishReason === null || state.buffer.length === 0) {
          return [choice];
        }
        const converted = feedXmlReasoning(state, "", true);
        templates.delete(choice.index);
        return [
          {
            ...choice,
            delta: {
              ...choice.delta,
              content: converted.content.length === 0 ? null : converted.content,
              ...includeWhen(!(converted.reasoning.length === 0), {
                reasoning: converted.reasoning,
              }),
            },
          },
        ];
      }
      const converted = feedXmlReasoning(state, value, choice.finishReason !== null);
      const normalized = {
        ...choice,
        delta: {
          ...choice.delta,
          content: converted.content.length === 0 ? null : converted.content,
          ...includeWhen(!(converted.reasoning.length === 0), { reasoning: converted.reasoning }),
        },
      };
      const emitted =
        converted.content.length > 0 ||
        converted.reasoning.length > 0 ||
        state.buffer.length === 0 ||
        Object.keys(choice.delta).some((key) => key !== "content");
      templates.set(choice.index, { choice: normalized, chunk, emitted });
      return emitted || choice.finishReason !== null ? [normalized] : [];
    });
    if (choices.length > 0 || chunk.choices.length === 0 || chunk.usage !== undefined) {
      yield { ...chunk, choices };
    }
  }

  for (const [index, state] of states) {
    if (state.buffer.length === 0) continue;
    const template = templates.get(index);
    if (template === undefined) continue;
    const converted = feedXmlReasoning(state, "", true);
    yield {
      ...(template.emitted ? withoutChunkUsage(template.chunk) : template.chunk),
      choices: [
        {
          ...template.choice,
          delta: {
            ...includeWhen(!template.emitted, template.choice.delta),
            content: converted.content.length === 0 ? null : converted.content,
            ...includeWhen(!(converted.reasoning.length === 0), { reasoning: converted.reasoning }),
          },
          finishReason: null,
        },
      ],
    };
  }
}

function repairAdjacentToolCallIndexes(
  stream: AsyncIterable<ChatCompletionChunk>,
): AsyncIterable<ChatCompletionChunk> {
  const openedByChoice = new Map<number, Set<number>>();
  const lastOpenedByChoice = new Map<number, number>();
  return mapAsyncIterable(stream, (chunk) => {
    for (const choice of chunk.choices) {
      const calls = choice.delta.toolCalls;
      if (calls === undefined) continue;
      const opened = openedByChoice.get(choice.index) ?? new Set<number>();
      openedByChoice.set(choice.index, opened);
      for (const call of calls) {
        if (call.id || call.function?.name) {
          opened.add(call.index);
          lastOpenedByChoice.set(choice.index, call.index);
        } else if (call.function?.arguments && !opened.has(call.index)) {
          const last = lastOpenedByChoice.get(choice.index);
          if (last !== undefined && call.index === last + 1) call.index = last;
        }
      }
    }
    return chunk;
  });
}

function normalizeXmlReasoningStream(
  stream: AsyncIterable<ChatCompletionChunk>,
): AsyncIterable<ChatCompletionChunk> {
  return produceClosingAsyncIterable(stream, xmlReasoningChunks);
}

async function* filterEmptyChunks(
  stream: AsyncIterable<ChatCompletionChunk>,
): AsyncIterable<ChatCompletionChunk> {
  for await (const chunk of iterateClosing(stream)) {
    if (chunk.choices.length > 0 || chunk.usage !== undefined) yield chunk;
  }
}

function filterEmptyStreamingChunks(
  stream: AsyncIterable<ChatCompletionChunk>,
): AsyncIterable<ChatCompletionChunk> {
  return produceClosingAsyncIterable(stream, filterEmptyChunks);
}

function normalizeReasoningDirective(value: JsonValue | undefined): JsonObject {
  if (!isObject(value)) return {};
  const raw = parseJsonObject(value);
  return compactObject({
    effort:
      isString(raw.effort) || isNumber(raw.effort) ? String(raw.effort).toLowerCase() : undefined,
    enabled: raw.enabled === undefined ? undefined : Boolean(raw.enabled),
    exclude: raw.exclude === undefined ? undefined : Boolean(raw.exclude),
    max_tokens:
      raw.max_tokens === undefined
        ? raw.maxTokens === undefined
          ? undefined
          : Number(raw.maxTokens)
        : Number(raw.max_tokens),
  });
}

function patchLlamaToolSchemas(value: Tool[] | undefined): Tool[] | undefined {
  if (!Array.isArray(value)) return value;
  return value.map((tool) => {
    if (!isObject(tool)) return tool;
    const cloned = parseJsonObject(structuredClone(tool));
    const fn = cloned.function;
    if (!isObject(fn)) return cloned;
    const parameters = parseJsonObject(fn).parameters;
    if (!isObject(parameters)) return cloned;
    const properties = parseJsonObject(parameters).properties;
    if (!isObject(properties)) return cloned;
    for (const property of Object.values(parseJsonObject(properties))) {
      if (!isObject(property)) continue;
      const schema = parseJsonObject(property);
      if (schema.oneOf !== undefined && schema.type === undefined) schema.type = "string";
    }
    return cloned;
  });
}

function makeSchemaStrict(value: JsonValue | undefined): JsonValue | undefined {
  if (Array.isArray(value)) return value.map((entry) => makeSchemaStrict(entry) ?? null);
  if (!isObject(value)) return value;
  const result: JsonObject = Object.fromEntries(
    Object.entries(value).map(([key, entry]) => [key, makeSchemaStrict(entry)]),
  );
  if (result.type === "object" && isObject(result.properties)) {
    result.additionalProperties = false;
    result.required = Object.keys(result.properties);
  }
  return result;
}

function togetherResponseFormat(format: JsonObject, definition: JsonObject) {
  let jsonSchema = { ...definition };
  if (!("schema" in jsonSchema)) {
    const metadata: JsonObject = {};
    const bareSchema = Object.fromEntries(
      Object.entries(jsonSchema).filter(
        ([key]) => key !== "name" && key !== "description" && key !== "strict",
      ),
    );
    for (const key of ["name", "description", "strict"] as const) {
      if (format[key] !== undefined) metadata[key] = format[key];
      if (jsonSchema[key] !== undefined) metadata[key] = jsonSchema[key];
    }
    const topLevelSchema = format.schema;
    jsonSchema = {
      ...metadata,
      schema:
        Object.keys(bareSchema).length > 0
          ? bareSchema
          : isObject(topLevelSchema)
            ? topLevelSchema
            : {},
    };
  }
  return {
    json_schema: {
      ...jsonSchema,
      name: jsonSchema.name ?? "response_schema",
    },
    type: "json_schema",
  };
}

function normalizeBatchStatus(value: JsonValue | undefined): BatchStatus {
  if (
    value === "cancelled" ||
    value === "cancelling" ||
    value === "completed" ||
    value === "expired" ||
    value === "failed" ||
    value === "finalizing" ||
    value === "in_progress" ||
    value === "validating"
  ) {
    return value;
  }
  return "in_progress";
}

function optionalNumber(value: JsonValue | undefined): number | undefined {
  return isNumber(value) ? value : undefined;
}

function optionalString(value: JsonValue | undefined): string | undefined {
  return isString(value) ? value : undefined;
}

function booleanRecord<Value>(value: Value): Record<string, boolean> {
  if (!isObject(value)) return {};
  return Object.fromEntries(
    Object.entries(value).filter((entry): entry is [string, boolean] => isBoolean(entry[1])),
  );
}

function numberRecord<Value>(value: Value): Record<string, number> {
  if (!isObject(value)) return {};
  return Object.fromEntries(
    Object.entries(value).filter(
      (entry): entry is [string, number] => isNumber(entry[1]) && Number.isFinite(entry[1]),
    ),
  );
}

function stringArrayRecord<Value>(value: Value): Record<string, string[]> | undefined {
  if (!isObject(value)) return undefined;
  const entries = Object.entries(value).flatMap(([key, item]) =>
    Array.isArray(item)
      ? [[key, item.filter((entry): entry is string => isString(entry))] as const]
      : [],
  );
  return entries.length === 0 ? undefined : Object.fromEntries(entries);
}

function normalizeBatch<Value>(value: Value, provider: string): Batch {
  const batch = parseJsonObject(value);
  const counts = parseOptionalJsonObject(batch.request_counts);
  const normalized: Batch = {
    completionWindow: isString(batch.completion_window) ? batch.completion_window : "24h",
    createdAt: Number(batch.created_at ?? 0),
    endpoint: isString(batch.endpoint) ? batch.endpoint : "/v1/chat/completions",
    id: isString(batch.id) ? batch.id : "",
    object: "batch",
    provider,
    status: normalizeBatchStatus(batch.status),
    raw: value,
  };
  const dateFields = [
    ["cancelledAt", batch.cancelled_at],
    ["cancellingAt", batch.cancelling_at],
    ["completedAt", batch.completed_at],
    ["expiredAt", batch.expired_at],
    ["expiresAt", batch.expires_at],
    ["failedAt", batch.failed_at],
    ["finalizingAt", batch.finalizing_at],
    ["inProgressAt", batch.in_progress_at],
  ] as const;
  for (const [key, raw] of dateFields) {
    const date = optionalNumber(raw);
    if (date !== undefined) normalized[key] = date;
  }
  if (isString(batch.error_file_id) || batch.error_file_id === null) {
    normalized.errorFileId = batch.error_file_id;
  }
  if (batch.errors !== undefined) normalized.errors = batch.errors;
  const inputFileId = optionalString(batch.input_file_id);
  if (inputFileId !== undefined) normalized.inputFileId = inputFileId;
  if (batch.metadata === null) normalized.metadata = null;
  else if (isObject(batch.metadata)) {
    const entries = Object.entries(batch.metadata).filter((entry): entry is [string, string] =>
      isString(entry[1]),
    );
    normalized.metadata = Object.fromEntries(entries);
  }
  const model = optionalString(batch.model);
  if (model !== undefined) normalized.model = model;
  if (isString(batch.output_file_id) || batch.output_file_id === null) {
    normalized.outputFileId = batch.output_file_id;
  }
  if (counts !== undefined) {
    normalized.requestCounts = {
      completed: Number(counts.completed ?? 0),
      failed: Number(counts.failed ?? 0),
      total: Number(counts.total ?? 0),
    };
  }
  if (batch.usage !== undefined) normalized.usage = parseJsonObject(batch.usage);
  return normalized;
}

export class OpenAIProvider extends BaseProvider {
  readonly metadata: ProviderMetadata;
  protected readonly client: OpenAI;
  protected readonly config: OpenAIProviderConfig;

  constructor(config: OpenAIProviderConfig, options: ProviderOptions = {}, client?: OpenAI) {
    super(options);
    this.config = config;
    const apiBase = options.apiBase ?? getEnvironmentVariable(config.envApiBase) ?? config.apiBase;
    const clientOptions = options.clientOptions ?? {};
    const maxRetries = resolvedMaxRetries(options);
    // SAFETY: The provider contract establishes the asserted representation at this boundary.
    this.client =
      client ??
      new OpenAI({
        ...(clientOptions as Omit<ClientOptions, "apiKey" | "baseURL">),
        apiKey: resolveApiKey(config, options.apiKey),
        ...includeWhen(!(apiBase === undefined), { baseURL: apiBase }),
        ...includeWhen(maxRetries !== undefined, { maxRetries }),
      });
    this.metadata = completeProviderMetadata(
      {
        capabilities: {
          ...baseOpenAICompatibleCapabilities,
          ...config.capabilities,
        },
        documentationUrl: config.documentationUrl,
        name: config.name,
        requiresApiKey: config.requiresApiKey !== false,
        ...includeWhen(!(apiBase === undefined), { apiBase }),
        ...includeWhen(!(config.envApiBase === undefined), { envApiBase: config.envApiBase }),
        ...includeWhen(!(config.envApiKey === undefined), { envApiKey: config.envApiKey }),
        ...includeWhen(!(config.promptCacheKeySupport === undefined), {
          promptCacheKeySupport: config.promptCacheKeySupport,
        }),
        supportsCompletionN: config.supportsCompletionN ?? true,
        supportsCompletionResponseFormat: config.supportsCompletionResponseFormat !== false,
        fileOperations: config.fileOperations ?? [],
        ...includeWhen(config.messagesNative === true, { messagesNative: true }),
      },
      config.gatewayControls === false ? "other" : "openai",
    );
  }

  protected mediaRequestOptions(
    _providerOptions: JsonObject | undefined,
  ): { query: JsonObject } | undefined {
    return undefined;
  }

  override completion(
    params: CompletionParams,
    operation: CompletionOperationOptions = {},
  ): Promise<AsyncIterable<ChatCompletionChunk> | ChatCompletion> {
    if (params.messages.length === 0) {
      return Promise.reject(new TypeError("The messages array cannot be empty."));
    }
    if (params.n !== undefined && params.n !== 1 && !this.metadata.supportsCompletionN) {
      return Promise.reject(
        new UnsupportedParameterError(
          "n",
          this.metadata.name,
          `${this.metadata.name} returns one choice per request; omit n or set it to 1.`,
        ),
      );
    }
    params = completionParamsWithValidatedN(params, this.metadata);
    if (params.responseFormat !== undefined && this.config.quirks?.rejectResponseFormat === true) {
      return Promise.reject(new UnsupportedParameterError("responseFormat", this.metadata.name));
    }
    if (
      params.stream === true &&
      params.responseFormat !== undefined &&
      this.config.quirks?.rejectStreamingResponseFormat === true
    ) {
      return Promise.reject(
        new UnsupportedParameterError("stream and responseFormat", this.metadata.name),
      );
    }

    return this.execute(async () => {
      const request = this.completionRequest(params);
      const requestOptions = completionRequestOptions(params.timeout, operation);
      if (params.stream === true) {
        notifyCompletionDispatch(this.metadata.id, operation);
        // SAFETY: The provider contract establishes the asserted representation at this boundary.
        const stream =
          requestOptions === undefined
            ? await this.client.chat.completions.create({
                ...request,
                stream: true,
              } as never)
            : await this.client.chat.completions.create(
                { ...request, stream: true } as never,
                requestOptions,
              );
        if (!isAsyncIterable(stream)) {
          throw new ProviderError(
            `${this.metadata.name} returned a non-streaming completion response.`,
            { provider: this.metadata.name },
          );
        }
        const chunks = requireFinishedChoices(
          mapAsyncIterable(stream, (chunk) => this.normalizeChunk(chunk)),
          this.metadata.name,
        );
        const filtered =
          this.config.quirks?.filterEmptyStreamingChunks === true
            ? filterEmptyStreamingChunks(chunks)
            : chunks;
        const normalized =
          this.config.quirks?.xmlReasoning === true
            ? normalizeXmlReasoningStream(filtered)
            : filtered;
        return this.protectStream(
          this.config.quirks?.repairAdjacentToolCallIndexes === true
            ? repairAdjacentToolCallIndexes(normalized)
            : normalized,
        );
      }
      notifyCompletionDispatch(this.metadata.id, operation);
      // SAFETY: The provider contract establishes the asserted representation at this boundary.
      const response =
        requestOptions === undefined
          ? await this.client.chat.completions.create({
              ...request,
              stream: false,
            } as never)
          : await this.client.chat.completions.create(
              { ...request, stream: false } as never,
              requestOptions,
            );
      if (!isObject(response) || !Array.isArray(parseJsonObject(response).choices)) {
        throw new ProviderError("Provider returned an invalid chat completion response.", {
          provider: this.metadata.name,
        });
      }
      return this.normalizeCompletion(response);
    });
  }

  override responses(
    params: ResponsesParams,
  ): Promise<AsyncIterable<ResponseStreamEvent> | Response> {
    if (
      params.maxToolCalls !== undefined &&
      this.config.quirks?.rejectResponsesMaxToolCalls === true
    ) {
      return Promise.reject(new UnsupportedParameterError("maxToolCalls", this.metadata.name));
    }
    return this.execute(async () => {
      const { providerOptions, responseFormat, ...paramsWithoutFormat } = params;
      const request = compactObject({
        background: paramsWithoutFormat.background,
        context_management: paramsWithoutFormat.contextManagement,
        conversation: paramsWithoutFormat.conversation,
        frequency_penalty: paramsWithoutFormat.frequencyPenalty,
        include: paramsWithoutFormat.include,
        input: paramsWithoutFormat.input,
        instructions: paramsWithoutFormat.instructions,
        max_output_tokens: paramsWithoutFormat.maxOutputTokens,
        max_tool_calls: paramsWithoutFormat.maxToolCalls,
        metadata: paramsWithoutFormat.metadata,
        model: paramsWithoutFormat.model,
        parallel_tool_calls: paramsWithoutFormat.parallelToolCalls,
        presence_penalty: paramsWithoutFormat.presencePenalty,
        previous_response_id: paramsWithoutFormat.previousResponseId,
        prompt_cache_key: paramsWithoutFormat.promptCacheKey,
        prompt_cache_retention: paramsWithoutFormat.promptCacheRetention,
        reasoning: paramsWithoutFormat.reasoning,
        safety_identifier: paramsWithoutFormat.safetyIdentifier,
        service_tier: paramsWithoutFormat.serviceTier,
        store: paramsWithoutFormat.store,
        stream: paramsWithoutFormat.stream ?? false,
        stream_options: paramsWithoutFormat.streamOptions,
        temperature: paramsWithoutFormat.temperature,
        text:
          responseFormat === undefined
            ? paramsWithoutFormat.text
            : { ...(paramsWithoutFormat.text ?? {}), format: responseFormat },
        tool_choice: paramsWithoutFormat.toolChoice,
        tools: flattenResponsesTools(paramsWithoutFormat.tools),
        top_logprobs: paramsWithoutFormat.topLogprobs,
        top_p: paramsWithoutFormat.topP,
        truncation: paramsWithoutFormat.truncation,
        user: paramsWithoutFormat.user,
        ...providerOptions,
      });
      const requestOptions = timeoutRequestOptions(params.timeout);
      // SAFETY: The provider contract establishes the asserted representation at this boundary.
      const response =
        requestOptions === undefined
          ? await this.client.responses.create(request as never)
          : await this.client.responses.create(request as never, requestOptions);
      if (isAsyncIterable(response)) {
        // SAFETY: The streaming Responses SDK overload yields ResponseStreamEvent values.
        return this.protectStream(response as AsyncIterable<ResponseStreamEvent>);
      }
      // SAFETY: A non-streaming Responses API call returns the SDK Response representation.
      return response as Response;
    });
  }

  override embedding(params: EmbeddingParams): Promise<EmbeddingResponse> {
    if (hasEmbeddingContentParts(params.input))
      return Promise.reject(
        new UnsupportedParameterError("multimodal embedding input", this.metadata.name),
      );
    if (this.config.quirks?.localEmbeddingEncoding === true) {
      return this.execute(async () => {
        const { encodingFormat, providerOptions } = resolveEncodingFormat(
          params.encodingFormat,
          params.providerOptions,
          this.metadata.name,
        );
        const response = parseJsonObject(
          await this.client.post("/embeddings", {
            body: compactObject({
              dimensions: params.dimensions,
              input: params.input,
              model: params.model,
              user: params.user,
              ...providerOptions,
            }),
          }),
        );
        const data = parseJsonObjectArray(response.data).map((item, index) => {
          const vector = item.embedding;
          if (!isString(vector) && !(Array.isArray(vector) && vector.every(isNumber)))
            throw new ProviderError("Invalid embedding vector", { provider: this.metadata.name });
          return {
            embedding: vector,
            index: isNumber(item.index) ? item.index : index,
            object: "embedding" as const,
          };
        });
        const usage = parseOptionalJsonObject(response.usage);
        return applyEncodingFormat(
          {
            data,
            model: isString(response.model) ? response.model : params.model,
            object: "list",
            provider: this.metadata.name,
            raw: response,
            usage: {
              promptTokens: isNumber(usage?.prompt_tokens) ? usage.prompt_tokens : 0,
              totalTokens: isNumber(usage?.total_tokens) ? usage.total_tokens : 0,
            },
          },
          encodingFormat,
        );
      });
    }
    return this.execute(async () => {
      // SAFETY: The provider contract establishes the asserted representation at this boundary.
      const response = await this.client.embeddings.create({
        dimensions: params.dimensions,
        encoding_format: params.encodingFormat,
        input: params.input,
        model: params.model,
        user: params.user,
        ...params.providerOptions,
      } as never);
      return {
        data: response.data.map((item) => ({
          embedding: item.embedding,
          index: item.index,
          object: "embedding",
        })),
        model: response.model,
        object: "list",
        provider: this.metadata.name,
        raw: response,
        usage: {
          promptTokens: response.usage.prompt_tokens,
          totalTokens: response.usage.total_tokens,
        },
      };
    });
  }

  override listModels(providerOptions: JsonObject = {}): Promise<Model[]> {
    return this.execute(async () => {
      const page = await this.client.models.list(providerOptions);
      const models: Model[] = [];
      // Gateways such as TokenHub omit owned_by; GitHub already used "unknown".
      const ownedBy = this.config.quirks?.defaultModelOwner ?? "unknown";
      for await (const model of page) {
        const listed = listedModel(model, { ownedBy });
        if (listed !== undefined) models.push(listed);
      }
      return models;
    });
  }

  override imageGeneration(params: ImageGenerationParams): Promise<ImageGenerationResponse> {
    return this.execute(async () => {
      const requestOptions = this.mediaRequestOptions(params.providerOptions);
      // SAFETY: The provider contract establishes the asserted representation at this boundary.
      const body = {
        background: params.background,
        model: params.model,
        n: params.n,
        output_format: params.outputFormat,
        prompt: params.prompt,
        quality: params.quality,
        response_format: params.responseFormat,
        size: params.size,
        style: params.style,
        user: params.user,
        ...withoutExtraQuery(params.providerOptions),
      } as never;
      const response =
        requestOptions === undefined
          ? await this.client.images.generate(body)
          : await this.client.images.generate(body, requestOptions);
      return {
        created: response.created,
        data: (response.data ?? []).map((image) => ({
          ...includeWhen(!(image.b64_json === undefined), { b64Json: image.b64_json }),
          ...includeWhen(!(image.revised_prompt === undefined), {
            revisedPrompt: image.revised_prompt,
          }),
          ...includeWhen(!(image.url === undefined), { url: image.url }),
        })),
        provider: this.metadata.name,
        raw: response,
      };
    });
  }

  override imageEdit(params: ImageEditParams): Promise<ImageGenerationResponse> {
    return this.execute(async () => {
      const requestOptions = this.mediaRequestOptions(params.providerOptions);
      const image = await resolveImages(params.image, this.metadata.name);
      const mask =
        params.mask === undefined
          ? undefined
          : await resolveImages(params.mask, this.metadata.name);
      // SAFETY: The provider contract establishes the asserted representation at this boundary.
      const body = {
        image,
        model: params.model,
        n: params.n,
        prompt: params.prompt,
        quality: params.quality,
        response_format: params.responseFormat,
        size: params.size,
        user: params.user,
        ...includeWhen(mask !== undefined, { mask }),
        ...withoutExtraQuery(params.providerOptions),
      } as never;
      const response =
        requestOptions === undefined
          ? await this.client.images.edit(body)
          : await this.client.images.edit(body, requestOptions);
      return {
        created: response.created,
        data: (response.data ?? []).map((edited) => ({
          ...includeWhen(!(edited.b64_json === undefined), { b64Json: edited.b64_json }),
          ...includeWhen(!(edited.revised_prompt === undefined), {
            revisedPrompt: edited.revised_prompt,
          }),
          ...includeWhen(!(edited.url === undefined), { url: edited.url }),
        })),
        provider: this.metadata.name,
        raw: response,
      };
    });
  }

  override transcription(params: TranscriptionParams): Promise<Transcription> {
    return this.execute(async () => {
      const requestOptions = this.mediaRequestOptions(params.providerOptions);
      // SAFETY: The provider contract establishes the asserted representation at this boundary.
      const body = {
        file: await resolveTranscriptionFile(
          params.file,
          params.filename,
          params.mimeType,
          this.metadata.name,
        ),
        language: params.language,
        model: params.model,
        prompt: params.prompt,
        response_format: params.responseFormat,
        temperature: params.temperature,
        timestamp_granularities: params.timestampGranularities,
        ...withoutExtraQuery(params.providerOptions),
      } as never;
      const response =
        requestOptions === undefined
          ? await this.client.audio.transcriptions.create(body)
          : await this.client.audio.transcriptions.create(body, requestOptions);
      const text = isString(response) ? response : response.text;
      return { provider: this.metadata.name, raw: response, text };
    });
  }

  protected refuseUnsupportedSpeech(params: SpeechParams): void {
    const quirks = this.config.quirks;
    if (quirks?.rejectSpeechInstructions === true && params.instructions !== undefined) {
      throw new UnsupportedParameterError(
        "instructions",
        this.metadata.name,
        quirks.speechInstructionsHint,
      );
    }
    if (quirks?.rejectSpeechSpeed === true && params.speed !== undefined) {
      throw new UnsupportedParameterError("speed", this.metadata.name);
    }
    const allowed = quirks?.speechResponseFormats;
    if (
      allowed !== undefined &&
      params.responseFormat !== undefined &&
      !allowed.includes(params.responseFormat)
    ) {
      throw new UnsupportedParameterError(
        "response_format",
        this.metadata.name,
        `${this.metadata.name} speech returns ${[...allowed].toSorted().join(", ")}, not ${JSON.stringify(params.responseFormat)}.`,
      );
    }
  }

  override async speech(params: SpeechParams): Promise<Uint8Array> {
    this.refuseUnsupportedSpeech(params);
    const responseFormat = params.responseFormat ?? this.config.quirks?.defaultSpeechResponseFormat;
    return this.execute(async () => {
      const requestOptions = this.mediaRequestOptions(params.providerOptions);
      // SAFETY: The provider contract establishes the asserted representation at this boundary.
      const body = {
        input: params.input,
        model: params.model,
        voice: params.voice,
        ...includeWhen(params.instructions !== undefined, { instructions: params.instructions }),
        ...includeWhen(responseFormat !== undefined, { response_format: responseFormat }),
        ...includeWhen(params.speed !== undefined, { speed: params.speed }),
        ...withoutExtraQuery(params.providerOptions),
      } as never;
      const response =
        requestOptions === undefined
          ? await this.client.audio.speech.create(body)
          : await this.client.audio.speech.create(body, requestOptions);
      return new Uint8Array(await response.arrayBuffer());
    });
  }

  override moderation(params: ModerationParams): Promise<ModerationResponse> {
    return this.execute(async () => {
      // SAFETY: The provider contract establishes the asserted representation at this boundary.
      const response = await this.client.moderations.create({
        input: params.input,
        model: params.model,
        ...params.providerOptions,
      } as never);
      return {
        id: response.id,
        model: response.model,
        results: response.results.map((item) => {
          const raw = parseJsonObject(item);
          const categoryAppliedInputTypes = stringArrayRecord(raw.category_applied_input_types);
          return {
            categories: booleanRecord(raw.categories),
            categoryScores: numberRecord(raw.category_scores),
            flagged: item.flagged,
            ...includeWhen(!(categoryAppliedInputTypes === undefined), {
              categoryAppliedInputTypes,
            }),
            ...includeWhen(params.includeRaw === true, { providerRaw: raw }),
          };
        }),
      };
    });
  }

  override createBatch(params: CreateBatchParams): Promise<Batch> {
    if (!this.metadata.capabilities.batch) return super.createBatch(params);
    return this.execute(async () => {
      const bytes = await readFile(params.inputFilePath);
      const file = await toFile(bytes, basename(params.inputFilePath));
      const uploaded = await this.client.files.create({
        file,
        purpose: "batch",
      });
      // SAFETY: The provider contract establishes the asserted representation at this boundary.
      const response = await this.client.batches.create({
        completion_window: params.completionWindow ?? "24h",
        endpoint: params.endpoint,
        input_file_id: uploaded.id,
        metadata: params.metadata ?? {},
        ...params.providerOptions,
      } as never);
      return normalizeBatch(response, this.metadata.name);
    });
  }

  override retrieveBatch(batchId: string, providerOptions: JsonObject = {}): Promise<Batch> {
    if (!this.metadata.capabilities.batch) return super.retrieveBatch(batchId, providerOptions);
    return this.execute(async () => {
      const response = await this.client.batches.retrieve(batchId, providerOptions);
      return normalizeBatch(response, this.metadata.name);
    });
  }

  override cancelBatch(batchId: string, providerOptions: JsonObject = {}): Promise<Batch> {
    if (!this.metadata.capabilities.batch) return super.cancelBatch(batchId, providerOptions);
    return this.execute(async () => {
      const response = await this.client.batches.cancel(batchId, providerOptions);
      return normalizeBatch(response, this.metadata.name);
    });
  }

  override listBatches(params: ListBatchesParams = {}): Promise<Batch[]> {
    if (!this.metadata.capabilities.batch) return super.listBatches(params);
    return this.execute(async () => {
      const response = await this.client.batches.list(
        compactObject({
          after: params.after,
          limit: params.limit,
          ...params.providerOptions,
        }),
      );
      return response.data.map((batch) => normalizeBatch(batch, this.metadata.name));
    });
  }

  override retrieveBatchResults(
    batchId: string,
    providerOptions: JsonObject = {},
  ): Promise<BatchResult> {
    if (!this.metadata.capabilities.batch)
      return super.retrieveBatchResults(batchId, providerOptions);
    return this.execute(async () => {
      const batch = await this.client.batches.retrieve(batchId, providerOptions);
      if (batch.status !== "completed") {
        throw new BatchNotCompleteError(batchId, batch.status, this.metadata.name);
      }
      if (batch.output_file_id === undefined) return { results: [] };

      const content = await this.client.files.content(batch.output_file_id);
      const results: BatchResult["results"] = [];
      for (const line of (await content.text()).split("\n")) {
        if (line.trim().length === 0) continue;
        const entry = parseJsonObject(JSON.parse(line));
        const customId = isString(entry.custom_id) ? entry.custom_id : "";
        const response = parseOptionalJsonObject(entry.response);
        if (response?.status_code === 200 && isObject(response.body) && response.body !== null) {
          results.push({
            customId,
            result: this.normalizeCompletion(response.body),
          });
          continue;
        }
        const error = parseOptionalJsonObject(entry.error);
        results.push({
          customId,
          error: {
            code: isString(error?.code) ? error.code : "unknown",
            message: isString(error?.message) ? error.message : "Unexpected response format",
          },
        });
      }
      return { results };
    });
  }

  override uploadFile(params: UploadFileParams): Promise<FileMetadata> {
    if (!this.metadata.fileOperations.includes("upload")) return super.uploadFile(params);
    return this.execute(() => uploadOpenAIFile(this.client, params, this.metadata.name));
  }

  override listFiles(params: ListFilesParams = {}): Promise<FilePage> {
    if (!this.metadata.fileOperations.includes("list")) return super.listFiles(params);
    return this.execute(() => listOpenAIFiles(this.client, params, this.metadata.name));
  }

  override retrieveFile(params: FileResourceParams): Promise<FileMetadata> {
    if (!this.metadata.fileOperations.includes("retrieve")) return super.retrieveFile(params);
    return this.execute(() => retrieveOpenAIFile(this.client, params, this.metadata.name), {
      fileOperation: true,
    });
  }

  override deleteFile(params: FileResourceParams): Promise<FileDeleted> {
    if (!this.metadata.fileOperations.includes("delete")) return super.deleteFile(params);
    return this.execute(() => deleteOpenAIFile(this.client, params, this.metadata.name), {
      fileOperation: true,
    });
  }

  override downloadFile(params: DownloadFileParams): Promise<FileDownload> {
    if (!this.metadata.fileOperations.includes("download")) return super.downloadFile(params);
    return this.execute(
      () =>
        downloadOpenAIFile(this.client, params, this.metadata.name, {
          unifiedExceptions: this.unifiedExceptions,
        }),
      { fileOperation: true },
    );
  }

  override messages(
    params: MessagesParams,
    options?: CompletionOperationOptions,
  ): Promise<AsyncIterable<MessageStreamEvent> | MessageResponse> {
    if (
      !(this.config.messagesToolsThinkingViaResponses === true && messagesNeedsResponses(params))
    ) {
      return super.messages(params, options);
    }
    if (params.container !== undefined) {
      normalizeMessagesContainer(params.container);
      return Promise.reject(
        new UnsupportedOperationError("Messages container continuity", this.metadata.name),
      );
    }
    if (params.safeguards !== undefined)
      return Promise.reject(
        new UnsupportedOperationError("Messages safeguards", this.metadata.name),
      );
    if (params.contextManagement !== undefined || (params.betas?.length ?? 0) > 0) {
      return Promise.reject(
        new UnsupportedOperationError(
          "Messages context management and beta features",
          this.metadata.name,
        ),
      );
    }
    if (params.stopSequences !== undefined) {
      return Promise.reject(
        new UnsupportedParameterError(
          "stopSequences",
          this.metadata.name,
          "Messages requests with tools and enabled thinking are served by the Responses API, which has no stop parameter.",
        ),
      );
    }
    return this.responses(messagesParamsToResponsesParams(params)).then((result) =>
      isAsyncIterable(result) ? convertResponsesStream(result) : responseToMessageResponse(result),
    );
  }

  protected completionRequest(params: CompletionParams) {
    const maxCompletionTokens = params.maxCompletionTokens ?? params.maxTokens;
    const reasoningEffort = params.reasoningEffort === "auto" ? undefined : params.reasoningEffort;
    const request = {
      ...params.providerOptions,
      ...compactObject({
        frequency_penalty: params.frequencyPenalty,
        logit_bias: params.logitBias,
        logprobs: params.logprobs,
        max_completion_tokens: maxCompletionTokens,
        messages: params.messages.map((message) =>
          toOpenAIMessage(message, this.metadata.name, {
            keepExtraContentNamespaces:
              this.config.quirks?.reasoningDirective === "deepseek" ||
              this.config.quirks?.reasoningField === "reasoning"
                ? []
                : ["google"],
            reasoningField: this.config.quirks?.reasoningField ?? "reasoning_content",
            replayDeepSeekReasoning:
              this.config.quirks?.reasoningDirective === "deepseek" && params.tools !== undefined,
            flattenTextContentParts: this.config.quirks?.flattenTextContentParts === true,
            emptyToolResultAsString: this.config.quirks?.emptyToolResultAsString === true,
          }),
        ),
        model: params.model,
        n: params.n,
        parallel_tool_calls: params.parallelToolCalls,
        presence_penalty: params.presencePenalty,
        prompt_cache_key: params.promptCacheKey,
        reasoning_effort: reasoningEffort,
        response_format: params.responseFormat,
        seed: params.seed,
        service_tier: params.serviceTier,
        stop: params.stop,
        stream_options: params.streamOptions,
        temperature: params.temperature,
        tool_choice: params.toolChoice,
        tools: params.tools,
        top_logprobs: params.topLogprobs,
        top_p: params.topP,
        user: params.user,
      }),
    };

    const quirks = this.config.quirks;
    if (quirks?.stopStringAsArray === true && isString(request.stop))
      Object.assign(request, { stop: [request.stop] });
    if (
      quirks?.maxCompletionTokensAsMaxTokens === true &&
      request.max_completion_tokens !== undefined
    ) {
      Object.assign(request, { max_tokens: request.max_completion_tokens });
      delete request.max_completion_tokens;
    }
    if (quirks?.patchLlamaToolSchemas === true) {
      Object.assign(request, { tools: patchLlamaToolSchemas(request.tools) });
    }
    if (quirks?.responseFormatMode !== undefined) {
      const responseFormat = request.response_format;
      if (isObject(responseFormat)) {
        const format = parseJsonObject(responseFormat);
        const jsonSchema = format.json_schema;
        if (format.type === "json_schema" && isObject(jsonSchema)) {
          const definition: JsonObject = parseJsonObject(jsonSchema);
          if (quirks.responseFormatMode === "together") {
            request.response_format = togetherResponseFormat(format, definition);
          } else {
            request.response_format = {
              ...format,
              json_schema: {
                ...definition,
                schema: makeSchemaStrict(definition.schema),
                strict: true,
              },
            };
          }
        }
      }
    }
    if (quirks?.reasoningDirective === "deepseek") {
      applyDeepSeekV4ChatRequest(request, params);
      applyDeepSeekJsonMode(request);
    } else if (
      quirks?.reasoningDirective === "openrouter" ||
      quirks?.reasoningDirective === "requesty"
    ) {
      const direct = params.providerOptions?.reasoning;
      let reasoning: JsonObject | undefined;
      if (direct !== undefined) reasoning = normalizeReasoningDirective(direct);
      else if (
        params.reasoningEffort === "low" ||
        params.reasoningEffort === "medium" ||
        params.reasoningEffort === "high"
      ) {
        reasoning = { effort: params.reasoningEffort };
      }
      delete request.reasoning_effort;
      if (reasoning !== undefined) Object.assign(request, { reasoning });
    }
    return request;
  }

  protected normalizeCompletion<Value>(value: Value): ChatCompletion {
    const response = parseJsonObject(value);
    const groq = isObject(response.x_groq) ? parseJsonObject(response.x_groq) : undefined;
    const usage = normalizeUsage(response.usage ?? groq?.usage);
    const normalized: ChatCompletion = {
      choices: parseJsonObjectArray(response.choices).map((choice) => {
        const message = parseJsonObject(choice.message);
        let reasoning = message.reasoning ?? message.reasoning_content;
        // SAFETY: The provider contract establishes the asserted representation at this boundary.
        let content = (message.content ?? null) as ChatMessage["content"];
        if (this.config.quirks?.trimReasoningAtResponseTag === true) {
          const split = splitResponseTagFromReasoning(content, reasoning);
          content = split.content;
          reasoning = split.reasoning;
        }
        const toolCalls = normalizeToolCalls(message.tool_calls ?? message.toolCalls);
        const refusal = message.refusal;
        const normalizedMessage: ChatMessage & { role: "assistant" } = {
          content,
          role: "assistant",
        };
        if (isString(refusal)) normalizedMessage.refusal = refusal;
        if (isString(reasoning)) normalizedMessage.reasoning = reasoning;
        if (this.metadata.name === "deepseek" && isString(reasoning)) {
          normalizedMessage.extraContent = {
            deepseek: { reasoning_content: reasoning },
          };
        }
        if (toolCalls !== undefined) normalizedMessage.toolCalls = toolCalls;
        return {
          finishReason: normalizeFinishReason(
            choice.finish_reason ?? choice.finishReason,
            this.config.quirks?.finishReasonMap,
          ),
          index: isNumber(choice.index) ? choice.index : 0,
          logprobs: choice.logprobs,
          message: normalizedMessage,
        };
      }),
      created: isNumber(response.created) ? response.created : 0,
      id: isString(response.id) ? response.id : "",
      model: isString(response.model) ? response.model : "",
      object: "chat.completion",
      provider: this.metadata.name,
      raw: value,
    };
    const serviceTier = response.service_tier ?? response.serviceTier;
    if (isString(serviceTier) || serviceTier === null) normalized.serviceTier = serviceTier;
    const systemFingerprint = response.system_fingerprint ?? response.systemFingerprint;
    if (isString(systemFingerprint) || systemFingerprint === null) {
      normalized.systemFingerprint = systemFingerprint;
    }
    if (usage !== undefined) normalized.usage = usage;
    if (isObject(response.metadata) && !Array.isArray(response.metadata)) {
      normalized.metadata = Object.fromEntries(
        Object.entries(response.metadata).filter((entry): entry is [string, string] =>
          isString(entry[1]),
        ),
      );
    }
    if (this.config.quirks?.xmlReasoning === true) {
      for (const choice of normalized.choices) {
        if (!isString(choice.message.content)) continue;
        const extracted = extractXmlReasoning(choice.message.content);
        choice.message.content = extracted.content;
        if (extracted.reasoning !== undefined) {
          choice.message.reasoning = !choice.message.reasoning
            ? extracted.reasoning
            : `${choice.message.reasoning}\n${extracted.reasoning}`;
        }
      }
    }
    return normalized;
  }

  protected normalizeChunk<Value>(value: Value): ChatCompletionChunk {
    const response = parseJsonObject(value);
    const error = response.error;
    if (isObject(error) || error || response.object === "error") {
      const details = isObject(error) ? parseJsonObject(error) : response;
      const status = [details.status_code, details.status, details.code].find(
        (value) => isNumber(value) && Number.isInteger(value) && value >= 400 && value <= 599,
      );
      throw normalizeProviderError(
        {
          ...details,
          message: isString(details.message)
            ? details.message
            : isString(error)
              ? error
              : "The provider reported an error during streaming.",
          status,
        },
        this.metadata.name,
      );
    }

    const groq = isObject(response.x_groq) ? parseJsonObject(response.x_groq) : undefined;
    const usage = normalizeUsage(response.usage ?? groq?.usage);
    const normalized: ChatCompletionChunk = {
      choices: (Array.isArray(response.choices) ? response.choices : []).flatMap((entry) => {
        if (!isObject(entry)) return [];
        const choice = parseJsonObject(entry);
        if (!isObject(choice.delta) && choice.finish_reason == null && choice.finishReason == null)
          return [];
        const delta = isObject(choice.delta) ? parseJsonObject(choice.delta) : {};
        const extraContent = delta.extra_content ?? delta.extraContent;
        let content = isString(delta.content) || delta.content === null ? delta.content : undefined;
        let reasoning = delta.reasoning ?? delta.reasoning_content;
        if (this.config.quirks?.trimReasoningAtResponseTag === true) {
          const split = splitResponseTagFromReasoning(content, reasoning);
          content = split.content;
          reasoning = split.reasoning;
        }
        const normalizedDelta: ChatCompletionChunk["choices"][number]["delta"] = {};
        if (content !== undefined) normalizedDelta.content = content;
        if (isObject(extraContent)) normalizedDelta.extraContent = parseJsonObject(extraContent);
        if (isString(delta.refusal)) normalizedDelta.refusal = delta.refusal;
        if (delta.role === "assistant") normalizedDelta.role = "assistant";
        if (isString(reasoning)) normalizedDelta.reasoning = reasoning;
        const rawToolCalls = delta.tool_calls ?? delta.toolCalls;
        if (Array.isArray(rawToolCalls)) {
          normalizedDelta.toolCalls = rawToolCalls.flatMap((entry, toolIndex) => {
            if (!isObject(entry)) return [];
            const toolCall = parseJsonObject(entry);
            const functionValue = isObject(toolCall.function)
              ? parseJsonObject(toolCall.function)
              : undefined;
            const normalizedToolCall: NonNullable<
              ChatCompletionChunk["choices"][number]["delta"]["toolCalls"]
            >[number] = {
              index: isNumber(toolCall.index) ? toolCall.index : toolIndex,
            };
            if (functionValue !== undefined) {
              normalizedToolCall.function = {};
              if (isString(functionValue.arguments)) {
                normalizedToolCall.function.arguments = functionValue.arguments;
              }
              if (isString(functionValue.name))
                normalizedToolCall.function.name = functionValue.name;
            }
            if (isString(toolCall.id)) normalizedToolCall.id = toolCall.id;
            if (toolCall.type === "function") normalizedToolCall.type = "function";
            const toolExtra = toolCall.extra_content ?? toolCall.extraContent;
            if (isObject(toolExtra)) normalizedToolCall.extraContent = parseJsonObject(toolExtra);
            return [normalizedToolCall];
          });
        }
        return [
          {
            delta: normalizedDelta,
            finishReason: normalizeFinishReason(
              choice.finish_reason ?? choice.finishReason,
              this.config.quirks?.finishReasonMap,
            ),
            index: isNumber(choice.index) ? choice.index : 0,
            logprobs: choice.logprobs,
          },
        ];
      }),
      created: Number(response.created),
      id: isString(response.id) ? response.id : "",
      model: isString(response.model) ? response.model : "",
      object: "chat.completion.chunk",
      provider: this.metadata.name,
      raw: value,
    };
    const serviceTier = response.service_tier ?? response.serviceTier;
    if (isString(serviceTier) || serviceTier === null) normalized.serviceTier = serviceTier;
    const systemFingerprint = response.system_fingerprint ?? response.systemFingerprint;
    if (isString(systemFingerprint) || systemFingerprint === null) {
      normalized.systemFingerprint = systemFingerprint;
    }
    if (usage !== undefined) normalized.usage = usage;
    return normalized;
  }
}

export class AzureOpenAIProvider extends OpenAIProvider {
  constructor(options: AzureProviderOptions = {}) {
    // SAFETY: Azure-specific constructor fields live on clientOptions alongside OpenAI ClientOptions.
    const clientOptions = {
      ...options.clientOptions,
    } as AzureOpenAIClientOptions;
    const {
      azureADToken: clientAzureADToken,
      azureADTokenProvider: clientAzureADTokenProvider,
      azureDeployment,
      azureEndpoint,
      ...sdkClientOptions
    } = clientOptions;
    if (options.apiVersion !== undefined && options.apiVersion !== "v1") {
      throw new UnsupportedParameterError(
        "apiVersion",
        "azureopenai",
        'Azure OpenAI now uses /openai/v1/. Remove the dated version or set apiVersion="v1".',
      );
    }
    if (azureDeployment !== undefined) {
      throw new UnsupportedParameterError(
        "azureDeployment",
        "azureopenai",
        "Pass your Azure deployment name as `model` on each request instead of `azureDeployment`.",
      );
    }
    const environmentVersion = getEnvironmentVariable("OPENAI_API_VERSION");
    if (environmentVersion !== undefined && environmentVersion !== "v1") {
      console.warn(
        `Ignoring OPENAI_API_VERSION=${environmentVersion}: the azureopenai provider always uses /openai/v1/.`,
      );
    }
    const explicitApiKey = options.apiKey;
    const explicitToken = clientAzureADToken;
    const explicitProvider = isFunction(clientAzureADTokenProvider)
      ? clientAzureADTokenProvider
      : undefined;
    const explicitCredentials = [explicitApiKey, explicitToken, explicitProvider].filter(
      (value) => value !== undefined,
    ).length;
    if (explicitCredentials > 1) {
      throw new TypeError(
        "The apiKey, azureADToken and azureADTokenProvider arguments are mutually exclusive; only one can be passed at a time.",
      );
    }
    let apiKey = isString(explicitApiKey) && explicitApiKey.length > 0 ? explicitApiKey : undefined;
    let azureADToken =
      isString(explicitToken) && explicitToken.length > 0 ? explicitToken : undefined;
    if (explicitCredentials === 0) {
      azureADToken = getEnvironmentVariable("AZURE_OPENAI_AD_TOKEN");
      if (azureADToken === undefined) apiKey = getEnvironmentVariable("AZURE_OPENAI_API_KEY");
    }
    const credential = azureOpenAICredential(apiKey, azureADToken, explicitProvider);
    const endpoint =
      options.apiBase ??
      (isString(azureEndpoint) && azureEndpoint.length > 0 ? azureEndpoint : undefined) ??
      getEnvironmentVariable("AZURE_OPENAI_ENDPOINT");
    if (endpoint === undefined) {
      throw new TypeError(
        "Azure OpenAI requires apiBase or azureEndpoint, or the AZURE_OPENAI_ENDPOINT environment variable.",
      );
    }
    // SAFETY: Remaining clientOptions are OpenAI SDK constructor fields after Azure-only keys are stripped.
    const client = new OpenAI({
      ...(sdkClientOptions as Omit<ClientOptions, "apiKey" | "baseURL">),
      apiKey: credential,
      baseURL: azureOpenAIBaseUrl(endpoint),
    });
    super(
      {
        apiBase: endpoint,
        capabilities: {
          ...openAICapabilities,
          batch: false,
          imageEdit: false,
          moderation: false,
          pdfInput: false,
          reasoning: false,
        },
        documentationUrl: "https://learn.microsoft.com/azure/foundry/openai/api-version-lifecycle",
        envApiBase: "AZURE_OPENAI_ENDPOINT",
        envApiKey: "AZURE_OPENAI_API_KEY",
        fileOperations: openAIFileOperations,
        messagesToolsThinkingViaResponses: true,
        name: "azureopenai",
      },
      options,
      client,
    );
  }

  protected override mediaRequestOptions(providerOptions: JsonObject | undefined) {
    return { query: { "api-version": "preview", ...extraQuery(providerOptions) } };
  }
}

export function createOpenAIProvider(options: ProviderOptions = {}): OpenAIProvider {
  return new OpenAIProvider(
    {
      apiBase: "https://api.openai.com/v1",
      documentationUrl: "https://platform.openai.com/docs/api-reference",
      envApiBase: "OPENAI_BASE_URL",
      envApiKey: "OPENAI_API_KEY",
      fileOperations: openAIFileOperations,
      messagesToolsThinkingViaResponses: true,
      name: "openai",
      capabilities: openAICapabilities,
    },
    options,
  );
}

export type { OpenAIProviderConfig };
