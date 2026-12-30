import { includeWhen } from "../utils.js";
import type { JsonValue } from "../types.js";
import {
  parseJsonObject,
  parseJsonObjectArray,
  parseJsonValue,
  parseOptionalJsonObject,
} from "../utils.js";
import type { JsonObject } from "../types.js";
import { isBoolean, isJsonObject, isNumber, isObject, isString } from "../utils.js";
import { readFile } from "node:fs/promises";

import Anthropic from "@anthropic-ai/sdk";
import { originBoundFetch } from "../redirects.js";

import {
  BatchNotCompleteError,
  MissingApiKeyError,
  ProviderError,
  UnsupportedParameterError,
} from "../errors.js";
import { normalizeOutputConfig } from "../structured-output.js";
import type {
  Batch,
  BatchResult,
  ChatCompletion,
  ChatCompletionChunk,
  ChatMessage,
  CompletionOperationOptions,
  CompletionParams,
  CompletionUsage,
  CreateBatchParams,
  DownloadFileParams,
  FileDeleted,
  FileDownload,
  FileMetadata,
  FileOperation,
  FilePage,
  FileResourceParams,
  FinishReason,
  FunctionTool,
  ListBatchesParams,
  ListFilesParams,
  MessageContentBlock,
  MessageResponse,
  MessageStopReason,
  MessageStreamEvent,
  MessagesInputContentBlock,
  MessagesParams,
  Model,
  ProviderCapabilities,
  ProviderMetadata,
  ProviderOptions,
  ToolCall,
  UploadFileParams,
} from "../types.js";
import {
  compactObject,
  completionRequestOptions,
  getEnvironmentVariable,
  isAsyncIterable,
  iterateClosing,
  mapAsyncIterable,
  notifyCompletionDispatch,
  produceClosingAsyncIterable,
  resolveOutputTokenLimit,
  resolvedMaxRetries,
  timeoutRequestOptions,
  unixTimestamp,
} from "../utils.js";
import {
  messagesContainerRequest,
  normalizeMessagesContainer,
  prepareBlocksForNativeMessages,
} from "../messages-compat.js";
import { BaseProvider } from "./base.js";
import { completeProviderMetadata } from "../provider-metadata.js";
import {
  deleteAnthropicFile,
  downloadAnthropicFile,
  listAnthropicFiles,
  retrieveAnthropicFile,
  uploadAnthropicFile,
} from "./anthropic-files.js";

const anthropicCapabilities: ProviderCapabilities = {
  audioSpeech: false,
  audioTranscription: false,
  batch: true,
  completion: true,
  embedding: false,
  files: false,
  imageEdit: false,
  imageGeneration: false,
  listModels: true,
  messages: true,
  moderation: false,
  pdfInput: true,
  reasoning: true,
  rerank: false,
  responses: false,
  streaming: true,
  videoGeneration: false,
  vision: true,
};

const ANTHROPIC_CLIENT_OPTION_KEYS = new Set([
  "apiKey",
  "authToken",
  "baseURL",
  "dangerouslyAllowBrowser",
  "defaultHeaders",
  "defaultQuery",
  "fetch",
  "httpAgent",
  "logLevel",
  "logger",
  "maxRetries",
  "timeout",
]);

/** Keep constructor fields the Anthropic SDK accepts when sharing OpenAI client options. */
export function anthropicClientOptions(options: ProviderOptions["clientOptions"]) {
  if (options === undefined) return {};
  return Object.fromEntries(
    Object.entries(options).filter(([key]) => ANTHROPIC_CLIENT_OPTION_KEYS.has(key)),
  );
}

/** Require Anthropic's terminal event on natural exhaustion, not caller cancellation. */
export function completeAnthropicEvents(
  stream: AsyncIterable<JsonObject>,
  provider: string,
): AsyncIterable<JsonObject> {
  return produceClosingAsyncIterable(stream, async function* (source) {
    let stopped = false;
    for await (const event of iterateClosing(source)) {
      if (event.type === "message_stop") stopped = true;
      yield event;
    }
    if (!stopped) {
      throw new ProviderError("Stream ended before Anthropic sent message_stop.", { provider });
    }
  });
}

const anthropicFileOperations: FileOperation[] = [
  "delete",
  "download",
  "list",
  "retrieve",
  "upload",
];

const ANTHROPIC_CONTENT_FILTER_REFUSAL = "Response blocked by Anthropic content filtering.";

export interface AnthropicProviderConfig {
  capabilities?: Partial<ProviderCapabilities>;
  documentationUrl?: string;
  envApiBase?: string;
  envApiKey?: string;
  name?: string;
  requiresApiKey?: boolean;
}

function resolveApiKey(options: ProviderOptions): string {
  const apiKey = options.apiKey ?? getEnvironmentVariable("ANTHROPIC_API_KEY");
  if (apiKey === undefined) throw new MissingApiKeyError("anthropic", "ANTHROPIC_API_KEY");
  return apiKey;
}

function dataUrlSource(url: string) {
  const match = /^data:([^;,]+);base64,(.+)$/u.exec(url);
  if (match === null) return undefined;
  return { data: match[2], media_type: match[1], type: "base64" };
}

function toAnthropicContent(content: ChatMessage["content"]): JsonObject[] | string {
  if (isString(content)) return content;
  if (content === null) return [];

  return content.flatMap((part): JsonObject[] => {
    if (part.type === "text" && "text" in part && isString(part.text)) {
      return [{ text: part.text, type: "text" }];
    }
    if (part.type === "image_url" && "image_url" in part) {
      // SAFETY: The provider contract establishes the asserted representation at this boundary.
      const imageUrl = part.image_url as string | { url: string };
      const url = isString(imageUrl) ? imageUrl : imageUrl.url;
      const source = dataUrlSource(url) ?? { type: "url", url };
      return [{ source, type: "image" }];
    }
    if (part.type === "file" && "file" in part) {
      // SAFETY: The provider contract establishes the asserted representation at this boundary.
      const file = part.file as { file_data?: string };
      if (file.file_data !== undefined) {
        const source = dataUrlSource(file.file_data);
        return source === undefined ? [] : [{ source, type: "document" }];
      }
    }
    return [];
  });
}

function assistantContent(message: ChatMessage): JsonObject[] {
  const blocks: JsonObject[] = [];
  const anthropicExtra = message.extraContent?.anthropic;
  const signature =
    isObject(anthropicExtra) && isString(parseJsonObject(anthropicExtra).signature)
      ? parseJsonObject(anthropicExtra).signature
      : undefined;
  if (message.reasoning !== undefined && message.reasoning !== null && signature !== undefined) {
    blocks.push({ signature, thinking: message.reasoning, type: "thinking" });
  }
  const content = toAnthropicContent(message.content);
  if (isString(content)) {
    if (content.length > 0) blocks.push({ text: content, type: "text" });
  } else {
    blocks.push(...content);
  }
  for (const toolCall of message.toolCalls ?? []) {
    let input: JsonValue;
    try {
      input = parseJsonValue(JSON.parse(toolCall.function.arguments || "{}"), "tool arguments");
    } catch {
      input = { arguments: toolCall.function.arguments };
    }
    blocks.push({
      id: toolCall.id,
      input,
      name: toolCall.function.name,
      type: "tool_use",
    });
  }
  return blocks;
}

function systemCacheControl(part: {
  cacheControl?: JsonValue;
  type: string;
}): JsonObject | undefined {
  if (isJsonObject(part.cacheControl)) return part.cacheControl;
  if ("cache_control" in part && isJsonObject(part.cache_control)) return part.cache_control;
  return undefined;
}

function systemTextBlocks(content: Exclude<ChatMessage["content"], string | null>): JsonObject[] {
  return content.flatMap((part) => {
    if (part.type !== "text" || !("text" in part) || !isString(part.text)) return [];
    const cacheControl = systemCacheControl(part);
    return [
      {
        text: part.text,
        type: "text",
        ...includeWhen(cacheControl !== undefined, { cache_control: cacheControl }),
      },
    ];
  });
}

function systemFromContent(content: ChatMessage["content"]): JsonObject[] | string | undefined {
  if (content === null) return undefined;
  if (isString(content)) return content;
  return systemTextBlocks(content);
}

function asSystemBlocks(value: JsonObject[] | string): JsonObject[] {
  if (isString(value)) return value.length === 0 ? [] : [{ text: value, type: "text" }];
  return [...value];
}

function appendSystemContent(
  system: JsonObject[] | string | undefined,
  content: ChatMessage["content"],
): JsonObject[] | string | undefined {
  const next = systemFromContent(content);
  if (next === undefined) return system;
  if (system === undefined) return next;
  if (isString(system) && isString(next)) return `${system}\n${next}`;
  return [...asSystemBlocks(system), ...asSystemBlocks(next)];
}

function convertMessages(messages: ChatMessage[]) {
  let system: JsonObject[] | string | undefined;
  for (const message of messages) {
    if (message.role === "developer" || message.role === "system") {
      system = appendSystemContent(system, message.content);
    }
  }

  const converted = messages.flatMap((message): JsonObject[] => {
    if (message.role === "developer" || message.role === "system") return [];
    if (message.role === "tool") {
      return [
        {
          content: [
            {
              content: isString(message.content)
                ? message.content
                : JSON.stringify(message.content),
              tool_use_id: message.toolCallId ?? "",
              type: "tool_result",
            },
          ],
          role: "user",
        },
      ];
    }
    return [
      {
        content:
          message.role === "assistant"
            ? assistantContent(message)
            : toAnthropicContent(message.content),
        role: message.role,
      },
    ];
  });
  const emptySystem = system === undefined || system.length === 0;
  return emptySystem ? { messages: converted } : { messages: converted, system };
}

function convertTools(tools: CompletionParams["tools"], providerName: string) {
  if (tools === undefined) return undefined;
  const converted = tools.flatMap((tool) => {
    if (tool.type === "custom" && "custom" in tool)
      throw new UnsupportedParameterError("OpenAI custom tools", providerName);
    if (tool.type !== "function" || !("function" in tool)) return [parseJsonObject(tool)];
    // SAFETY: The provider contract establishes the asserted representation at this boundary.
    const functionTool = tool as FunctionTool;
    const parameters = isObject(functionTool.function.parameters)
      ? parseJsonObject(functionTool.function.parameters)
      : {};
    return [
      {
        description: functionTool.function.description,
        input_schema: {
          properties: {},
          required: [],
          type: "object",
          ...parameters,
        },
        name: functionTool.function.name,
      },
    ];
  });
  return converted.length === 0 ? undefined : converted;
}

interface AnthropicToolChoice {
  type: "any" | "auto" | "none" | "tool";
  disable_parallel_tool_use?: boolean;
  name?: string;
}

function convertToolChoice(value: CompletionParams["toolChoice"]): AnthropicToolChoice | undefined {
  if (value === undefined) return undefined;
  if (value === "none") return { type: "none" };
  if (value === "auto") return { type: "auto" };
  if (value === "required") return { type: "any" };
  if (isObject(value)) {
    const named = value.function ?? value.custom;
    if (isObject(named)) {
      const name = parseJsonObject(named).name;
      if (isString(name)) return { name, type: "tool" };
    }
  }
  return undefined;
}

const BUDGET_THINKING_MODEL_PREFIXES = [
  "claude-3",
  "claude-opus-4-0",
  "claude-opus-4-1",
  "claude-opus-4-5",
  "claude-opus-4-2025",
  "claude-opus-4@",
  "claude-sonnet-4-0",
  "claude-sonnet-4-5",
  "claude-sonnet-4-2025",
  "claude-sonnet-4@",
  "claude-haiku-4-5",
] as const;
const thinkingBudgetsByReasoningEffort = {
  high: 24_576,
  low: 2_048,
  max: 32_768,
  medium: 8_192,
  minimal: 1_024,
  xhigh: 32_768,
} as const;
const anthropicEffortByReasoningEffort = {
  high: "high",
  low: "low",
  max: "max",
  medium: "medium",
  minimal: "low",
  xhigh: "xhigh",
} as const;
const BUDGET_THINKING_EFFORT_MODEL_PREFIX = "claude-opus-4-5";
const MIN_THINKING_BUDGET = 1_024;

function usesBudgetThinking(model: string): boolean {
  const id = model.toLowerCase();
  return BUDGET_THINKING_MODEL_PREFIXES.some((prefix) => id.startsWith(prefix));
}

function reasoningConfiguration(params: CompletionParams, providerName: string, maxTokens: number) {
  if (params.reasoningEffort === "none") {
    return { thinking: { type: "disabled" } };
  }
  if (params.reasoningEffort === undefined || params.reasoningEffort === "auto") return {};
  if (usesBudgetThinking(params.model)) {
    const budget = Math.min(
      thinkingBudgetsByReasoningEffort[params.reasoningEffort],
      maxTokens - MIN_THINKING_BUDGET,
    );
    if (budget < MIN_THINKING_BUDGET) {
      throw new UnsupportedParameterError(
        `reasoningEffort with maxTokens below ${2 * MIN_THINKING_BUDGET}`,
        providerName,
        `${params.model} needs a thinking budget of at least ${MIN_THINKING_BUDGET} tokens plus room for the answer. Set maxTokens to at least ${2 * MIN_THINKING_BUDGET}.`,
      );
    }
    const thinking = { budget_tokens: budget, type: "enabled" as const };
    if (!params.model.toLowerCase().startsWith(BUDGET_THINKING_EFFORT_MODEL_PREFIX)) {
      return { thinking };
    }
    const effort = anthropicEffortByReasoningEffort[params.reasoningEffort];
    return {
      output_config: {
        effort: effort === "low" || effort === "medium" || effort === "high" ? effort : "high",
      },
      thinking,
    };
  }
  return {
    output_config: { effort: anthropicEffortByReasoningEffort[params.reasoningEffort] },
    thinking: { type: "adaptive" },
  };
}

const JSON_SCHEMA_MAPPING_KEYWORDS = new Set([
  "$defs",
  "dependencies",
  "dependentSchemas",
  "patternProperties",
  "properties",
]);
const JSON_SCHEMA_COMPOSITION_KEYWORDS = ["anyOf", "oneOf", "allOf"] as const;
const JSON_SCHEMA_SEQUENCE_KEYWORDS = new Set([...JSON_SCHEMA_COMPOSITION_KEYWORDS, "prefixItems"]);
const JSON_SCHEMA_VALUE_KEYWORDS = new Set([
  "additionalItems",
  "additionalProperties",
  "contains",
  "contentSchema",
  "else",
  "if",
  "not",
  "propertyNames",
  "then",
  "unevaluatedItems",
  "unevaluatedProperties",
]);
const JSON_SCHEMA_TYPE_SPECIFIC_KEYWORDS = {
  array: new Set(["contains", "items", "maxItems", "minItems", "uniqueItems"]),
  boolean: new Set<string>(),
  integer: new Set(["exclusiveMaximum", "exclusiveMinimum", "maximum", "minimum", "multipleOf"]),
  null: new Set<string>(),
  number: new Set(["exclusiveMaximum", "exclusiveMinimum", "maximum", "minimum", "multipleOf"]),
  object: new Set([
    "additionalProperties",
    "maxProperties",
    "minProperties",
    "patternProperties",
    "properties",
    "required",
  ]),
  string: new Set(["format", "maxLength", "minLength", "pattern"]),
} as const satisfies Record<string, ReadonlySet<string>>;

function jsonSchemaTypeSpecificKeywords(typeName: string): ReadonlySet<string> {
  if (!Object.hasOwn(JSON_SCHEMA_TYPE_SPECIFIC_KEYWORDS, typeName)) return new Set();
  // SAFETY: Object.hasOwn confirms typeName is one of the typed schema-type keys.
  return JSON_SCHEMA_TYPE_SPECIFIC_KEYWORDS[
    typeName as keyof typeof JSON_SCHEMA_TYPE_SPECIFIC_KEYWORDS
  ];
}

function normalizeAnthropicSchemaKeyword(keyword: string, value: JsonValue): JsonValue {
  if (JSON_SCHEMA_MAPPING_KEYWORDS.has(keyword) && isJsonObject(value)) {
    return Object.fromEntries(
      Object.entries(value).flatMap(([name, schema]) =>
        schema === undefined ? [] : [[name, normalizeAnthropicTypeArrays(schema)]],
      ),
    );
  }
  if (JSON_SCHEMA_SEQUENCE_KEYWORDS.has(keyword) && Array.isArray(value)) {
    return value.map((schema) => normalizeAnthropicTypeArrays(schema));
  }
  if (keyword === "items" && Array.isArray(value)) {
    return value.map((schema) => normalizeAnthropicTypeArrays(schema));
  }
  if (keyword === "items" || JSON_SCHEMA_VALUE_KEYWORDS.has(keyword)) {
    return normalizeAnthropicTypeArrays(value);
  }
  return value;
}

function containsJsonSchemaRef(value: JsonValue): boolean {
  if (!isJsonObject(value)) return false;
  if ("$ref" in value) return true;

  for (const [keyword, item] of Object.entries(value)) {
    if (item === undefined) continue;
    if (JSON_SCHEMA_MAPPING_KEYWORDS.has(keyword) && isJsonObject(item)) {
      if (
        Object.values(item).some((schema) => schema !== undefined && containsJsonSchemaRef(schema))
      ) {
        return true;
      }
    } else if (JSON_SCHEMA_SEQUENCE_KEYWORDS.has(keyword) && Array.isArray(item)) {
      if (item.some((schema) => containsJsonSchemaRef(schema))) return true;
    } else if (keyword === "items" && Array.isArray(item)) {
      if (item.some((schema) => containsJsonSchemaRef(schema))) return true;
    } else if (keyword === "items" || JSON_SCHEMA_VALUE_KEYWORDS.has(keyword)) {
      if (containsJsonSchemaRef(item)) return true;
    }
  }
  return false;
}

/** Rewrite JSON Schema type arrays that Anthropic structured output rejects. */
export function normalizeAnthropicTypeArrays(value: JsonValue): JsonValue {
  if (!isJsonObject(value)) return value;
  if ("definitions" in value) {
    throw new TypeError(
      "The Anthropic SDK schema transformer does not support legacy 'definitions'; use '$defs' and update '#/definitions/...' references to '#/$defs/...'",
    );
  }

  const normalized: JsonObject = {};
  for (const [key, item] of Object.entries(value)) {
    normalized[key] = item === undefined ? item : normalizeAnthropicSchemaKeyword(key, item);
  }
  const typeValue = value.type;
  if (!Array.isArray(typeValue)) return normalized;
  if (typeValue.length === 0 || !typeValue.every((item) => isString(item))) {
    throw new TypeError("JSON Schema type arrays must contain at least one string type");
  }

  const compositionConstraints = JSON_SCHEMA_COMPOSITION_KEYWORDS.filter(
    (keyword) => keyword in normalized,
  ).map((keyword) => ({ [keyword]: normalized[keyword] }));
  if (compositionConstraints.some((constraint) => containsJsonSchemaRef(constraint))) {
    throw new TypeError(
      "Anthropic structured outputs do not support combining type arrays with composition constraints containing $ref",
    );
  }
  const typeSpecificKeywords = new Set(
    typeValue.flatMap((typeName) =>
      [...jsonSchemaTypeSpecificKeywords(typeName)].filter((keyword) => keyword in normalized),
    ),
  );
  const typeUnion = {
    anyOf: typeValue.map((typeName) => {
      const extras: JsonObject = {};
      for (const keyword of jsonSchemaTypeSpecificKeywords(typeName)) {
        if (keyword in normalized) extras[keyword] = normalized[keyword];
      }
      return { type: typeName, ...extras };
    }),
  };
  const excluded = new Set(["type", ...JSON_SCHEMA_COMPOSITION_KEYWORDS, ...typeSpecificKeywords]);
  const rootKeywords: JsonObject = {};
  for (const [key, item] of Object.entries(normalized)) {
    if (!excluded.has(key)) rootKeywords[key] = item;
  }
  if (compositionConstraints.length > 0) {
    return { ...rootKeywords, allOf: [typeUnion, ...compositionConstraints] };
  }
  return { ...rootKeywords, ...typeUnion };
}

function structuredOutputConfiguration(responseFormat: JsonObject | undefined) {
  if (responseFormat === undefined) return {};
  if (responseFormat.type !== "json_schema") {
    throw new TypeError(
      "Anthropic structured output requires responseFormat.type to be json_schema.",
    );
  }
  const jsonSchema = responseFormat.json_schema;
  if (!isObject(jsonSchema)) {
    throw new TypeError("responseFormat.json_schema must be an object.");
  }
  const schema = parseJsonObject(jsonSchema).schema;
  if (!isObject(schema)) {
    throw new TypeError("responseFormat.json_schema.schema must be an object.");
  }
  return {
    output_config: {
      format: {
        schema: normalizeAnthropicTypeArrays(parseJsonObject(schema)),
        type: "json_schema",
      },
    },
  };
}

function nativeInputBlock(block: MessagesInputContentBlock) {
  if (block.type === "tool_result" && "toolUseId" in block) {
    return {
      content: "content" in block ? block.content : undefined,
      is_error: "isError" in block ? block.isError : undefined,
      tool_use_id: block.toolUseId,
      type: "tool_result",
    };
  }
  if (block.type === "image" && "source" in block) {
    const source = parseJsonObject(block.source);
    return {
      source: {
        data: source.data,
        media_type: source.mediaType,
        type: source.type,
        url: source.url,
      },
      type: "image",
    };
  }
  if (block.type === "text" && "text" in block) {
    return {
      cache_control: "cacheControl" in block ? block.cacheControl : undefined,
      text: block.text,
      type: "text",
      ...includeWhen("extraContent" in block && block.extraContent !== undefined, {
        extra_content: block.extraContent,
      }),
    };
  }
  if (block.type === "tool_use" && "id" in block && "name" in block) {
    return {
      id: block.id,
      input: "input" in block ? block.input : {},
      name: block.name,
      type: "tool_use",
      ...includeWhen("extraContent" in block && block.extraContent !== undefined, {
        extra_content: block.extraContent,
      }),
    };
  }
  return { ...block };
}

const COMPACTION_BETA = "compact-2026-01-12";
const COMPACTION_MIN_TRIGGER_TOKENS = 50_000;
const CONTEXT_MANAGEMENT_BETA = "context-management-2025-06-27";

function contextEditType(edit: JsonValue): string | undefined {
  if (!isObject(edit) || Array.isArray(edit)) return undefined;
  const type = parseJsonObject(edit).type;
  return isString(type) ? type : undefined;
}

function validateCompactionTrigger(edit: JsonObject): void {
  const trigger = parseOptionalJsonObject(edit.trigger);
  if (trigger === undefined || trigger.type !== "input_tokens") return;
  const value = trigger.value;
  if (!isNumber(value) || !Number.isInteger(value) || value < COMPACTION_MIN_TRIGGER_TOKENS) {
    throw new TypeError(
      "compact_20260112 input_tokens trigger value must be an integer greater than or equal to 50000",
    );
  }
}

/** Infer Anthropic beta headers from Messages context-management edits. */
export function messagesBetas(params: MessagesParams): string[] {
  const betas = [...(params.betas ?? [])];
  const hasExplicitBetas = (params.betas?.length ?? 0) > 0;
  if (params.contextManagement === undefined) return betas;
  const edits = params.contextManagement.edits;
  if (edits === undefined) return betas;
  if (!Array.isArray(edits)) {
    throw new TypeError("context_management.edits must be a list");
  }
  for (const edit of edits) {
    const editType = contextEditType(parseJsonValue(edit, "context-management edit"));
    let inferred: string | undefined;
    if (editType === "compact_20260112") {
      validateCompactionTrigger(parseJsonObject(edit));
      inferred = COMPACTION_BETA;
    } else if (editType === "clear_tool_uses_20250919" || editType === "clear_thinking_20251015") {
      inferred = CONTEXT_MANAGEMENT_BETA;
    }
    if (inferred !== undefined && !betas.includes(inferred)) betas.push(inferred);
    else if (inferred === undefined && editType !== undefined && !hasExplicitBetas) {
      console.warn(
        `Cannot infer an Anthropic beta for context-management edit type ${JSON.stringify(editType)}; pass betas explicitly.`,
      );
    }
  }
  return betas;
}

export function nativeMessagesRequest(params: MessagesParams) {
  return {
    betas: params.betas,
    cache_control: params.cacheControl,
    container:
      params.container === undefined
        ? undefined
        : messagesContainerRequest(normalizeMessagesContainer(params.container)),
    context_management: params.contextManagement,
    max_tokens: params.maxTokens,
    messages: prepareBlocksForNativeMessages(
      params.messages.map((message) => ({
        content: isString(message.content)
          ? message.content
          : message.content.map(nativeInputBlock),
        role: message.role,
      })),
    ),
    metadata: params.metadata,
    model: params.model,
    output_config:
      params.outputFormat === undefined ? undefined : normalizeOutputConfig(params.outputFormat),
    ...includeWhen(params.inferenceGeo !== undefined, { inference_geo: params.inferenceGeo }),
    service_tier: params.serviceTier,
    safeguards: params.safeguards,
    stop_sequences: params.stopSequences,
    stream: params.stream,
    system: isString(params.system)
      ? params.system
      : params.system?.map((block) => ({
          cache_control: block.cacheControl,
          text: block.text,
          type: block.type,
        })),
    temperature: params.temperature,
    thinking: params.thinking,
    tool_choice: params.toolChoice,
    tools: params.tools?.map((tool) => {
      const record = parseJsonObject(tool);
      if (!("inputSchema" in record) && !("input_schema" in record)) return record;
      return {
        cache_control: record.cacheControl ?? record.cache_control,
        description: record.description,
        input_schema: record.inputSchema ?? record.input_schema,
        name: record.name,
        ...includeWhen(record.strict === true || record.strict === false, {
          strict: record.strict,
        }),
        ...includeWhen(record.deferLoading === true || record.defer_loading === true, {
          defer_loading: true,
        }),
      };
    }),
    top_k: params.topK,
    top_p: params.topP,
    ...params.providerOptions,
  };
}

function nativeContentBlock(value: JsonValue | undefined): MessageContentBlock {
  const block = parseJsonObject(value);
  if (block.type === "text") return { text: stringValue(block.text), type: "text" };
  if (block.type === "thinking") {
    return {
      thinking: stringValue(block.thinking),
      type: "thinking",
      ...includeWhen(isString(block.signature), { signature: block.signature }),
    };
  }
  if (block.type === "tool_use") {
    return {
      id: stringValue(block.id),
      input: block.input ?? {},
      name: stringValue(block.name),
      type: "tool_use",
    };
  }
  // SAFETY: The provider contract establishes the asserted representation at this boundary.
  return block as MessageContentBlock;
}

function stringValue(value: JsonValue | undefined, fallback = ""): string {
  return isString(value) ? value : fallback;
}

function messageStopReason(value: JsonValue | undefined): MessageStopReason | null {
  return value === "end_turn" ||
    value === "max_tokens" ||
    value === "refusal" ||
    value === "schema_enforcement_failed" ||
    value === "stop_sequence" ||
    value === "tool_use"
    ? value
    : null;
}

export function nativeMessage<Value>(value: Value): MessageResponse {
  const response = parseJsonObject(value);
  const usage = parseJsonObject(response.usage ?? {});
  const normalizedUsage: MessageResponse["usage"] = {
    inputTokens: Number(usage.input_tokens ?? 0),
    outputTokens: Number(usage.output_tokens ?? 0),
  };
  if (isNumber(usage.cache_creation_input_tokens)) {
    normalizedUsage.cacheCreationInputTokens = usage.cache_creation_input_tokens;
  }
  if (isNumber(usage.cache_read_input_tokens)) {
    normalizedUsage.cacheReadInputTokens = usage.cache_read_input_tokens;
  }
  if (isString(usage.inference_geo)) normalizedUsage.inferenceGeo = usage.inference_geo;
  if (isString(usage.service_tier)) normalizedUsage.serviceTier = usage.service_tier;
  if (isObject(usage.cache_creation) && !Array.isArray(usage.cache_creation)) {
    const ttl = parseJsonObject(usage.cache_creation);
    const ephemeral5m = isNumber(ttl.ephemeral_5m_input_tokens)
      ? ttl.ephemeral_5m_input_tokens
      : isNumber(ttl.ephemeral5mInputTokens)
        ? ttl.ephemeral5mInputTokens
        : undefined;
    const ephemeral1h = isNumber(ttl.ephemeral_1h_input_tokens)
      ? ttl.ephemeral_1h_input_tokens
      : isNumber(ttl.ephemeral1hInputTokens)
        ? ttl.ephemeral1hInputTokens
        : undefined;
    if (ephemeral5m !== undefined || ephemeral1h !== undefined) {
      normalizedUsage.cacheCreation = {
        ...includeWhen(!(ephemeral5m === undefined), { ephemeral5mInputTokens: ephemeral5m }),
        ...includeWhen(!(ephemeral1h === undefined), { ephemeral1hInputTokens: ephemeral1h }),
      };
    }
  }
  return {
    content: Array.isArray(response.content) ? response.content.map(nativeContentBlock) : [],
    id: stringValue(response.id),
    model: stringValue(response.model),
    role: "assistant",
    stopReason: messageStopReason(response.stop_reason),
    type: "message",
    usage: normalizedUsage,
    ...includeWhen(Array.isArray(response.safeguard_results), {
      safeguardResults: Array.isArray(response.safeguard_results)
        ? parseJsonObjectArray(response.safeguard_results)
        : [],
    }),
    raw: value,
  };
}

export function nativeMessageEvent<Value>(value: Value): MessageStreamEvent {
  const event = parseJsonObject(value);
  if (event.type === "message_start")
    return { message: nativeMessage(event.message), type: "message_start" };
  if (event.type === "content_block_start") {
    return {
      contentBlock: nativeContentBlock(event.content_block),
      index: Number(event.index),
      type: "content_block_start",
    };
  }
  if (event.type === "content_block_delta") {
    const delta = parseJsonObject(event.delta);
    const normalized =
      delta.type === "input_json_delta"
        ? {
            partialJson: stringValue(delta.partial_json),
            type: "input_json_delta" as const,
          }
        : delta;
    // SAFETY: The provider contract establishes the asserted representation at this boundary.
    return {
      delta: normalized as never,
      index: Number(event.index),
      type: "content_block_delta",
    };
  }
  if (event.type === "content_block_stop") {
    return { index: Number(event.index), type: "content_block_stop" };
  }
  if (event.type === "message_delta") {
    const rawDelta = parseJsonObject(event.delta ?? {});
    const usage = parseJsonObject(event.usage ?? {});
    const normalizedUsage: MessageResponse["usage"] = {
      inputTokens: Number(usage.input_tokens ?? 0),
      outputTokens: Number(usage.output_tokens ?? 0),
    };
    if (isNumber(usage.cache_read_input_tokens)) {
      normalizedUsage.cacheReadInputTokens = usage.cache_read_input_tokens;
    }
    if (isString(usage.inference_geo)) normalizedUsage.inferenceGeo = usage.inference_geo;
    if (isString(usage.service_tier)) normalizedUsage.serviceTier = usage.service_tier;
    const stopSequence = rawDelta.stop_sequence;
    const normalizedDelta: Extract<MessageStreamEvent, { type: "message_delta" }>["delta"] = {
      stopReason: messageStopReason(rawDelta.stop_reason),
    };
    if (Array.isArray(rawDelta.safeguard_results))
      normalizedDelta.safeguardResults = parseJsonObjectArray(rawDelta.safeguard_results);
    if (isString(stopSequence) || stopSequence === null) {
      normalizedDelta.stopSequence = stopSequence;
    }
    return {
      delta: normalizedDelta,
      type: "message_delta",
      usage: normalizedUsage,
    };
  }
  return { type: "message_stop" };
}

function timestamp(value: JsonValue | undefined): number | undefined {
  if (!isString(value)) return undefined;
  const milliseconds = Date.parse(value);
  return Number.isNaN(milliseconds) ? undefined : Math.floor(milliseconds / 1_000);
}

function normalizeAnthropicBatch<Value>(value: Value, provider: string): Batch {
  const batch = parseJsonObject(value);
  const counts = parseOptionalJsonObject(batch.request_counts);
  const succeeded = Number(counts?.succeeded ?? 0);
  const errored = Number(counts?.errored ?? 0);
  const canceled = Number(counts?.canceled ?? 0);
  const expired = Number(counts?.expired ?? 0);
  const processing = Number(counts?.processing ?? 0);
  const status =
    batch.processing_status === "ended"
      ? "completed"
      : batch.processing_status === "canceling"
        ? "cancelling"
        : "in_progress";
  const completedAt = timestamp(batch.ended_at);
  const cancellingAt = timestamp(batch.cancel_initiated_at);
  const expiresAt = timestamp(batch.expires_at);
  return {
    completionWindow: "24h",
    createdAt: timestamp(batch.created_at) ?? 0,
    endpoint: "/v1/chat/completions",
    id: isString(batch.id) ? batch.id : "",
    object: "batch",
    provider,
    status,
    raw: value,
    ...includeWhen(!(completedAt === undefined), { completedAt }),
    ...includeWhen(!(cancellingAt === undefined), { cancellingAt }),
    ...includeWhen(!(expiresAt === undefined), { expiresAt }),
    ...(isString(batch.results_url) ? { outputFileId: batch.results_url } : { outputFileId: null }),
    ...includeWhen(!(counts === undefined), {
      requestCounts: {
        completed: succeeded,
        failed: errored + canceled + expired,
        total: succeeded + errored + canceled + expired + processing,
      },
    }),
  };
}

function assertUsableCompletionStopReason(value: JsonValue | undefined, provider: string): void {
  if (value === "schema_enforcement_failed") {
    throw new ProviderError(
      "The model output did not match the response schema or strict tool. Discard the response and do not run its tool calls.",
      { code: value, provider },
    );
  }
}

function finishReason(value: JsonValue | undefined, missing: FinishReason = "stop"): FinishReason {
  if (value === null || value === undefined) return missing;
  if (!isString(value)) return "stop";
  if (value === "max_tokens" || value === "model_context_window_exceeded") return "length";
  if (value === "tool_use") return "tool_calls";
  if (value === "refusal") return "content_filter";
  return "stop";
}

function refusalStopDetails<Value>(value: Value): JsonObject | undefined {
  if (!isObject(value)) return undefined;
  const details = parseJsonObject(value).stop_details;
  if (!isObject(details) || Array.isArray(details)) return undefined;
  const normalized = parseJsonObject(details);
  const entries = Object.entries(normalized).filter(
    ([, entry]) => entry !== undefined && entry !== null,
  );
  return entries.length === 0 ? undefined : Object.fromEntries(entries);
}

function anthropicUsage(value: JsonObject): CompletionUsage {
  const cacheRead = isNumber(value.cache_read_input_tokens)
    ? value.cache_read_input_tokens
    : undefined;
  const cacheWrite = isNumber(value.cache_creation_input_tokens)
    ? value.cache_creation_input_tokens
    : undefined;
  const ttl =
    isObject(value.cache_creation) && !Array.isArray(value.cache_creation)
      ? parseJsonObject(value.cache_creation)
      : undefined;
  const ephemeral5m =
    ttl !== undefined && isNumber(ttl.ephemeral_5m_input_tokens)
      ? ttl.ephemeral_5m_input_tokens
      : undefined;
  const ephemeral1h =
    ttl !== undefined && isNumber(ttl.ephemeral_1h_input_tokens)
      ? ttl.ephemeral_1h_input_tokens
      : undefined;
  const cacheCreationTokenDetails =
    ttl === undefined
      ? undefined
      : {
          ...includeWhen(!(ephemeral5m === undefined), { ephemeral5mInputTokens: ephemeral5m }),
          ...includeWhen(!(ephemeral1h === undefined), { ephemeral1hInputTokens: ephemeral1h }),
        };
  const promptTokens =
    (isNumber(value.input_tokens) ? value.input_tokens : 0) + (cacheRead ?? 0) + (cacheWrite ?? 0);
  const completionTokens = isNumber(value.output_tokens) ? value.output_tokens : 0;
  const promptTokensDetails =
    cacheRead === undefined && cacheWrite === undefined && ttl === undefined
      ? undefined
      : {
          ...includeWhen(!(cacheRead === undefined), { cachedTokens: cacheRead }),
          ...includeWhen(!(cacheWrite === undefined), { cacheWriteTokens: cacheWrite }),
          ...includeWhen(!(cacheCreationTokenDetails === undefined), { cacheCreationTokenDetails }),
        };
  const inferenceGeo = isString(value.inference_geo) ? value.inference_geo : undefined;
  const server = isJsonObject(value.server_tool_use)
    ? parseJsonObject(value.server_tool_use)
    : undefined;
  const count = server?.web_search_requests;
  return {
    completionTokens,
    promptTokens,
    totalTokens: completionTokens + promptTokens,
    ...includeWhen(!(promptTokensDetails === undefined), { promptTokensDetails }),
    ...includeWhen(inferenceGeo !== undefined, { inferenceGeo }),
    ...includeWhen(isNumber(count), {
      serverToolUse: { webSearchRequests: isNumber(count) ? count : 0 },
    }),
  };
}

export class AnthropicProvider extends BaseProvider {
  override readonly supportsMessagesStructuredOutputStreaming = true;
  override readonly supportsMessagesInferenceGeo: boolean;
  readonly metadata: ProviderMetadata;
  private readonly client: Anthropic;
  private readonly providerName: string;

  constructor(
    options: ProviderOptions = {},
    client?: Anthropic,
    config: AnthropicProviderConfig = {},
  ) {
    super(options);
    this.providerName = config.name ?? "anthropic";
    this.supportsMessagesInferenceGeo = this.providerName === "anthropic";
    const apiBase =
      options.apiBase ?? getEnvironmentVariable(config.envApiBase ?? "ANTHROPIC_BASE_URL");
    // SAFETY: The provider contract establishes the asserted representation at this boundary.
    const maxRetries = resolvedMaxRetries(options);
    // SAFETY: The supplied clientOptions are forwarded to this SDK; the redirect wrapper preserves its fetch contract.
    const clientOptions = { ...options.clientOptions } as ConstructorParameters<
      typeof Anthropic
    >[0];
    this.client =
      client ??
      new Anthropic({
        ...clientOptions,
        apiKey: resolveApiKey(options),
        fetch: originBoundFetch(clientOptions?.fetch),
        ...includeWhen(!(apiBase === undefined), { baseURL: apiBase }),
        ...includeWhen(maxRetries !== undefined, { maxRetries }),
      });
    this.metadata = completeProviderMetadata(
      {
        capabilities: { ...anthropicCapabilities, ...config.capabilities },
        documentationUrl: config.documentationUrl ?? "https://docs.anthropic.com/en/api/",
        envApiBase: config.envApiBase ?? "ANTHROPIC_BASE_URL",
        envApiKey: config.envApiKey ?? "ANTHROPIC_API_KEY",
        fileOperations: this.providerName === "anthropic" ? anthropicFileOperations : [],
        messagesNative: true,
        name: this.providerName,
        requiresApiKey: config.requiresApiKey ?? true,
        ...includeWhen(!(apiBase === undefined), { apiBase }),
      },
      "anthropic",
    );
  }

  override completion(
    params: CompletionParams,
    operation: CompletionOperationOptions = {},
  ): Promise<AsyncIterable<ChatCompletionChunk> | ChatCompletion> {
    if (params.messages.length === 0) {
      return Promise.reject(new TypeError("The messages array cannot be empty."));
    }
    const request = this.completionRequest(params);
    return this.execute(async () => {
      const requestOptions = completionRequestOptions(params.timeout, operation);
      if (params.stream === true) {
        notifyCompletionDispatch(this.metadata.id, operation);
        // SAFETY: The provider contract establishes the asserted representation at this boundary.
        const stream =
          requestOptions === undefined
            ? await this.client.messages.create({
                ...request,
                stream: true,
              } as never)
            : await this.client.messages.create(
                { ...request, stream: true } as never,
                requestOptions,
              );
        if (!isAsyncIterable(stream)) {
          throw new TypeError(`${this.providerName} returned a non-streaming completion response.`);
        }
        return this.protectStream(
          produceClosingAsyncIterable(
            completeAnthropicEvents(
              mapAsyncIterable(stream, (event) => parseJsonObject(event, "Anthropic stream event")),
              this.providerName,
            ),
            (events) => this.normalizeStream(events, params.model),
          ),
        );
      }
      notifyCompletionDispatch(this.metadata.id, operation);
      // SAFETY: The provider contract establishes the asserted representation at this boundary.
      const response =
        requestOptions === undefined
          ? await this.client.messages.create({
              ...request,
              stream: false,
            } as never)
          : await this.client.messages.create(
              { ...request, stream: false } as never,
              requestOptions,
            );
      return this.normalizeCompletion(response);
    });
  }

  override messages(
    params: MessagesParams,
  ): Promise<AsyncIterable<MessageStreamEvent> | MessageResponse> {
    return this.execute(async () => {
      const requestOptions = timeoutRequestOptions(params.timeout);
      // SAFETY: The provider contract establishes the asserted representation at this boundary.
      const response =
        requestOptions === undefined
          ? await this.client.messages.create(nativeMessagesRequest(params) as never)
          : await this.client.messages.create(
              nativeMessagesRequest(params) as never,
              requestOptions,
            );
      if (isAsyncIterable(response)) {
        return this.protectStream(
          mapAsyncIterable(
            completeAnthropicEvents(
              mapAsyncIterable(response, (event) =>
                parseJsonObject(event, "Anthropic stream event"),
              ),
              this.providerName,
            ),
            nativeMessageEvent,
          ),
        );
      }
      return nativeMessage(response);
    });
  }

  override createBatch(params: CreateBatchParams): Promise<Batch> {
    if (!this.metadata.capabilities.batch) return super.createBatch(params);
    return this.execute(async () => {
      const requests = [];
      for (const line of (await readFile(params.inputFilePath, "utf8")).split("\n")) {
        if (line.trim().length === 0) continue;
        const entry = parseJsonObject(JSON.parse(line));
        const body = parseJsonObject(entry.body ?? {});
        const tools = Array.isArray(body.tools)
          ? convertTools(parseJsonObjectArray(body.tools), this.providerName)
          : undefined;
        const rawChoice = body.tool_choice;
        let choice =
          isJsonObject(rawChoice) && rawChoice.type !== "function" && rawChoice.type !== "custom"
            ? rawChoice
            : convertToolChoice(
                isString(rawChoice) || isJsonObject(rawChoice) ? rawChoice : undefined,
              );
        if (isBoolean(body.parallel_tool_calls) && choice?.type !== "none")
          choice = {
            ...(choice ?? { type: "auto" }),
            disable_parallel_tool_use: !body.parallel_tool_calls,
          };
        const stop = body.stop_sequences ?? body.stop;
        requests.push({
          custom_id: isString(entry.custom_id) ? entry.custom_id : "",
          params: compactObject({
            max_tokens: body.max_tokens ?? 1_024,
            messages: body.messages ?? [],
            model: body.model ?? "",
            system: body.system,
            temperature: body.temperature,
            top_p: body.top_p,
            thinking: body.thinking,
            tools,
            tool_choice: choice,
            stop_sequences: isString(stop) ? [stop] : stop,
          }),
        });
      }
      // SAFETY: The provider contract establishes the asserted representation at this boundary.
      const response = await this.client.messages.batches.create({
        requests,
        ...params.providerOptions,
      } as never);
      return normalizeAnthropicBatch(response, this.providerName);
    });
  }

  override retrieveBatch(batchId: string, providerOptions: JsonObject = {}): Promise<Batch> {
    if (!this.metadata.capabilities.batch) return super.retrieveBatch(batchId, providerOptions);
    return this.execute(async () => {
      const response = await this.client.messages.batches.retrieve(batchId, providerOptions);
      return normalizeAnthropicBatch(response, this.providerName);
    });
  }

  override cancelBatch(batchId: string, providerOptions: JsonObject = {}): Promise<Batch> {
    if (!this.metadata.capabilities.batch) return super.cancelBatch(batchId, providerOptions);
    return this.execute(async () => {
      const response = await this.client.messages.batches.cancel(batchId, providerOptions);
      return normalizeAnthropicBatch(response, this.providerName);
    });
  }

  override listBatches(params: ListBatchesParams = {}): Promise<Batch[]> {
    if (!this.metadata.capabilities.batch) return super.listBatches(params);
    return this.execute(async () => {
      const page = await this.client.messages.batches.list(
        compactObject({
          after_id: params.after,
          limit: params.limit,
          ...params.providerOptions,
        }),
      );
      return page.data.map((batch) => normalizeAnthropicBatch(batch, this.providerName));
    });
  }

  override retrieveBatchResults(
    batchId: string,
    providerOptions: JsonObject = {},
  ): Promise<BatchResult> {
    if (!this.metadata.capabilities.batch) {
      return super.retrieveBatchResults(batchId, providerOptions);
    }
    return this.execute(async () => {
      const batch = await this.client.messages.batches.retrieve(batchId, providerOptions);
      if (batch.processing_status !== "ended") {
        throw new BatchNotCompleteError(
          batchId,
          normalizeAnthropicBatch(batch, this.providerName).status,
          this.providerName,
        );
      }
      const response = await this.client.messages.batches.results(batchId, providerOptions);
      const results: BatchResult["results"] = [];
      for await (const entry of response) {
        if (entry.result.type === "succeeded") {
          try {
            results.push({
              customId: entry.custom_id,
              result: this.normalizeCompletion(entry.result.message),
            });
          } catch (error) {
            if (!(error instanceof ProviderError)) throw error;
            results.push({
              customId: entry.custom_id,
              error: { code: error.code ?? "unknown", message: error.message },
            });
          }
          continue;
        }
        if (entry.result.type === "errored") {
          results.push({
            customId: entry.custom_id,
            error: {
              code: entry.result.error.error.type,
              message: entry.result.error.error.message,
            },
          });
          continue;
        }
        results.push({
          customId: entry.custom_id,
          error: {
            code: entry.result.type,
            message: `Request ${entry.result.type}`,
          },
        });
      }
      return { results };
    });
  }

  override listModels(providerOptions: JsonObject = {}): Promise<Model[]> {
    if (!this.metadata.capabilities.listModels) return super.listModels(providerOptions);
    return this.execute(async () => {
      const page = await this.client.models.list(providerOptions);
      const models: Model[] = [];
      for await (const model of page) {
        models.push({
          created: Math.floor(Date.parse(model.created_at) / 1_000),
          id: model.id,
          object: "model",
          ownedBy: "anthropic",
          raw: model,
        });
      }
      return models;
    });
  }

  override uploadFile(params: UploadFileParams): Promise<FileMetadata> {
    if (!this.metadata.fileOperations.includes("upload")) return super.uploadFile(params);
    return this.execute(() => uploadAnthropicFile(this.client, params, this.providerName));
  }

  override listFiles(params: ListFilesParams = {}): Promise<FilePage> {
    if (!this.metadata.fileOperations.includes("list")) return super.listFiles(params);
    return this.execute(() => listAnthropicFiles(this.client, params, this.providerName));
  }

  override retrieveFile(params: FileResourceParams): Promise<FileMetadata> {
    if (!this.metadata.fileOperations.includes("retrieve")) return super.retrieveFile(params);
    return this.execute(() => retrieveAnthropicFile(this.client, params, this.providerName), {
      fileOperation: true,
    });
  }

  override deleteFile(params: FileResourceParams): Promise<FileDeleted> {
    if (!this.metadata.fileOperations.includes("delete")) return super.deleteFile(params);
    return this.execute(() => deleteAnthropicFile(this.client, params, this.providerName), {
      fileOperation: true,
    });
  }

  override downloadFile(params: DownloadFileParams): Promise<FileDownload> {
    if (!this.metadata.fileOperations.includes("download")) return super.downloadFile(params);
    return this.execute(
      () =>
        downloadAnthropicFile(this.client, params, this.providerName, {
          unifiedExceptions: this.unifiedExceptions,
        }),
      { fileOperation: true },
    );
  }

  private completionRequest(params: CompletionParams) {
    const convertedMessages = convertMessages(params.messages);
    const maxTokens = resolveOutputTokenLimit(params) ?? 8_192;
    const reasoning = reasoningConfiguration(params, this.providerName, maxTokens);
    const structuredOutput = structuredOutputConfiguration(params.responseFormat);
    const outputConfig = {
      ...(parseOptionalJsonObject(structuredOutput.output_config) ?? {}),
      ...(parseOptionalJsonObject(reasoning.output_config) ?? {}),
    };
    let toolChoice = convertToolChoice(params.toolChoice);
    if (params.parallelToolCalls !== undefined && toolChoice?.type !== "none") {
      (toolChoice ??= { type: "auto" }).disable_parallel_tool_use = !params.parallelToolCalls;
    }
    return {
      ...params.providerOptions,
      ...convertedMessages,
      max_tokens: maxTokens,
      model: params.model,
      ...includeWhen(!(Object.keys(outputConfig).length === 0), { output_config: outputConfig }),
      ...includeWhen("thinking" in reasoning, { thinking: reasoning.thinking }),
      stop_sequences: isString(params.stop) ? [params.stop] : params.stop,
      service_tier: params.serviceTier,
      stream: params.stream,
      temperature: params.temperature,
      tool_choice: toolChoice,
      tools: convertTools(params.tools, this.providerName),
      top_p: params.topP,
    };
  }

  private normalizeCompletion<Value>(value: Value): ChatCompletion {
    const response = parseJsonObject(value);
    assertUsableCompletionStopReason(response.stop_reason, this.providerName);
    const contentBlocks = parseJsonObjectArray(response.content);
    const text = contentBlocks
      .filter((block) => block.type === "text")
      .map((block) => stringValue(block.text))
      .join("");
    const reasoning = contentBlocks
      .filter((block) => block.type === "thinking")
      .map((block) => stringValue(block.thinking))
      .join("");
    // SAFETY: The provider contract establishes the asserted representation at this boundary.
    const thinkingSignature = contentBlocks.find(
      (block) => block.type === "thinking" && isString(block.signature),
    )?.signature as string | undefined;
    const reason = finishReason(response.stop_reason);
    const anthropicExtra: JsonObject = {};
    if (thinkingSignature !== undefined) anthropicExtra.signature = thinkingSignature;
    const providerBlocks = contentBlocks.filter(
      (block) =>
        !["text", "tool_use", "thinking", "redacted_thinking"].includes(stringValue(block.type)),
    );
    if (providerBlocks.length > 0) anthropicExtra.content_blocks = providerBlocks;
    const stopDetails = refusalStopDetails(response);
    if (stopDetails !== undefined) anthropicExtra.stop_details = stopDetails;
    const toolCalls = contentBlocks.flatMap((block): ToolCall[] =>
      block.type === "tool_use"
        ? [
            {
              function: {
                arguments: JSON.stringify(block.input),
                name: stringValue(block.name),
              },
              id: stringValue(block.id),
              type: "function",
            },
          ]
        : [],
    );
    const usage = parseJsonObject(response.usage);
    const serviceTier = isString(usage.service_tier) ? usage.service_tier : undefined;
    return {
      choices: [
        {
          finishReason: reason,
          index: 0,
          message: {
            content: text.length === 0 ? null : text,
            role: "assistant",
            ...includeWhen(reason === "content_filter", {
              refusal: ANTHROPIC_CONTENT_FILTER_REFUSAL,
            }),
            ...includeWhen(!(reasoning.length === 0), { reasoning }),
            ...includeWhen(!(Object.keys(anthropicExtra).length === 0), {
              extraContent: { anthropic: anthropicExtra },
            }),
            ...includeWhen(!(toolCalls.length === 0), { toolCalls }),
          },
        },
      ],
      created: unixTimestamp(),
      id: stringValue(response.id),
      model: stringValue(response.model),
      object: "chat.completion",
      provider: this.providerName,
      raw: value,
      usage: anthropicUsage(usage),
      ...includeWhen(serviceTier !== undefined, { serviceTier }),
    };
  }

  private async *normalizeStream(
    stream: AsyncIterable<JsonObject>,
    requestedModel: string,
  ): AsyncIterable<ChatCompletionChunk> {
    let id = "anthropic-stream";
    let model = requestedModel;
    let created = unixTimestamp();
    let inputTokens = 0;
    let pendingUsage: CompletionUsage | undefined;
    let inferenceGeo: string | undefined;
    let serviceTier: string | undefined;
    let serverToolUse: JsonValue | undefined;
    const openBlocks = new Map<
      number,
      { type: string; providerBlock?: JsonObject; partial: string[] }
    >();

    for await (const event of iterateClosing(stream)) {
      if (event.type === "message_start") {
        const message = parseJsonObject(event.message);
        const messageUsage = parseJsonObject(message.usage ?? {});
        id = stringValue(message.id, id);
        model = stringValue(message.model, model);
        created = unixTimestamp();
        inputTokens = Number(messageUsage.input_tokens ?? 0);
        serverToolUse = messageUsage.server_tool_use;
        inferenceGeo = isString(messageUsage.inference_geo)
          ? messageUsage.inference_geo
          : undefined;
        serviceTier = isString(messageUsage.service_tier) ? messageUsage.service_tier : undefined;
        yield this.chunk(id, model, created, { role: "assistant" }, null, event);
        continue;
      }
      if (event.type === "content_block_start") {
        const block = parseJsonObject(event.content_block);
        const type = stringValue(block.type);
        const state = {
          type,
          partial: [],
          ...includeWhen(!["text", "tool_use", "thinking", "redacted_thinking"].includes(type), {
            providerBlock: structuredClone(block),
          }),
        };
        openBlocks.set(Number(event.index), state);
        if (block.type === "text" && isString(block.text) && block.text.length > 0) {
          yield this.chunk(id, model, created, { content: block.text }, null, event);
        } else if (
          block.type === "thinking" &&
          isString(block.thinking) &&
          block.thinking.length > 0
        ) {
          yield this.chunk(id, model, created, { reasoning: block.thinking }, null, event);
        } else if (block.type === "tool_use") {
          yield this.chunk(
            id,
            model,
            created,
            {
              toolCalls: [
                {
                  function: { arguments: "", name: stringValue(block.name) },
                  id: stringValue(block.id),
                  index: Number(event.index),
                  type: "function",
                },
              ],
            },
            null,
            event,
          );
        }
        continue;
      }
      if (event.type === "content_block_delta") {
        const delta = parseJsonObject(event.delta);
        const open = openBlocks.get(Number(event.index));
        if (open?.providerBlock !== undefined) {
          if (delta.type === "input_json_delta" && isString(delta.partial_json))
            open.partial.push(delta.partial_json);
          continue;
        }
        if (delta.type === "text_delta") {
          yield this.chunk(id, model, created, { content: stringValue(delta.text) }, null, event);
        } else if (delta.type === "thinking_delta") {
          yield this.chunk(
            id,
            model,
            created,
            { reasoning: stringValue(delta.thinking) },
            null,
            event,
          );
        } else if (delta.type === "input_json_delta" && open?.type === "tool_use") {
          yield this.chunk(
            id,
            model,
            created,
            {
              toolCalls: [
                {
                  function: { arguments: stringValue(delta.partial_json) },
                  index: Number(event.index),
                },
              ],
            },
            null,
            event,
          );
        } else if (delta.type === "signature_delta") {
          yield this.chunk(
            id,
            model,
            created,
            {
              extraContent: {
                anthropic: { signature: stringValue(delta.signature) },
              },
            },
            null,
            event,
          );
        }
        continue;
      }
      if (event.type === "content_block_stop") {
        const index = Number(event.index);
        const open = openBlocks.get(index);
        openBlocks.delete(index);
        if (open?.providerBlock !== undefined) {
          if (open.partial.length > 0) {
            try {
              open.providerBlock.input = parseJsonValue(JSON.parse(open.partial.join("")));
            } catch {
              /* Preserve the provider start input if fragments were not JSON. */
            }
          }
          yield this.chunk(
            id,
            model,
            created,
            { extraContent: { anthropic: { content_blocks: [open.providerBlock] } } },
            null,
            event,
          );
        }
        continue;
      }
      if (event.type === "message_delta") {
        const eventUsage = parseJsonObject(event.usage ?? {});
        const eventDelta = parseJsonObject(event.delta ?? {});
        assertUsableCompletionStopReason(eventDelta.stop_reason, this.providerName);
        const reason = finishReason(eventDelta.stop_reason, null);
        const stopDetails = refusalStopDetails(eventDelta);
        const delta: ChatCompletionChunk["choices"][number]["delta"] = {};
        if (reason === "content_filter") {
          delta.refusal = ANTHROPIC_CONTENT_FILTER_REFUSAL;
        }
        if (stopDetails !== undefined) {
          delta.extraContent = { anthropic: { stop_details: stopDetails } };
        }
        pendingUsage = anthropicUsage({
          cache_creation_input_tokens: eventUsage.cache_creation_input_tokens,
          cache_read_input_tokens: eventUsage.cache_read_input_tokens,
          input_tokens: isNumber(eventUsage.input_tokens) ? eventUsage.input_tokens : inputTokens,
          output_tokens: eventUsage.output_tokens,
          server_tool_use: eventUsage.server_tool_use ?? serverToolUse,
        });
        yield this.chunk(id, model, created, delta, reason, event);
        continue;
      }
      if (event.type === "message_stop") {
        const message = parseOptionalJsonObject(event.message);
        let usage =
          message?.usage === undefined
            ? pendingUsage
            : anthropicUsage(parseJsonObject(message.usage));
        if (
          usage !== undefined &&
          usage.serverToolUse === undefined &&
          pendingUsage?.serverToolUse !== undefined
        )
          usage = { ...usage, serverToolUse: pendingUsage.serverToolUse };
        if (usage !== undefined && inferenceGeo !== undefined && usage.inferenceGeo === undefined) {
          usage = { ...usage, inferenceGeo };
        }
        yield {
          choices: [],
          created,
          id,
          model,
          object: "chat.completion.chunk",
          provider: this.providerName,
          raw: event,
          ...includeWhen(serviceTier !== undefined, { serviceTier }),
          ...includeWhen(!(usage === undefined), { usage }),
        };
      }
    }
  }

  private chunk(
    id: string,
    model: string,
    created: number,
    delta: ChatCompletionChunk["choices"][number]["delta"],
    reason: FinishReason,
    raw: JsonValue | undefined,
  ): ChatCompletionChunk {
    return {
      choices: [{ delta, finishReason: reason, index: 0 }],
      created,
      id,
      model,
      object: "chat.completion.chunk",
      provider: this.providerName,
      raw,
    };
  }
}
