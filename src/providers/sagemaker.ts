import { applyEncodingFormat, resolveEncodingFormat } from "../embedding.js";
import { withUsageDetails } from "../usage.js";
import { includeWhen } from "../utils.js";
import type { JsonValue } from "../types.js";
import { parseJsonObject, parseJsonValue } from "../utils.js";
import type { JsonObject } from "../types.js";
import { isNumber, isObject, isString } from "../utils.js";
import {
  InvokeEndpointCommand,
  InvokeEndpointWithResponseStreamCommand,
  SageMakerRuntimeClient,
  type SageMakerRuntimeClientConfig,
} from "@aws-sdk/client-sagemaker-runtime";

import { UnsupportedParameterError } from "../errors.js";
import type {
  ChatCompletion,
  ChatCompletionChunk,
  CompletionParams,
  CompletionUsage,
  EmbeddingParams,
  EmbeddingResponse,
  FinishReason,
  ProviderCapabilities,
  ProviderMetadata,
  ProviderOptions,
  ToolCall,
  ToolCallDelta,
} from "../types.js";
import {
  compactObject,
  getEnvironmentVariable,
  iterateClosing,
  rejectMaxRetries,
  unixTimestamp,
} from "../utils.js";
import { BaseProvider } from "./base.js";
import { completeProviderMetadata } from "../provider-metadata.js";

export type SageMakerRuntimeClientLike = Pick<SageMakerRuntimeClient, "send">;

type SageMakerBody = string | Uint8Array | { transformToString(): Promise<string> };

interface SageMakerPayloadPart {
  PayloadPart?: { Bytes?: Uint8Array };
}

const sagemakerCapabilities: ProviderCapabilities = {
  audioSpeech: false,
  audioTranscription: false,
  batch: false,
  completion: true,
  embedding: true,
  files: false,
  imageEdit: false,
  imageGeneration: false,
  listModels: false,
  messages: true,
  moderation: false,
  pdfInput: true,
  reasoning: false,
  rerank: false,
  responses: false,
  streaming: true,
  videoGeneration: false,
  vision: true,
};

function createSageMakerClient(options: ProviderOptions): SageMakerRuntimeClient {
  const endpoint = options.apiBase ?? getEnvironmentVariable("SAGEMAKER_ENDPOINT_URL");
  // SAFETY: The provider contract establishes the asserted representation at this boundary.
  return new SageMakerRuntimeClient({
    ...(options.clientOptions as SageMakerRuntimeClientConfig),
    ...includeWhen(!(endpoint === undefined), { endpoint }),
  });
}

async function bodyText(body: SageMakerBody | undefined): Promise<string> {
  if (body === undefined) return "";
  if (isString(body)) return body;
  if ("transformToString" in body) return body.transformToString();
  return new TextDecoder().decode(body);
}

function completionRequest(params: CompletionParams) {
  return compactObject({
    ...params.providerOptions,
    max_tokens: params.maxCompletionTokens ?? params.maxTokens,
    messages: params.messages,
    stop: isString(params.stop) ? [params.stop] : params.stop,
    ...includeWhen(params.stream === true, { stream: true, stream_options: params.streamOptions }),
    temperature: params.temperature,
    tool_choice: params.toolChoice,
    tools: params.tools,
    top_p: params.topP,
  });
}

function objectValue(value: JsonValue | undefined) {
  return isObject(value) ? parseJsonObject(value) : {};
}

function textValue(value: JsonValue | undefined): string | null {
  if (value === null || value === undefined) return null;
  if (isString(value)) return value;
  return JSON.stringify(value);
}

function toolCalls(value: JsonValue | undefined): ToolCall[] | undefined {
  if (!Array.isArray(value)) return undefined;
  const converted = value.flatMap((item, index): ToolCall[] => {
    const call = objectValue(item);
    const fn = objectValue(call.function);
    if (!isString(fn.name)) return [];
    return [
      {
        function: {
          arguments: isString(fn.arguments) ? fn.arguments : JSON.stringify(fn.arguments ?? {}),
          name: fn.name,
        },
        id: isString(call.id) ? call.id : `call_${unixTimestamp()}_${index}`,
        type: "function",
      },
    ];
  });
  return converted.length === 0 ? undefined : converted;
}

function finishReason(value: JsonValue | undefined): FinishReason {
  if (
    value === "content_filter" ||
    value === "function_call" ||
    value === "length" ||
    value === "stop" ||
    value === "tool_calls"
  ) {
    return value;
  }
  return value === null ? null : "stop";
}

function usage(value: JsonValue | undefined): CompletionUsage | undefined {
  const raw = objectValue(value);
  if (Object.keys(raw).length === 0) return undefined;
  const completionTokens = Number(raw.completion_tokens ?? 0);
  const promptTokens = Number(raw.prompt_tokens ?? 0);
  return withUsageDetails(
    {
      completionTokens,
      promptTokens,
      totalTokens: Number(raw.total_tokens ?? completionTokens + promptTokens),
    },
    raw,
  );
}

function normalizeCompletion(value: JsonValue | undefined, model: string): ChatCompletion {
  const response = objectValue(value);
  let choices: ChatCompletion["choices"];
  if (Array.isArray(response.choices)) {
    choices = response.choices.map((item, index) => {
      const choice = objectValue(item);
      const message = objectValue(choice.message);
      const calls = toolCalls(message.tool_calls);
      return {
        finishReason: finishReason(choice.finish_reason),
        index: Number(choice.index ?? index),
        message: {
          content: textValue(message.content),
          role: "assistant" as const,
          ...includeWhen(!(calls === undefined), { toolCalls: calls }),
        },
      };
    });
  } else {
    let content = response.generated_text;
    if (content === undefined && response.outputs !== undefined) {
      content = Array.isArray(response.outputs) ? response.outputs[0] : response.outputs;
    }
    if (content === undefined) content = response.content;
    if (content === undefined) content = response;
    choices = [
      {
        finishReason: "stop",
        index: 0,
        message: { content: textValue(content), role: "assistant" },
      },
    ];
  }

  const responseUsage = usage(response.usage);
  return {
    choices,
    created: Number(response.created ?? unixTimestamp()),
    id: isString(response.id) ? response.id : `chatcmpl-${unixTimestamp()}`,
    model,
    object: "chat.completion",
    provider: "sagemaker",
    raw: value,
    ...includeWhen(!(responseUsage === undefined), { usage: responseUsage }),
  };
}

function normalizeChunk(value: JsonObject, model: string): ChatCompletionChunk {
  let content: string | null | undefined;
  let reason: FinishReason = null;
  let calls: ToolCallDelta[] | undefined;
  const token = objectValue(value.token);
  if (isString(token.text)) content = token.text;
  else if (value.outputs !== undefined) {
    const output = Array.isArray(value.outputs) ? value.outputs[0] : value.outputs;
    const outputObject = objectValue(output);
    content = textValue(outputObject.text);
  } else if (isString(value.generated_text)) {
    content = value.generated_text;
  } else if (Array.isArray(value.choices) && value.choices.length > 0) {
    const choice = objectValue(value.choices[0]);
    const delta = objectValue(choice.delta);
    content = textValue(delta.content);
    reason = choice.finish_reason === undefined ? null : finishReason(choice.finish_reason);
    if (Array.isArray(delta.tool_calls)) {
      calls = delta.tool_calls.map((entry, index) => {
        const call = objectValue(entry);
        const fn = objectValue(call.function);
        const functionDelta: NonNullable<ToolCallDelta["function"]> = {};
        const normalized: ToolCallDelta = {
          function: functionDelta,
          index: isNumber(call.index) ? call.index : index,
        };
        if (isString(fn.arguments)) functionDelta.arguments = fn.arguments;
        if (isString(fn.name)) functionDelta.name = fn.name;
        if (isString(call.id)) normalized.id = call.id;
        if (call.type === "function" || call.function !== undefined) normalized.type = "function";
        return normalized;
      });
    }
  }
  if (value.is_finished === true && reason === null) reason = "stop";

  return {
    choices:
      Array.isArray(value.choices) && value.choices.length === 0
        ? []
        : [
            {
              delta: {
                content: content ?? null,
                role: "assistant",
                ...includeWhen(calls !== undefined, { toolCalls: calls }),
              },
              finishReason: reason,
              index: 0,
            },
          ],
    created: isNumber(value.created) ? value.created : unixTimestamp(),
    id: isString(value.id) ? value.id : `chatcmpl-${unixTimestamp()}`,
    model,
    object: "chat.completion.chunk",
    provider: "sagemaker",
    raw: value,
    ...includeWhen(usage(value.usage) !== undefined, { usage: usage(value.usage) }),
  };
}

async function* normalizeStream(
  body: AsyncIterable<SageMakerPayloadPart>,
  model: string,
): AsyncIterable<ChatCompletionChunk> {
  const decoder = new TextDecoder();
  const maxBytes = 1024 * 1024;
  let pending = "";
  function* consume(): Iterable<JsonObject> {
    for (;;) {
      pending = pending.trimStart();
      if (pending.length === 0 || "data:".startsWith(pending)) return;
      if (pending.startsWith("data:")) pending = pending.slice(5).trimStart();
      if (pending.length === 0) return;
      if (!pending.startsWith("{")) {
        const newline = pending.indexOf("\n");
        pending = newline < 0 ? "" : pending.slice(newline + 1);
        continue;
      }
      let depth = 0,
        quoted = false,
        escaped = false,
        end = -1;
      for (let index = 0; index < pending.length; index++) {
        const char = pending[index];
        if (quoted) {
          if (escaped) escaped = false;
          else if (char === "\\") escaped = true;
          else if (char === '"') quoted = false;
        } else if (char === '"') quoted = true;
        else if (char === "{") depth++;
        else if (char === "}" && --depth === 0) {
          end = index + 1;
          break;
        }
      }
      const record = end < 0 ? pending : pending.slice(0, end);
      if (Buffer.byteLength(record) > maxBytes)
        throw new TypeError("SageMaker stream message exceeds 1048576 bytes");
      if (end < 0) return;
      pending = pending.slice(end);
      try {
        const value: unknown = JSON.parse(record);
        if (isObject(value) && !Array.isArray(value)) yield parseJsonObject(value);
      } catch {
        // Ignore malformed standalone records from custom inference containers.
      }
    }
  }
  for await (const event of iterateClosing(body)) {
    const bytes = event.PayloadPart?.Bytes;
    if (bytes === undefined) continue;
    pending += decoder.decode(bytes, { stream: true });
    for (const value of consume()) yield normalizeChunk(value, model);
  }
  pending += decoder.decode();
  for (const value of consume()) yield normalizeChunk(value, model);
}

/** Experimental adapter for arbitrary AWS SageMaker inference endpoints. */
export class SageMakerProvider extends BaseProvider {
  readonly metadata: ProviderMetadata;
  private readonly client: SageMakerRuntimeClientLike;

  constructor(options: ProviderOptions = {}, client?: SageMakerRuntimeClientLike) {
    if (options.maxRetries !== undefined) rejectMaxRetries("sagemaker");
    super(options);
    const apiBase = options.apiBase ?? getEnvironmentVariable("SAGEMAKER_ENDPOINT_URL");
    const resolved = client ?? createSageMakerClient(options);
    this.client = resolved;
    if (client === undefined && resolved instanceof SageMakerRuntimeClient)
      this.ownResource(resolved, () => {
        resolved.destroy();
      });
    this.metadata = completeProviderMetadata({
      capabilities: { ...sagemakerCapabilities },
      documentationUrl: "https://aws.amazon.com/sagemaker/",
      envApiBase: "SAGEMAKER_ENDPOINT_URL",
      envApiKey: "AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY",
      name: "sagemaker",
      requiresApiKey: false,
      supportsCompletionResponseFormat: false,
      ...includeWhen(!(apiBase === undefined), { apiBase }),
    });
  }

  override async completion(
    params: CompletionParams,
  ): Promise<AsyncIterable<ChatCompletionChunk> | ChatCompletion> {
    if (params.timeout !== undefined) {
      throw new UnsupportedParameterError("timeout", "sagemaker");
    }
    if (params.responseFormat !== undefined) {
      throw new UnsupportedParameterError("responseFormat", "sagemaker");
    }
    const body = new TextEncoder().encode(JSON.stringify(completionRequest(params)));
    if (params.stream === true) {
      // SAFETY: The provider contract establishes the asserted representation at this boundary.
      const output = (await this.execute(() =>
        this.client.send(
          new InvokeEndpointWithResponseStreamCommand({
            Body: body,
            ContentType: "application/json",
            EndpointName: params.model,
          }),
        ),
      )) as { Body?: AsyncIterable<SageMakerPayloadPart> };
      if (output.Body === undefined) {
        throw new TypeError("SageMaker streaming response did not include a body.");
      }
      return this.protectStream(normalizeStream(output.Body, params.model));
    }

    return this.execute(async () => {
      // SAFETY: The provider contract establishes the asserted representation at this boundary.
      const output = (await this.client.send(
        new InvokeEndpointCommand({
          Body: body,
          ContentType: "application/json",
          EndpointName: params.model,
        }),
      )) as { Body?: SageMakerBody };
      const value = parseJsonValue(
        JSON.parse(await bodyText(output.Body)),
        "SageMaker completion response",
      );
      return normalizeCompletion(value, params.model);
    });
  }

  override embedding(params: EmbeddingParams): Promise<EmbeddingResponse> {
    const inputs = isString(params.input)
      ? [params.input]
      : Array.isArray(params.input) && params.input.every((value) => isString(value))
        ? params.input
        : undefined;
    if (inputs === undefined) {
      return Promise.reject(
        new TypeError("SageMaker embeddings require a string or an array of strings."),
      );
    }

    return this.execute(async () => {
      const { encodingFormat, providerOptions } = resolveEncodingFormat(
        params.encodingFormat,
        params.providerOptions,
        "sagemaker",
      );
      const data: EmbeddingResponse["data"] = [];
      let totalTokens = 0;
      for (const [index, input] of inputs.entries()) {
        const request = compactObject({
          dimensions: params.dimensions,
          inputs: input,
          ...providerOptions,
        });
        // SAFETY: The provider contract establishes the asserted representation at this boundary.
        const output = (await this.client.send(
          new InvokeEndpointCommand({
            Body: new TextEncoder().encode(JSON.stringify(request)),
            ContentType: "application/json",
            EndpointName: params.model,
          }),
        )) as { Body?: SageMakerBody };
        const raw = parseJsonValue(
          JSON.parse(await bodyText(output.Body)),
          "SageMaker embedding response",
        );
        const response = Array.isArray(raw) ? {} : objectValue(raw);
        const rawEmbedding = response.embeddings ?? response.embedding ?? raw;
        const embedding =
          Array.isArray(rawEmbedding) && Array.isArray(rawEmbedding[0])
            ? rawEmbedding[0]
            : rawEmbedding;
        if (!Array.isArray(embedding) || !embedding.every((item) => isNumber(item))) {
          throw new TypeError(`SageMaker embedding ${index} did not contain a numeric vector.`);
        }
        data.push({ embedding, index, object: "embedding" });
        const rawUsage = objectValue(response.usage);
        totalTokens += Number(
          rawUsage.prompt_tokens ?? input.trim().split(/\s+/u).filter(Boolean).length,
        );
      }
      return applyEncodingFormat(
        {
          data,
          model: params.model,
          object: "list",
          provider: "sagemaker",
          usage: { promptTokens: totalTokens, totalTokens },
        },
        encodingFormat,
      );
    });
  }
}
