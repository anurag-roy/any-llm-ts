import { randomUUID } from "node:crypto";
import { includeWhen } from "../utils.js";
import { parseJsonObject } from "../utils.js";
import type { JsonObject } from "../types.js";
import { isBoolean, isFunction, isJsonObject, isNumber, isObject, isString } from "../utils.js";
import { InferenceClient } from "@huggingface/inference";
import OpenAI from "openai";
import type { ClientOptions } from "openai";

import { contextWindowFromListing, listedModel } from "../model.js";
import { MissingApiKeyError, UnsupportedParameterError } from "../errors.js";
import type {
  ChatCompletion,
  ChatCompletionChunk,
  CompletionParams,
  Model,
  ProviderOptions,
} from "../types.js";
import { getEnvironmentVariable, mapAsyncIterable } from "../utils.js";
import { requireFinishedChoices } from "../streaming.js";
import { OpenAIProvider } from "./openai.js";

type Fetch = (input: string | URL | Request, init?: RequestInit) => Promise<Response>;

export const HUGGINGFACE_OPENRESPONSES_URL = "https://evalstate-openresponses.hf.space/v1";
export const HUGGINGFACE_MODELS_ROUTER_URL = "https://router.huggingface.co/v1";
const HF_BILL_TO_HEADER = "X-HF-Bill-To";

export type HuggingFaceInferenceClientLike = Pick<
  InferenceClient,
  "chatCompletion" | "chatCompletionStream"
>;

export interface HuggingFaceProviderClients {
  inference?: HuggingFaceInferenceClientLike;
  models?: OpenAI;
  responses?: OpenAI;
}

export interface HuggingFaceSdkOptions {
  inference: {
    billTo?: string;
    endpointUrl?: string;
    fetch: Fetch;
  };
  models: {
    apiKey: string;
    baseURL: string;
    fetch: Fetch;
  };
  responses: {
    apiKey: string;
    baseURL: string;
    defaultHeaders?: JsonObject;
    fetch: Fetch;
  };
}

function huggingFaceBillTo(clientOptions: ProviderOptions["clientOptions"]): string | undefined {
  if (!isObject(clientOptions) || !("billTo" in clientOptions)) return undefined;
  return isString(clientOptions.billTo) && clientOptions.billTo.length > 0
    ? clientOptions.billTo
    : undefined;
}

/** Split Hugging Face constructor options so `billTo` reaches both SDK clients. */
export function huggingfaceSdkOptions(options: ProviderOptions): HuggingFaceSdkOptions {
  const apiKey = options.apiKey ?? getEnvironmentVariable("HF_TOKEN");
  if (apiKey === undefined) throw new MissingApiKeyError("huggingface", "HF_TOKEN");
  const apiBase = options.apiBase ?? getEnvironmentVariable("HUGGINGFACE_API_BASE");
  const nested = options.clientOptions;
  const configuredFetch =
    isObject(nested) && "fetch" in nested && isFunction(nested.fetch) ? nested.fetch : undefined;
  // SAFETY: isFunction verifies callability; Fetch supplies the transport's parameter contract.
  const fetchImplementation = configuredFetch ? (configuredFetch as Fetch) : globalThis.fetch;
  const openAIOptions = isObject(nested) && "openAI" in nested ? nested.openAI : undefined;
  const huggingFaceOptions =
    isObject(nested) && "huggingFace" in nested ? nested.huggingFace : undefined;
  const openAIClientOptions = isJsonObject(openAIOptions) ? openAIOptions : {};
  const huggingFaceClientOptions = isJsonObject(huggingFaceOptions) ? huggingFaceOptions : {};
  const billTo = huggingFaceBillTo(nested);
  const existingHeaders = isJsonObject(openAIClientOptions.defaultHeaders)
    ? parseJsonObject(openAIClientOptions.defaultHeaders)
    : {};
  return {
    // SAFETY: Nested Hugging Face clientOptions are JSON constructor fields plus fetch and billTo.
    inference: {
      ...includeWhen(!(apiBase === undefined), { endpointUrl: apiBase }),
      fetch: fetchImplementation,
      ...huggingFaceClientOptions,
      ...includeWhen(billTo !== undefined, { billTo }),
    },
    // SAFETY: Nested OpenAI clientOptions are JSON constructor fields plus fetch.
    models: {
      ...openAIClientOptions,
      apiKey,
      baseURL: HUGGINGFACE_MODELS_ROUTER_URL,
      fetch: fetchImplementation,
    },
    // SAFETY: Nested OpenAI clientOptions are JSON constructor fields plus fetch and billing headers.
    responses: {
      ...openAIClientOptions,
      apiKey,
      baseURL: HUGGINGFACE_OPENRESPONSES_URL,
      fetch: fetchImplementation,
      ...includeWhen(billTo !== undefined, {
        defaultHeaders: Object.assign({}, existingHeaders, { [HF_BILL_TO_HEADER]: billTo }),
      }),
    },
  };
}

function normalizeEmptyToolArguments<Value>(value: Value): void {
  const response = parseJsonObject(value);
  if (!Array.isArray(response.choices)) return;
  for (const choice of response.choices) {
    if (!isObject(choice)) continue;
    const message = parseJsonObject(choice).message;
    if (!isObject(message)) continue;
    const toolCalls = parseJsonObject(message).tool_calls;
    if (!Array.isArray(toolCalls)) continue;
    for (const toolCall of toolCalls) {
      if (!isObject(toolCall)) continue;
      const fn = parseJsonObject(toolCall).function;
      if (isObject(fn) && parseJsonObject(fn).arguments === null) {
        parseJsonObject(fn).arguments = "{}";
      }
    }
  }
}

function hubQueryValue<Value>(value: Value): string | undefined {
  if (isString(value) || isNumber(value) || isBoolean(value)) return String(value);
  return undefined;
}

function hubModelsUrl(options: JsonObject): string {
  const url = new URL("https://huggingface.co/api/models");
  const inference =
    options.inference !== undefined
      ? options.inference
      : options.inference_provider === undefined
        ? "warm"
        : undefined;
  const inferenceValue = hubQueryValue(inference);
  if (inferenceValue !== undefined) url.searchParams.set("inference", inferenceValue);
  const limit = hubQueryValue(options.limit ?? 20);
  if (limit !== undefined) url.searchParams.set("limit", limit);
  for (const [key, value] of Object.entries(options)) {
    if (key === "inference" || key === "limit") continue;
    const serialized = hubQueryValue(value);
    if (serialized !== undefined) url.searchParams.set(key, serialized);
  }
  return url.toString();
}

export class HuggingFaceProvider extends OpenAIProvider {
  private readonly apiKey: string;
  private readonly fetch: Fetch;
  private readonly inference: HuggingFaceInferenceClientLike;
  private readonly modelsClient: OpenAI;

  constructor(options: ProviderOptions = {}, clients: HuggingFaceProviderClients = {}) {
    const sdk = huggingfaceSdkOptions(options);
    // SAFETY: huggingfaceSdkOptions returns OpenAI constructor fields for the OpenResponses client.
    const responsesClient = clients.responses ?? new OpenAI(sdk.responses as ClientOptions);
    super(
      {
        capabilities: {
          audioSpeech: false,
          audioTranscription: false,
          batch: false,
          completion: true,
          embedding: false,
          imageGeneration: false,
          listModels: true,
          messages: true,
          moderation: false,
          pdfInput: false,
          reasoning: false,
          rerank: false,
          responses: true,
          streaming: true,
          vision: false,
        },
        documentationUrl: "https://huggingface.co/docs/huggingface.js/inference/README",
        envApiBase: "HUGGINGFACE_API_BASE",
        envApiKey: "HF_TOKEN",
        gatewayControls: false,
        name: "huggingface",
      },
      { ...options, apiKey: sdk.responses.apiKey },
      responsesClient,
    );
    this.apiKey = sdk.responses.apiKey;
    this.fetch = sdk.responses.fetch;
    this.inference =
      clients.inference ??
      // SAFETY: huggingfaceSdkOptions returns InferenceClient constructor fields, including billTo.
      new InferenceClient(sdk.responses.apiKey, sdk.inference);
    this.modelsClient = clients.models ?? new OpenAI(sdk.models);
  }

  override completion(
    params: CompletionParams,
  ): Promise<AsyncIterable<ChatCompletionChunk> | ChatCompletion> {
    if (params.timeout !== undefined) {
      return Promise.reject(new UnsupportedParameterError("timeout", "huggingface"));
    }
    const request = this.completionRequest(params);
    delete request.parallel_tool_calls;
    if (isString(request.stop)) request.stop = [request.stop];
    if (request.reasoning_effort === "none") {
      delete request.reasoning_effort;
    }
    if ("max_completion_tokens" in request) {
      Object.assign(request, { max_tokens: request.max_completion_tokens });
      delete request.max_completion_tokens;
    }
    if (params.stream === true) {
      // SAFETY: completionRequest produces the Hugging Face chat request fields for this endpoint.
      const stream = this.inference.chatCompletionStream(request as never);
      let streamId: string | undefined;
      return Promise.resolve(
        this.protectStream(
          requireFinishedChoices(
            mapAsyncIterable(stream, (chunk) => {
              const normalized = this.normalizeChunk(
                parseJsonObject(chunk, "Hugging Face completion chunk"),
              );
              streamId ??= normalized.id.length > 0 ? normalized.id : `chatcmpl-${randomUUID()}`;
              return { ...normalized, id: streamId };
            }),
            this.metadata.name,
          ),
        ),
      );
    }
    return this.execute(async () => {
      // SAFETY: completionRequest produces the Hugging Face chat request fields for this endpoint.
      const response = await this.inference.chatCompletion(request as never);
      normalizeEmptyToolArguments(response);
      return this.normalizeCompletion(
        parseJsonObject(response, "Hugging Face completion response"),
      );
    });
  }

  override listModels(providerOptions: JsonObject = {}): Promise<Model[]> {
    if (Object.keys(providerOptions).length === 0) {
      return this.execute(async () => {
        const page = await this.modelsClient.models.list();
        const models: Model[] = [];
        for await (const model of page) {
          const listed = listedModel(model, { ownedBy: "huggingface" });
          if (listed !== undefined) models.push(listed);
        }
        return models;
      });
    }
    return this.execute(async () => {
      const response = await this.fetch(hubModelsUrl(providerOptions), {
        headers: { Authorization: `Bearer ${this.apiKey}` },
      });
      if (!response.ok) {
        const body = parseJsonObject(await response.json().catch(() => ({})));
        throw Object.assign(new Error(isString(body.error) ? body.error : response.statusText), {
          headers: response.headers,
          status: response.status,
        });
      }
      // SAFETY: The provider contract establishes the asserted representation at this boundary.
      const payload = (await response.json()) as unknown;
      if (!Array.isArray(payload)) return [];
      return payload.flatMap((item): Model[] => {
        if (!isObject(item)) return [];
        const record = parseJsonObject(item);
        const id = isString(record.id)
          ? record.id
          : isString(record.modelId)
            ? record.modelId
            : undefined;
        if (id === undefined) return [];
        const created = record.createdAt ?? record.created_at;
        const milliseconds = isString(created) ? Date.parse(created) : Number.NaN;
        const contextWindow = contextWindowFromListing(record);
        return [
          {
            created: Number.isNaN(milliseconds) ? 0 : Math.floor(milliseconds / 1_000),
            id,
            object: "model",
            ownedBy: "huggingface",
            raw: item,
            ...includeWhen(contextWindow !== undefined, { contextWindow }),
          },
        ];
      });
    });
  }
}
