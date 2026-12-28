import { isJsonObject } from "../utils.js";
import { includeWhen } from "../utils.js";
import { parseJsonObject, parseOptionalJsonObject } from "../utils.js";
import type { JsonObject } from "../types.js";
import { isNumber, isObject, isString } from "../utils.js";
import { readFile } from "node:fs/promises";
import { basename } from "node:path";

import { Mistral } from "@mistralai/mistralai";
import type { BatchJob } from "@mistralai/mistralai/models/components";

import {
  BatchNotCompleteError,
  InvalidRequestError,
  MissingApiKeyError,
  UnsupportedParameterError,
} from "../errors.js";
import type {
  Batch,
  BatchResult,
  BatchStatus,
  ChatMessage,
  CompletionParams,
  CompletionOperationOptions,
  ChatCompletion,
  ChatCompletionChunk,
  CreateBatchParams,
  ListBatchesParams,
  ProviderOptions,
  SpeechParams,
} from "../types.js";
import { getEnvironmentVariable, timeoutMilliseconds } from "../utils.js";
import { OpenAIProvider } from "./openai.js";

function batchStatus(value: BatchJob["status"]): BatchStatus {
  if (value === "SUCCESS") return "completed";
  if (value === "FAILED") return "failed";
  if (value === "TIMEOUT_EXCEEDED") return "expired";
  if (value === "CANCELLATION_REQUESTED") return "cancelling";
  if (value === "CANCELLED") return "cancelled";
  if (value === "QUEUED") return "validating";
  return "in_progress";
}

function normalizeBatch(job: BatchJob): Batch {
  return {
    completionWindow: "24h",
    createdAt: job.createdAt,
    endpoint: job.endpoint,
    id: job.id,
    object: "batch",
    provider: "mistral",
    status: batchStatus(job.status),
    raw: job,
    ...includeWhen(!(job.completedAt === undefined || job.completedAt === null), {
      completedAt: job.completedAt ?? undefined,
    }),
    ...includeWhen(!(job.errorFile === undefined), { errorFileId: job.errorFile }),
    ...includeWhen(!(job.errors.length === 0), { errors: job.errors }),
    ...includeWhen(!(job.inputFiles[0] === undefined), { inputFileId: job.inputFiles[0] }),
    ...includeWhen(!(job.metadata === undefined || job.metadata === null), {
      metadata: Object.fromEntries(
        Object.entries(job.metadata ?? {}).map(([key, value]) => [key, String(value)]),
      ),
    }),
    ...includeWhen(!(job.model === undefined || job.model === null), {
      model: job.model ?? undefined,
    }),
    ...includeWhen(!(job.outputFile === undefined || job.outputFile === null), {
      outputFileId: job.outputFile ?? undefined,
    }),
    ...includeWhen(!(job.startedAt === undefined || job.startedAt === null), {
      inProgressAt: job.startedAt ?? undefined,
    }),
    requestCounts: {
      completed: job.completedRequests,
      failed: job.failedRequests,
      total: job.totalRequests,
    },
  };
}

function completionWindowHours(value: string | undefined): number {
  const window = value?.trim().toLowerCase() ?? "24h";
  const match = /^(\d+)h$/u.exec(window);
  if (match?.[1] === undefined) {
    throw new TypeError(
      `Invalid completionWindow "${value ?? ""}". Expected a positive number of hours such as "24h".`,
    );
  }
  const hours = Number(match[1]);
  if (hours <= 0) throw new TypeError("completionWindow must be positive.");
  return hours;
}

function modelInBatchFile(content: string): string | undefined {
  if (content.trim().length === 0) throw new TypeError("The batch input file cannot be empty.");
  const models = new Set<string>();
  for (const line of content.split("\n")) {
    if (line.trim().length === 0) continue;
    const entry = parseJsonObject(JSON.parse(line));
    const body = parseOptionalJsonObject(entry.body);
    if (isString(body?.model) && body.model.length > 0) models.add(body.model);
  }
  if (models.size > 1) {
    throw new TypeError(
      `Mistral batches require one model; found: ${[...models].sort().join(", ")}.`,
    );
  }
  return models.values().next().value;
}

const MISTRAL_SPEECH_RESPONSE_FORMATS = new Set(["flac", "mp3", "opus", "pcm", "wav"]);
type MistralSpeechResponseFormat = "flac" | "mp3" | "opus" | "pcm" | "wav";

function mistralSpeechResponseFormat(
  format: SpeechParams["responseFormat"],
): MistralSpeechResponseFormat | UnsupportedParameterError | undefined {
  if (format === undefined) return undefined;
  if (
    format === "flac" ||
    format === "mp3" ||
    format === "opus" ||
    format === "pcm" ||
    format === "wav"
  ) {
    return format;
  }
  return new UnsupportedParameterError(
    "response_format",
    "mistral",
    `Mistral speech returns ${[...MISTRAL_SPEECH_RESPONSE_FORMATS].toSorted().join(", ")}, not ${JSON.stringify(format)}.`,
  );
}

interface MistralSpeechResponse {
  audioData?: string;
  audio_data?: string;
}

function resolveApiKey(options: ProviderOptions): string {
  const apiKey = options.apiKey ?? getEnvironmentVariable("MISTRAL_API_KEY");
  if (apiKey === undefined) throw new MissingApiKeyError("mistral", "MISTRAL_API_KEY");
  return apiKey;
}

function isEmptyAssistantContent(content: ChatMessage["content"]): boolean {
  if (content === null || content === "") return true;
  if (!Array.isArray(content)) return false;
  return content.every((part) => part.type === "text" && !part.text);
}

function isEmptyAssistantMessage(message: ChatMessage): boolean {
  return (
    message.role === "assistant" &&
    isEmptyAssistantContent(message.content) &&
    (message.toolCalls === undefined || message.toolCalls.length === 0) &&
    (message.reasoning === undefined || message.reasoning === null || message.reasoning === "")
  );
}

/** Drop assistant turns that carry nothing. Mistral rejects empty assistant content. */
export function dropEmptyAssistantMessages(messages: ChatMessage[]): ChatMessage[] {
  return messages.filter((message) => !isEmptyAssistantMessage(message));
}

export class MistralProvider extends OpenAIProvider {
  private readonly mistral: Mistral;

  constructor(options: ProviderOptions = {}, client?: Mistral) {
    super(
      {
        apiBase: "https://api.mistral.ai/v1",
        capabilities: {
          audioSpeech: true,
          batch: true,
          embedding: true,
          moderation: true,
          pdfInput: false,
          reasoning: true,
          vision: false,
        },
        documentationUrl: "https://docs.mistral.ai/api/",
        envApiBase: "MISTRAL_API_BASE",
        envApiKey: "MISTRAL_API_KEY",
        name: "mistral",
        quirks: {
          finishReasonMap: { model_length: "length" },
          maxCompletionTokensAsMaxTokens: true,
          trimReasoningAtResponseTag: true,
        },
      },
      options,
    );
    const apiBase = options.apiBase ?? getEnvironmentVariable("MISTRAL_API_BASE");
    const serverURL = apiBase?.replace(/\/v1\/?$/u, "");
    this.mistral =
      client ??
      new Mistral({
        apiKey: resolveApiKey(options),
        ...includeWhen(!(serverURL === undefined), { serverURL }),
      });
  }

  protected override completionRequest(params: CompletionParams) {
    const request = super.completionRequest({
      ...params,
      messages: dropEmptyAssistantMessages(params.messages).map((message) => {
        if (
          message.role !== "assistant" ||
          !isString(message.reasoning) ||
          message.reasoning.length === 0
        )
          return message;
        const { reasoning, ...rest } = message;
        if (Array.isArray(message.content)) return rest;
        const mistral = message.extraContent?.mistral;
        const signature = isJsonObject(mistral) ? mistral.signature : undefined;
        return {
          ...rest,
          content: [
            {
              type: "thinking",
              thinking: [{ type: "text", text: reasoning }],
              ...includeWhen(isString(signature), { signature }),
            },
            ...(isString(message.content) && message.content.length > 0
              ? [{ type: "text", text: message.content }]
              : []),
          ],
        };
      }),
    });
    if (request.seed !== undefined) {
      Object.assign(request, { random_seed: request.seed });
      delete request.seed;
    }
    if (params.reasoningEffort !== undefined && params.reasoningEffort !== "auto") {
      const large = new Set([
        "mistral-large-4",
        "mistral-large-4-0",
        "mistral-large-latest",
        "mistral-large",
      ]);
      const effort = params.reasoningEffort;
      if (large.has(params.model)) {
        request.reasoning_effort =
          effort === "none" || effort === "minimal"
            ? "low"
            : effort === "xhigh" || effort === "max"
              ? "high"
              : effort;
      } else if (effort === "none") delete request.reasoning_effort;
      else request.reasoning_effort = "high";
    }
    if (params.providerOptions?.reasoning_effort !== undefined)
      Object.assign(request, { reasoning_effort: params.providerOptions.reasoning_effort });
    return request;
  }

  override async completion(
    params: CompletionParams,
    operation: CompletionOperationOptions = {},
  ): Promise<AsyncIterable<ChatCompletionChunk> | ChatCompletion> {
    try {
      return await super.completion(params, operation);
    } catch (error) {
      if (
        !(error instanceof InvalidRequestError) ||
        error.statusCode !== 400 ||
        params.temperature === undefined ||
        params.temperature === 1 ||
        !error.message.includes("temperature is controlled by reasoning_effort for this model") ||
        operation.signal?.aborted === true
      )
        throw error;
      const retry = { ...params };
      delete retry.temperature;
      return super.completion(retry, operation);
    }
  }

  protected override normalizeCompletion<Value>(value: Value): ChatCompletion {
    const completion = super.normalizeCompletion(value);
    const usage = parseJsonObject(value).usage;
    const tier = isJsonObject(usage) ? usage.service_tier : undefined;
    if (isString(tier)) completion.serviceTier = tier;
    return completion;
  }

  protected override normalizeChunk<Value>(value: Value): ChatCompletionChunk {
    const chunk = super.normalizeChunk(value);
    const usage = parseJsonObject(value).usage;
    const tier = isJsonObject(usage) ? usage.service_tier : undefined;
    if (isString(tier)) chunk.serviceTier = tier;
    for (const choice of chunk.choices)
      for (const call of choice.delta.toolCalls ?? []) {
        if (call.id === "") delete call.id;
        if (call.function?.name === "") delete call.function.name;
      }
    return chunk;
  }

  override speech(params: SpeechParams): Promise<Uint8Array> {
    if (params.instructions !== undefined) {
      return Promise.reject(new UnsupportedParameterError("instructions", "mistral"));
    }
    if (params.speed !== undefined) {
      return Promise.reject(new UnsupportedParameterError("speed", "mistral"));
    }
    const responseFormat = mistralSpeechResponseFormat(params.responseFormat);
    if (responseFormat instanceof UnsupportedParameterError) {
      return Promise.reject(responseFormat);
    }
    return this.execute(async () => {
      const extras = { ...(params.providerOptions ?? {}) };
      if (extras.stream === true) {
        throw new UnsupportedParameterError("stream", "mistral");
      }
      if (isNumber(extras.timeout)) {
        extras.timeout_ms = timeoutMilliseconds(extras.timeout);
        delete extras.timeout;
      }
      // SAFETY: extras are JSON kwargs the speech endpoint accepts next to the required fields.
      const response = (await this.mistral.audio.speech.complete({
        input: params.input,
        model: params.model,
        voiceId: params.voice,
        ...includeWhen(responseFormat !== undefined, { responseFormat }),
        ...extras,
      })) as MistralSpeechResponse;
      const encoded = response.audioData ?? response.audio_data;
      if (!isString(encoded) || encoded.length === 0) {
        throw new TypeError("Mistral speech returned no audio_data.");
      }
      return Uint8Array.from(Buffer.from(encoded, "base64"));
    });
  }

  override createBatch(params: CreateBatchParams): Promise<Batch> {
    return this.execute(async () => {
      const bytes = await readFile(params.inputFilePath);
      const content = bytes.toString("utf8");
      const fileModel = modelInBatchFile(content);
      const options = params.providerOptions ?? {};
      const requestedModel = isString(options.model) ? options.model : undefined;
      if (requestedModel !== undefined && fileModel !== undefined && requestedModel !== fileModel) {
        throw new TypeError(
          `Mistral batch model mismatch: providerOptions.model is "${requestedModel}" but the file uses "${fileModel}".`,
        );
      }
      const model = requestedModel ?? fileModel;
      if (model === undefined)
        throw new TypeError(
          "Mistral batch jobs require a model in providerOptions or the JSONL body.",
        );
      const uploaded = await this.mistral.files.upload({
        file: new File([bytes], basename(params.inputFilePath)),
        purpose: "batch",
      });
      // SAFETY: The provider contract establishes the asserted representation at this boundary.
      const job = await this.mistral.batch.jobs.create({
        endpoint: params.endpoint as never,
        inputFiles: [uploaded.id],
        metadata: params.metadata,
        model,
        timeoutHours: completionWindowHours(params.completionWindow),
      });
      return normalizeBatch(job);
    });
  }

  override retrieveBatch(batchId: string, providerOptions: JsonObject = {}): Promise<Batch> {
    return this.execute(async () =>
      normalizeBatch(await this.mistral.batch.jobs.get({ jobId: batchId }, providerOptions)),
    );
  }

  override cancelBatch(batchId: string, providerOptions: JsonObject = {}): Promise<Batch> {
    return this.execute(async () =>
      normalizeBatch(await this.mistral.batch.jobs.cancel({ jobId: batchId }, providerOptions)),
    );
  }

  override listBatches(params: ListBatchesParams = {}): Promise<Batch[]> {
    if (params.after !== undefined) {
      return Promise.reject(
        new TypeError(
          "Mistral uses page-based pagination; pass providerOptions.page instead of after.",
        ),
      );
    }
    return this.execute(async () => {
      const options = params.providerOptions ?? {};
      const response = await this.mistral.batch.jobs.list({
        page: isNumber(options.page) ? options.page : 0,
        pageSize: params.limit ?? 100,
      });
      return (response.data ?? []).map(normalizeBatch);
    });
  }

  override retrieveBatchResults(
    batchId: string,
    providerOptions: JsonObject = {},
  ): Promise<BatchResult> {
    return this.execute(async () => {
      const job = await this.mistral.batch.jobs.get({ jobId: batchId }, providerOptions);
      const normalized = normalizeBatch(job);
      if (normalized.status !== "completed") {
        throw new BatchNotCompleteError(batchId, normalized.status, "mistral");
      }
      if (job.outputFile === undefined || job.outputFile === null) return { results: [] };
      const stream = await this.mistral.files.download({
        fileId: job.outputFile,
      });
      const results: BatchResult["results"] = [];
      for (const line of (await new Response(stream).text()).split("\n")) {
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
}
