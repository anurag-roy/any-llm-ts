import { beforeAll, describe, expect, it, vi } from "vitest";

import { completeProviderMetadata } from "../src/provider-metadata.js";
import { isString } from "../src/utils.js";

import {
  BaseProvider,
  RateLimitError,
  cancelBatch,
  completeVideoJob,
  createBatch,
  deleteFile,
  downloadFile,
  downloadVideo,
  embedding,
  imageGeneration,
  listBatches,
  listFiles,
  listModels,
  moderation,
  registerProvider,
  rerank,
  responses,
  retrieveBatch,
  retrieveBatchResults,
  retrieveFile,
  retrieveVideo,
  pollVideo,
  speech,
  transcription,
  uploadFile,
  videoGeneration,
} from "../src/index.js";
import type {
  Batch,
  BatchResult,
  ChatCompletion,
  ChatCompletionChunk,
  CompletionParams,
  CreateBatchParams,
  EmbeddingParams,
  EmbeddingResponse,
  ImageGenerationParams,
  ImageGenerationResponse,
  JsonObject,
  ListBatchesParams,
  Model,
  ModerationParams,
  ModerationResponse,
  ProviderMetadata,
  ResponsesParams,
  Response,
  ResponseStreamEvent,
  RerankParams,
  RerankResponse,
  SpeechParams,
  Transcription,
  TranscriptionParams,
  VideoGenerationParams,
  VideoJob,
} from "../src/index.js";

const metadata: ProviderMetadata = completeProviderMetadata({
  capabilities: {
    audioSpeech: true,
    audioTranscription: true,
    batch: true,
    completion: true,
    embedding: true,
    imageGeneration: true,
    listModels: true,
    messages: false,
    moderation: true,
    pdfInput: false,
    reasoning: false,
    rerank: false,
    responses: true,
    streaming: true,
    videoGeneration: true,
    vision: false,
  },
  documentationUrl: "https://example.com",
  name: "api-fake",
  promptCacheKeySupport: "unsupported",
  requiresApiKey: false,
  tier: "community",
});

class ApiProvider extends BaseProvider {
  readonly metadata = metadata;

  override completion(
    _params: CompletionParams,
  ): Promise<AsyncIterable<ChatCompletionChunk> | ChatCompletion> {
    throw new Error("not used");
  }

  override responses(
    params: ResponsesParams,
  ): Promise<AsyncIterable<ResponseStreamEvent> | Response> {
    if (params.stream === true) {
      return Promise.resolve(
        (async function* () {
          yield {
            content_index: 0,
            delta: "delta",
            item_id: "item-1",
            logprobs: [],
            output_index: 0,
            sequence_number: 1,
            type: "response.output_text.delta",
          } satisfies ResponseStreamEvent;
        })(),
      );
    }
    return Promise.resolve({
      created_at: 1,
      error: null,
      id: "response-1",
      incomplete_details: null,
      instructions: null,
      metadata: null,
      model: params.model,
      object: "response",
      output: [],
      output_text: "",
      parallel_tool_calls: false,
      temperature: null,
      tool_choice: "auto",
      tools: [],
      top_p: null,
    } satisfies Response);
  }

  override embedding(params: EmbeddingParams): Promise<EmbeddingResponse> {
    return Promise.resolve({
      data: [{ embedding: [1], index: 0, object: "embedding" }],
      model: params.model,
      object: "list",
      provider: "api-fake",
      usage: { promptTokens: 1, totalTokens: 1 },
    });
  }

  override listModels(): Promise<Model[]> {
    return Promise.resolve([{ created: 1, id: "model", object: "model", ownedBy: "api-fake" }]);
  }

  override imageGeneration(params: ImageGenerationParams): Promise<ImageGenerationResponse> {
    return Promise.resolve({
      created: 1,
      data: [{ revisedPrompt: params.prompt }],
      provider: "api-fake",
    });
  }

  override transcription(_params: TranscriptionParams): Promise<Transcription> {
    return Promise.resolve({ provider: "api-fake", text: "transcribed" });
  }

  override speech(params: SpeechParams): Promise<Uint8Array> {
    return Promise.resolve(new TextEncoder().encode(params.input));
  }

  override moderation(_params: ModerationParams): Promise<ModerationResponse> {
    return Promise.resolve({ id: "mod-1", model: "moderation", results: [] });
  }

  override createBatch(params: CreateBatchParams): Promise<Batch> {
    return Promise.resolve(this.batch("batch-created", { endpoint: params.endpoint }));
  }

  override retrieveBatch(batchId: string): Promise<Batch> {
    return Promise.resolve(this.batch(batchId));
  }

  override cancelBatch(batchId: string): Promise<Batch> {
    return Promise.resolve(this.batch(batchId, { status: "cancelling" }));
  }

  override listBatches(_params: ListBatchesParams): Promise<Batch[]> {
    return Promise.resolve([this.batch("batch-listed")]);
  }

  override retrieveBatchResults(_batchId: string): Promise<BatchResult> {
    return Promise.resolve({ results: [{ customId: "request-1" }] });
  }

  override videoGeneration(params: VideoGenerationParams): Promise<VideoJob> {
    return Promise.resolve({
      done: false,
      id: "vid-1",
      model: params.model,
      outputs: [],
      status: "queued",
    });
  }

  override retrieveVideo(videoId: string): Promise<VideoJob> {
    return Promise.resolve({
      done: true,
      id: videoId,
      model: "video",
      outputs: [{ mimeType: "video/mp4", url: "https://cdn.example/v.mp4" }],
      status: "completed",
    });
  }

  override completeVideoJob(payload: JsonObject, model?: string): VideoJob {
    return {
      done: true,
      id: isString(payload.request_id) ? payload.request_id : "vid-callback",
      model: model ?? "video",
      outputs: [{ mimeType: "video/mp4", url: "https://cdn.example/v.mp4" }],
      status: "completed",
    };
  }

  override rerank(params: RerankParams): Promise<RerankResponse> {
    return Promise.resolve({
      results: params.documents.map((_, index) => ({
        index,
        relevanceScore: 1 - index / 10,
      })),
    });
  }

  private batch(id: string, overrides: Partial<Batch> = {}): Batch {
    return {
      completionWindow: "24h",
      createdAt: 1,
      endpoint: "/v1/chat/completions",
      id,
      object: "batch",
      provider: "api-fake",
      status: "in_progress",
      ...overrides,
    };
  }
}

beforeAll(() => {
  registerProvider("api-fake", () => new ApiProvider(), {
    metadata,
    override: true,
  });
});

describe("stateless operation helpers", () => {
  it("delegates Responses API calls, including streams", async () => {
    await expect(
      responses({
        apiBase: "https://unused.example/v1",
        apiKey: "unused",
        clientOptions: { maxRetries: 0 },
        input: "hello",
        model: "api-fake:model",
      }),
    ).resolves.toMatchObject({
      id: "response-1",
      model: "model",
    });
    const stream = await responses({
      input: "hello",
      model: "model",
      provider: "api-fake",
      stream: true,
    });
    const values = [];
    for await (const value of stream) values.push(value);
    expect(values).toEqual([
      {
        content_index: 0,
        delta: "delta",
        item_id: "item-1",
        logprobs: [],
        output_index: 0,
        sequence_number: 1,
        type: "response.output_text.delta",
      },
    ]);
  });

  it("delegates embeddings and image generation", async () => {
    await expect(embedding({ input: "hello", model: "api-fake:embed" })).resolves.toMatchObject({
      model: "embed",
      provider: "api-fake",
    });
    await expect(
      imageGeneration({
        model: "image",
        prompt: "a fox",
        provider: "api-fake",
      }),
    ).resolves.toMatchObject({ data: [{ revisedPrompt: "a fox" }] });
  });

  it("delegates audio operations", async () => {
    await expect(
      transcription({ file: new Blob(), model: "audio", provider: "api-fake" }),
    ).resolves.toMatchObject({ text: "transcribed" });
    await expect(
      speech({
        input: "hi",
        model: "tts",
        provider: "api-fake",
        voice: "voice",
      }),
    ).resolves.toEqual(new TextEncoder().encode("hi"));
  });

  it("delegates moderation and model listing", async () => {
    await expect(moderation({ input: "hello", provider: "api-fake" })).resolves.toEqual({
      id: "mod-1",
      model: "moderation",
      results: [],
    });
    await expect(listModels({ provider: "api-fake" })).resolves.toMatchObject([{ id: "model" }]);
  });

  it("delegates the complete batch lifecycle", async () => {
    await expect(
      createBatch({
        endpoint: "/v1/chat/completions",
        inputFilePath: "input.jsonl",
        provider: "api-fake",
      }),
    ).resolves.toMatchObject({
      endpoint: "/v1/chat/completions",
      id: "batch-created",
    });
    await expect(
      retrieveBatch({ batchId: "batch-1", provider: "api-fake" }),
    ).resolves.toMatchObject({
      id: "batch-1",
    });
    await expect(cancelBatch({ batchId: "batch-1", provider: "api-fake" })).resolves.toMatchObject({
      status: "cancelling",
    });
    await expect(listBatches({ limit: 1, provider: "api-fake" })).resolves.toMatchObject([
      { id: "batch-listed" },
    ]);
    await expect(
      retrieveBatchResults({ batchId: "batch-1", provider: "api-fake" }),
    ).resolves.toEqual({
      results: [{ customId: "request-1" }],
    });
  });

  it("delegates reranking and resolves provider-prefixed models", async () => {
    await expect(
      rerank({
        documents: ["a", "b"],
        model: "api-fake:rerank-model",
        query: "query",
        topN: 1,
      }),
    ).resolves.toEqual({
      model: "rerank-model",
      results: [
        { index: 0, relevanceScore: 1 },
        { index: 1, relevanceScore: 0.9 },
      ],
    });
  });

  it("delegates video generation, retrieve, poll, and download", async () => {
    await expect(
      videoGeneration({
        model: "api-fake:ByteDance/Seedance-2.0",
        prompt: "A yellow rubber duck sits on a wooden table.",
        size: "1280x720",
      }),
    ).resolves.toMatchObject({ id: "vid-1", model: "ByteDance/Seedance-2.0", status: "queued" });
    await expect(retrieveVideo({ provider: "api-fake", videoId: "vid-1" })).resolves.toMatchObject({
      done: true,
      id: "vid-1",
    });
    await expect(
      pollVideo({ pollInterval: 0, provider: "api-fake", videoId: "vid-1" }),
    ).resolves.toMatchObject({
      status: "completed",
    });
    await expect(
      downloadVideo({
        output: { b64Data: "dmlkZW8=" },
        provider: "api-fake",
      }),
    ).resolves.toEqual(new TextEncoder().encode("video"));
    expect(
      completeVideoJob({
        payload: { request_id: "vid-callback" },
        provider: "api-fake",
      }),
    ).toMatchObject({ id: "vid-callback", model: "video", status: "completed" });
  });

  it("delegates Files helpers to the selected provider", async () => {
    await expect(
      uploadFile({ file: new Uint8Array([1]), provider: "api-fake" }),
    ).rejects.toMatchObject({ name: "UnsupportedOperationError" });
    await expect(listFiles({ provider: "api-fake" })).rejects.toMatchObject({
      name: "UnsupportedOperationError",
    });
    await expect(retrieveFile({ fileId: "file-1", provider: "api-fake" })).rejects.toMatchObject({
      name: "UnsupportedOperationError",
    });
    await expect(deleteFile({ fileId: "file-1", provider: "api-fake" })).rejects.toMatchObject({
      name: "UnsupportedOperationError",
    });
    await expect(downloadFile({ fileId: "file-1", provider: "api-fake" })).rejects.toMatchObject({
      name: "UnsupportedOperationError",
    });
  });
});

it("top-level embeddings normalize provider HTTP errors", async () => {
  const fetch = vi
    .fn<typeof globalThis.fetch>()
    .mockResolvedValue(
      Response.json({ error: { message: "slow down", type: "rate_limit_error" } }, { status: 429 }),
    );
  await expect(
    embedding({
      provider: "openai",
      model: "embedding",
      input: "hi",
      apiKey: "test",
      clientOptions: { fetch, maxRetries: 0 },
    }),
  ).rejects.toBeInstanceOf(RateLimitError);
});
