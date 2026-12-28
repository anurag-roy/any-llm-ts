import type { JsonObject } from "../src/types.js";
import OpenAI from "openai";
import { fileURLToPath } from "node:url";
import { describe, expect, it, vi } from "vitest";

import {
  AnyLLM,
  BatchNotCompleteError,
  TogetherProvider,
  UnsupportedParameterError,
} from "../src/index.js";
import { createProvider } from "../src/providers/registry.js";

function completionResponse() {
  return {
    choices: [
      {
        finish_reason: "stop",
        index: 0,
        message: { content: "done", role: "assistant" },
      },
    ],
    created: 1,
    id: "chat-1",
    model: "model-a",
    usage: { completion_tokens: 1, prompt_tokens: 2, total_tokens: 3 },
  };
}

function job(overrides: JsonObject = {}) {
  return {
    created_at: "2026-08-12T12:00:00.000Z",
    endpoint: "/v1/chat/completions",
    id: "batch-1",
    input_file_id: "file-in",
    job_deadline: "2026-08-13T12:00:00.000Z",
    model_id: "model-a",
    status: "IN_PROGRESS",
    ...overrides,
  };
}

interface TogetherClientOverrides {
  audio?: object;
  batches?: object;
  chat?: object;
  embeddings?: object;
  files?: object;
  models?: object;
}

function client(overrides: TogetherClientOverrides = {}): OpenAI {
  return Object.assign(new OpenAI({ apiKey: "test" }), {
    batches: {
      cancel: vi.fn(),
      create: vi.fn(),
      list: vi.fn(),
      retrieve: vi.fn(),
    },
    chat: { completions: { create: vi.fn() } },
    embeddings: { create: vi.fn() },
    files: { content: vi.fn(), create: vi.fn() },
    models: { list: vi.fn() },
    ...overrides,
  });
}

describe("Together provider", () => {
  it("uses the native adapter and advertises embeddings and batches", () => {
    expect(createProvider("together", { apiKey: "secret" })).toBeInstanceOf(TogetherProvider);
    expect(AnyLLM.getProviderMetadata("together")).toMatchObject({
      capabilities: {
        audioSpeech: true,
        batch: true,
        embedding: true,
        rerank: true,
        videoGeneration: true,
      },
      promptCacheKeySupport: "supported",
    });
  });

  it("forwards promptCacheKey on chat completions", async () => {
    const create = vi.fn().mockResolvedValue(completionResponse());
    const provider = new TogetherProvider(
      { apiKey: "secret" },
      client({ chat: { completions: { create } } }),
    );
    await AnyLLM.fromProvider(provider).completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "deepseek-ai/DeepSeek-V4.1-Flash",
      promptCacheKey: "tenant-1",
    });
    expect(create.mock.calls[0]?.[0]).toMatchObject({ prompt_cache_key: "tenant-1" });
  });

  it("reranks documents and sorts by descending relevance", async () => {
    const post = vi.fn().mockResolvedValue({
      id: "rerank-together-1",
      model: "Salesforce/Llama-Rank-v1",
      results: [
        { index: 0, relevance_score: 0.3 },
        { index: 1, relevance_score: 0.9 },
      ],
      usage: { total_tokens: 42 },
    });
    const sdk = client();
    sdk.post = post;
    const provider = new TogetherProvider({ apiKey: "secret" }, sdk);
    await expect(
      provider.rerank({
        documents: ["doc1", "doc2"],
        model: "Salesforce/Llama-Rank-v1",
        query: "What does a reranker do?",
        topN: 2,
      }),
    ).resolves.toMatchObject({
      id: "rerank-together-1",
      model: "Salesforce/Llama-Rank-v1",
      results: [
        { index: 1, relevanceScore: 0.9 },
        { index: 0, relevanceScore: 0.3 },
      ],
      usage: { totalTokens: 42 },
    });
    expect(post).toHaveBeenCalledWith("/rerank", {
      body: {
        documents: ["doc1", "doc2"],
        model: "Salesforce/Llama-Rank-v1",
        query: "What does a reranker do?",
        top_n: 2,
      },
    });
    await expect(
      provider.rerank({
        documents: ["d"],
        maxTokensPerDoc: 512,
        model: "Salesforce/Llama-Rank-v1",
        query: "q",
      }),
    ).rejects.toBeInstanceOf(UnsupportedParameterError);
    await expect(
      provider.rerank({
        documents: ["d"],
        model: "Salesforce/Llama-Rank-v1",
        providerOptions: { rank_fields: ["title"] },
        query: "q",
      }),
    ).rejects.toBeInstanceOf(UnsupportedParameterError);
  });

  it("normalizes embeddings through Together's OpenAI-compatible endpoint", async () => {
    const create = vi.fn().mockResolvedValue({
      data: [{ embedding: [0.1, 0.2], index: 0 }],
      model: "embed-a",
      usage: { prompt_tokens: 2, total_tokens: 2 },
    });
    const sdk = client();
    Object.defineProperty(sdk, "post", { value: create });
    const provider = new TogetherProvider({ apiKey: "secret" }, sdk);
    await expect(provider.embedding({ input: "hello", model: "embed-a" })).resolves.toMatchObject({
      data: [{ embedding: [0.1, 0.2], index: 0 }],
      provider: "together",
      usage: { promptTokens: 2, totalTokens: 2 },
    });
  });

  it("removes empty assistant tool-call history before completion", async () => {
    const create = vi.fn().mockResolvedValue(completionResponse());
    const provider = new TogetherProvider(
      { apiKey: "secret" },
      client({ chat: { completions: { create } } }),
    );

    await provider.completion({
      messages: [{ content: "done", role: "assistant", toolCalls: [] }],
      model: "model-a",
    });

    expect(create.mock.calls[0]?.[0].messages).toEqual([{ content: "done", role: "assistant" }]);
  });

  it("implements Together's upload, batch lifecycle, and result format", async () => {
    const files = {
      content: vi.fn().mockResolvedValue(
        new Response(
          [
            JSON.stringify({
              custom_id: "ok",
              response: { body: completionResponse(), status_code: 200 },
            }),
            JSON.stringify({
              custom_id: "bad",
              error: { code: "invalid", message: "bad request" },
            }),
          ].join("\n"),
        ),
      ),
      create: vi.fn().mockResolvedValue({ id: "file-in" }),
    };
    const batches = {
      cancel: vi.fn().mockResolvedValue(job({ status: "CANCELING" })),
      create: vi.fn().mockResolvedValue({ job: job(), warning: null }),
      list: vi.fn().mockResolvedValue([job(), job({ id: "batch-2", status: "COMPLETED" })]),
      retrieve: vi
        .fn()
        .mockResolvedValueOnce(job())
        .mockResolvedValueOnce(job())
        .mockResolvedValueOnce(job({ output_file_id: "file-out", status: "COMPLETED" })),
    };
    const provider = new TogetherProvider({ apiKey: "secret" }, client({ batches, files }));
    const inputFilePath = fileURLToPath(new URL("./fixtures/batch.jsonl", import.meta.url));

    await expect(
      provider.createBatch({
        completionWindow: "24h",
        endpoint: "/v1/chat/completions",
        inputFilePath,
        metadata: { ignored: "yes" },
        providerOptions: { priority: 2 },
      }),
    ).resolves.toMatchObject({
      id: "batch-1",
      provider: "together",
      status: "in_progress",
    });
    expect(files.create).toHaveBeenCalledWith(
      expect.objectContaining({
        check: false,
        purpose: "batch-api",
      }),
    );
    expect(batches.create).toHaveBeenCalledWith({
      completion_window: "24h",
      endpoint: "/v1/chat/completions",
      input_file_id: "file-in",
      priority: 2,
    });

    await expect(provider.retrieveBatch("batch-1")).resolves.toMatchObject({
      status: "in_progress",
    });
    await expect(provider.cancelBatch("batch-1")).resolves.toMatchObject({
      status: "cancelling",
    });
    await expect(provider.listBatches({ limit: 1 })).resolves.toHaveLength(1);
    await expect(provider.listBatches({ after: "cursor" })).rejects.toBeInstanceOf(
      UnsupportedParameterError,
    );
    await expect(provider.retrieveBatchResults("batch-1")).rejects.toBeInstanceOf(
      BatchNotCompleteError,
    );
    await expect(provider.retrieveBatchResults("batch-1")).resolves.toMatchObject({
      results: [
        { customId: "ok", result: { provider: "together" } },
        { customId: "bad", error: { code: "invalid", message: "bad request" } },
      ],
    });
  });

  it("sends speech through the OpenAI-compatible audio endpoint", async () => {
    const create = vi.fn().mockResolvedValue(new Response(new Uint8Array([9, 8, 7])));
    const provider = new TogetherProvider(
      { apiKey: "secret" },
      client({ audio: { speech: { create } } }),
    );
    await expect(
      provider.speech({ input: "Hello", model: "hexgrad/Kokoro-82M", voice: "af_bella" }),
    ).resolves.toEqual(new Uint8Array([9, 8, 7]));
    expect(create).toHaveBeenCalledWith(
      expect.objectContaining({
        input: "Hello",
        model: "hexgrad/Kokoro-82M",
        voice: "af_bella",
      }),
    );
  });

  it.each(["mp3", "wav"] as const)("forwards Together speech format %s", async (responseFormat) => {
    const create = vi.fn().mockResolvedValue(new Response(new Uint8Array([1])));
    await new TogetherProvider(
      { apiKey: "secret" },
      client({ audio: { speech: { create } } }),
    ).speech({ input: "Hello", model: "hexgrad/Kokoro-82M", responseFormat, voice: "af_bella" });
    expect(create.mock.calls[0]?.[0]).toMatchObject({ response_format: responseFormat });
  });

  it.each(["opus", "aac", "flac", "pcm"] as const)(
    "rejects Together speech format %s",
    async (responseFormat) => {
      const create = vi.fn();
      await expect(
        new TogetherProvider(
          { apiKey: "secret" },
          client({ audio: { speech: { create } } }),
        ).speech({
          input: "Hello",
          model: "hexgrad/Kokoro-82M",
          responseFormat,
          voice: "af_bella",
        }),
      ).rejects.toBeInstanceOf(UnsupportedParameterError);
      expect(create).not.toHaveBeenCalled();
    },
  );

  it("rejects Together speech instructions and speed", async () => {
    const create = vi.fn();
    const provider = new TogetherProvider(
      { apiKey: "secret" },
      client({ audio: { speech: { create } } }),
    );
    await expect(
      provider.speech({
        input: "Hello",
        instructions: "Speak slowly",
        model: "hexgrad/Kokoro-82M",
        voice: "af_bella",
      }),
    ).rejects.toThrow(/instructions/u);
    await expect(
      provider.speech({
        input: "Hello",
        model: "hexgrad/Kokoro-82M",
        speed: 1.5,
        voice: "af_bella",
      }),
    ).rejects.toThrow(/speed/u);
    expect(create).not.toHaveBeenCalled();
  });
});
