import { afterEach, describe, expect, it, vi } from "vitest";

import {
  AnyLLM,
  MissingApiKeyError,
  UnsupportedOperationError,
  UnsupportedParameterError,
  VoyageProvider,
} from "../src/index.js";
import type { VoyageAIClientLike } from "../src/providers/voyage.js";
import { isString } from "../src/utils.js";

function fakeVoyage(
  embed: ReturnType<typeof vi.fn>,
  rerank: ReturnType<typeof vi.fn> = vi.fn(),
): VoyageAIClientLike {
  // SAFETY: This test double implements the provider surface exercised by this test.
  return { embed, rerank } as VoyageAIClientLike;
}

afterEach(() => {
  delete process.env.VOYAGE_API_BASE;
  delete process.env.VOYAGE_API_KEY;
});

describe("Voyage provider", () => {
  it("requires its API key", () => {
    expect(() => new VoyageProvider()).toThrow(MissingApiKeyError);
  });

  it("normalizes a single embedding and forwards Voyage options", async () => {
    const embed = vi.fn().mockResolvedValue({
      data: [{ embedding: [0.1, 0.2], index: 0, object: "embedding" }],
      model: "voyage-3-large",
      object: "list",
      usage: { totalTokens: 7 },
    });
    const provider = new VoyageProvider({}, fakeVoyage(embed));

    await expect(
      provider.embedding({
        dimensions: 512,
        input: "hello",
        model: "voyage-3-large",
        providerOptions: {
          inputType: "document",
          outputDtype: "float",
          truncation: false,
        },
      }),
    ).resolves.toMatchObject({
      data: [{ embedding: [0.1, 0.2], index: 0, object: "embedding" }],
      model: "voyage-3-large",
      provider: "voyage",
      usage: { promptTokens: 7, totalTokens: 7 },
    });
    expect(embed).toHaveBeenCalledWith({
      input: ["hello"],
      inputType: "document",
      model: "voyage-3-large",
      outputDimension: 512,
      outputDtype: "float",
      truncation: false,
    });
  });

  it("preserves multiple texts and response defaults", async () => {
    const embed = vi.fn().mockResolvedValue({
      data: [{ embedding: [1] }, { embedding: [2] }],
    });
    const provider = new VoyageProvider({}, fakeVoyage(embed));

    await expect(
      provider.embedding({ input: ["one", "two"], model: "voyage-3-lite" }),
    ).resolves.toMatchObject({
      data: [{ index: 0 }, { index: 1 }],
      model: "voyage-3-lite",
      usage: { promptTokens: 0, totalTokens: 0 },
    });
    expect(embed).toHaveBeenCalledWith({
      input: ["one", "two"],
      model: "voyage-3-lite",
    });
  });

  it("encodes float embeddings as base64 without sending encoding_format", async () => {
    const embed = vi.fn().mockResolvedValue({
      data: [{ embedding: [0.1, 0.2, 0.3], index: 0 }],
      model: "voyage-3",
      usage: { totalTokens: 2 },
    });
    const provider = new VoyageProvider({}, fakeVoyage(embed));
    const result = await provider.embedding({
      encodingFormat: "base64",
      input: "hello",
      model: "voyage-3",
      providerOptions: { encoding_format: "base64", inputType: "document" },
    });
    expect(embed).toHaveBeenCalledWith({
      input: ["hello"],
      inputType: "document",
      model: "voyage-3",
    });
    const encoded = result.data[0]?.embedding;
    expect(isString(encoded)).toBe(true);
    const decoded = Buffer.from(isString(encoded) ? encoded : "", "base64");
    expect(decoded.readFloatLE(0)).toBeCloseTo(0.1);
    expect(decoded.readFloatLE(4)).toBeCloseTo(0.2);
    expect(decoded.readFloatLE(8)).toBeCloseTo(0.3);
  });

  it("rejects token IDs, unknown encodings, and unsupported operations", async () => {
    const provider = new VoyageProvider({}, fakeVoyage(vi.fn()));

    await expect(provider.embedding({ input: [1, 2], model: "voyage-3" })).rejects.toThrow(
      /string or an array of strings/u,
    );
    await expect(
      provider.embedding({
        input: "hello",
        model: "voyage-3",
        providerOptions: { encoding_format: "int8" },
      }),
    ).rejects.toBeInstanceOf(UnsupportedParameterError);
    await expect(
      provider.completion({
        messages: [{ content: "hello", role: "user" }],
        model: "voyage-3",
      }),
    ).rejects.toBeInstanceOf(UnsupportedOperationError);
  });

  it("is registered with embedding-only capabilities", () => {
    expect(AnyLLM.getSupportedProviders()).toContain("voyage");
    expect(AnyLLM.getProviderMetadata("voyage")).toMatchObject({
      capabilities: {
        completion: false,
        embedding: true,
        listModels: false,
        messages: false,
        rerank: true,
        streaming: false,
      },
      name: "voyage",
    });
  });

  it("maps topN to topK and omits a Voyage response id", async () => {
    const rerank = vi.fn().mockResolvedValue({
      data: [
        { index: 0, relevanceScore: 0.3 },
        { index: 1, relevanceScore: 0.9 },
      ],
      usage: { totalTokens: 17 },
    });
    const provider = new VoyageProvider({}, fakeVoyage(vi.fn(), rerank));
    await expect(
      provider.rerank({
        documents: ["doc1", "doc2"],
        model: "rerank-2.5-lite",
        providerOptions: { truncation: false },
        query: "What does a reranker do?",
        topN: 1,
      }),
    ).resolves.toMatchObject({
      results: [
        { index: 1, relevanceScore: 0.9 },
        { index: 0, relevanceScore: 0.3 },
      ],
      usage: { totalTokens: 17 },
    });
    expect(rerank).toHaveBeenCalledWith({
      documents: ["doc1", "doc2"],
      model: "rerank-2.5-lite",
      query: "What does a reranker do?",
      topK: 1,
      truncation: false,
    });
    const result = await provider.rerank({
      documents: ["doc1", "doc2"],
      model: "rerank-2.5-lite",
      query: "q",
    });
    expect(result.id).toBeUndefined();
    await expect(
      provider.rerank({
        documents: ["d"],
        maxTokensPerDoc: 512,
        model: "rerank-2.5-lite",
        query: "q",
      }),
    ).rejects.toBeInstanceOf(UnsupportedParameterError);
  });
});

it("honors custom API base without duplicate trailing slash on SDK wire", async () => {
  const fetch = vi.fn<typeof globalThis.fetch>().mockResolvedValue(
    Response.json({
      data: [{ embedding: [1], index: 0, object: "embedding" }],
      model: "voyage-test",
      object: "list",
      usage: { total_tokens: 2 },
    }),
  );
  const provider = new VoyageProvider({
    apiKey: "test",
    apiBase: "https://example.test/v1/",
    clientOptions: { fetch },
    maxRetries: 0,
  });
  await provider.embedding({ model: "voyage-test", input: "hi" });
  const url = fetch.mock.calls[0]?.[0];
  expect(url instanceof Request ? url.url : url instanceof URL ? url.href : url).toBe(
    "https://example.test/v1/embeddings",
  );
});
