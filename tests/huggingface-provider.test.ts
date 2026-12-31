import OpenAI from "openai";
import { describe, expect, it, vi } from "vitest";

import {
  HUGGINGFACE_MODELS_ROUTER_URL,
  HUGGINGFACE_OPENRESPONSES_URL,
  HuggingFaceProvider,
  huggingfaceSdkOptions,
  MissingApiKeyError,
} from "../src/index.js";
import type {
  ChatCompletionChunk,
  HuggingFaceInferenceClientLike,
  HuggingFaceProviderClients,
} from "../src/index.js";

function fakeClients(
  inference: Partial<HuggingFaceInferenceClientLike>,
  responsesCreate = vi.fn(),
): HuggingFaceProviderClients {
  // SAFETY: This test double implements the provider surface exercised by this test.
  return {
    inference: inference as HuggingFaceInferenceClientLike,
    responses: Object.assign(new OpenAI({ apiKey: "test" }), {
      responses: { create: responsesCreate },
    }),
  };
}

describe("Hugging Face provider", () => {
  it("requires an HF token", () => {
    expect(() => new HuggingFaceProvider()).toThrow(MissingApiKeyError);
  });

  it("bills Inference Providers usage to an organization on both clients", () => {
    const sdk = huggingfaceSdkOptions({
      apiKey: "test-api-key",
      clientOptions: { billTo: "my-org", huggingFace: { timeout: 10 }, openAI: { timeout: 10 } },
    });
    expect(sdk.inference).toMatchObject({ billTo: "my-org", timeout: 10 });
    expect(sdk.responses).toMatchObject({
      apiKey: "test-api-key",
      baseURL: HUGGINGFACE_OPENRESPONSES_URL,
      defaultHeaders: { "X-HF-Bill-To": "my-org" },
      timeout: 10,
    });
    expect(sdk.inference).not.toHaveProperty("bill_to");
    expect(sdk.responses).not.toHaveProperty("billTo");
    expect(sdk.models).toMatchObject({
      apiKey: "test-api-key",
      baseURL: HUGGINGFACE_MODELS_ROUTER_URL,
      timeout: 10,
    });
    expect(sdk.models).not.toHaveProperty("defaultHeaders");
  });

  it("bills the token account when billTo is omitted", () => {
    const sdk = huggingfaceSdkOptions({ apiKey: "test-api-key" });
    expect(sdk.inference).not.toHaveProperty("billTo");
    expect(sdk.responses).not.toHaveProperty("defaultHeaders");
    expect(sdk.responses).toMatchObject({
      apiKey: "test-api-key",
      baseURL: HUGGINGFACE_OPENRESPONSES_URL,
    });
    expect(sdk.models).toMatchObject({
      apiKey: "test-api-key",
      baseURL: HUGGINGFACE_MODELS_ROUTER_URL,
    });
    expect(sdk.models).not.toHaveProperty("defaultHeaders");
  });

  it("uses the official inference client and normalizes empty tool arguments", async () => {
    const chatCompletion = vi.fn().mockResolvedValue({
      choices: [
        {
          finish_reason: "tool_calls",
          index: 0,
          message: {
            content: null,
            role: "assistant",
            tool_calls: [
              {
                function: { arguments: null, name: "now" },
                id: "call-1",
                type: "function",
              },
            ],
          },
        },
      ],
      created: 1,
      id: "chat-1",
      model: "org/model",
      system_fingerprint: "fp",
      usage: {
        completion_tokens: 1,
        prompt_tokens: 2,
        total_tokens: 3,
        prompt_tokens_details: { cached_tokens: 0 },
        completion_tokens_details: { reasoning_tokens: 1 },
      },
    });
    const provider = new HuggingFaceProvider(
      { apiKey: "hf-token" },
      fakeClients({ chatCompletion, chatCompletionStream: vi.fn() }),
    );
    await expect(
      provider.completion({
        maxCompletionTokens: 100,
        messages: [{ content: "hello", role: "user" }],
        model: "org/model",
        parallelToolCalls: true,
        stop: "done",
      }),
    ).resolves.toMatchObject({
      choices: [
        {
          message: {
            toolCalls: [{ function: { arguments: "{}" }, id: "call-1" }],
          },
        },
      ],
      provider: "huggingface",
      usage: {
        totalTokens: 3,
        promptTokensDetails: { cachedTokens: 0 },
        completionTokensDetails: { reasoningTokens: 1 },
      },
    });
    expect(chatCompletion).toHaveBeenCalledWith(
      expect.objectContaining({ max_tokens: 100, stop: ["done"] }),
    );
    expect(chatCompletion.mock.calls[0]?.[0]).not.toHaveProperty("max_completion_tokens");
    expect(chatCompletion.mock.calls[0]?.[0]).not.toHaveProperty("parallel_tool_calls");
  });

  it.each(["high", "auto", "none"] as const)(
    "forwards only explicit reasoning effort (%s) through JS SDK arguments",
    async (reasoningEffort) => {
      const chatCompletion = vi
        .fn()
        .mockResolvedValue({ choices: [], id: "chat", model: "org/model", created: 1 });
      const provider = new HuggingFaceProvider(
        { apiKey: "hf_test" },
        fakeClients({ chatCompletion }),
      );
      await provider.completion({
        messages: [{ content: "hello", role: "user" }],
        model: "org/model",
        reasoningEffort,
        providerOptions: { custom: true },
      });
      expect(chatCompletion.mock.calls[0]?.[0]).toHaveProperty("custom", true);
      if (reasoningEffort === "high") {
        expect(chatCompletion.mock.calls[0]?.[0]).toHaveProperty("reasoning_effort", "high");
      } else {
        expect(chatCompletion.mock.calls[0]?.[0]).not.toHaveProperty("reasoning_effort");
      }
    },
  );

  it("normalizes official inference streaming chunks", async () => {
    async function* chunks() {
      yield {
        choices: [
          {
            delta: { content: "Hi", role: "assistant" },
            finish_reason: null,
            index: 2,
          },
        ],
        created: 1,
        id: "chunk-1",
        model: "org/model",
      };
      yield {
        choices: [{ delta: {}, finish_reason: "stop", index: 2 }],
        created: 2,
        id: "chunk-2",
        model: "org/model",
      };
    }
    const provider = new HuggingFaceProvider(
      { apiKey: "hf-token" },
      fakeClients({
        chatCompletion: vi.fn(),
        chatCompletionStream: vi.fn().mockReturnValue(chunks()),
      }),
    );
    const stream = await provider.completion({
      messages: [],
      model: "org/model",
      stream: true,
    });
    const values: ChatCompletionChunk[] = [];
    // SAFETY: This test double implements the provider surface exercised by this test.
    for await (const chunk of stream as AsyncIterable<ChatCompletionChunk>) values.push(chunk);
    expect(values).toMatchObject([
      { id: "chunk-1", choices: [{ index: 2, delta: { content: "Hi" } }], provider: "huggingface" },
      { id: "chunk-1", choices: [{ index: 2, finishReason: "stop" }] },
    ]);
  });

  it("uses the separate OpenResponses router", async () => {
    const create = vi.fn().mockResolvedValue({ id: "response-1", output: [], output_text: "" });
    const provider = new HuggingFaceProvider(
      { apiKey: "hf-token" },
      fakeClients({ chatCompletion: vi.fn(), chatCompletionStream: vi.fn() }, create),
    );
    await expect(provider.responses({ input: "hello", model: "org/model" })).resolves.toMatchObject(
      {
        id: "response-1",
      },
    );
    expect(create).toHaveBeenCalledWith(
      expect.objectContaining({ input: "hello", model: "org/model" }),
    );
  });

  it("lists chat models from the Inference Providers router", async () => {
    const page = {
      async *[Symbol.asyncIterator]() {
        yield {
          created: 0,
          id: "swiss-ai/Apertus-70B-Instruct-2509",
          object: "model",
          owned_by: "swiss-ai",
        };
      },
    };
    const list = vi.fn().mockResolvedValue(page);
    const fetch = vi.fn();
    const provider = new HuggingFaceProvider(
      { apiKey: "hf-token", clientOptions: { fetch } },
      {
        ...fakeClients({ chatCompletion: vi.fn(), chatCompletionStream: vi.fn() }),
        models: Object.assign(new OpenAI({ apiKey: "test" }), {
          models: { list },
        }),
      },
    );
    await expect(provider.listModels()).resolves.toMatchObject([
      { id: "swiss-ai/Apertus-70B-Instruct-2509", object: "model", ownedBy: "swiss-ai" },
    ]);
    expect(list).toHaveBeenCalledOnce();
    expect(fetch).not.toHaveBeenCalled();
  });

  it("lists warm models from the Hugging Face Hub API", async () => {
    const fetch = vi
      .fn()
      .mockResolvedValue(
        new Response(
          JSON.stringify([
            { createdAt: "2026-01-01T00:00:00Z", id: "org/model-a" },
            { modelId: "org/model-b" },
            { invalid: true },
          ]),
          { status: 200 },
        ),
      );
    const provider = new HuggingFaceProvider(
      { apiKey: "hf-token", clientOptions: { fetch } },
      fakeClients({ chatCompletion: vi.fn(), chatCompletionStream: vi.fn() }),
    );
    await expect(provider.listModels({ limit: 2 })).resolves.toMatchObject([
      { id: "org/model-a", ownedBy: "huggingface" },
      { created: 0, id: "org/model-b" },
    ]);
    const url = String(fetch.mock.calls[0]?.[0]);
    expect(url).toContain("inference=warm");
    expect(url).toContain("limit=2");
  });

  it("searches the Hub when given Hub filters", async () => {
    const fetch = vi
      .fn()
      .mockResolvedValue(
        new Response(JSON.stringify([{ id: "swiss-ai/Apertus-v1.5-70B" }]), { status: 200 }),
      );
    const list = vi.fn();
    const provider = new HuggingFaceProvider(
      { apiKey: "hf-token", clientOptions: { fetch } },
      {
        ...fakeClients({ chatCompletion: vi.fn(), chatCompletionStream: vi.fn() }),
        models: Object.assign(new OpenAI({ apiKey: "test" }), {
          models: { list },
        }),
      },
    );
    await expect(provider.listModels({ search: "Apertus" })).resolves.toMatchObject([
      { id: "swiss-ai/Apertus-v1.5-70B", ownedBy: "huggingface" },
    ]);
    const url = String(fetch.mock.calls[0]?.[0]);
    expect(url).toContain("search=Apertus");
    expect(url).toContain("inference=warm");
    expect(url).toContain("limit=20");
    expect(list).not.toHaveBeenCalled();
  });
});

it("does not invent tool IDs for streamed argument-only continuations", async () => {
  async function* stream() {
    yield {
      created: 1,
      id: "c",
      model: "m",
      choices: [
        {
          index: 0,
          delta: {
            tool_calls: [{ id: "call", index: 0, function: { name: "lookup", arguments: "{" } }],
          },
          finish_reason: null,
        },
      ],
    };
    yield {
      created: 1,
      id: "c",
      model: "m",
      choices: [
        {
          index: 0,
          delta: { tool_calls: [{ index: 0, function: { arguments: "}" } }] },
          finish_reason: "tool_calls",
        },
      ],
    };
  }
  const provider = new HuggingFaceProvider(
    { apiKey: "test" },
    fakeClients({ chatCompletionStream: vi.fn().mockReturnValue(stream()) }),
  );
  const result = await provider.completion({
    model: "m",
    messages: [{ role: "user", content: "hi" }],
    stream: true,
  });
  if (!(Symbol.asyncIterator in result)) throw new Error("expected stream");
  const chunks = [];
  for await (const chunk of result) chunks.push(chunk);
  expect(chunks[0]?.choices[0]?.delta.toolCalls?.[0]?.id).toBe("call");
  expect(chunks[1]?.choices[0]?.delta.toolCalls?.[0]).toEqual({
    index: 0,
    function: { arguments: "}" },
  });
});
