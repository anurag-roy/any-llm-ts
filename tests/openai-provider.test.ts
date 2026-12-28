import { isString, parseJsonObject } from "../src/utils.js";
import OpenAI from "openai";
import { fileURLToPath } from "node:url";
import { afterEach, describe, expect, it, vi } from "vitest";

import {
  AnyLLM,
  AuthenticationError,
  BatchNotCompleteError,
  MissingApiKeyError,
  ProviderError,
  UnsupportedOperationError,
  UnsupportedParameterError,
} from "../src/index.js";
import {
  AzureOpenAIProvider,
  OpenAIProvider,
  createOpenAIProvider,
} from "../src/providers/openai.js";
import type { ChatCompletionChunk } from "../src/types.js";

const config = {
  apiBase: "https://provider.example/v1",
  capabilities: { batch: true },
  documentationUrl: "https://provider.example/docs",
  envApiBase: "TEST_API_BASE",
  envApiKey: "TEST_API_KEY",
  name: "test-openai",
};

interface OpenAITestOverrides {
  audio?: object;
  batches?: object;
  chat?: object;
  embeddings?: object;
  files?: object;
  images?: object;
  models?: object;
  moderations?: object;
  responses?: object;
}

function fakeClient(overrides: OpenAITestOverrides = {}): OpenAI {
  return Object.assign(new OpenAI({ apiKey: "test" }), {
    audio: {
      speech: { create: vi.fn() },
      transcriptions: { create: vi.fn() },
    },
    batches: {
      cancel: vi.fn(),
      create: vi.fn(),
      list: vi.fn(),
      retrieve: vi.fn(),
    },
    chat: { completions: { create: vi.fn() } },
    embeddings: { create: vi.fn() },
    files: { content: vi.fn(), create: vi.fn() },
    images: { edit: vi.fn(), generate: vi.fn() },
    models: { list: vi.fn() },
    moderations: { create: vi.fn() },
    responses: { create: vi.fn() },
    ...overrides,
  });
}

function completionResponse() {
  return {
    choices: [
      {
        finish_reason: "tool_calls",
        index: 0,
        logprobs: null,
        message: {
          content: null,
          reasoning_content: "thinking",
          role: "assistant",
          tool_calls: [
            {
              function: { arguments: '{"city":"Paris"}', name: "weather" },
              id: "call-1",
              type: "function",
            },
          ],
        },
      },
    ],
    created: 100,
    id: "chat-1",
    model: "model-a",
    object: "chat.completion",
    service_tier: "default",
    system_fingerprint: "fp-1",
    usage: {
      completion_tokens: 5,
      completion_tokens_details: { reasoning_tokens: 2 },
      prompt_tokens: 7,
      prompt_tokens_details: { cached_tokens: 3 },
      queue_time: 0.1,
      prompt_time: 0.2,
      completion_time: 0.3,
      total_time: 0.6,
      total_tokens: 12,
    },
  };
}

afterEach(() => {
  delete process.env.TEST_API_BASE;
  delete process.env.TEST_API_KEY;
  delete process.env.AZURE_OPENAI_AD_TOKEN;
  delete process.env.AZURE_OPENAI_API_KEY;
  delete process.env.AZURE_OPENAI_ENDPOINT;
  delete process.env.OPENAI_API_VERSION;
});

describe("OpenAI-compatible terminal stream guarantees", () => {
  const payload = { created: 1, id: "test", model: "model" };
  const params = {
    messages: [{ content: "hello", role: "user" as const }],
    model: "model",
    stream: true as const,
  };
  function mockStream(...chunks: unknown[]) {
    async function* stream() {
      yield* chunks;
    }
    return new OpenAIProvider(
      config,
      { apiKey: "test" },
      fakeClient({
        chat: { completions: { create: vi.fn().mockResolvedValue(stream()) } },
      }),
    );
  }

  it("rejects incomplete multi-choice streams after yielding received chunks", async () => {
    const provider = mockStream(
      {
        ...payload,
        choices: [
          { index: 0, delta: { content: "a" }, finish_reason: "stop" },
          { index: 1, delta: { content: "b" }, finish_reason: null },
        ],
      },
      {
        ...payload,
        choices: [],
        usage: { prompt_tokens: 1, completion_tokens: 2, total_tokens: 3 },
      },
    );
    const result = await provider.completion(params);
    if (!(Symbol.asyncIterator in result)) throw new Error("Expected stream");
    const iterator = result[Symbol.asyncIterator]();
    expect((await iterator.next()).done).toBe(false);
    expect((await iterator.next()).done).toBe(false);
    await expect(iterator.next()).rejects.toThrow(/finish_reason.*1/u);
  });

  it("does not reopen a completed choice on trailing usage", async () => {
    const provider = mockStream(
      { ...payload, choices: [{ index: 0, delta: { content: "a" }, finish_reason: null }] },
      { ...payload, choices: [{ index: 0, finish_reason: "stop" }] },
      {
        ...payload,
        choices: [{ index: 0, delta: {}, finish_reason: null }],
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      },
    );
    const result = await provider.completion(params);
    if (!(Symbol.asyncIterator in result)) throw new Error("Expected stream");
    const values = [];
    for await (const chunk of result) values.push(chunk);
    expect(values).toMatchObject([
      { choices: [{ delta: { content: "a" } }] },
      { choices: [{ finishReason: "stop" }] },
      { usage: { totalTokens: 2 } },
    ]);
  });

  it("normalizes error payloads instead of yielding empty choices", async () => {
    const provider = mockStream(
      { ...payload, choices: [{ index: 0, delta: { content: "start" } }] },
      { error: { message: "slow down", code: 429 } },
    );
    const result = await provider.completion(params);
    if (!(Symbol.asyncIterator in result)) throw new Error("Expected stream");
    const iterator = result[Symbol.asyncIterator]();
    expect((await iterator.next()).done).toBe(false);
    await expect(iterator.next()).rejects.toMatchObject({
      message: "slow down",
      name: "RateLimitError",
      statusCode: 429,
      provider: "test-openai",
    });
  });

  it("allows consumers to stop reading a partial stream", async () => {
    const provider = mockStream({
      ...payload,
      choices: [{ index: 0, delta: { content: "start" } }],
    });
    const result = await provider.completion(params);
    if (!(Symbol.asyncIterator in result)) throw new Error("Expected stream");
    const iterator = result[Symbol.asyncIterator]();
    expect((await iterator.next()).done).toBe(false);
    await expect(iterator.return?.()).resolves.toMatchObject({ done: true });
  });
});

describe("OpenAI-compatible provider", () => {
  it("advertises image edit on the OpenAI provider", () => {
    expect(createOpenAIProvider({ apiKey: "secret" }).metadata.capabilities.imageEdit).toBe(true);
  });

  it("normalizes non-streaming completions and request parameters", async () => {
    const create = vi.fn().mockResolvedValue(completionResponse());
    const provider = new OpenAIProvider(
      config,
      {},
      fakeClient({ chat: { completions: { create } } }),
    );
    const response = await provider.completion({
      frequencyPenalty: 0.2,
      maxTokens: 200,
      messages: [
        { content: "system", role: "system" },
        {
          content: null,
          role: "assistant",
          toolCalls: [
            {
              function: { arguments: "{}", name: "old_call" },
              id: "old-1",
              type: "function",
            },
          ],
        },
        { content: "done", role: "tool", toolCallId: "old-1" },
      ],
      model: "model-a",
      providerOptions: {
        messages: [{ content: "overridden", role: "user" }],
        metadata: { trace: "one" },
        model: "overridden",
        stream: true,
      },
      reasoningEffort: "high",
      serviceTier: "priority",
      temperature: 0.4,
      tools: [
        {
          function: { name: "weather", parameters: { type: "object" } },
          type: "function",
        },
      ],
    });

    expect(create).toHaveBeenCalledWith(
      expect.objectContaining({
        frequency_penalty: 0.2,
        max_completion_tokens: 200,
        metadata: { trace: "one" },
        reasoning_effort: "high",
        service_tier: "priority",
        stream: false,
        temperature: 0.4,
      }),
    );
    const request = parseJsonObject(create.mock.calls[0]?.[0]);
    expect(request.model).toBe("model-a");
    expect(request.n).toBeUndefined();
    expect(request.stream).toBe(false);
    expect(request.messages[0].content).toBe("system");
    expect(request.messages[1].tool_calls[0].function.name).toBe("old_call");
    expect(request.messages[2].tool_call_id).toBe("old-1");
    expect(response).toMatchObject({
      choices: [
        {
          finishReason: "tool_calls",
          message: {
            reasoning: "thinking",
            toolCalls: [{ function: { name: "weather" }, id: "call-1" }],
          },
        },
      ],
      provider: "test-openai",
      serviceTier: "default",
      systemFingerprint: "fp-1",
      usage: {
        completionTime: 0.3,
        completionTokens: 5,
        promptTime: 0.2,
        promptTokens: 7,
        promptTokensDetails: { cachedTokens: 3, cached_tokens: 3 },
        queueTime: 0.1,
        totalTime: 0.6,
        totalTokens: 12,
      },
    });
  });

  it("keeps only string metadata on a chat completion", async () => {
    const create = vi.fn().mockResolvedValue({
      ...completionResponse(),
      metadata: {
        region: "eu-north1",
        weight_versions: [{ end: 57, start: 0, version: "default" }],
      },
    });
    const provider = new OpenAIProvider(
      config,
      {},
      fakeClient({ chat: { completions: { create } } }),
    );

    const response = await provider.completion({
      messages: [{ content: "Hello", role: "user" }],
      model: "deepseek-ai/DeepSeek-V4.1-Flash",
    });

    expect(response).toMatchObject({
      choices: [{ message: { content: null } }],
      metadata: { region: "eu-north1" },
    });
  });

  it("drops a chat completion metadata object that has no string values", async () => {
    const create = vi.fn().mockResolvedValue({
      choices: [
        {
          finish_reason: "stop",
          index: 0,
          message: { content: '{"answer":"Earth"}', role: "assistant" },
        },
      ],
      created: 0,
      id: "chatcmpl-nebius",
      metadata: { weight_versions: [{ end: 57, start: 0, version: "default" }] },
      model: "deepseek-ai/DeepSeek-V4.1-Flash",
    });
    const provider = new OpenAIProvider(
      config,
      {},
      fakeClient({ chat: { completions: { create } } }),
    );

    const response = await provider.completion({
      messages: [{ content: "Hello", role: "user" }],
      model: "deepseek-ai/DeepSeek-V4.1-Flash",
    });

    expect(response).toMatchObject({
      choices: [{ message: { content: '{"answer":"Earth"}' } }],
      metadata: {},
    });
  });

  it("keeps cached token details from nested or top-level usage fields", async () => {
    const create = vi
      .fn()
      .mockResolvedValueOnce({
        ...completionResponse(),
        usage: {
          completion_tokens: 5,
          completion_tokens_details: { reasoning_tokens: 5 },
          prompt_tokens: 10439,
          prompt_tokens_details: { cached_tokens: 10368 },
          total_tokens: 10444,
        },
      })
      .mockResolvedValueOnce({
        ...completionResponse(),
        usage: {
          cached_tokens: 64,
          completion_tokens: 1,
          prompt_tokens: 100,
          prompt_tokens_details: { cached_tokens: null },
          total_tokens: 101,
        },
      });
    const provider = new OpenAIProvider(
      config,
      {},
      fakeClient({ chat: { completions: { create } } }),
    );
    const nested = await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "model-a",
    });
    expect(Symbol.asyncIterator in nested).toBe(false);
    if (!(Symbol.asyncIterator in nested)) {
      expect(nested.usage).toMatchObject({
        completionTokens: 5,
        completionTokensDetails: { reasoning_tokens: 5 },
        promptTokens: 10439,
        promptTokensDetails: { cachedTokens: 10368 },
        totalTokens: 10444,
      });
    }
    const fallback = await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "model-a",
    });
    expect(Symbol.asyncIterator in fallback).toBe(false);
    if (!(Symbol.asyncIterator in fallback)) {
      expect(fallback.usage?.promptTokensDetails).toMatchObject({ cachedTokens: 64 });
    }
  });

  it("does not send an unset n to chat completions", async () => {
    const create = vi.fn().mockResolvedValue(completionResponse());
    const provider = new OpenAIProvider(
      config,
      {},
      fakeClient({ chat: { completions: { create } } }),
    );

    await provider.completion({
      messages: [{ content: "Hello", role: "user" }],
      model: "model-a",
    });

    expect(create).toHaveBeenCalled();
    expect(parseJsonObject(create.mock.calls[0]?.[0]).n).toBeUndefined();
  });

  it("does not send n=1 to chat completions", async () => {
    const create = vi.fn().mockResolvedValue(completionResponse());
    const provider = new OpenAIProvider(
      config,
      {},
      fakeClient({ chat: { completions: { create } } }),
    );

    await provider.completion({
      messages: [{ content: "Hello", role: "user" }],
      model: "model-a",
      n: 1,
    });

    expect(create).toHaveBeenCalled();
    expect(parseJsonObject(create.mock.calls[0]?.[0]).n).toBeUndefined();
  });

  it("forwards n greater than 1 to chat completions", async () => {
    const create = vi.fn().mockResolvedValue(completionResponse());
    const provider = new OpenAIProvider(
      config,
      {},
      fakeClient({ chat: { completions: { create } } }),
    );

    await provider.completion({
      messages: [{ content: "Hello", role: "user" }],
      model: "model-a",
      n: 2,
    });

    expect(parseJsonObject(create.mock.calls[0]?.[0]).n).toBe(2);
  });

  it("keeps google extraContent, drops other side-channels, and does not send is_error", async () => {
    const create = vi.fn().mockResolvedValue(completionResponse());
    const provider = new OpenAIProvider(
      config,
      {},
      fakeClient({ chat: { completions: { create } } }),
    );
    await provider.completion({
      messages: [
        {
          content: null,
          extraContent: {
            anthropic: { signature: "sig-abc" },
            google: { thoughtSignature: "sig" },
          },
          reasoning: "call the tool",
          role: "assistant",
          toolCalls: [
            {
              extraContent: {
                anthropic: { signature: "drop" },
                google: { thoughtSignature: "tool-sig" },
              },
              function: { arguments: "{}", name: "screenshot" },
              id: "toolu_1",
              type: "function",
            },
          ],
        },
        {
          content: "partial capture:",
          isError: true,
          role: "tool",
          toolCallId: "toolu_1",
        },
      ],
      model: "model-a",
    });
    const request = parseJsonObject(create.mock.calls[0]?.[0]);
    expect(request.messages[0]).toMatchObject({
      extra_content: { google: { thoughtSignature: "sig" } },
      reasoning_content: "call the tool",
    });
    expect(request.messages[0]).not.toHaveProperty("is_error");
    expect(request.messages[0].extra_content).not.toHaveProperty("anthropic");
    expect(request.messages[0].tool_calls[0]).toEqual({
      extra_content: { google: { thoughtSignature: "tool-sig" } },
      function: { arguments: "{}", name: "screenshot" },
      id: "toolu_1",
      type: "function",
    });
    expect(request.messages[1]).toEqual({
      content: "partial capture:",
      role: "tool",
      tool_call_id: "toolu_1",
    });
  });

  it("maps per-request timeout seconds to OpenAI request milliseconds", async () => {
    const create = vi.fn().mockResolvedValue(completionResponse());
    const provider = new OpenAIProvider(
      config,
      {},
      fakeClient({ chat: { completions: { create } } }),
    );
    await provider.completion({
      messages: [{ content: "hello", role: "user" }],
      model: "model-a",
      timeout: 1.25,
    });
    expect(create).toHaveBeenCalledWith(
      expect.objectContaining({ model: "model-a", stream: false }),
      { timeout: 1_250 },
    );
  });

  it("propagates abort, disables SDK retries, and exposes the dispatch boundary", async () => {
    const create = vi.fn().mockResolvedValue(completionResponse());
    const provider = new OpenAIProvider(
      config,
      {},
      fakeClient({ chat: { completions: { create } } }),
    );
    const controller = new AbortController();
    const evidence: object[] = [];

    await provider.completion(
      {
        messages: [{ content: "hello", role: "user" }],
        model: "model-a",
      },
      {
        onDispatch: (event) => evidence.push(event),
        retryPolicy: "none",
        signal: controller.signal,
      },
    );

    expect(create).toHaveBeenCalledWith(
      expect.objectContaining({ model: "model-a", stream: false }),
      { maxRetries: 0, signal: controller.signal },
    );
    expect(evidence).toEqual([
      {
        boundary: "provider_sdk",
        operation: "completion",
        providerId: "test-openai",
      },
    ]);
  });

  it("normalizes completion streams and protects iteration errors", async () => {
    async function* chunks() {
      yield {
        choices: [
          {
            delta: {
              content: "Hel",
              reasoning: "why",
              role: "assistant",
              tool_calls: [
                {
                  function: { arguments: "{", name: "weather" },
                  id: "call-1",
                  index: 0,
                  type: "function",
                },
              ],
            },
            finish_reason: null,
            index: 0,
          },
        ],
        created: "101",
        id: "chunk-1",
        model: "model-a",
      };
      throw { message: "stream broke", status: 500 };
    }

    const create = vi.fn().mockResolvedValue(chunks());
    const provider = new OpenAIProvider(
      config,
      {},
      fakeClient({ chat: { completions: { create } } }),
    );
    const controller = new AbortController();
    const evidence: object[] = [];
    const result = await provider.completion(
      {
        messages: [{ content: "Hi", role: "user" }],
        model: "model-a",
        stream: true,
      },
      {
        onDispatch: (event) => evidence.push(event),
        retryPolicy: "none",
        signal: controller.signal,
      },
    );
    expect(create).toHaveBeenCalledWith(
      expect.objectContaining({ model: "model-a", stream: true }),
      { maxRetries: 0, signal: controller.signal },
    );
    expect(evidence).toHaveLength(1);
    // SAFETY: This test double implements the provider surface exercised by this test.
    const iterator = (result as AsyncIterable<ChatCompletionChunk>)[Symbol.asyncIterator]();
    const first = await iterator.next();
    expect(first.value).toMatchObject({
      choices: [
        {
          delta: {
            content: "Hel",
            reasoning: "why",
            toolCalls: [{ function: { arguments: "{", name: "weather" }, index: 0 }],
          },
        },
      ],
      created: 101,
      object: "chat.completion.chunk",
      provider: "test-openai",
    });
    await expect(iterator.next()).rejects.toBeInstanceOf(ProviderError);
  });

  it("closes the SDK stream when a completion stream is closed before the first read", async () => {
    const abort = vi.fn();
    const sdkStream = {
      controller: { abort },
      async *[Symbol.asyncIterator]() {
        yield {
          choices: [{ delta: { content: "Hi" }, finish_reason: null, index: 0 }],
          created: 1,
          id: "chunk-1",
          model: "model-a",
        };
      },
    };
    const create = vi.fn().mockResolvedValue(sdkStream);
    const provider = new OpenAIProvider(
      config,
      {},
      fakeClient({ chat: { completions: { create } } }),
    );
    const result = await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "model-a",
      stream: true,
    });
    // SAFETY: completion() is overloaded; stream: true yields an async iterable of chunks.
    const iterator = (result as AsyncIterable<ChatCompletionChunk>)[Symbol.asyncIterator]();
    await iterator.return?.();
    expect(abort).toHaveBeenCalled();
  });

  it("closes the SDK stream when a Responses stream is closed before the first read", async () => {
    const abort = vi.fn();
    const sdkStream = {
      controller: { abort },
      async *[Symbol.asyncIterator]() {
        yield { type: "response.created" };
      },
    };
    const create = vi.fn().mockResolvedValue(sdkStream);
    const provider = new OpenAIProvider(
      { ...config, capabilities: { responses: true } },
      {},
      fakeClient({ responses: { create } }),
    );
    const result = await provider.responses({
      input: "Hi",
      model: "model-a",
      stream: true,
    });
    // SAFETY: responses() is overloaded; stream: true yields an async iterable of events.
    const iterator = (result as AsyncIterable<{ type: string }>)[Symbol.asyncIterator]();
    await iterator.return?.();
    expect(abort).toHaveBeenCalled();
  });

  it("preserves OpenAI-typed safety refusals", async () => {
    const create = vi.fn().mockResolvedValue({
      choices: [
        {
          finish_reason: "content_filter",
          index: 0,
          message: {
            content: null,
            refusal: "I can't help with that.",
            role: "assistant",
          },
        },
      ],
      created: 100,
      id: "chat-refused",
      model: "model-a",
    });
    const provider = new OpenAIProvider(
      config,
      {},
      fakeClient({ chat: { completions: { create } } }),
    );
    const response = await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "model-a",
    });
    expect(response).toMatchObject({
      choices: [
        {
          finishReason: "content_filter",
          message: { content: null, refusal: "I can't help with that." },
        },
      ],
    });
  });

  it("rejects empty conversations before making a request", async () => {
    const create = vi.fn();
    const provider = new OpenAIProvider(
      config,
      {},
      fakeClient({ chat: { completions: { create } } }),
    );
    const evidence: object[] = [];
    await expect(
      provider.completion(
        { messages: [], model: "model-a" },
        { onDispatch: (event) => evidence.push(event), retryPolicy: "none" },
      ),
    ).rejects.toThrow("messages array cannot be empty");
    expect(create).not.toHaveBeenCalled();
    expect(evidence).toEqual([]);
  });

  it("passes through responses and wraps streaming responses", async () => {
    async function* events(): AsyncIterable<{ type: string }> {
      yield { type: "response.output_text.delta" };
    }
    const create = vi
      .fn()
      .mockResolvedValueOnce({ id: "response-1" })
      .mockResolvedValueOnce(events());
    const provider = new OpenAIProvider(config, {}, fakeClient({ responses: { create } }));
    await expect(
      provider.responses({
        input: "hello",
        maxOutputTokens: 123,
        model: "model-a",
        previousResponseId: "response-0",
        responseFormat: {
          name: "answer",
          schema: { type: "object" },
          type: "json_schema",
        },
        tools: [
          {
            function: {
              description: "Get weather",
              name: "weather",
              parameters: { type: "object" },
            },
            type: "function",
          },
        ],
        topP: 0.8,
      }),
    ).resolves.toEqual({ id: "response-1" });
    expect(create).toHaveBeenNthCalledWith(
      1,
      expect.objectContaining({
        max_output_tokens: 123,
        previous_response_id: "response-0",
        stream: false,
        text: {
          format: {
            name: "answer",
            schema: { type: "object" },
            type: "json_schema",
          },
        },
        tools: [
          {
            description: "Get weather",
            name: "weather",
            parameters: { type: "object" },
            type: "function",
          },
        ],
        top_p: 0.8,
      }),
    );
    const stream = await provider.responses({
      input: "hello",
      model: "model-a",
      stream: true,
    });
    const values = [];
    // SAFETY: This test double implements the provider surface exercised by this test.
    for await (const event of stream as AsyncIterable<unknown>) values.push(event);
    expect(values).toEqual([{ type: "response.output_text.delta" }]);
  });

  it("normalizes embeddings", async () => {
    const create = vi.fn().mockResolvedValue({
      data: [{ embedding: [0.1, 0.2], index: 0, object: "embedding" }],
      model: "embed-a",
      object: "list",
      usage: { prompt_tokens: 2, total_tokens: 2 },
    });
    const provider = new OpenAIProvider(config, {}, fakeClient({ embeddings: { create } }));
    await expect(
      provider.embedding({ dimensions: 2, input: "hello", model: "embed-a" }),
    ).resolves.toMatchObject({
      data: [{ embedding: [0.1, 0.2], index: 0 }],
      provider: "test-openai",
      usage: { promptTokens: 2, totalTokens: 2 },
    });
  });

  it("normalizes model pages", async () => {
    const page = {
      async *[Symbol.asyncIterator]() {
        yield {
          created: 123,
          id: "model-a",
          object: "model",
          owned_by: "provider",
        };
      },
    };
    const provider = new OpenAIProvider(
      config,
      {},
      fakeClient({ models: { list: vi.fn().mockResolvedValue(page) } }),
    );
    await expect(provider.listModels({ limit: 1 })).resolves.toMatchObject([
      { created: 123, id: "model-a", ownedBy: "provider" },
    ]);
  });

  it("reads the served context window from model listings", async () => {
    const page = {
      async *[Symbol.asyncIterator]() {
        yield { id: "plain" };
        yield { context_length: 512_000, id: "router", max_model_len: 256_000 };
        yield { id: "engine", max_model_len: 8192 };
        yield { context_window: "128k", id: "malformed" };
      },
    };
    const provider = new OpenAIProvider(
      config,
      {},
      fakeClient({ models: { list: vi.fn().mockResolvedValue(page) } }),
    );
    const models = await provider.listModels();
    expect(models).toMatchObject([
      { id: "plain" },
      { contextWindow: 256_000, id: "router" },
      { contextWindow: 8192, id: "engine" },
      { id: "malformed" },
    ]);
    expect(models[0]).not.toHaveProperty("contextWindow");
    expect(models[3]).not.toHaveProperty("contextWindow");
  });

  it("fills the model fields a gateway listing omits", async () => {
    const page = {
      async *[Symbol.asyncIterator]() {
        yield {
          context_length: 1_024_000,
          created: 1_786_665_600,
          id: "glm-5.3",
          name: "GLM-5.3",
          object: "model",
        };
        yield { id: "bare-model" };
        yield {
          created: 1_687_882_411,
          id: "gpt-4",
          object: "model",
          owned_by: "openai",
        };
      },
    };
    const provider = new OpenAIProvider(
      config,
      {},
      fakeClient({ models: { list: vi.fn().mockResolvedValue(page) } }),
    );
    await expect(provider.listModels()).resolves.toMatchObject([
      {
        contextWindow: 1_024_000,
        created: 1_786_665_600,
        id: "glm-5.3",
        object: "model",
        ownedBy: "unknown",
      },
      { created: 0, id: "bare-model", object: "model", ownedBy: "unknown" },
      { created: 1_687_882_411, id: "gpt-4", ownedBy: "openai" },
    ]);
  });

  it("normalizes image, transcription, speech, and moderation operations", async () => {
    const image = vi.fn().mockResolvedValue({
      created: 123,
      data: [
        {
          b64_json: "abc",
          revised_prompt: "better",
          url: "https://example.com/image.png",
        },
      ],
    });
    const transcription = vi.fn().mockResolvedValue({ text: "transcribed" });
    const speech = vi.fn().mockResolvedValue(new Response(new Uint8Array([1, 2, 3])));
    const moderation = vi.fn().mockResolvedValue({
      id: "mod-1",
      model: "omni-moderation-latest",
      results: [
        {
          categories: { harassment: false, unknown: null },
          category_applied_input_types: { harassment: ["text"], unknown: null },
          category_scores: { harassment: 0.01, unknown: null },
          flagged: false,
        },
      ],
    });
    const provider = new OpenAIProvider(
      config,
      {},
      fakeClient({
        audio: {
          speech: { create: speech },
          transcriptions: { create: transcription },
        },
        images: { edit: vi.fn(), generate: image },
        moderations: { create: moderation },
      }),
    );

    await expect(
      provider.imageGeneration({
        model: "image-a",
        prompt: "cat",
        responseFormat: "b64_json",
        style: "vivid",
        user: "user-1",
      }),
    ).resolves.toMatchObject({
      data: [{ b64Json: "abc", revisedPrompt: "better" }],
      provider: "test-openai",
    });
    await expect(
      provider.transcription({ file: new Blob(["audio"]), model: "whisper" }),
    ).resolves.toMatchObject({
      provider: "test-openai",
      text: "transcribed",
    });
    await expect(
      provider.speech({ input: "hello", model: "tts", voice: "alloy" }),
    ).resolves.toEqual(new Uint8Array([1, 2, 3]));
    expect(image).toHaveBeenCalledWith(
      expect.objectContaining({
        response_format: "b64_json",
        style: "vivid",
        user: "user-1",
      }),
    );

    const edit = vi.fn().mockResolvedValue({
      created: 124,
      data: [{ b64_json: "edited" }],
    });
    const editor = new OpenAIProvider(
      config,
      {},
      fakeClient({ images: { edit, generate: vi.fn() } }),
    );
    const png = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00]);
    await expect(
      editor.imageEdit({ image: png, model: "gpt-image-1", prompt: "make it blue" }),
    ).resolves.toMatchObject({
      data: [{ b64Json: "edited" }],
      provider: "test-openai",
    });
    expect(edit).toHaveBeenCalledWith(
      expect.objectContaining({
        model: "gpt-image-1",
        prompt: "make it blue",
      }),
    );
    await expect(provider.moderation({ includeRaw: true, input: "hello" })).resolves.toMatchObject({
      id: "mod-1",
      model: "omni-moderation-latest",
      results: [
        {
          categories: { harassment: false },
          categoryAppliedInputTypes: { harassment: ["text"] },
          categoryScores: { harassment: 0.01 },
          flagged: false,
          providerRaw: { flagged: false },
        },
      ],
    });
  });

  it("names in-memory transcription uploads from filename or sniffed bytes", async () => {
    const transcription = vi.fn().mockResolvedValue({ text: "ok" });
    const provider = new OpenAIProvider(
      config,
      {},
      fakeClient({
        audio: {
          speech: { create: vi.fn() },
          transcriptions: { create: transcription },
        },
      }),
    );
    const flac = new Uint8Array([0x66, 0x4c, 0x61, 0x43, 0x00]);
    await provider.transcription({ file: flac, model: "whisper" });
    const uploaded = transcription.mock.calls[0]?.[0]?.file;
    expect(uploaded).toBeInstanceOf(File);
    expect(uploaded).toMatchObject({ name: "audio.flac", type: "audio/flac" });

    await provider.transcription({
      file: new Blob([flac]),
      filename: "voice.bin",
      mimeType: "audio/flac",
      model: "whisper",
    });
    const named = transcription.mock.calls[1]?.[0]?.file;
    expect(named).toBeInstanceOf(File);
    expect(named).toMatchObject({ name: "voice.bin.flac" });
  });

  it("honors maxRetries on the OpenAI SDK client", () => {
    class InspectableOpenAIProvider extends OpenAIProvider {
      clientMaxRetries(): number {
        return this.client.maxRetries;
      }
    }
    const provider = new InspectableOpenAIProvider(config, { apiKey: "secret", maxRetries: 0 });
    expect(provider.clientMaxRetries()).toBe(0);
  });

  it("accepts plain-text transcription responses", async () => {
    const provider = new OpenAIProvider(
      config,
      {},
      fakeClient({
        audio: {
          speech: { create: vi.fn() },
          transcriptions: { create: vi.fn().mockResolvedValue("ok") },
        },
      }),
    );
    await expect(
      provider.transcription({ file: new Blob(), model: "whisper" }),
    ).resolves.toMatchObject({ text: "ok" });
  });

  it("supports the OpenAI batch lifecycle and normalizes batch objects", async () => {
    const rawBatch = {
      cancelled_at: 90,
      cancelling_at: 89,
      completed_at: 110,
      completion_window: "24h",
      created_at: 100,
      endpoint: "/v1/chat/completions",
      error_file_id: "file-errors",
      errors: { data: [{ code: "warning" }] },
      expired_at: 120,
      expires_at: 130,
      failed_at: 115,
      finalizing_at: 109,
      id: "batch-1",
      in_progress_at: 101,
      input_file_id: "file-input",
      metadata: { project: "test" },
      model: "model-a",
      object: "batch",
      output_file_id: null,
      request_counts: { completed: 1, failed: 0, total: 1 },
      status: "completed",
      usage: { input_tokens: 10 },
    };
    const files = {
      content: vi.fn(),
      create: vi.fn().mockResolvedValue({ id: "file-input" }),
    };
    const batches = {
      cancel: vi.fn().mockResolvedValue({ ...rawBatch, status: "cancelling" }),
      create: vi.fn().mockResolvedValue(rawBatch),
      list: vi.fn().mockResolvedValue({ data: [rawBatch, { status: "unexpected" }] }),
      retrieve: vi.fn().mockResolvedValue(rawBatch),
    };
    const provider = new OpenAIProvider(config, {}, fakeClient({ batches, files }));
    const inputFilePath = fileURLToPath(new URL("./fixtures/batch.jsonl", import.meta.url));

    await expect(
      provider.createBatch({
        completionWindow: "24h",
        endpoint: "/v1/chat/completions",
        inputFilePath,
        metadata: { project: "test" },
        providerOptions: { extra: true },
      }),
    ).resolves.toMatchObject({
      completionWindow: "24h",
      createdAt: 100,
      id: "batch-1",
      provider: "test-openai",
      requestCounts: { completed: 1, failed: 0, total: 1 },
      status: "completed",
    });
    expect(files.create).toHaveBeenCalledWith(expect.objectContaining({ purpose: "batch" }));
    expect(batches.create).toHaveBeenCalledWith(
      expect.objectContaining({
        endpoint: "/v1/chat/completions",
        extra: true,
        input_file_id: "file-input",
      }),
    );
    await expect(provider.retrieveBatch("batch-1", { request: true })).resolves.toMatchObject({
      id: "batch-1",
    });
    await expect(provider.cancelBatch("batch-1")).resolves.toMatchObject({
      status: "cancelling",
    });
    await expect(provider.listBatches({ after: "batch-0", limit: 5 })).resolves.toMatchObject([
      { id: "batch-1" },
      {
        completionWindow: "24h",
        createdAt: 0,
        endpoint: "/v1/chat/completions",
        id: "",
        status: "in_progress",
      },
    ]);
    expect(batches.retrieve).toHaveBeenCalledWith("batch-1", { request: true });
    expect(batches.list).toHaveBeenCalledWith({ after: "batch-0", limit: 5 });
  });

  it("routes Messages tools and enabled thinking through Responses", async () => {
    const create = vi.fn().mockResolvedValue({
      id: "resp-1",
      model: "gpt-5",
      output: [
        { summary: [{ text: "plan", type: "summary_text" }], type: "reasoning" },
        { content: [{ text: "done", type: "output_text" }], type: "message" },
        {
          arguments: '{"city":"Paris"}',
          call_id: "call_1",
          name: "weather",
          type: "function_call",
        },
      ],
      status: "completed",
      usage: { input_tokens: 4, output_tokens: 2 },
    });
    const provider = new OpenAIProvider(
      {
        ...config,
        capabilities: { responses: true },
        messagesToolsThinkingViaResponses: true,
      },
      {},
      fakeClient({ responses: { create } }),
    );
    await expect(
      provider.messages({
        maxTokens: 64,
        messages: [{ content: "hi", role: "user" }],
        model: "gpt-5",
        thinking: { budgetTokens: 8192, type: "enabled" },
        tools: [{ inputSchema: { type: "object" }, name: "weather" }],
      }),
    ).resolves.toMatchObject({
      content: [
        { thinking: "plan", type: "thinking" },
        { text: "done", type: "text" },
        { id: "call_1", name: "weather", type: "tool_use" },
      ],
      stopReason: "tool_use",
    });
    expect(create).toHaveBeenCalledWith(
      expect.objectContaining({
        reasoning: { effort: "medium", summary: "auto" },
        tools: [expect.objectContaining({ name: "weather", type: "function" })],
      }),
    );
  });

  it("refuses stopSequences when Messages tools and thinking use Responses", async () => {
    const provider = new OpenAIProvider(
      {
        ...config,
        capabilities: { responses: true },
        messagesToolsThinkingViaResponses: true,
      },
      {},
      fakeClient(),
    );
    await expect(
      provider.messages({
        maxTokens: 16,
        messages: [{ content: "hi", role: "user" }],
        model: "gpt-5",
        stopSequences: ["END"],
        thinking: { type: "enabled" },
        tools: [{ inputSchema: { type: "object" }, name: "weather" }],
      }),
    ).rejects.toBeInstanceOf(UnsupportedParameterError);
  });

  it("blocks batch calls for OpenAI-compatible providers without batch support", async () => {
    const provider = new OpenAIProvider(
      { ...config, capabilities: { batch: false } },
      {},
      fakeClient(),
    );
    await expect(
      provider.createBatch({
        endpoint: "/v1/chat/completions",
        inputFilePath: "input.jsonl",
      }),
    ).rejects.toBeInstanceOf(UnsupportedOperationError);
    await expect(provider.retrieveBatch("batch-1")).rejects.toBeInstanceOf(
      UnsupportedOperationError,
    );
    await expect(provider.cancelBatch("batch-1")).rejects.toBeInstanceOf(UnsupportedOperationError);
    await expect(provider.listBatches()).rejects.toBeInstanceOf(UnsupportedOperationError);
    await expect(provider.retrieveBatchResults("batch-1")).rejects.toBeInstanceOf(
      UnsupportedOperationError,
    );
  });

  it("retrieves normalized OpenAI batch results and reports incomplete batches", async () => {
    const output = [
      JSON.stringify({
        custom_id: "ok",
        response: { body: completionResponse(), status_code: 200 },
      }),
      JSON.stringify({
        custom_id: "bad",
        error: { code: "invalid", message: "Bad request" },
      }),
      JSON.stringify({ custom_id: "unexpected" }),
      "",
    ].join("\n");
    const content = vi.fn().mockResolvedValue(new Response(output));
    const retrieve = vi
      .fn()
      .mockResolvedValueOnce({
        output_file_id: "output-1",
        status: "completed",
      })
      .mockResolvedValueOnce({ status: "in_progress" })
      .mockResolvedValueOnce({ status: "completed" });
    const provider = new OpenAIProvider(
      config,
      {},
      fakeClient({
        batches: { cancel: vi.fn(), create: vi.fn(), list: vi.fn(), retrieve },
        files: { content, create: vi.fn() },
      }),
    );

    await expect(provider.retrieveBatchResults("batch-1")).resolves.toMatchObject({
      results: [
        { customId: "ok", result: { id: "chat-1", provider: "test-openai" } },
        { customId: "bad", error: { code: "invalid", message: "Bad request" } },
        {
          customId: "unexpected",
          error: { code: "unknown", message: "Unexpected response format" },
        },
      ],
    });
    await expect(provider.retrieveBatchResults("batch-2")).rejects.toBeInstanceOf(
      BatchNotCompleteError,
    );
    await expect(provider.retrieveBatchResults("batch-3")).resolves.toEqual({
      results: [],
    });
    expect(content).toHaveBeenCalledWith("output-1");
  });

  it("normalizes request failures", async () => {
    const create = vi.fn().mockRejectedValue({ message: "server down", status: 500 });
    const provider = new OpenAIProvider(
      config,
      {},
      fakeClient({ chat: { completions: { create } } }),
    );
    await expect(
      provider.completion({
        messages: [{ content: "Hi", role: "user" }],
        model: "model-a",
      }),
    ).rejects.toBeInstanceOf(ProviderError);
  });

  it("resolves configuration from environment variables", () => {
    process.env.TEST_API_BASE = "https://env.example/v1";
    process.env.TEST_API_KEY = "secret";
    const provider = new OpenAIProvider(config);
    expect(provider.metadata.apiBase).toBe("https://env.example/v1");
  });

  it("requires API keys except for explicitly keyless providers", () => {
    expect(() => new OpenAIProvider(config)).toThrow(MissingApiKeyError);
    const provider = new OpenAIProvider({ ...config, requiresApiKey: false });
    expect(provider.metadata.requiresApiKey).toBe(false);
  });
});

describe("Azure OpenAI provider", () => {
  function captureFetch() {
    const requests: URL[] = [];
    const fetchMock = vi.fn(async (input: string | URL | Request) => {
      const href = isString(input) ? input : input instanceof URL ? input.href : input.url;
      requests.push(new URL(href));
      return new Response(
        JSON.stringify({
          choices: [
            {
              finish_reason: "stop",
              index: 0,
              message: { content: "Hello from Azure", role: "assistant" },
            },
          ],
          created: 1,
          id: "chat-1",
          model: "deployment",
          object: "chat.completion",
        }),
        { headers: { "content-type": "application/json" }, status: 200 },
      );
    });
    return { fetchMock, requests };
  }

  it("requires an endpoint and API key", () => {
    expect(() => new AzureOpenAIProvider()).toThrow(MissingApiKeyError);
    process.env.AZURE_OPENAI_API_KEY = "secret";
    expect(() => new AzureOpenAIProvider()).toThrow(/requires apiBase/u);
  });

  it("constructs a generic OpenAI client at /openai/v1/", async () => {
    const { fetchMock, requests } = captureFetch();
    const provider = new AzureOpenAIProvider({
      apiBase: "https://resource.openai.azure.com",
      apiKey: "secret",
      clientOptions: { fetch: fetchMock, maxRetries: 0 },
    });
    expect(provider.metadata).toMatchObject({
      apiBase: "https://resource.openai.azure.com",
      documentationUrl: "https://learn.microsoft.com/azure/foundry/openai/api-version-lifecycle",
      name: "azureopenai",
    });
    await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "deployment",
    });
    expect(requests[0]?.origin).toBe("https://resource.openai.azure.com");
    expect(requests[0]?.pathname).toBe("/openai/v1/chat/completions");
  });

  it("normalizes endpoints that already include /openai/v1", async () => {
    const { fetchMock, requests } = captureFetch();
    const provider = new AzureOpenAIProvider({
      apiBase: "https://resource.openai.azure.com/openai/v1/",
      apiKey: "secret",
      clientOptions: { fetch: fetchMock, maxRetries: 0 },
    });
    await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "deployment",
    });
    expect(requests[0]?.pathname).toBe("/openai/v1/chat/completions");
  });

  it("rejects dated apiVersion and azureDeployment with migration guidance", () => {
    expect(
      () =>
        new AzureOpenAIProvider({
          apiBase: "https://resource.openai.azure.com",
          apiKey: "secret",
          apiVersion: "2025-01-01-preview",
        }),
    ).toThrow(UnsupportedParameterError);
    expect(
      () =>
        new AzureOpenAIProvider({
          apiBase: "https://resource.openai.azure.com",
          apiKey: "secret",
          apiVersion: "2025-01-01-preview",
        }),
    ).toThrow(/Remove the dated version/u);
    expect(
      () =>
        new AzureOpenAIProvider({
          apiBase: "https://resource.openai.azure.com",
          apiKey: "secret",
          clientOptions: { azureDeployment: "old" },
        }),
    ).toThrow(/Pass your Azure deployment name as `model`/u);
  });

  it("accepts apiVersion v1 and ignores a dated OPENAI_API_VERSION", () => {
    process.env.OPENAI_API_VERSION = "2025-03-01-preview";
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    expect(
      () =>
        new AzureOpenAIProvider({
          apiBase: "https://resource.openai.azure.com",
          apiKey: "secret",
          apiVersion: "v1",
        }),
    ).not.toThrow();
    expect(warn).toHaveBeenCalledWith(
      "Ignoring OPENAI_API_VERSION=2025-03-01-preview: the azureopenai provider always uses /openai/v1/.",
    );
    warn.mockRestore();
  });

  it("treats apiKey, azureADToken, and azureADTokenProvider as mutually exclusive", () => {
    expect(
      () =>
        new AzureOpenAIProvider({
          apiBase: "https://resource.openai.azure.com",
          apiKey: "secret",
          clientOptions: { azureADToken: "token" },
        }),
    ).toThrow(/mutually exclusive/u);
    expect(
      () =>
        new AzureOpenAIProvider({
          apiBase: "https://resource.openai.azure.com",
          clientOptions: {
            azureADToken: "token",
            azureADTokenProvider: async () => "other-token",
          },
        }),
    ).toThrow(/mutually exclusive/u);
  });

  it("does not fall back to environment credentials after an empty explicit apiKey", () => {
    process.env.AZURE_OPENAI_API_KEY = "environment-key";
    expect(
      () =>
        new AzureOpenAIProvider({
          apiBase: "https://resource.openai.azure.com",
          apiKey: "",
        }),
    ).toThrow(MissingApiKeyError);
  });

  it("accepts an Entra token or token provider instead of an API key", () => {
    expect(
      () =>
        new AzureOpenAIProvider({
          apiBase: "https://resource.openai.azure.com",
          clientOptions: { azureADTokenProvider: async () => "token" },
        }),
    ).not.toThrow();

    process.env.AZURE_OPENAI_AD_TOKEN = "token";
    expect(
      () => new AzureOpenAIProvider({ apiBase: "https://resource.openai.azure.com" }),
    ).not.toThrow();
  });

  it("adds api-version=preview on media requests unless the caller set one", async () => {
    const requests: URL[] = [];
    const fetchMock = vi.fn(async (input: string | URL | Request) => {
      const href = isString(input) ? input : input instanceof URL ? input.href : input.url;
      requests.push(new URL(href));
      return new Response(JSON.stringify({ created: 1, data: [{ b64_json: "aW1hZ2U=" }] }), {
        headers: { "content-type": "application/json" },
        status: 200,
      });
    });
    const provider = new AzureOpenAIProvider({
      apiBase: "https://resource.openai.azure.com",
      apiKey: "secret",
      clientOptions: { fetch: fetchMock, maxRetries: 0 },
    });
    await provider.imageGeneration({ model: "image-deployment", prompt: "A cat" });
    expect(requests[0]?.pathname).toBe("/openai/v1/images/generations");
    expect(requests[0]?.searchParams.get("api-version")).toBe("preview");

    requests.length = 0;
    await provider.imageGeneration({
      model: "image-deployment",
      prompt: "A cat",
      providerOptions: { extra_query: { "api-version": "v1", request: "yes" } },
    });
    expect(requests[0]?.searchParams.get("api-version")).toBe("v1");
    expect(requests[0]?.searchParams.get("request")).toBe("yes");
  });

  it("keeps Azure's own Responses reply, including cache_write_tokens", async () => {
    const requests: URL[] = [];
    const fetchMock = vi.fn(async (input: string | URL | Request) => {
      const href = isString(input) ? input : input instanceof URL ? input.href : input.url;
      requests.push(new URL(href));
      return new Response(
        JSON.stringify({
          background: false,
          created_at: 1,
          frequency_penalty: 0,
          id: "resp-test",
          model: "deployment-name",
          object: "response",
          output: [],
          parallel_tool_calls: true,
          presence_penalty: 0,
          service_tier: "default",
          status: "completed",
          store: true,
          temperature: 1,
          text: { format: { type: "text" } },
          tool_choice: "auto",
          tools: [],
          top_logprobs: 0,
          top_p: 1,
          truncation: "disabled",
          usage: {
            input_tokens: 10,
            input_tokens_details: { cache_write_tokens: 8, cached_tokens: 2 },
            output_tokens: 1,
            output_tokens_details: { reasoning_tokens: 0 },
            total_tokens: 11,
          },
        }),
        { headers: { "content-type": "application/json" }, status: 200 },
      );
    });
    const provider = new AzureOpenAIProvider({
      apiBase: "https://resource.openai.azure.com",
      apiKey: "secret",
      clientOptions: { fetch: fetchMock, maxRetries: 0 },
    });
    const response = await provider.responses({ input: "Hello", model: "deployment-name" });
    expect(requests[0]?.pathname).toBe("/openai/v1/responses");
    expect(Symbol.asyncIterator in response).toBe(false);
    expect(response).toMatchObject({
      id: "resp-test",
      usage: {
        input_tokens: 10,
        input_tokens_details: { cache_write_tokens: 8, cached_tokens: 2 },
      },
    });
  });
});

describe("per-instance unified exceptions", () => {
  const original = Object.assign(new Error("Invalid API key"), { status: 401 });

  it("normalizes provider errors by default", async () => {
    const create = vi.fn().mockRejectedValue(original);
    const provider = new OpenAIProvider(
      config,
      { apiKey: "secret" },
      fakeClient({ chat: { completions: { create } } }),
    );
    await expect(
      provider.completion({
        messages: [{ content: "hello", role: "user" }],
        model: "model-a",
      }),
    ).rejects.toBeInstanceOf(AuthenticationError);
  });

  it("keeps the original SDK error when unifiedExceptions is false", async () => {
    const create = vi.fn().mockRejectedValue(original);
    const provider = new OpenAIProvider(
      config,
      { apiKey: "secret", unifiedExceptions: false },
      fakeClient({ chat: { completions: { create } } }),
    );
    await expect(
      provider.completion({
        messages: [{ content: "hello", role: "user" }],
        model: "model-a",
      }),
    ).rejects.toBe(original);
  });

  it("still raises AnyLLMError subclasses when unification is disabled", async () => {
    const provider = new OpenAIProvider(
      config,
      { apiKey: "secret", unifiedExceptions: false },
      fakeClient(),
    );
    await expect(
      provider.rerank({ documents: ["a"], model: "r", query: "q" }),
    ).rejects.toBeInstanceOf(UnsupportedOperationError);
  });

  it("drops the cache_control extraContent side-channel on completions", async () => {
    const create = vi.fn().mockResolvedValue(completionResponse());
    const provider = new OpenAIProvider(
      config,
      {},
      fakeClient({ chat: { completions: { create } } }),
    );
    await provider.completion({
      messages: [
        {
          content: "Be brief.",
          extraContent: { cache_control: { type: "ephemeral" } },
          role: "system",
        },
        { content: "Hello", role: "user" },
      ],
      model: "gpt-5.6",
    });
    const body = JSON.stringify(create.mock.calls[0]?.[0]);
    expect(body).not.toContain("cache_control");
    expect(body).not.toContain("extra_content");
  });

  it("does not send Messages cache_control breakpoints through the OpenAI bridge", async () => {
    const create = vi.fn().mockResolvedValue(completionResponse());
    const provider = new OpenAIProvider(
      config,
      {},
      fakeClient({ chat: { completions: { create } } }),
    );
    const ephemeral = { ttl: "1h", type: "ephemeral" };
    await provider.messages({
      cacheControl: ephemeral,
      maxTokens: 100,
      messages: [
        { content: [{ cacheControl: ephemeral, text: "Hello", type: "text" }], role: "user" },
      ],
      model: "gpt-5.6",
      system: [{ cacheControl: ephemeral, text: "Be brief.", type: "text" }],
    });
    const body = JSON.stringify(create.mock.calls[0]?.[0]);
    expect(body).not.toContain("cache_control");
    expect(body).not.toContain("extra_content");
    expect(create.mock.calls[0]?.[0].messages[0]).toEqual({ content: "Be brief.", role: "system" });
  });
});

it.each(["sambanova", "together", "lmstudio"])(
  "encodes local float vectors for %s without forwarding encoding_format",
  async (name) => {
    const fetch = vi.fn<typeof globalThis.fetch>().mockImplementation(async () =>
      Response.json({
        data: [{ embedding: [1, 2], index: 0, object: "embedding" }],
        model: "embed",
        object: "list",
        usage: { prompt_tokens: 2, total_tokens: 2 },
      }),
    );
    const provider = AnyLLM.create(name, {
      apiKey: "test",
      clientOptions: { fetch },
      maxRetries: 0,
    });
    const encoded = await provider.embedding({
      model: "embed",
      input: "hi",
      encodingFormat: "base64",
      providerOptions: { encoding_format: "base64" },
    });
    expect(encoded.data[0]?.embedding).toBe("AACAPwAAAEA=");
    const requestBody = fetch.mock.calls[0]?.[1]?.body;
    if (!isString(requestBody)) throw new TypeError("expected JSON body");
    expect(JSON.parse(requestBody)).not.toHaveProperty("encoding_format");
    const plain = await provider.embedding({
      model: "embed",
      input: "hi",
      encodingFormat: "float",
    });
    expect(plain.data[0]?.embedding).toEqual([1, 2]);
  },
);

it("reports successful non-JSON bodies as provider errors", async () => {
  const provider = new OpenAIProvider(config, {
    apiKey: "test",
    clientOptions: {
      fetch: vi
        .fn()
        .mockResolvedValue(
          new Response("<html>proxy error</html>", { headers: { "content-type": "text/html" } }),
        ),
    },
  });
  await expect(
    provider.completion({ model: "model", messages: [{ role: "user", content: "hi" }] }),
  ).rejects.toBeInstanceOf(ProviderError);
});
