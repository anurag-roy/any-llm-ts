import { parseJsonObject } from "../src/utils.js";
import Anthropic from "@anthropic-ai/sdk";
import { fileURLToPath } from "node:url";
import { afterEach, describe, expect, it, vi } from "vitest";

import {
  AnyLLM,
  BatchNotCompleteError,
  MissingApiKeyError,
  ProviderError,
  UnsupportedParameterError,
} from "../src/index.js";
import { AnthropicProvider, normalizeAnthropicTypeArrays } from "../src/providers/anthropic.js";
import type {
  ChatCompletion,
  ChatCompletionChunk,
  JsonObject,
  ProviderDispatchEvidence,
} from "../src/types.js";

interface AnthropicTestOverrides {
  messages?: object;
  models?: object;
}

interface AnthropicUsageFixture {
  cache_creation_input_tokens?: number;
  cache_read_input_tokens?: number;
  inference_geo?: string;
  input_tokens: number;
  output_tokens: number;
  service_tier?: string;
}

interface AnthropicResponseFixture {
  content: JsonObject[];
  id: string;
  model: string;
  role: string;
  stop_details?: JsonObject;
  stop_reason: string | null;
  type: string;
  usage: AnthropicUsageFixture;
}

function fakeAnthropic(overrides: AnthropicTestOverrides = {}): Anthropic {
  return Object.assign(new Anthropic({ apiKey: "test" }), {
    messages: { create: vi.fn() },
    models: { list: vi.fn() },
    ...overrides,
  });
}

function anthropicResponse(): AnthropicResponseFixture {
  return {
    content: [
      {
        signature: "signature",
        thinking: "I should call a tool",
        type: "thinking",
      },
      {
        id: "tool-1",
        input: { city: "Paris" },
        name: "weather",
        type: "tool_use",
      },
      { text: "Checking now.", type: "text" },
    ],
    id: "msg-1",
    model: "claude-test",
    role: "assistant",
    stop_reason: "tool_use",
    type: "message",
    usage: {
      cache_creation_input_tokens: 2,
      cache_read_input_tokens: 3,
      input_tokens: 10,
      output_tokens: 5,
    },
  };
}

afterEach(() => {
  delete process.env.ANTHROPIC_API_KEY;
  delete process.env.ANTHROPIC_BASE_URL;
});

describe("Anthropic provider", () => {
  it("converts OpenAI-shaped conversations and normalizes responses", async () => {
    const create = vi.fn().mockResolvedValue(anthropicResponse());
    const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));
    // SAFETY: This test double implements the provider surface exercised by this test.
    const result = (await provider.completion({
      maxTokens: 4_096,
      messages: [
        { content: "You are concise.", role: "system" },
        { content: [{ text: "Use tools", type: "text" }], role: "developer" },
        {
          content: [
            { image_url: "data:image/png;base64,aGVsbG8=", type: "image_url" },
            {
              image_url: { url: "https://example.com/image.png" },
              type: "image_url",
            },
            { text: "What is the weather?", type: "text" },
          ],
          role: "user",
        },
        {
          content: "Calling",
          extraContent: { anthropic: { signature: "previous-signature" } },
          reasoning: "Previous thought",
          role: "assistant",
          toolCalls: [
            {
              function: { arguments: "not-json", name: "weather" },
              id: "old-tool",
              type: "function",
            },
          ],
        },
        { content: "Sunny", role: "tool", toolCallId: "old-tool" },
      ],
      model: "claude-test",
      providerOptions: {
        max_tokens: 1,
        messages: [{ content: "overridden", role: "user" }],
        metadata: { user_id: "123" },
        model: "overridden",
        stream: true,
      },
      reasoningEffort: "high",
      serviceTier: "auto",
      stop: "END",
      timeout: 1.5,
      toolChoice: { function: { name: "weather" }, type: "function" },
      tools: [
        {
          function: {
            description: "Get weather",
            name: "weather",
            parameters: {
              properties: { city: { type: "string" } },
              type: "object",
            },
          },
          type: "function",
        },
        { type: "provider_builtin" },
      ],
    })) as ChatCompletion;

    const request = parseJsonObject(create.mock.calls[0]?.[0]);
    expect(request).toMatchObject({
      max_tokens: 4096,
      metadata: { user_id: "123" },
      model: "claude-test",
      stop_sequences: ["END"],
      system: [
        { text: "You are concise.", type: "text" },
        { text: "Use tools", type: "text" },
      ],
      output_config: { effort: "high" },
      service_tier: "auto",
      thinking: { type: "adaptive" },
      tool_choice: { name: "weather", type: "tool" },
      tools: [{ name: "weather" }, { type: "provider_builtin" }],
    });
    expect(create.mock.calls[0]?.[1]).toEqual({ timeout: 1_500 });
    expect(request.messages[0].content[0]).toMatchObject({
      source: { data: "aGVsbG8=", media_type: "image/png", type: "base64" },
      type: "image",
    });
    expect(request.messages[0].content[1]).toMatchObject({
      source: { type: "url", url: "https://example.com/image.png" },
    });
    expect(request.messages[1].content.map((block: { type: string }) => block.type)).toEqual([
      "thinking",
      "text",
      "tool_use",
    ]);
    expect(request.messages[1].content[0]).toMatchObject({
      signature: "previous-signature",
      thinking: "Previous thought",
      type: "thinking",
    });
    expect(request.messages[1].content[1]).toEqual({ text: "Calling", type: "text" });
    expect(request.messages[1].content[2]).toMatchObject({
      input: { arguments: "not-json" },
      type: "tool_use",
    });
    expect(request.messages[2].content[0]).toMatchObject({
      tool_use_id: "old-tool",
      type: "tool_result",
    });

    expect(result).toMatchObject({
      choices: [
        {
          finishReason: "tool_calls",
          message: {
            content: "Checking now.",
            reasoning: "I should call a tool",
            extraContent: { anthropic: { signature: "signature" } },
            toolCalls: [
              {
                function: { arguments: '{"city":"Paris"}', name: "weather" },
                id: "tool-1",
              },
            ],
          },
        },
      ],
      id: "msg-1",
      provider: "anthropic",
      usage: {
        completionTokens: 5,
        promptTokens: 15,
        promptTokensDetails: { cacheWriteTokens: 2, cachedTokens: 3 },
        totalTokens: 20,
      },
    });
    expect(result.serviceTier).toBeUndefined();
    expect(result.usage?.inferenceGeo).toBeUndefined();
  });

  it("reports inference_geo and service_tier on completions", async () => {
    const payload = anthropicResponse();
    payload.usage = {
      ...payload.usage,
      inference_geo: "us",
      service_tier: "priority",
    };
    const create = vi.fn().mockResolvedValue(payload);
    const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));
    // SAFETY: The non-streaming request makes this completion result concrete in the test.
    const result = (await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "claude-test",
    })) as ChatCompletion;
    expect(result.serviceTier).toBe("priority");
    expect(result.usage).toMatchObject({ inferenceGeo: "us" });
  });

  it("reports inference_geo from message_start on the trailing usage chunk", async () => {
    async function* events(): AsyncIterable<JsonObject> {
      yield {
        message: {
          id: "msg-geo",
          model: "claude-stream",
          usage: {
            inference_geo: "us",
            input_tokens: 10,
            output_tokens: 1,
            service_tier: "standard",
          },
        },
        type: "message_start",
      };
      yield {
        delta: { text: "Hi", type: "text_delta" },
        index: 0,
        type: "content_block_delta",
      };
      yield {
        delta: { stop_reason: "end_turn" },
        type: "message_delta",
        usage: { output_tokens: 5 },
      };
      yield { type: "message_stop" };
    }
    const create = vi.fn().mockResolvedValue(events());
    const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));
    const result = await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "claude-test",
      stream: true,
    });
    const chunks: ChatCompletionChunk[] = [];
    // SAFETY: The streaming request makes this completion result an async iterable in the test.
    for await (const chunk of result as AsyncIterable<ChatCompletionChunk>) chunks.push(chunk);
    const usageChunk = chunks.find((chunk) => chunk.usage !== undefined);
    expect(usageChunk).toMatchObject({
      serviceTier: "standard",
      usage: { completionTokens: 5, inferenceGeo: "us" },
    });
  });

  it("does not fabricate empty text on a tool-only assistant turn", async () => {
    const create = vi.fn().mockResolvedValue(anthropicResponse());
    const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));
    await provider.completion({
      messages: [
        {
          content: "",
          role: "assistant",
          toolCalls: [
            {
              function: { arguments: "{}", name: "get_weather" },
              id: "toolu_1",
              type: "function",
            },
          ],
        },
        { content: "I will check the weather.", role: "assistant", toolCalls: [] },
      ],
      model: "claude-test",
    });
    const request = parseJsonObject(create.mock.calls[0]?.[0]);
    expect(request.messages[0].content.map((block: { type: string }) => block.type)).toEqual([
      "tool_use",
    ]);
    expect(request.messages[1].content).toEqual([
      { text: "I will check the weather.", type: "text" },
    ]);
  });

  it("joins string system messages and promotes developer text to system", async () => {
    const create = vi.fn().mockResolvedValue(anthropicResponse());
    const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));
    await provider.completion({
      messages: [
        { content: "First part.", role: "system" },
        { content: "Second part.", role: "developer" },
        { content: "Hello", role: "user" },
      ],
      model: "claude-test",
    });
    expect(parseJsonObject(create.mock.calls[0]?.[0]).system).toBe("First part.\nSecond part.");
  });

  it("combines mixed string and text-block system messages into text blocks", async () => {
    const create = vi.fn().mockResolvedValue(anthropicResponse());
    const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));
    await provider.completion({
      messages: [
        { content: "First part.", role: "system" },
        {
          content: [{ cacheControl: { type: "ephemeral" }, text: "Second part.", type: "text" }],
          role: "system",
        },
        { content: "Hello", role: "user" },
      ],
      model: "claude-test",
    });
    expect(parseJsonObject(create.mock.calls[0]?.[0]).system).toEqual([
      { text: "First part.", type: "text" },
      { cache_control: { type: "ephemeral" }, text: "Second part.", type: "text" },
    ]);
  });

  it("replays streamed tool calls that accumulated empty arguments as empty input", async () => {
    const create = vi.fn().mockResolvedValue(anthropicResponse());
    const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));
    await provider.completion({
      messages: [
        { content: "What time is it?", role: "user" },
        {
          content: null,
          role: "assistant",
          toolCalls: [
            { function: { arguments: "", name: "get_time" }, id: "toolu_1", type: "function" },
          ],
        },
      ],
      model: "claude-test",
    });
    expect(parseJsonObject(create.mock.calls[0]?.[0]).messages[1].content).toEqual([
      { id: "toolu_1", input: {}, name: "get_time", type: "tool_use" },
    ]);
  });

  it("nests a bare outputFormat object before the native Messages call", async () => {
    const create = vi.fn().mockResolvedValue({
      content: [{ text: '{"city_name":"Paris"}', type: "text" }],
      id: "msg-format",
      model: "claude-test",
      role: "assistant",
      stop_reason: "end_turn",
      type: "message",
      usage: { input_tokens: 1, output_tokens: 1 },
    });
    const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));
    await provider.messages({
      maxTokens: 1024,
      messages: [{ content: "Capital of France?", role: "user" }],
      model: "claude-test",
      outputFormat: { schema: { type: "object" }, type: "json_schema" },
    });
    expect(create.mock.calls[0]?.[0]).toMatchObject({
      output_config: { format: { schema: { type: "object" }, type: "json_schema" } },
    });
  });

  it("copies complete tool schemas and named custom tool_choice", async () => {
    const schema = {
      $defs: { count: { type: "integer" } },
      additionalProperties: false,
      properties: {},
      required: [],
      type: "object",
      "x-future": { enabled: false },
    };
    const create = vi.fn().mockResolvedValue({
      content: [{ text: "ok", type: "text" }],
      id: "msg-tools",
      model: "claude-test",
      role: "assistant",
      stop_reason: "end_turn",
      type: "message",
      usage: { input_tokens: 1, output_tokens: 1 },
    });
    const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));
    await provider.completion({
      messages: [{ content: "hello", role: "user" }],
      model: "claude-test",
      parallelToolCalls: false,
      toolChoice: { custom: { name: "ping" }, type: "custom" },
      tools: [{ function: { name: "ping", parameters: schema }, type: "function" }],
    });
    const request = parseJsonObject(create.mock.calls[0]?.[0]);
    expect(request.tool_choice).toEqual({
      disable_parallel_tool_use: true,
      name: "ping",
      type: "tool",
    });
    expect(request.tools).toMatchObject([
      {
        input_schema: schema,
        name: "ping",
      },
    ]);
    expect(request.tools?.[0]?.input_schema).not.toBe(schema);
    schema.additionalProperties = true;
    expect(request.tools?.[0]?.input_schema).toMatchObject({ additionalProperties: false });
  });

  it("forwards container continuity on the native Messages request", async () => {
    const create = vi.fn().mockResolvedValue({
      content: [{ text: "ok", type: "text" }],
      id: "msg-container",
      model: "claude-test",
      role: "assistant",
      stop_reason: "end_turn",
      type: "message",
      usage: { input_tokens: 1, output_tokens: 1 },
    });
    const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));
    await provider.messages({
      container: "container_123",
      maxTokens: 100,
      messages: [{ content: "continue", role: "user" }],
      model: "claude-test",
    });
    expect(create.mock.calls[0]?.[0]).toMatchObject({
      container: "container_123",
    });
  });

  it("forwards Anthropic Skills container objects on the native Messages request", async () => {
    const create = vi.fn().mockResolvedValue({
      content: [{ text: "ok", type: "text" }],
      id: "msg-skills",
      model: "claude-test",
      role: "assistant",
      stop_reason: "end_turn",
      type: "message",
      usage: { input_tokens: 1, output_tokens: 1 },
    });
    const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));
    await provider.messages({
      container: {
        id: "container_123",
        skills: [
          { skillId: "xlsx", type: "anthropic", version: "latest" },
          { skillId: "skill_abc", type: "custom" },
        ],
      },
      maxTokens: 100,
      messages: [{ content: "Create a spreadsheet", role: "user" }],
      model: "claude-test",
    });
    expect(create.mock.calls[0]?.[0]).toMatchObject({
      container: {
        id: "container_123",
        skills: [
          { skill_id: "xlsx", type: "anthropic", version: "latest" },
          { skill_id: "skill_abc", type: "custom" },
        ],
      },
    });
  });

  it("streams a nested outputFormat on the native Messages call", async () => {
    const create = vi.fn().mockResolvedValue(
      (async function* events(): AsyncIterable<JsonObject> {
        yield { type: "message_stop" };
      })(),
    );
    const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));
    const stream = await provider.messages({
      maxTokens: 1024,
      messages: [{ content: "Capital of France?", role: "user" }],
      model: "claude-test",
      outputFormat: { schema: { type: "object" }, type: "json_schema" },
      stream: true,
    });
    const values: { type: string }[] = [];
    // SAFETY: This test double implements the provider surface exercised by this test.
    for await (const event of stream as AsyncIterable<{ type: string }>) values.push(event);
    expect(values).toEqual([{ type: "message_stop" }]);
    expect(create.mock.calls[0]?.[0]).toMatchObject({
      output_config: { format: { schema: { type: "object" }, type: "json_schema" } },
      stream: true,
    });
  });

  it.each(["completion", "messages"] as const)(
    "rejects natural %s exhaustion without message_stop",
    async (operation) => {
      async function* events(): AsyncIterable<JsonObject> {
        yield {
          type: "message_start",
          message: {
            id: "msg",
            model: "claude",
            content: [],
            role: "assistant",
            usage: { input_tokens: 1, output_tokens: 0 },
          },
        };
        yield {
          type: "message_delta",
          delta: { stop_reason: "end_turn" },
          usage: { output_tokens: 1 },
        };
      }
      const provider = new AnthropicProvider(
        {},
        fakeAnthropic({ messages: { create: vi.fn().mockResolvedValue(events()) } }),
      );
      const result = await provider[operation]({
        maxTokens: 10,
        messages: [{ content: "hi", role: "user" }],
        model: "claude",
        stream: true,
      });
      if (!(Symbol.asyncIterator in result)) throw new Error("Expected stream");
      const iterator = result[Symbol.asyncIterator]();
      expect((await iterator.next()).done).toBe(false);
      expect((await iterator.next()).done).toBe(false);
      await expect(iterator.next()).rejects.toThrow(/message_stop/u);
    },
  );

  it("cancels a native completion stream before iteration without a false truncation error", async () => {
    const close = vi.fn(async () => ({ done: true as const, value: undefined }));
    const raw = {
      next: vi.fn(async () => ({ done: false as const, value: { type: "message_start" } })),
      return: close,
      [Symbol.asyncIterator]() {
        return this;
      },
    };
    const provider = new AnthropicProvider(
      {},
      fakeAnthropic({ messages: { create: vi.fn().mockResolvedValue(raw) } }),
    );
    const stream = await provider.completion({
      messages: [{ role: "user", content: "hi" }],
      model: "claude",
      stream: true,
    });
    if (!(Symbol.asyncIterator in stream)) throw new Error("Expected stream");
    await expect(stream[Symbol.asyncIterator]().return?.()).resolves.toMatchObject({ done: true });
    expect(close).toHaveBeenCalled();
    expect(raw.next).not.toHaveBeenCalled();
  });

  it("propagates abort, disables SDK retries, and exposes dispatch for responses and streams", async () => {
    const create = vi
      .fn()
      .mockResolvedValueOnce(anthropicResponse())
      .mockResolvedValueOnce(
        (async function* events(): AsyncIterable<JsonObject> {
          yield { message: { id: "msg-stream", model: "claude-test" }, type: "message_start" };
        })(),
      );
    const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));
    const controller = new AbortController();
    const evidence: object[] = [];
    const operation = {
      onDispatch: (event: ProviderDispatchEvidence) => evidence.push(event),
      retryPolicy: "none" as const,
      signal: controller.signal,
    };

    await provider.completion(
      {
        messages: [{ content: "hello", role: "user" }],
        model: "claude-test",
      },
      operation,
    );
    await provider.completion(
      {
        messages: [{ content: "hello", role: "user" }],
        model: "claude-test",
        stream: true,
      },
      operation,
    );

    expect(create.mock.calls[0]?.[1]).toEqual({
      maxRetries: 0,
      signal: controller.signal,
    });
    expect(create.mock.calls[1]?.[1]).toEqual({
      maxRetries: 0,
      signal: controller.signal,
    });
    expect(evidence).toEqual([
      {
        boundary: "provider_sdk",
        operation: "completion",
        providerId: "anthropic",
      },
      {
        boundary: "provider_sdk",
        operation: "completion",
        providerId: "anthropic",
      },
    ]);

    const aborted = new AbortController();
    aborted.abort();
    await expect(
      provider.completion(
        {
          messages: [{ content: "hello", role: "user" }],
          model: "claude-test",
        },
        {
          onDispatch: (event) => evidence.push(event),
          retryPolicy: "none",
          signal: aborted.signal,
        },
      ),
    ).rejects.toThrow();
    expect(create).toHaveBeenCalledTimes(2);
    expect(evidence).toHaveLength(2);
  });

  it("uses sensible defaults and maps common stop reasons", async () => {
    const response = anthropicResponse();
    response.content = [];
    response.stop_reason = "max_tokens";
    response.usage = {
      cache_creation_input_tokens: 0,
      cache_read_input_tokens: 0,
      input_tokens: 0,
      output_tokens: 0,
    };
    const create = vi.fn().mockResolvedValue(response);
    const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));
    // SAFETY: This test double implements the provider surface exercised by this test.
    const result = (await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "claude-test",
      toolChoice: "required",
    })) as ChatCompletion;
    expect(create).toHaveBeenCalledWith(
      expect.objectContaining({
        max_tokens: 8192,
        tool_choice: { type: "any" },
      }),
    );
    expect(result.choices[0]).toMatchObject({
      finishReason: "length",
      message: { content: null },
    });
  });

  it("maps every Anthropic stop reason and preserves typed refusals", async () => {
    const expected = {
      end_turn: { finishReason: "stop", refusal: undefined },
      stop_sequence: { finishReason: "stop", refusal: undefined },
      pause_turn: { finishReason: "stop", refusal: undefined },
      max_tokens: { finishReason: "length", refusal: undefined },
      model_context_window_exceeded: { finishReason: "length", refusal: undefined },
      tool_use: { finishReason: "tool_calls", refusal: undefined },
      refusal: {
        finishReason: "content_filter",
        refusal: "Response blocked by Anthropic content filtering.",
      },
    } as const;

    for (const [stopReason, mapped] of Object.entries(expected)) {
      const payload = anthropicResponse();
      payload.content = [{ text: "Hello", type: "text" }];
      payload.stop_reason = stopReason;
      payload.usage = { input_tokens: 10, output_tokens: 5 };
      const create = vi.fn().mockResolvedValue(payload);
      const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));
      // SAFETY: The non-streaming request makes this completion result concrete in the test.
      const result = (await provider.completion({
        messages: [{ content: "Hi", role: "user" }],
        model: "claude-test",
      })) as ChatCompletion;
      expect(result.choices[0]?.finishReason, stopReason).toBe(mapped.finishReason);
      expect(result.choices[0]?.message.refusal, stopReason).toBe(mapped.refusal);
    }

    const missing = anthropicResponse();
    missing.content = [{ text: "Hello", type: "text" }];
    missing.stop_reason = null;
    missing.usage = { input_tokens: 10, output_tokens: 5 };
    const create = vi.fn().mockResolvedValue(missing);
    const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));
    // SAFETY: The non-streaming request makes this completion result concrete in the test.
    const result = (await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "claude-test",
    })) as ChatCompletion;
    expect(result.choices[0]?.finishReason).toBe("stop");
    expect(result.choices[0]?.message.refusal).toBeUndefined();
  });

  it("preserves Anthropic refusal stop details on completions and streams", async () => {
    const stopDetails = { type: "refusal", category: "bio", explanation: "Request declined." };
    const payload = anthropicResponse();
    payload.content = [{ text: "Request declined.", type: "text" }];
    payload.stop_reason = "refusal";
    payload.stop_details = stopDetails;
    payload.usage = { input_tokens: 10, output_tokens: 5 };
    const create = vi
      .fn()
      .mockResolvedValueOnce(payload)
      .mockResolvedValueOnce(
        (async function* events(): AsyncIterable<JsonObject> {
          yield { message: { id: "msg-refusal", model: "claude-test" }, type: "message_start" };
          yield {
            delta: { stop_details: stopDetails, stop_reason: "refusal" },
            type: "message_delta",
            usage: { output_tokens: 5 },
          };
          yield { type: "message_stop" };
        })(),
      );
    const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));

    // SAFETY: The non-streaming request makes this completion result concrete in the test.
    const completion = (await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "claude-test",
    })) as ChatCompletion;
    expect(completion.choices[0]).toMatchObject({
      finishReason: "content_filter",
      message: {
        extraContent: { anthropic: { stop_details: stopDetails } },
        refusal: "Response blocked by Anthropic content filtering.",
      },
    });

    const stream = await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "claude-test",
      stream: true,
    });
    const chunks: ChatCompletionChunk[] = [];
    // SAFETY: The streaming request makes this completion result an async iterable in the test.
    for await (const chunk of stream as AsyncIterable<ChatCompletionChunk>) chunks.push(chunk);
    expect(chunks.map((chunk) => chunk.choices[0]?.finishReason).filter(Boolean)).toEqual([
      "content_filter",
    ]);
    expect(
      chunks.find((chunk) => chunk.choices[0]?.finishReason === "content_filter")?.choices[0]
        ?.delta,
    ).toMatchObject({
      extraContent: { anthropic: { stop_details: stopDetails } },
      refusal: "Response blocked by Anthropic content filtering.",
    });
    expect(chunks.at(-1)).toMatchObject({
      choices: [],
      usage: { completionTokens: 5, promptTokens: 0, totalTokens: 5 },
    });
  });

  it("emits a single streaming terminal reason from message_delta", async () => {
    async function* events(): AsyncIterable<JsonObject> {
      yield { message: { id: "msg-stream", model: "claude-stream" }, type: "message_start" };
      yield { index: 0, type: "content_block_stop" };
      yield {
        delta: { stop_reason: "tool_use" },
        type: "message_delta",
        usage: { output_tokens: 1 },
      };
      yield { type: "message_stop" };
    }
    const create = vi.fn().mockResolvedValue(events());
    const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));
    const result = await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "claude-test",
      stream: true,
    });
    const chunks: ChatCompletionChunk[] = [];
    // SAFETY: The streaming request makes this completion result an async iterable in the test.
    for await (const chunk of result as AsyncIterable<ChatCompletionChunk>) chunks.push(chunk);
    expect(chunks.map((chunk) => chunk.choices[0]?.finishReason).filter(Boolean)).toEqual([
      "tool_calls",
    ]);
    expect(chunks.at(-1)).toMatchObject({
      choices: [],
      usage: { completionTokens: 1, promptTokens: 0, totalTokens: 1 },
    });
  });

  it("leaves choices empty on the trailing usage-only message_stop chunk", async () => {
    async function* events(): AsyncIterable<JsonObject> {
      yield { message: { id: "msg-usage", model: "claude-stream" }, type: "message_start" };
      yield {
        delta: { text: "hi", type: "text_delta" },
        index: 0,
        type: "content_block_delta",
      };
      yield {
        delta: { stop_reason: "end_turn" },
        type: "message_delta",
        usage: { output_tokens: 7 },
      };
      yield {
        message: { usage: { input_tokens: 12, output_tokens: 7 } },
        type: "message_stop",
      };
    }
    const create = vi.fn().mockResolvedValue(events());
    const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));
    const result = await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "claude-test",
      stream: true,
    });
    const chunks: ChatCompletionChunk[] = [];
    // SAFETY: The streaming request makes this completion result an async iterable in the test.
    for await (const chunk of result as AsyncIterable<ChatCompletionChunk>) chunks.push(chunk);

    const finishIndex = chunks.findIndex((chunk) => chunk.choices[0]?.finishReason === "stop");
    const usageChunks = chunks.filter((chunk) => chunk.usage !== undefined);
    const [usageChunk] = usageChunks;
    expect(finishIndex).toBeGreaterThanOrEqual(0);
    expect(usageChunks).toHaveLength(1);
    expect(usageChunk === undefined ? -1 : chunks.indexOf(usageChunk)).toBeGreaterThan(finishIndex);
    expect(usageChunk).toMatchObject({
      choices: [],
      usage: { completionTokens: 7, promptTokens: 12, totalTokens: 19 },
    });
  });

  it("emits a message_stop chunk with neither choices nor usage when no message accumulated", async () => {
    async function* events(): AsyncIterable<JsonObject> {
      yield { type: "message_stop" };
    }
    const create = vi.fn().mockResolvedValue(events());
    const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));
    const result = await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "claude-test",
      stream: true,
    });
    const chunks: ChatCompletionChunk[] = [];
    // SAFETY: The streaming request makes this completion result an async iterable in the test.
    for await (const chunk of result as AsyncIterable<ChatCompletionChunk>) chunks.push(chunk);
    expect(chunks).toHaveLength(1);
    expect(chunks[0]?.choices).toEqual([]);
    expect(chunks[0]?.usage).toBeUndefined();
  });

  it("lets an OpenAI-style consumer read text, finishReason, and usage from Anthropic streams", async () => {
    async function* events(): AsyncIterable<JsonObject> {
      yield {
        message: { id: "msg-consumer", model: "claude-stream", usage: { input_tokens: 13 } },
        type: "message_start",
      };
      yield {
        delta: { text: "Hi", type: "text_delta" },
        index: 0,
        type: "content_block_delta",
      };
      yield {
        delta: { text: "!", type: "text_delta" },
        index: 0,
        type: "content_block_delta",
      };
      yield {
        delta: { stop_reason: "end_turn" },
        type: "message_delta",
        usage: { output_tokens: 5 },
      };
      yield { type: "message_stop" };
    }
    const create = vi.fn().mockResolvedValue(events());
    const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));
    const stream = await provider.completion({
      messages: [{ content: "Say hi.", role: "user" }],
      model: "claude-test",
      stream: true,
    });
    let text = "";
    const finishReasons: string[] = [];
    let usage: ChatCompletionChunk["usage"];
    // SAFETY: The streaming request makes this completion result an async iterable in the test.
    for await (const chunk of stream as AsyncIterable<ChatCompletionChunk>) {
      if (chunk.choices.length > 0) {
        text += chunk.choices[0]?.delta.content ?? "";
        if (chunk.choices[0]?.finishReason) {
          finishReasons.push(chunk.choices[0].finishReason);
        }
      } else {
        usage = chunk.usage;
      }
    }
    expect(text).toBe("Hi!");
    expect(finishReasons).toEqual(["stop"]);
    expect(usage).toEqual({ completionTokens: 5, promptTokens: 13, totalTokens: 18 });
  });

  it.each([
    "claude-haiku-4-5",
    "claude-haiku-4-5-20251001",
    "claude-sonnet-4-5",
    "claude-opus-4-1-20250805",
    "claude-opus-4@20250514",
    "claude-sonnet-4@20250514",
    "claude-sonnet-4-20250514",
    "claude-3-7-sonnet-latest",
  ])("uses budget thinking on %s, which has no adaptive thinking", async (model) => {
    const create = vi.fn().mockResolvedValue(anthropicResponse());
    const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));
    await provider.completion({
      maxTokens: 16_000,
      messages: [{ content: "Hello", role: "user" }],
      model,
      reasoningEffort: "low",
    });
    expect(create).toHaveBeenCalledWith(
      expect.objectContaining({ thinking: { budget_tokens: 2_048, type: "enabled" } }),
    );
    expect(create.mock.calls[0]?.[0]).not.toHaveProperty("output_config");
  });

  it.each([
    ["claude-opus-4-5", "low", "low"],
    ["claude-opus-4-5-20251101", "medium", "medium"],
    ["claude-opus-4-5@20251101", "high", "high"],
    ["claude-opus-4-5", "max", "high"],
  ] as const)(
    "sends budget thinking on %s with mapped effort %s",
    async (model, reasoningEffort, expectedEffort) => {
      const create = vi.fn().mockResolvedValue(anthropicResponse());
      const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));
      await provider.completion({
        maxTokens: 64_000,
        messages: [{ content: "Hello", role: "user" }],
        model,
        reasoningEffort,
      });
      expect(create).toHaveBeenCalledWith(
        expect.objectContaining({
          output_config: { effort: expectedEffort },
          thinking: expect.objectContaining({ type: "enabled" }),
        }),
      );
    },
  );

  it("caps the thinking budget so the answer still has room under maxTokens", async () => {
    const create = vi.fn().mockResolvedValue(anthropicResponse());
    const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));
    await provider.completion({
      messages: [{ content: "Hello", role: "user" }],
      model: "claude-haiku-4-5",
      reasoningEffort: "high",
    });
    expect(create).toHaveBeenCalledWith(
      expect.objectContaining({
        max_tokens: 8_192,
        thinking: { budget_tokens: 7_168, type: "enabled" },
      }),
    );
  });

  it("refuses budget thinking when maxTokens cannot hold the minimum budget and an answer", async () => {
    const provider = new AnthropicProvider({}, fakeAnthropic());
    expect(() =>
      provider.completion({
        maxTokens: 2_000,
        messages: [{ content: "Hello", role: "user" }],
        model: "claude-haiku-4-5",
        reasoningEffort: "low",
      }),
    ).toThrow(/reasoningEffort with maxTokens below 2048/u);
  });

  it.each(["claude-opus-4-6", "claude-sonnet-4-6", "claude-opus-4-7", "claude-sonnet-5"])(
    "keeps adaptive thinking on newer model %s",
    async (model) => {
      const create = vi.fn().mockResolvedValue(anthropicResponse());
      const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));
      await provider.completion({
        messages: [{ content: "Hello", role: "user" }],
        model,
        reasoningEffort: "low",
      });
      expect(create).toHaveBeenCalledWith(
        expect.objectContaining({
          output_config: { effort: "low" },
          thinking: { type: "adaptive" },
        }),
      );
    },
  );

  it("maps JSON schema output, adaptive effort, and parallel tool choice", async () => {
    const create = vi.fn().mockResolvedValue(anthropicResponse());
    const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));
    await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "claude-test",
      parallelToolCalls: false,
      reasoningEffort: "minimal",
      responseFormat: {
        json_schema: {
          name: "answer",
          schema: {
            properties: { answer: { type: "string" } },
            required: ["answer"],
            type: "object",
          },
        },
        type: "json_schema",
      },
    });
    expect(create).toHaveBeenCalledWith(
      expect.objectContaining({
        output_config: {
          effort: "low",
          format: {
            schema: {
              properties: { answer: { type: "string" } },
              required: ["answer"],
              type: "object",
            },
            type: "json_schema",
          },
        },
        thinking: { type: "adaptive" },
        tool_choice: { disable_parallel_tool_use: true, type: "auto" },
      }),
    );
  });

  it("validates Anthropic structured output configuration", () => {
    const provider = new AnthropicProvider({}, fakeAnthropic());
    expect(() =>
      provider.completion({
        messages: [{ content: "Hi", role: "user" }],
        model: "claude-test",
        responseFormat: { type: "json_object" },
      }),
    ).toThrow(/requires responseFormat.type to be json_schema/u);
    expect(() =>
      provider.completion({
        messages: [{ content: "Hi", role: "user" }],
        model: "claude-test",
        responseFormat: { json_schema: "bad", type: "json_schema" },
      }),
    ).toThrow(/json_schema must be an object/u);
    expect(() =>
      provider.completion({
        messages: [{ content: "Hi", role: "user" }],
        model: "claude-test",
        responseFormat: { json_schema: { schema: "bad" }, type: "json_schema" },
      }),
    ).toThrow(/json_schema.schema must be an object/u);
  });

  it("rewrites JSON Schema type arrays before Anthropic structured output", async () => {
    const create = vi.fn().mockResolvedValue(anthropicResponse());
    const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));
    await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "claude-test",
      responseFormat: {
        json_schema: {
          name: "CodeStep",
          schema: {
            additionalProperties: false,
            properties: {
              answer: { type: ["string", "null"] },
              code: { type: "string" },
            },
            required: ["code", "answer"],
            type: "object",
          },
        },
        type: "json_schema",
      },
    });
    expect(create).toHaveBeenCalledWith(
      expect.objectContaining({
        output_config: {
          format: {
            schema: {
              additionalProperties: false,
              properties: {
                answer: { anyOf: [{ type: "string" }, { type: "null" }] },
                code: { type: "string" },
              },
              required: ["code", "answer"],
              type: "object",
            },
            type: "json_schema",
          },
        },
      }),
    );
  });

  it("keeps type arrays separate from composition keywords", () => {
    expect(
      normalizeAnthropicTypeArrays({
        anyOf: [{ maxLength: 20, type: "string" }, { type: "null" }],
        type: ["string", "null"],
      }),
    ).toEqual({
      allOf: [
        { anyOf: [{ type: "string" }, { type: "null" }] },
        { anyOf: [{ maxLength: 20, type: "string" }, { type: "null" }] },
      ],
    });
  });

  it.each(["anyOf", "oneOf", "allOf"] as const)(
    "rejects type arrays combined with %s $ref constraints",
    (compositionKeyword) => {
      expect(() =>
        normalizeAnthropicTypeArrays({
          $defs: { Value: { type: "string" } },
          [compositionKeyword]: [{ $ref: "#/$defs/Value" }],
          type: ["string", "null"],
        }),
      ).toThrow(
        /Anthropic structured outputs do not support combining type arrays with composition constraints containing \$ref/u,
      );
    },
  );

  it.each([
    { properties: { value: { $ref: "#/$defs/Value" } } },
    { items: [{ $ref: "#/$defs/Value" }] },
    { not: { $ref: "#/$defs/Value" } },
  ])("rejects nested composition $ref in %j", (schemaWithRef) => {
    expect(() =>
      normalizeAnthropicTypeArrays({
        anyOf: [schemaWithRef],
        type: ["object", "null"],
      }),
    ).toThrow(/composition constraints containing \$ref/u);
  });

  it("ignores $ref keys in instance values and property names", () => {
    const compositionSchema = {
      additionalProperties: false,
      const: { $ref: "literal const" },
      default: { $ref: "literal default" },
      enum: [{ $ref: "literal enum" }],
      examples: [{ $ref: "literal example" }],
      properties: { $ref: { type: "string" } },
      type: "object",
    };
    expect(
      normalizeAnthropicTypeArrays({
        anyOf: [compositionSchema],
        type: ["object", "null"],
      }),
    ).toMatchObject({
      allOf: [{ anyOf: [{ type: "object" }, { type: "null" }] }, { anyOf: [compositionSchema] }],
    });
  });

  it("keeps nested nullable objects linear", () => {
    let schema: JsonObject = { type: "string" };
    for (let index = 0; index < 16; index += 1) {
      schema = {
        description: "Nullable node",
        properties: { child: schema },
        required: ["child"],
        type: ["object", "null"],
      };
    }
    const normalized = parseJsonObject(normalizeAnthropicTypeArrays(schema));
    expect(JSON.stringify(normalized).length).toBeLessThan(JSON.stringify(schema).length * 3);
    expect(normalized).toMatchObject({
      anyOf: [{ type: "object" }, { type: "null" }],
      description: "Nullable node",
    });
    const objectBranch = Array.isArray(normalized.anyOf) ? normalized.anyOf[0] : undefined;
    expect(objectBranch).toMatchObject({ properties: expect.any(Object) });
  });

  it("rejects legacy definitions and accepts $defs", async () => {
    const create = vi.fn().mockResolvedValue(anthropicResponse());
    const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));
    expect(() =>
      provider.completion({
        messages: [{ content: "Hi", role: "user" }],
        model: "claude-test",
        responseFormat: {
          json_schema: {
            name: "LegacyDefinitions",
            schema: {
              definitions: { Value: { type: "string" } },
              properties: { value: { $ref: "#/definitions/Value" } },
              type: ["object", "null"],
            },
          },
          type: "json_schema",
        },
      }),
    ).toThrow(
      "The Anthropic SDK schema transformer does not support legacy 'definitions'; use '$defs' and update '#/definitions/...' references to '#/$defs/...'",
    );

    await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "claude-test",
      responseFormat: {
        json_schema: {
          name: "ModernDefinitions",
          schema: {
            $defs: { Value: { type: "string" } },
            properties: { value: { $ref: "#/$defs/Value" } },
            required: ["value"],
            type: "object",
          },
        },
        type: "json_schema",
      },
    });
    expect(create).toHaveBeenCalledWith(
      expect.objectContaining({
        output_config: {
          format: {
            schema: {
              $defs: { Value: { type: "string" } },
              properties: { value: { $ref: "#/$defs/Value" } },
              required: ["value"],
              type: "object",
            },
            type: "json_schema",
          },
        },
      }),
    );
  });

  it("preserves instance values and recurses only through subschemas", () => {
    const schema = {
      const: { type: ["integer", "null"] },
      default: { definitions: {}, type: ["string", "null"] },
      enum: [{ type: [] }, { type: ["number", "null"] }],
      examples: [{ type: [] }],
      type: "object",
    };
    expect(normalizeAnthropicTypeArrays(schema)).toEqual(schema);
    expect(
      normalizeAnthropicTypeArrays({
        $defs: { optionalName: { type: ["string", "null"] } },
        allOf: [{ properties: { count: { type: ["integer", "null"] } } }],
        items: { type: ["boolean", "null"] },
      }),
    ).toEqual({
      $defs: { optionalName: { anyOf: [{ type: "string" }, { type: "null" }] } },
      allOf: [
        {
          properties: {
            count: { anyOf: [{ type: "integer" }, { type: "null" }] },
          },
        },
      ],
      items: { anyOf: [{ type: "boolean" }, { type: "null" }] },
    });
  });

  it.each([{ type: [] }, { type: ["string", 1] }])(
    "rejects invalid type arrays %j",
    (typeSchema) => {
      expect(() => normalizeAnthropicTypeArrays(typeSchema)).toThrow(/at least one string type/u);
    },
  );

  it("converts document data URLs and ignores unsupported content blocks", async () => {
    const create = vi.fn().mockResolvedValue(anthropicResponse());
    const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));
    await provider.completion({
      messages: [
        {
          content: [
            {
              file: { file_data: "data:application/pdf;base64,cGRm" },
              type: "file",
            },
            { file: { file_id: "unsupported" }, type: "file" },
            {
              input_audio: { data: "audio", format: "mp3" },
              type: "input_audio",
            },
          ],
          role: "user",
        },
      ],
      model: "claude-test",
      toolChoice: "none",
      reasoningEffort: "none",
    });
    const request = parseJsonObject(create.mock.calls[0]?.[0]);
    expect(request.messages[0].content).toEqual([
      {
        source: { data: "cGRm", media_type: "application/pdf", type: "base64" },
        type: "document",
      },
    ]);
    expect(request.tool_choice).toEqual({ type: "none" });
    expect(request.thinking).toEqual({ type: "disabled" });
  });

  it("normalizes text, thinking, tool-call, and terminal stream events", async () => {
    async function* events() {
      yield {
        message: {
          id: "msg-stream",
          model: "claude-stream",
          usage: { input_tokens: 4 },
        },
        type: "message_start",
      };
      yield {
        content_block: { text: "A", type: "text" },
        index: 0,
        type: "content_block_start",
      };
      yield {
        delta: { text: "B", type: "text_delta" },
        index: 0,
        type: "content_block_delta",
      };
      yield {
        content_block: { thinking: "X", type: "thinking" },
        index: 1,
        type: "content_block_start",
      };
      yield {
        delta: { thinking: "Y", type: "thinking_delta" },
        index: 1,
        type: "content_block_delta",
      };
      yield {
        content_block: {
          id: "tool-1",
          input: {},
          name: "weather",
          type: "tool_use",
        },
        index: 2,
        type: "content_block_start",
      };
      yield {
        delta: { partial_json: "{", type: "input_json_delta" },
        index: 2,
        type: "content_block_delta",
      };
      yield {
        delta: { signature: "stream-signature", type: "signature_delta" },
        index: 1,
        type: "content_block_delta",
      };
      yield {
        delta: { stop_reason: "end_turn" },
        type: "message_delta",
        usage: { output_tokens: 3 },
      };
      yield { type: "message_stop" };
    }

    const create = vi.fn().mockResolvedValue(events());
    const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));
    const result = await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "claude-test",
      stream: true,
    });
    const chunks: ChatCompletionChunk[] = [];
    // SAFETY: This test double implements the provider surface exercised by this test.
    for await (const chunk of result as AsyncIterable<ChatCompletionChunk>) chunks.push(chunk);

    expect(
      chunks.filter((chunk) => chunk.choices.length > 0).map((chunk) => chunk.choices[0]?.delta),
    ).toEqual([
      { role: "assistant" },
      { content: "A" },
      { content: "B" },
      { reasoning: "X" },
      { reasoning: "Y" },
      {
        toolCalls: [
          {
            function: { arguments: "", name: "weather" },
            id: "tool-1",
            index: 2,
            type: "function",
          },
        ],
      },
      { toolCalls: [{ function: { arguments: "{" }, index: 2 }] },
      { extraContent: { anthropic: { signature: "stream-signature" } } },
      {},
    ]);
    const finishIndex = chunks.findIndex((chunk) => chunk.choices[0]?.finishReason === "stop");
    expect(finishIndex).toBeGreaterThanOrEqual(0);
    expect(chunks.at(-1)).toMatchObject({
      choices: [],
      usage: { completionTokens: 3, promptTokens: 4, totalTokens: 7 },
    });
    expect(chunks.length - 1).toBeGreaterThan(finishIndex);
  });

  it("passes through native Messages API responses and streams", async () => {
    const native = {
      content: [
        { text: "hello", type: "text" },
        { signature: "signature", thinking: "reasoning", type: "thinking" },
        {
          id: "tool-1",
          input: { city: "Paris" },
          name: "weather",
          type: "tool_use",
        },
        { data: true, type: "server_block" },
      ],
      id: "native",
      model: "claude",
      role: "assistant",
      stop_reason: "end_turn",
      type: "message",
      usage: {
        cache_creation_input_tokens: 1,
        cache_read_input_tokens: 2,
        input_tokens: 4,
        output_tokens: 3,
      },
    };
    async function* events() {
      yield { message: native, type: "message_start" };
      yield {
        content_block: { text: "", type: "text" },
        index: 0,
        type: "content_block_start",
      };
      yield {
        delta: { text: "hello", type: "text_delta" },
        index: 0,
        type: "content_block_delta",
      };
      yield {
        content_block: { thinking: "", type: "thinking" },
        index: 1,
        type: "content_block_start",
      };
      yield {
        content_block: {
          id: "tool-2",
          input: {},
          name: "lookup",
          type: "tool_use",
        },
        index: 2,
        type: "content_block_start",
      };
      yield {
        delta: { partial_json: "{}", type: "input_json_delta" },
        index: 2,
        type: "content_block_delta",
      };
      yield { index: 2, type: "content_block_stop" };
      yield {
        delta: { stop_reason: "tool_use", stop_sequence: "STOP" },
        type: "message_delta",
        usage: {
          cache_read_input_tokens: 2,
          input_tokens: 4,
          output_tokens: 3,
        },
      };
      yield { type: "message_stop" };
    }
    const create = vi.fn().mockResolvedValueOnce(native).mockResolvedValueOnce(events());
    const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));
    await expect(
      provider.messages({
        cacheControl: { type: "ephemeral" },
        maxTokens: 10,
        messages: [
          {
            content: [
              {
                cacheControl: { type: "ephemeral" },
                text: "hello",
                type: "text",
              },
              {
                content: "result",
                isError: false,
                toolUseId: "tool-1",
                type: "tool_result",
              },
              {
                source: {
                  data: "aGVsbG8=",
                  mediaType: "image/png",
                  type: "base64",
                },
                type: "image",
              },
              { custom: true, type: "custom" },
            ],
            role: "user",
          },
        ],
        metadata: { userId: "user-1" },
        model: "claude",
        outputFormat: {
          format: { schema: { type: "object" }, type: "json_schema" },
        },
        inferenceGeo: "us",
        providerOptions: { custom_option: true },
        serviceTier: "auto",
        stopSequences: ["STOP"],
        system: [{ cacheControl: { type: "ephemeral" }, text: "system", type: "text" }],
        temperature: 0.2,
        thinking: { budget_tokens: 1_000, type: "enabled" },
        timeout: 2,
        toolChoice: { name: "weather", type: "tool" },
        tools: [
          {
            cacheControl: { type: "ephemeral" },
            inputSchema: { type: "object" },
            name: "weather",
          },
        ],
        topK: 10,
        topP: 0.8,
      }),
    ).resolves.toMatchObject({
      content: [
        { text: "hello", type: "text" },
        { signature: "signature", thinking: "reasoning", type: "thinking" },
        {
          id: "tool-1",
          input: { city: "Paris" },
          name: "weather",
          type: "tool_use",
        },
        { data: true, type: "server_block" },
      ],
      id: "native",
      stopReason: "end_turn",
      usage: {
        cacheCreationInputTokens: 1,
        cacheReadInputTokens: 2,
        inputTokens: 4,
        outputTokens: 3,
      },
    });
    const stream = await provider.messages({
      maxTokens: 10,
      messages: [],
      model: "claude",
      stream: true,
    });
    const values = [];
    // SAFETY: This test double implements the provider surface exercised by this test.
    for await (const event of stream as AsyncIterable<unknown>) values.push(event);
    expect(values).toMatchObject([
      {
        message: { id: "native", stopReason: "end_turn" },
        type: "message_start",
      },
      {
        contentBlock: { text: "", type: "text" },
        index: 0,
        type: "content_block_start",
      },
      {
        delta: { text: "hello", type: "text_delta" },
        index: 0,
        type: "content_block_delta",
      },
      {
        contentBlock: { thinking: "", type: "thinking" },
        index: 1,
        type: "content_block_start",
      },
      {
        contentBlock: { id: "tool-2", type: "tool_use" },
        index: 2,
        type: "content_block_start",
      },
      {
        delta: { partialJson: "{}", type: "input_json_delta" },
        index: 2,
        type: "content_block_delta",
      },
      { index: 2, type: "content_block_stop" },
      {
        delta: { stopReason: "tool_use", stopSequence: "STOP" },
        type: "message_delta",
        usage: { cacheReadInputTokens: 2, inputTokens: 4, outputTokens: 3 },
      },
      { type: "message_stop" },
    ]);
    expect(create).toHaveBeenNthCalledWith(
      1,
      expect.objectContaining({
        cache_control: { type: "ephemeral" },
        custom_option: true,
        max_tokens: 10,
        messages: [
          {
            content: [
              {
                cache_control: { type: "ephemeral" },
                text: "hello",
                type: "text",
              },
              {
                content: "result",
                is_error: false,
                tool_use_id: "tool-1",
                type: "tool_result",
              },
              {
                source: {
                  data: "aGVsbG8=",
                  media_type: "image/png",
                  type: "base64",
                  url: undefined,
                },
                type: "image",
              },
              { custom: true, type: "custom" },
            ],
            role: "user",
          },
        ],
        inference_geo: "us",
        model: "claude",
        service_tier: "auto",
        stop_sequences: ["STOP"],
        top_k: 10,
        top_p: 0.8,
      }),
      { timeout: 2_000 },
    );
  });

  it("normalizes model pages", async () => {
    const page = {
      async *[Symbol.asyncIterator]() {
        yield { created_at: "2026-01-01T00:00:00.000Z", id: "claude-test" };
      },
    };
    const provider = new AnthropicProvider(
      {},
      fakeAnthropic({ models: { list: vi.fn().mockResolvedValue(page) } }),
    );
    await expect(provider.listModels()).resolves.toMatchObject([
      { created: 1_767_225_600, id: "claude-test", ownedBy: "anthropic" },
    ]);
  });

  it("supports the Anthropic batch lifecycle", async () => {
    const batch = {
      cancel_initiated_at: null,
      created_at: "2026-01-01T00:00:00.000Z",
      ended_at: "2026-01-01T00:01:00.000Z",
      expires_at: "2026-01-02T00:00:00.000Z",
      id: "msgbatch-1",
      processing_status: "ended",
      request_counts: {
        canceled: 0,
        errored: 1,
        expired: 0,
        processing: 0,
        succeeded: 2,
      },
      results_url: "https://example.com/results",
      type: "message_batch",
    };
    const batches = {
      cancel: vi.fn().mockResolvedValue({ ...batch, processing_status: "canceling" }),
      create: vi.fn().mockResolvedValue(batch),
      list: vi.fn().mockResolvedValue({ data: [batch] }),
      results: vi.fn(),
      retrieve: vi.fn().mockResolvedValue(batch),
    };
    const provider = new AnthropicProvider(
      {},
      fakeAnthropic({ messages: { batches, create: vi.fn() } }),
    );
    const inputFilePath = fileURLToPath(new URL("./fixtures/batch.jsonl", import.meta.url));

    await expect(
      provider.createBatch({
        endpoint: "/v1/chat/completions",
        inputFilePath,
        providerOptions: { user_profile_id: "profile-1" },
      }),
    ).resolves.toMatchObject({
      completedAt: 1_767_225_660,
      createdAt: 1_767_225_600,
      id: "msgbatch-1",
      outputFileId: "https://example.com/results",
      provider: "anthropic",
      requestCounts: { completed: 2, failed: 1, total: 3 },
      status: "completed",
    });
    expect(batches.create).toHaveBeenCalledWith({
      requests: [
        {
          custom_id: "request-1",
          params: {
            max_tokens: 1_024,
            messages: [{ content: "Hello", role: "user" }],
            model: "model-a",
          },
        },
      ],
      user_profile_id: "profile-1",
    });
    await expect(provider.retrieveBatch("msgbatch-1")).resolves.toMatchObject({
      id: "msgbatch-1",
    });
    await expect(provider.cancelBatch("msgbatch-1")).resolves.toMatchObject({
      status: "cancelling",
    });
    await expect(provider.listBatches({ after: "previous", limit: 2 })).resolves.toMatchObject([
      { id: "msgbatch-1" },
    ]);
    expect(batches.list).toHaveBeenCalledWith({
      after_id: "previous",
      limit: 2,
    });
  });

  it("normalizes Anthropic batch results and rejects incomplete batches", async () => {
    const ended = { processing_status: "ended" };
    async function* resultEntries() {
      yield {
        custom_id: "ok",
        result: { message: anthropicResponse(), type: "succeeded" },
      };
      yield {
        custom_id: "bad-schema",
        result: {
          message: { ...anthropicResponse(), stop_reason: "schema_enforcement_failed" },
          type: "succeeded",
        },
      };
      yield {
        custom_id: "error",
        result: {
          error: {
            error: { message: "Bad request", type: "invalid_request_error" },
          },
          type: "errored",
        },
      };
      yield { custom_id: "cancelled", result: { type: "canceled" } };
    }
    const retrieve = vi
      .fn()
      .mockResolvedValueOnce(ended)
      .mockResolvedValueOnce({ processing_status: "in_progress" });
    const results = vi.fn().mockResolvedValue(resultEntries());
    const batches = {
      cancel: vi.fn(),
      create: vi.fn(),
      list: vi.fn(),
      results,
      retrieve,
    };
    const provider = new AnthropicProvider(
      {},
      fakeAnthropic({ messages: { batches, create: vi.fn() } }),
    );

    await expect(provider.retrieveBatchResults("msgbatch-1")).resolves.toMatchObject({
      results: [
        { customId: "ok", result: { id: "msg-1", provider: "anthropic" } },
        { customId: "bad-schema", error: { code: "schema_enforcement_failed" } },
        {
          customId: "error",
          error: { code: "invalid_request_error", message: "Bad request" },
        },
        {
          customId: "cancelled",
          error: { code: "canceled", message: "Request canceled" },
        },
      ],
    });
    await expect(provider.retrieveBatchResults("msgbatch-2")).rejects.toBeInstanceOf(
      BatchNotCompleteError,
    );
  });

  it("rejects empty messages and normalizes provider failures", async () => {
    const create = vi.fn().mockRejectedValue({ message: "failed", status: 500 });
    const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));
    const evidence: object[] = [];
    await expect(
      provider.completion(
        { messages: [], model: "claude" },
        { onDispatch: (event) => evidence.push(event), retryPolicy: "none" },
      ),
    ).rejects.toThrow("messages array cannot be empty");
    expect(create).not.toHaveBeenCalled();
    expect(evidence).toEqual([]);
    await expect(
      provider.completion({
        messages: [{ content: "Hi", role: "user" }],
        model: "claude",
      }),
    ).rejects.toBeInstanceOf(ProviderError);
  });

  it("resolves credentials and base URLs from the environment", () => {
    process.env.ANTHROPIC_API_KEY = "secret";
    process.env.ANTHROPIC_BASE_URL = "https://anthropic.example";
    const provider = new AnthropicProvider();
    expect(provider.metadata.apiBase).toBe("https://anthropic.example");
  });

  it("requires an API key", () => {
    expect(() => new AnthropicProvider()).toThrow(MissingApiKeyError);
  });

  it("does not send n=1 to messages.create", async () => {
    const create = vi.fn().mockResolvedValue(anthropicResponse());
    const llm = AnyLLM.fromProvider(
      new AnthropicProvider({}, fakeAnthropic({ messages: { create } })),
    );

    await llm.completion({
      messages: [{ content: "Hello", role: "user" }],
      model: "claude-test",
      n: 1,
    });

    expect(create).toHaveBeenCalled();
    expect(parseJsonObject(create.mock.calls[0]?.[0]).n).toBeUndefined();
  });

  it("refuses n greater than 1 before calling Anthropic", async () => {
    const create = vi.fn();
    const llm = AnyLLM.fromProvider(
      new AnthropicProvider({}, fakeAnthropic({ messages: { create } })),
    );

    await expect(
      llm.completion({
        messages: [{ content: "Hello", role: "user" }],
        model: "claude-test",
        n: 2,
      }),
    ).rejects.toBeInstanceOf(UnsupportedParameterError);
    expect(create).not.toHaveBeenCalled();
  });

  it("strips bridge extra_content from native Messages blocks", async () => {
    const create = vi.fn().mockResolvedValue({
      content: [{ text: "Hi!", type: "text" }],
      id: "msg_1",
      model: "claude-sonnet-4-5",
      role: "assistant",
      stop_reason: "end_turn",
      type: "message",
      usage: { input_tokens: 5, output_tokens: 2 },
    });
    const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));
    const conversation = [
      { content: "Weather?", role: "user" as const },
      {
        content: [
          {
            extraContent: { google: { thoughtSignature: "c2ln" } },
            text: "Checking.",
            type: "text" as const,
          },
          {
            extraContent: { google: { thoughtSignature: "c2ln" } },
            id: "call_a",
            input: {},
            name: "get_weather",
            type: "tool_use" as const,
          },
        ],
        role: "assistant" as const,
      },
      {
        content: [{ content: "Sunny", toolUseId: "call_a", type: "tool_result" as const }],
        role: "user" as const,
      },
    ];
    await provider.messages({
      maxTokens: 64,
      messages: conversation,
      model: "claude-sonnet-4-5",
    });
    const sent = parseJsonObject(create.mock.calls[0]?.[0]);
    expect(sent.messages[1].content).toEqual([
      { cache_control: undefined, text: "Checking.", type: "text" },
      { id: "call_a", input: {}, name: "get_weather", type: "tool_use" },
    ]);
    expect(conversation[1]?.content[0]).toHaveProperty("extraContent");
  });
});

describe("Anthropic upstream native tools and safeguards", () => {
  const serverBlock = {
    type: "server_tool_use",
    id: "server",
    name: "web_search",
    input: { query: "weather" },
  };
  const resultBlock = { type: "web_search_tool_result", tool_use_id: "server", content: [] };
  it("separates provider-executed tools from client tool calls in completion and stream", async () => {
    const response = {
      ...anthropicResponse(),
      content: [serverBlock, resultBlock, { type: "text", text: "ok" }],
      stop_reason: "end_turn",
      usage: { input_tokens: 2, output_tokens: 3, server_tool_use: { web_search_requests: 1 } },
    };
    async function* events() {
      yield {
        type: "message_start",
        message: { ...response, usage: { input_tokens: 2, output_tokens: 0 } },
      };
      yield { type: "content_block_start", index: 0, content_block: { ...serverBlock, input: {} } };
      yield {
        type: "content_block_delta",
        index: 0,
        delta: { type: "input_json_delta", partial_json: '{"query":' },
      };
      yield {
        type: "content_block_delta",
        index: 0,
        delta: { type: "input_json_delta", partial_json: '"weather"}' },
      };
      yield { type: "content_block_stop", index: 0 };
      yield { type: "content_block_start", index: 1, content_block: resultBlock };
      yield { type: "content_block_stop", index: 1 };
      yield {
        type: "message_delta",
        delta: { stop_reason: "end_turn" },
        usage: { output_tokens: 3, server_tool_use: { web_search_requests: 1 } },
      };
      yield { type: "message_stop" };
    }
    const create = vi.fn().mockResolvedValueOnce(response).mockResolvedValueOnce(events());
    const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));
    const params = {
      model: "claude",
      messages: [{ role: "user" as const, content: "hi" }],
      tools: [{ type: "web_search_20250305", name: "web_search", max_uses: 1 }],
    };
    const completion = await provider.completion(params);
    expect(completion).toMatchObject({
      choices: [
        {
          message: { extraContent: { anthropic: { content_blocks: [serverBlock, resultBlock] } } },
        },
      ],
      usage: { serverToolUse: { webSearchRequests: 1 } },
    });
    expect(create.mock.calls[0]?.[0].tools).toEqual(params.tools);
    const stream = await provider.completion({ ...params, stream: true });
    if (!(Symbol.asyncIterator in stream)) throw new TypeError("expected stream");
    const chunks = [];
    for await (const chunk of stream) chunks.push(chunk);
    expect(
      chunks.flatMap((chunk) => chunk.choices.flatMap((choice) => choice.delta.toolCalls ?? [])),
    ).toEqual([]);
    expect(chunks.filter((chunk) => chunk.choices[0]?.delta.extraContent?.anthropic)).toMatchObject(
      [
        {
          choices: [{ delta: { extraContent: { anthropic: { content_blocks: [serverBlock] } } } }],
        },
        {
          choices: [{ delta: { extraContent: { anthropic: { content_blocks: [resultBlock] } } } }],
        },
      ],
    );
    expect(chunks.at(-1)?.usage?.serverToolUse).toEqual({ webSearchRequests: 1 });
  });
  it("sends safeguards on the wire and preserves verdicts", async () => {
    const verdicts = [{ type: "dangerous_tool_use", verdict: "allow" }];
    const request = vi.fn<typeof globalThis.fetch>().mockImplementation(
      async () =>
        new Response(JSON.stringify({ ...anthropicResponse(), safeguard_results: verdicts }), {
          headers: { "content-type": "application/json" },
        }),
    );
    const provider = AnyLLM.create("anthropic", {
      apiKey: "test",
      clientOptions: { fetch: request },
      maxRetries: 0,
    });
    const output = await provider.messages({
      model: "claude",
      maxTokens: 128,
      messages: [{ role: "user", content: "hi" }],
      safeguards: [{ type: "dangerous_tool_use" }],
    });
    expect(output.safeguardResults).toEqual(verdicts);
    const body = request.mock.calls[0]?.[1]?.body;
    expect(body).toContain('"safeguards":[{"type":"dangerous_tool_use"}]');
  });
});

it("carries tools, thinking and stop into native Anthropic batch records", async () => {
  const create = vi.fn().mockResolvedValue({ id: "batch", processing_status: "in_progress" });
  const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { batches: { create } } }));
  await provider.createBatch({
    endpoint: "/v1/chat/completions",
    inputFilePath: fileURLToPath(
      new URL("./fixtures/anthropic-batch-tools.jsonl", import.meta.url),
    ),
  });
  expect(create.mock.calls[0]?.[0].requests).toMatchObject([
    {
      custom_id: "tools",
      params: {
        thinking: { type: "enabled", budget_tokens: 1024 },
        stop_sequences: ["STOP"],
        tool_choice: { type: "tool", name: "weather", disable_parallel_tool_use: true },
        tools: [
          { name: "weather", input_schema: { type: "object" } },
          { type: "web_search_20250305", name: "web_search" },
        ],
      },
    },
  ]);
});

it("does not send bridge markers as native signatures and preserves streamed safeguard verdicts", async () => {
  async function* events() {
    yield { type: "message_start", message: anthropicResponse() };
    yield {
      type: "message_delta",
      delta: {
        stop_reason: "end_turn",
        safeguard_results: [{ type: "dangerous_tool_use", verdict: "allow" }],
      },
      usage: { output_tokens: 3 },
    };
    yield { type: "message_stop" };
  }
  const create = vi.fn().mockResolvedValue(events());
  const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));
  const history = [
    {
      role: "assistant" as const,
      content: [
        { type: "thinking", thinking: "prior", signature: "any-llm:bridged-thinking" },
        { type: "thinking", thinking: "native", signature: "real-signature" },
      ],
    },
  ];
  const result = await provider.messages({
    model: "claude",
    messages: history,
    maxTokens: 64,
    stream: true,
    safeguards: [{ type: "dangerous_tool_use" }],
  });
  if (!(Symbol.asyncIterator in result)) throw new TypeError("expected stream");
  const received = [];
  for await (const event of result) received.push(event);
  expect(create.mock.calls[0]?.[0].messages[0].content).toMatchObject([
    { signature: "" },
    { signature: "real-signature" },
  ]);
  expect(history[0]?.content[0]?.signature).toBe("any-llm:bridged-thinking");
  expect(received).toContainEqual(
    expect.objectContaining({
      type: "message_delta",
      delta: {
        stopReason: "end_turn",
        safeguardResults: [{ type: "dangerous_tool_use", verdict: "allow" }],
      },
    }),
  );
});

it("rejects schema-enforcement failures in completions and preserves the native Messages reason", async () => {
  const failure = { ...anthropicResponse(), stop_reason: "schema_enforcement_failed" };
  async function* events(): AsyncIterable<JsonObject> {
    yield { message: { id: "msg-failed", model: "claude-test" }, type: "message_start" };
    yield {
      delta: { stop_reason: "schema_enforcement_failed" },
      type: "message_delta",
      usage: { output_tokens: 5 },
    };
    yield { type: "message_stop" };
  }
  const create = vi
    .fn()
    .mockResolvedValueOnce(failure)
    .mockResolvedValueOnce(events())
    .mockResolvedValueOnce(failure)
    .mockResolvedValueOnce(events());
  const provider = new AnthropicProvider({}, fakeAnthropic({ messages: { create } }));
  const params = { model: "claude-test", messages: [{ content: "hello", role: "user" as const }] };
  await expect(provider.completion(params)).rejects.toMatchObject({
    code: "schema_enforcement_failed",
    name: "ProviderError",
    provider: "anthropic",
  });
  const stream = await provider.completion({ ...params, stream: true });
  if (!(Symbol.asyncIterator in stream)) throw new TypeError("expected stream");
  await expect(async () => {
    for await (const chunk of stream) {
      expect(chunk.provider).toBe("anthropic");
    }
  }).rejects.toMatchObject({
    code: "schema_enforcement_failed",
    name: "ProviderError",
  });
  const nativeParams = { ...params, maxTokens: 32 };
  await expect(provider.messages(nativeParams)).resolves.toMatchObject({
    stopReason: "schema_enforcement_failed",
  });
  const nativeStream = await provider.messages({ ...nativeParams, stream: true });
  if (!(Symbol.asyncIterator in nativeStream)) throw new TypeError("expected native stream");
  const received = [];
  for await (const event of nativeStream) received.push(event);
  expect(received).toContainEqual(
    expect.objectContaining({
      type: "message_delta",
      delta: expect.objectContaining({ stopReason: "schema_enforcement_failed" }),
    }),
  );
});
