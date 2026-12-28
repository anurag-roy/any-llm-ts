import { describe, expect, it } from "vitest";

import { completeProviderMetadata } from "../src/provider-metadata.js";
import { isString } from "../src/utils.js";

import {
  AnyLLM,
  BaseProvider,
  InvalidRequestError,
  UnsupportedOperationError,
  UnsupportedParameterError,
  messages,
  registerProvider,
} from "../src/index.js";
import { normalizeOutputConfig } from "../src/structured-output.js";
import {
  completionStreamToMessageEvents,
  completionToMessageResponse,
  messagesToCompletionParams,
  normalizeMessagesContainer,
  prepareBlocksForNativeMessages,
} from "../src/messages-compat.js";
import type {
  ChatCompletion,
  ChatCompletionChunk,
  ChatCompletionDelta,
  CompletionParams,
  MessageStreamEvent,
  MessagesParams,
  PromptTokensDetails,
  ProviderMetadata,
} from "../src/index.js";

const metadata: ProviderMetadata = completeProviderMetadata({
  capabilities: {
    audioSpeech: false,
    audioTranscription: false,
    batch: false,
    completion: true,
    embedding: false,
    imageGeneration: false,
    listModels: false,
    messages: true,
    moderation: false,
    pdfInput: false,
    reasoning: true,
    rerank: false,
    responses: false,
    streaming: true,
    vision: true,
  },
  documentationUrl: "https://example.com",
  name: "messages-fake",
  promptCacheKeySupport: "passthrough",
  requiresApiKey: false,
  tier: "community",
});

function chunk(
  delta: ChatCompletionChunk["choices"][number]["delta"],
  finishReason: ChatCompletionChunk["choices"][number]["finishReason"] = null,
): ChatCompletionChunk {
  return {
    choices: [{ delta, finishReason, index: 0 }],
    created: 1,
    id: "stream-1",
    model: "model-a",
    object: "chat.completion.chunk",
    provider: "messages-fake",
  };
}

class MessagesProvider extends BaseProvider {
  readonly metadata = metadata;
  readonly requests: CompletionParams[] = [];

  override completion(
    params: CompletionParams,
  ): Promise<AsyncIterable<ChatCompletionChunk> | ChatCompletion> {
    this.requests.push(params);
    if (params.stream === true) {
      return Promise.resolve(
        (async function* () {
          yield chunk({ role: "assistant" });
          yield chunk({ reasoning: "plan" });
          yield chunk({ content: "hello" });
          yield chunk({
            toolCalls: [
              {
                function: { arguments: "", name: "weather" },
                id: "tool-1",
                index: 0,
              },
            ],
          });
          yield chunk({
            toolCalls: [{ function: { arguments: '{"city":' }, index: 0 }],
          });
          yield chunk({
            toolCalls: [{ function: { arguments: '"Paris"}' }, index: 0 }],
          });
          yield chunk({}, "tool_calls");
          yield {
            ...chunk({}),
            choices: [],
            usage: {
              completionTokens: 5,
              promptTokens: 10,
              promptTokensDetails: { cachedTokens: 3 },
              totalTokens: 15,
            },
          };
        })(),
      );
    }
    return Promise.resolve({
      choices: [
        {
          finishReason: "tool_calls",
          index: 0,
          message: {
            content: "sunny",
            reasoning: "checked the forecast",
            role: "assistant",
            toolCalls: [
              {
                function: { arguments: '{"city":"Paris"}', name: "weather" },
                id: "tool-1",
                type: "function",
              },
            ],
          },
        },
      ],
      created: 1,
      id: "message-1",
      model: params.model,
      object: "chat.completion",
      provider: "messages-fake",
      usage: {
        completionTokens: 4,
        promptTokens: 12,
        promptTokensDetails: { cachedTokens: 2 },
        totalTokens: 16,
      },
    });
  }
}

describe("Messages compatibility API", () => {
  it("bridges Messages requests and non-streaming completions", async () => {
    const provider = new MessagesProvider();
    const response = await AnyLLM.fromProvider(provider).messages({
      maxTokens: 512,
      messages: [
        {
          content: [
            { text: "What is the weather?", type: "text" },
            {
              source: { type: "url", url: "https://example.com/map.png" },
              type: "image",
            },
          ],
          role: "user",
        },
        {
          content: [
            { thinking: "I should check", type: "thinking" },
            {
              id: "tool-previous",
              input: { city: "Paris" },
              name: "weather",
              type: "tool_use",
            },
          ],
          role: "assistant",
        },
        {
          content: [
            {
              content: "18 C",
              toolUseId: "tool-previous",
              type: "tool_result",
            },
          ],
          role: "user",
        },
      ],
      model: "model-a",
      outputFormat: {
        format: { schema: { title: "Forecast", type: "object" } },
      },
      promptCacheKey: "conversation-1",
      system: [
        { text: "Be", type: "text" },
        { text: " concise", type: "text" },
      ],
      thinking: { budgetTokens: 1_000, type: "enabled" },
      toolChoice: { name: "weather", type: "tool" },
      tools: [
        {
          description: "Get weather",
          inputSchema: { type: "object" },
          name: "weather",
        },
      ],
    });

    expect(provider.requests[0]).toMatchObject({
      maxTokens: 512,
      messages: [
        { content: "Be concise", role: "system" },
        {
          content: [
            { text: "What is the weather?", type: "text" },
            {
              image_url: { url: "https://example.com/map.png" },
              type: "image_url",
            },
          ],
          role: "user",
        },
        {
          content: null,
          reasoning: "I should check",
          role: "assistant",
          toolCalls: [
            {
              function: { arguments: '{"city":"Paris"}', name: "weather" },
              id: "tool-previous",
              type: "function",
            },
          ],
        },
        { content: "18 C", role: "tool", toolCallId: "tool-previous" },
      ],
      model: "model-a",
      promptCacheKey: "conversation-1",
      reasoningEffort: "minimal",
      responseFormat: {
        json_schema: {
          name: "Forecast",
          schema: { title: "Forecast", type: "object" },
        },
        type: "json_schema",
      },
      toolChoice: { function: { name: "weather" }, type: "function" },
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
    });
    expect(response).toMatchObject({
      content: [
        { thinking: "checked the forecast", type: "thinking" },
        { text: "sunny", type: "text" },
        {
          id: "tool-1",
          input: { city: "Paris" },
          name: "weather",
          type: "tool_use",
        },
      ],
      id: "message-1",
      stopReason: "tool_use",
      usage: { cacheReadInputTokens: 2, inputTokens: 10, outputTokens: 4 },
    });
  });

  it("preserves cache write meters and explicit zero cache reads", () => {
    const completion = (details?: PromptTokensDetails): ChatCompletion => {
      const usage: ChatCompletion["usage"] = {
        completionTokens: 1,
        promptTokens: 100,
        totalTokens: 101,
      };
      if (details !== undefined) usage.promptTokensDetails = details;
      return {
        choices: [
          { finishReason: "stop", index: 0, message: { content: "ok", role: "assistant" } },
        ],
        created: 1,
        id: "completion",
        model: "model-a",
        object: "chat.completion",
        provider: "messages-fake",
        usage,
      };
    };

    expect(
      completionToMessageResponse(completion({ cachedTokens: 20, cacheWriteTokens: 12 })).usage,
    ).toEqual({
      cacheCreationInputTokens: 12,
      cacheReadInputTokens: 20,
      inputTokens: 68,
      outputTokens: 1,
    });
    expect(completionToMessageResponse(completion({ cachedTokens: 0 })).usage).toEqual({
      cacheReadInputTokens: 0,
      inputTokens: 100,
      outputTokens: 1,
    });
    expect(
      completionToMessageResponse(
        completion({
          cacheCreationTokenDetails: {
            ephemeral1hInputTokens: 4,
            ephemeral5mInputTokens: 8,
          },
          cacheWriteTokens: 12,
        }),
      ).usage,
    ).toMatchObject({
      cacheCreation: { ephemeral1hInputTokens: 4, ephemeral5mInputTokens: 8 },
      cacheCreationInputTokens: 12,
      inputTokens: 88,
    });
  });

  it("emits a Messages event stream with content block lifecycles and usage", async () => {
    const provider = new MessagesProvider();
    const stream = await AnyLLM.fromProvider(provider).messages({
      maxTokens: 100,
      messages: [{ content: "hello", role: "user" }],
      model: "model-a",
      stream: true,
    });
    const events = [];
    for await (const event of stream) events.push(event);

    expect(events.map((event) => event.type)).toEqual([
      "message_start",
      "content_block_start",
      "content_block_delta",
      "content_block_delta",
      "content_block_stop",
      "content_block_start",
      "content_block_delta",
      "content_block_stop",
      "content_block_start",
      "content_block_delta",
      "content_block_delta",
      "content_block_stop",
      "message_delta",
      "message_stop",
    ]);
    expect(events[3]).toEqual({
      type: "content_block_delta",
      index: 0,
      delta: { type: "signature_delta", signature: "any-llm:bridged-thinking" },
    });
    expect(events.at(-2)).toEqual({
      delta: { stopReason: "tool_use" },
      type: "message_delta",
      usage: { cacheReadInputTokens: 3, inputTokens: 7, outputTokens: 5 },
    });
    expect(provider.requests[0]).toMatchObject({
      stream: true,
      streamOptions: { include_usage: true },
    });
  });

  it("streams a raw outputFormat dict through the Completions bridge", async () => {
    class JsonStreamProvider extends MessagesProvider {
      override completion(
        params: CompletionParams,
      ): Promise<AsyncIterable<ChatCompletionChunk> | ChatCompletion> {
        this.requests.push(params);
        return Promise.resolve(
          (async function* () {
            yield chunk({ content: '{"city_name": ' });
            yield chunk({ content: '"Paris"}' }, "stop");
          })(),
        );
      }
    }
    const provider = new JsonStreamProvider();
    const stream = await AnyLLM.fromProvider(provider).messages({
      maxTokens: 128,
      messages: [{ content: "Capital of France?", role: "user" }],
      model: "model-a",
      outputFormat: {
        effort: "high",
        format: { schema: { title: "City", type: "object" }, type: "json_schema" },
      },
      stream: true,
    });
    const events: MessageStreamEvent[] = [];
    for await (const event of stream) events.push(event);
    const fragments: string[] = [];
    for (const event of events) {
      if (event.type !== "content_block_delta" || event.delta.type !== "text_delta") continue;
      const text = event.delta.text;
      if (isString(text)) fragments.push(text);
    }
    expect(JSON.parse(fragments.join(""))).toEqual({ city_name: "Paris" });
    expect(events.at(-1)?.type).toBe("message_stop");
    expect(provider.requests[0]).toMatchObject({
      reasoningEffort: "high",
      responseFormat: {
        json_schema: { name: "City", schema: { title: "City", type: "object" } },
        type: "json_schema",
      },
      stream: true,
    });
  });

  it("rejects native-only Messages controls on compatibility providers", async () => {
    const llm = AnyLLM.fromProvider(new MessagesProvider());
    await expect(
      llm.messages({
        contextManagement: { edits: [] },
        maxTokens: 10,
        messages: [],
        model: "model-a",
      }),
    ).rejects.toBeInstanceOf(UnsupportedOperationError);
    await expect(
      llm.messages({
        betas: ["context-management"],
        maxTokens: 10,
        messages: [],
        model: "model-a",
      }),
    ).rejects.toBeInstanceOf(UnsupportedOperationError);
    await expect(
      llm.messages({
        container: "container_123",
        maxTokens: 10,
        messages: [],
        model: "model-a",
      }),
    ).rejects.toMatchObject({
      message: expect.stringContaining("container"),
      name: "UnsupportedOperationError",
    });
    await expect(
      llm.messages({
        container: { skills: [{ skillId: "xlsx", type: "anthropic", version: "latest" }] },
        maxTokens: 10,
        messages: [],
        model: "model-a",
      }),
    ).rejects.toBeInstanceOf(UnsupportedOperationError);
    await expect(
      llm.messages({
        container: {},
        maxTokens: 10,
        messages: [],
        model: "model-a",
      }),
    ).rejects.toThrow(/id, skills, or both/u);
  });

  it("accepts Anthropic Skills container objects and rejects malformed ones", () => {
    expect(
      normalizeMessagesContainer({
        skills: [{ skill_id: "xlsx", type: "anthropic", version: "latest" }],
      }),
    ).toEqual({
      skills: [{ skillId: "xlsx", type: "anthropic", version: "latest" }],
    });
    expect(
      normalizeMessagesContainer({
        id: "container_123",
        skills: [
          { skillId: "skill_abc", type: "custom" },
          { skillId: "pdf", type: "anthropic", version: "latest" },
        ],
      }),
    ).toEqual({
      id: "container_123",
      skills: [
        { skillId: "skill_abc", type: "custom" },
        { skillId: "pdf", type: "anthropic", version: "latest" },
      ],
    });
    expect(() => normalizeMessagesContainer({ skills: [{ type: "anthropic" }] })).toThrow(
      /skillId/u,
    );
    expect(() =>
      normalizeMessagesContainer({ skills: [{ skillId: "xlsx", type: "unknown" }] }),
    ).toThrow(/anthropic" or "custom/u);
    expect(() =>
      normalizeMessagesContainer({
        skills: [{ skillId: "xlsx", type: "anthropic" }],
        unexpected: true,
      }),
    ).toThrow(/unexpected fields/u);
    expect(() => normalizeMessagesContainer(123)).toThrow(/string container ID/u);
    expect(() =>
      normalizeMessagesContainer({
        skills: Array.from({ length: 21 }, (_, index) => ({
          skillId: `skill-${index}`,
          type: "anthropic",
        })),
      }),
    ).toThrow(/20 entries/u);
  });

  it("maps optional request controls and uncommon content blocks", () => {
    const params = (overrides: Partial<MessagesParams> = {}): MessagesParams => ({
      maxTokens: 10,
      messages: [],
      model: "model-a",
      ...overrides,
    });

    expect(
      messagesToCompletionParams(
        params({
          messages: [
            {
              content: [
                {
                  content: [{ text: "tool text", type: "text" }],
                  toolUseId: "tool-a",
                  type: "tool_result",
                },
                { toolUseId: "tool-b", type: "tool_result" },
                {
                  source: {
                    data: "aGVsbG8=",
                    mediaType: "image/jpeg",
                    type: "base64",
                  },
                  type: "image",
                },
                { custom: true, type: "provider_block" },
              ],
              role: "user",
            },
            {
              content: [
                { text: "answer", type: "text" },
                { input: {}, type: "tool_use" },
              ],
              role: "assistant",
            },
          ],
          outputFormat: { format: { schema: { type: "object" }, type: "json_schema" } },
          providerOptions: { custom: true },
          serviceTier: "priority",
          stopSequences: ["STOP"],
          stream: false,
          temperature: 0,
          timeout: 2.5,
          toolChoice: { type: "any" },
          tools: [],
          topP: 0.9,
        }),
      ),
    ).toMatchObject({
      messages: [
        { content: "tool text", role: "tool", toolCallId: "tool-a" },
        { content: "", role: "tool", toolCallId: "tool-b" },
        {
          content: [
            {
              image_url: { url: "data:image/jpeg;base64,aGVsbG8=" },
              type: "image_url",
            },
            { custom: true, type: "provider_block" },
          ],
          role: "user",
        },
        { content: "answer", role: "assistant" },
      ],
      providerOptions: { custom: true },
      serviceTier: "priority",
      stop: ["STOP"],
      stream: false,
      temperature: 0,
      timeout: 2.5,
      toolChoice: "required",
      tools: [],
      topP: 0.9,
    });

    expect(() => messagesToCompletionParams(params({ outputFormat: { format: "json" } }))).toThrow(
      InvalidRequestError,
    );
    expect(
      messagesToCompletionParams(params({ thinking: { type: "disabled" } })).reasoningEffort,
    ).toBe("none");
    expect(
      messagesToCompletionParams(params({ thinking: { budgetTokens: 1_500, type: "enabled" } }))
        .reasoningEffort,
    ).toBe("low");
    expect(
      messagesToCompletionParams(params({ thinking: { budgetTokens: 4_000, type: "enabled" } }))
        .reasoningEffort,
    ).toBe("medium");
    expect(
      messagesToCompletionParams(params({ thinking: { budgetTokens: 12_000, type: "enabled" } }))
        .reasoningEffort,
    ).toBe("high");
    expect(
      messagesToCompletionParams(params({ thinking: { budgetTokens: 30_000, type: "enabled" } }))
        .reasoningEffort,
    ).toBe("xhigh");
    expect(
      messagesToCompletionParams(params({ thinking: { type: "enabled" } })).reasoningEffort,
    ).toBe("medium");
    expect(messagesToCompletionParams(params({ toolChoice: { type: "none" } })).toolChoice).toBe(
      "none",
    );
    expect(messagesToCompletionParams(params({ toolChoice: { type: "auto" } })).toolChoice).toBe(
      "auto",
    );
  });

  it("normalizes empty, malformed, and terminal completion variants", () => {
    const completion = (
      finishReason: ChatCompletion["choices"][number]["finishReason"],
      content: ChatCompletion["choices"][number]["message"]["content"],
      toolArguments?: string,
    ): ChatCompletion => {
      const message: ChatCompletion["choices"][number]["message"] = {
        content,
        role: "assistant",
      };
      if (toolArguments !== undefined) {
        message.toolCalls = [
          {
            function: { arguments: toolArguments, name: "tool" },
            id: "tool-1",
            type: "function",
          },
        ];
      }
      return {
        choices: [{ finishReason, index: 0, message }],
        created: 1,
        id: "completion",
        model: "model-a",
        object: "chat.completion",
        provider: "messages-fake",
      };
    };

    expect(completionToMessageResponse(completion("length", null))).toMatchObject({
      content: [{ text: "", type: "text" }],
      stopReason: "max_tokens",
      usage: { inputTokens: 0, outputTokens: 0 },
    });
    expect(
      completionToMessageResponse(
        completion("function_call", [{ text: "part", type: "text" }], "bad"),
      ),
    ).toMatchObject({
      content: [
        { text: "part", type: "text" },
        { input: {}, type: "tool_use" },
      ],
      stopReason: "tool_use",
    });
    expect(completionToMessageResponse(completion("stop", "done", ""))).toMatchObject({
      content: [
        { text: "done", type: "text" },
        { input: {}, type: "tool_use" },
      ],
      stopReason: "tool_use",
    });
    expect(completionToMessageResponse(completion("content_filter", "partial"))).toMatchObject({
      content: [{ text: "partial", type: "text" }],
      stopReason: "refusal",
    });
  });

  it("maps typed refusals to stop_reason=refusal and preserves the refusal text", () => {
    const completion = (message: ChatCompletion["choices"][number]["message"]): ChatCompletion => ({
      choices: [{ finishReason: "stop", index: 0, message }],
      created: 1,
      id: "completion",
      model: "model-a",
      object: "chat.completion",
      provider: "messages-fake",
    });

    expect(
      completionToMessageResponse(
        completion({
          content: null,
          refusal: "I cannot help with that request.",
          role: "assistant",
        }),
      ),
    ).toMatchObject({
      content: [{ text: "I cannot help with that request.", type: "text" }],
      stopReason: "refusal",
    });

    expect(
      completionToMessageResponse(
        completion({
          content: "partial",
          refusal: "Response blocked by Gemini content filtering.",
          role: "assistant",
        }),
      ),
    ).toMatchObject({
      content: [
        { text: "partial", type: "text" },
        { text: "Response blocked by Gemini content filtering.", type: "text" },
      ],
      stopReason: "refusal",
    });
  });

  it("maps streaming refusals and content_filter finish reasons", async () => {
    const eventsFrom = async (chunks: ChatCompletionChunk[]): Promise<MessageStreamEvent[]> => {
      const events: MessageStreamEvent[] = [];
      for await (const event of completionStreamToMessageEvents(
        (async function* () {
          yield* chunks;
        })(),
      )) {
        events.push(event);
      }
      return events;
    };

    const refusalEvents = await eventsFrom([
      chunk({ role: "assistant", refusal: "I cannot " }),
      chunk({ refusal: "assist with that." }),
      chunk({}, "stop"),
    ]);
    expect(refusalEvents).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          contentBlock: { text: "", type: "text" },
          type: "content_block_start",
        }),
        expect.objectContaining({
          delta: { text: "I cannot ", type: "text_delta" },
          type: "content_block_delta",
        }),
        expect.objectContaining({
          delta: { text: "assist with that.", type: "text_delta" },
          type: "content_block_delta",
        }),
        expect.objectContaining({ delta: { stopReason: "refusal" }, type: "message_delta" }),
      ]),
    );

    const filterEvents = await eventsFrom([
      chunk({ role: "assistant", content: "partial" }),
      chunk({}, "content_filter"),
    ]);
    expect(filterEvents).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          delta: { text: "partial", type: "text_delta" },
          type: "content_block_delta",
        }),
        expect.objectContaining({ delta: { stopReason: "refusal" }, type: "message_delta" }),
      ]),
    );

    const mixed = await eventsFrom([
      chunk(
        {
          content: "partial",
          refusal: "Response blocked by Gemini content filtering.",
        },
        "content_filter",
      ),
    ]);
    const textDeltas = mixed.filter(
      (event) =>
        event.type === "content_block_delta" &&
        "delta" in event &&
        event.delta.type === "text_delta",
    );
    expect(textDeltas).toHaveLength(2);
    expect(mixed).toEqual(
      expect.arrayContaining([
        expect.objectContaining({ delta: { stopReason: "refusal" }, type: "message_delta" }),
      ]),
    );
  });

  it("handles empty and failed completion streams", async () => {
    const empty = completionStreamToMessageEvents(
      (async function* (): AsyncIterable<ChatCompletionChunk> {
        yield* [];
      })(),
    );
    const emptyEvents = [];
    for await (const event of empty) emptyEvents.push(event);
    expect(emptyEvents).toEqual([]);

    const failed = completionStreamToMessageEvents(
      (async function* (): AsyncIterable<ChatCompletionChunk> {
        yield chunk({ content: "" }, "length");
        throw new Error("stream failed");
      })(),
    );
    const failedEvents: MessageStreamEvent[] = [];
    await expect(async () => {
      for await (const event of failed) failedEvents.push(event);
    }).rejects.toThrow("stream failed");
    expect(failedEvents.map((event) => event.type)).toEqual(["message_start", "message_delta"]);
  });

  it("holds text that arrives mid tool-call until the tool block stops", async () => {
    const events: MessageStreamEvent[] = [];
    for await (const event of completionStreamToMessageEvents(
      (async function* () {
        yield chunk({
          toolCalls: [
            {
              function: { arguments: '{"ci', name: "get_weather" },
              id: "call_a",
              index: 0,
            },
          ],
        });
        yield chunk({ content: "Checking." });
        yield chunk({
          toolCalls: [{ function: { arguments: 'ty":"Oslo"}' }, index: 0 }],
        });
        yield chunk({ content: " Done." });
        yield chunk({}, "tool_calls");
      })(),
    )) {
      events.push(event);
    }
    const blockEvents = events.filter(
      (event) =>
        event.type === "content_block_start" ||
        event.type === "content_block_delta" ||
        event.type === "content_block_stop",
    );
    expect(
      blockEvents.map((event) => [event.type, "index" in event ? event.index : undefined]),
    ).toEqual([
      ["content_block_start", 0],
      ["content_block_delta", 0],
      ["content_block_delta", 0],
      ["content_block_stop", 0],
      ["content_block_start", 1],
      ["content_block_delta", 1],
      ["content_block_stop", 1],
    ]);
    expect(
      events
        .filter(
          (event) =>
            event.type === "content_block_delta" &&
            "index" in event &&
            event.index === 1 &&
            event.delta.type === "text_delta",
        )
        .map((event) =>
          event.type === "content_block_delta" && event.delta.type === "text_delta"
            ? event.delta.text
            : "",
        ),
    ).toEqual(["Checking. Done."]);
    expect(events.at(-2)).toMatchObject({ delta: { stopReason: "tool_use" } });
  });

  it.each([
    ["tool_calls", "tool_use"],
    ["stop", "tool_use"],
    ["length", "max_tokens"],
    ["content_filter", "refusal"],
  ] as const)(
    "maps a tool-call completion with finish_reason %s to stop_reason %s",
    (finishReason, expectedStop) => {
      expect(
        completionToMessageResponse({
          choices: [
            {
              finishReason,
              index: 0,
              message: {
                content: null,
                role: "assistant",
                toolCalls: [
                  {
                    function: { arguments: '{"city":"London"}', name: "get_weather" },
                    id: "call_weather",
                    type: "function",
                  },
                ],
              },
            },
          ],
          created: 1,
          id: "chatcmpl-456",
          model: "model-a",
          object: "chat.completion",
          provider: "messages-fake",
        }),
      ).toMatchObject({ stopReason: expectedStop });
    },
  );

  it.each([
    [false, "tool_calls", "tool_use"],
    [true, "tool_calls", "tool_use"],
    [false, "stop", "tool_use"],
    [true, "stop", "tool_use"],
    [false, "length", "max_tokens"],
    [true, "length", "max_tokens"],
    [false, "content_filter", "refusal"],
    [true, "content_filter", "refusal"],
  ] as const)(
    "maps streamed tool use with finish_reason %s (separate finish %s) to %s",
    async (separateFinish, finishReason, expectedStop) => {
      const toolDelta: ChatCompletionChunk["choices"][number]["delta"] = {
        toolCalls: [
          {
            function: { arguments: '{"city":"London"}', name: "get_weather" },
            id: "call_weather",
            index: 0,
          },
        ],
      };
      const events: MessageStreamEvent[] = [];
      for await (const event of completionStreamToMessageEvents(
        (async function* () {
          yield chunk(toolDelta, separateFinish ? null : finishReason);
          if (separateFinish) yield chunk({}, finishReason);
        })(),
      )) {
        events.push(event);
      }
      expect(events.at(-2)).toMatchObject({ delta: { stopReason: expectedStop } });
    },
  );

  it.each<ChatCompletionDelta>([
    { content: "The capital of France is Par" },
    {
      toolCalls: [
        {
          function: { arguments: '{"city": "Par', name: "get_weather" },
          id: "call_1",
          index: 0,
        },
      ],
    },
    { refusal: "I can't help with" },
  ])("does not complete a stream that ends without a finish reason ($#)", async (delta) => {
    const events: MessageStreamEvent[] = [];
    for await (const event of completionStreamToMessageEvents(
      (async function* () {
        yield {
          ...chunk(delta),
          usage: { completionTokens: 10, promptTokens: 100, totalTokens: 110 },
        };
      })(),
    )) {
      events.push(event);
    }
    expect(events.map((event) => event.type)).toEqual([
      "message_start",
      "content_block_start",
      "content_block_delta",
      "message_delta",
    ]);
    const deltaEvent = events.at(-1);
    expect(deltaEvent).toMatchObject({
      delta: { stopReason: null },
      type: "message_delta",
      usage: { outputTokens: 10 },
    });
  });

  it("does not flush held text when a cut stream never sends a finish reason", async () => {
    const events: MessageStreamEvent[] = [];
    for await (const event of completionStreamToMessageEvents(
      (async function* () {
        yield chunk({
          toolCalls: [
            {
              function: { arguments: "{}", name: "get_weather" },
              id: "call_a",
              index: 0,
            },
          ],
        });
        yield chunk({ content: "Checking." });
      })(),
    )) {
      events.push(event);
    }
    expect(events.map((event) => event.type)).toEqual([
      "message_start",
      "content_block_start",
      "content_block_delta",
      "message_delta",
    ]);
    expect(events.at(-1)).toMatchObject({ delta: { stopReason: null }, type: "message_delta" });
    expect(
      events.some(
        (event) =>
          event.type === "content_block_delta" &&
          "delta" in event &&
          event.delta.type === "text_delta",
      ),
    ).toBe(false);
  });

  it("drops an unknown tool-argument fragment instead of filing it under text", async () => {
    const events: MessageStreamEvent[] = [];
    for await (const event of completionStreamToMessageEvents(
      (async function* () {
        yield chunk({ content: "Hi" });
        yield chunk({
          toolCalls: [{ function: { arguments: "{}" }, index: 3 }],
        });
      })(),
    )) {
      events.push(event);
    }
    expect(
      events.some(
        (event) =>
          event.type === "content_block_delta" &&
          "delta" in event &&
          event.delta.type === "input_json_delta",
      ),
    ).toBe(false);
  });

  it("omits an empty text block beside a non-streaming tool call", () => {
    const response = completionToMessageResponse({
      choices: [
        {
          finishReason: "tool_calls",
          index: 0,
          message: {
            content: "",
            role: "assistant",
            toolCalls: [
              {
                function: { arguments: '{"city":"Paris"}', name: "get_weather" },
                id: "call_a",
                type: "function",
              },
            ],
          },
        },
      ],
      created: 0,
      id: "chatcmpl-1",
      model: "deepseek-v4",
      object: "chat.completion",
      provider: "messages-fake",
    });
    expect(response.content).toHaveLength(1);
    expect(response.content[0]).toMatchObject({
      id: "call_a",
      input: { city: "Paris" },
      type: "tool_use",
    });
  });

  it("converts empty assistant text beside tool_use to null content", () => {
    expect(
      messagesToCompletionParams({
        maxTokens: 32,
        messages: [
          {
            content: [
              { text: "", type: "text" },
              {
                id: "call_a",
                input: { city: "Paris" },
                name: "get_weather",
                type: "tool_use",
              },
            ],
            role: "assistant",
          },
        ],
        model: "model-a",
      }).messages[0],
    ).toMatchObject({
      content: null,
      toolCalls: [{ function: { arguments: '{"city":"Paris"}' } }],
    });
  });

  it("keeps empty assistant text when there are no tool calls", () => {
    expect(
      messagesToCompletionParams({
        maxTokens: 32,
        messages: [{ content: [{ text: "", type: "text" }], role: "assistant" }],
        model: "model-a",
      }).messages[0],
    ).toMatchObject({ content: "", role: "assistant" });
    expect(
      messagesToCompletionParams({
        maxTokens: 32,
        messages: [{ content: [{ text: "", type: "text" }], role: "assistant" }],
        model: "model-a",
      }).messages[0],
    ).not.toHaveProperty("toolCalls");
  });

  it("opens no Messages text block for empty streamed content", async () => {
    const events: MessageStreamEvent[] = [];
    for await (const event of completionStreamToMessageEvents(
      (async function* () {
        yield chunk({ content: "" });
      })(),
    )) {
      events.push(event);
    }
    expect(events.map((event) => event.type)).toEqual(["message_start", "message_delta"]);
    expect(events.at(-1)).toMatchObject({ delta: { stopReason: null }, type: "message_delta" });
  });

  it("routes interleaved parallel tool-call arguments to their own content blocks", async () => {
    const stream = completionStreamToMessageEvents(
      (async function* (): AsyncIterable<ChatCompletionChunk> {
        yield chunk({ role: "assistant" });
        yield chunk({
          toolCalls: [{ function: { name: "first" }, id: "tool-1", index: 0 }],
        });
        yield chunk({
          toolCalls: [{ function: { name: "second" }, id: "tool-2", index: 1 }],
        });
        yield chunk({
          toolCalls: [{ function: { arguments: '{"one":' }, index: 0 }],
        });
        yield chunk({
          toolCalls: [{ function: { arguments: '{"two":' }, index: 1 }],
        });
        yield chunk({
          toolCalls: [{ function: { arguments: "1}" }, index: 0 }],
        });
        yield chunk({
          toolCalls: [{ function: { arguments: "2}" }, index: 1 }],
        });
        yield chunk({}, "tool_calls");
      })(),
    );
    const events: MessageStreamEvent[] = [];
    for await (const event of stream) events.push(event);

    expect(events.filter((event) => event.type === "content_block_start")).toMatchObject([
      { contentBlock: { id: "tool-1", name: "first" }, index: 0 },
      { contentBlock: { id: "tool-2", name: "second" }, index: 1 },
    ]);
    expect(events.filter((event) => event.type === "content_block_delta")).toMatchObject([
      { delta: { partialJson: '{"one":' }, index: 0 },
      { delta: { partialJson: '{"two":' }, index: 1 },
      { delta: { partialJson: "1}" }, index: 0 },
      { delta: { partialJson: "2}" }, index: 1 },
    ]);
    expect(events.filter((event) => event.type === "content_block_stop")).toEqual([
      { index: 0, type: "content_block_stop" },
      { index: 1, type: "content_block_stop" },
    ]);
  });

  it("preserves thinking, tool-result attachments, and sequential tool use", () => {
    const png = "abc123";
    const params = messagesToCompletionParams({
      maxTokens: 32,
      messages: [
        { content: "take a screenshot", role: "user" },
        {
          content: [
            { signature: "sig-abc", thinking: "call the tool", type: "thinking" },
            { id: "toolu_1", input: {}, name: "screenshot", type: "tool_use" },
          ],
          role: "assistant",
        },
        {
          content: [
            {
              content: [
                { text: "partial capture:", type: "text" },
                {
                  source: { data: png, mediaType: "image/png", type: "base64" },
                  type: "image",
                },
              ],
              isError: true,
              toolUseId: "toolu_1",
              type: "tool_result",
            },
          ],
          role: "user",
        },
      ],
      model: "model-a",
      toolChoice: { disableParallelToolUse: true, type: "auto" },
      tools: [
        {
          description: "grab the screen",
          inputSchema: { type: "object" },
          name: "screenshot",
        },
      ],
    });

    expect(params.parallelToolCalls).toBe(false);
    expect(params.toolChoice).toBe("auto");
    expect(params.messages[1]).toMatchObject({
      extraContent: { anthropic: { signature: "sig-abc" } },
      reasoning: "call the tool",
      role: "assistant",
    });
    expect(params.messages[2]).toEqual({
      content: "Error: partial capture:",
      role: "tool",
      toolCallId: "toolu_1",
    });
    expect(params.messages[3]).toEqual({
      content: [{ image_url: { url: `data:image/png;base64,${png}` }, type: "image_url" }],
      role: "user",
    });
  });

  it("prefixes tool-result errors and renders search, reference, and browser blocks as text", () => {
    const tabs = [{ active: true, id: "t1", title: "Example", url: "https://example.com" }];
    const changes = [{ tab_id: "t1", type: "tab_opened" }];
    const params = messagesToCompletionParams({
      maxTokens: 10,
      messages: [
        {
          content: [
            {
              content: "timed out",
              isError: true,
              toolUseId: "call_1",
              type: "tool_result",
            },
          ],
          role: "user",
        },
        {
          content: [
            {
              content: "",
              isError: true,
              toolUseId: "call_2",
              type: "tool_result",
            },
          ],
          role: "user",
        },
        {
          content: [
            {
              content: "Error: already prefixed",
              isError: true,
              toolUseId: "call_3",
              type: "tool_result",
            },
          ],
          role: "user",
        },
        {
          content: [
            {
              content: "ok",
              isError: false,
              toolUseId: "call_4",
              type: "tool_result",
            },
          ],
          role: "user",
        },
        {
          content: [
            {
              content: [
                { text: "Found:", type: "text" },
                {
                  content: [
                    { text: "Sunny, ", type: "text" },
                    { text: "15C", type: "text" },
                    { type: "image" },
                  ],
                  source: "https://example.com/paris",
                  title: "Paris weather",
                  type: "search_result",
                },
                { text: "Done.", type: "text" },
              ],
              toolUseId: "call_5",
              type: "tool_result",
            },
          ],
          role: "user",
        },
        {
          content: [
            {
              content: [
                { tool_name: "get_weather", type: "tool_reference" },
                {
                  cache_control: null,
                  state_changes: changes,
                  tabs,
                  type: "browser_state",
                },
                { tabs: [], type: "browser_state" },
              ],
              toolUseId: "call_6",
              type: "tool_result",
            },
          ],
          role: "user",
        },
      ],
      model: "model-a",
    });

    expect(params.messages[0]).toEqual({
      content: "Error: timed out",
      role: "tool",
      toolCallId: "call_1",
    });
    expect(params.messages[1]).toEqual({
      content: "Error",
      role: "tool",
      toolCallId: "call_2",
    });
    expect(params.messages[2]).toEqual({
      content: "Error: already prefixed",
      role: "tool",
      toolCallId: "call_3",
    });
    expect(params.messages[3]).toEqual({
      content: "ok",
      role: "tool",
      toolCallId: "call_4",
    });
    expect(params.messages[4]).toEqual({
      content: "Found:\nParis weather\nhttps://example.com/paris\nSunny, 15C\nDone.",
      role: "tool",
      toolCallId: "call_5",
    });
    expect(params.messages[5]).toEqual({
      content: [
        "Tool reference: get_weather",
        JSON.stringify({ tabs, state_changes: changes }),
        JSON.stringify({ tabs: [] }),
      ].join("\n"),
      role: "tool",
      toolCallId: "call_6",
    });
  });

  it("accepts a bare outputFormat schema and rejects empty ones", () => {
    expect(
      messagesToCompletionParams({
        maxTokens: 10,
        messages: [{ content: "Hello", role: "user" }],
        model: "model-a",
        outputFormat: { schema: { title: "City", type: "object" }, type: "json_schema" },
      }).responseFormat,
    ).toEqual({
      json_schema: { name: "City", schema: { title: "City", type: "object" } },
      type: "json_schema",
    });
    const effortOnly = messagesToCompletionParams({
      maxTokens: 10,
      messages: [{ content: "Hello", role: "user" }],
      model: "model-a",
      outputFormat: { effort: "high" },
    });
    expect(effortOnly.responseFormat).toBeUndefined();
    expect(effortOnly.reasoningEffort).toBe("high");
    const effortAndSchema = messagesToCompletionParams({
      maxTokens: 10,
      messages: [{ content: "Hello", role: "user" }],
      model: "model-a",
      outputFormat: {
        effort: "max",
        format: { schema: { type: "object" }, type: "json_schema" },
      },
    });
    expect(effortAndSchema.responseFormat).toEqual({
      json_schema: { name: "structured_output", schema: { type: "object" } },
      type: "json_schema",
    });
    expect(effortAndSchema.reasoningEffort).toBe("max");
    expect(
      messagesToCompletionParams({
        maxTokens: 4096,
        messages: [{ content: "Hello", role: "user" }],
        model: "model-a",
        outputFormat: { effort: "low" },
        thinking: { budgetTokens: 1024, type: "enabled" },
      }).reasoningEffort,
    ).toBe("low");
    expect(
      messagesToCompletionParams({
        maxTokens: 4096,
        messages: [{ content: "Hello", role: "user" }],
        model: "model-a",
        outputFormat: { effort: "low" },
        thinking: { type: "adaptive" },
      }).reasoningEffort,
    ).toBe("low");
    expect(
      messagesToCompletionParams({
        maxTokens: 4096,
        messages: [{ content: "Hello", role: "user" }],
        model: "model-a",
        outputFormat: { effort: "low" },
        thinking: { type: "disabled" },
      }).reasoningEffort,
    ).toBe("none");
    for (const effort of ["extreme", "none", "minimal", "auto"]) {
      expect(() =>
        messagesToCompletionParams({
          maxTokens: 10,
          messages: [{ content: "Hello", role: "user" }],
          model: "model-a",
          outputFormat: { effort },
        }),
      ).toThrow(InvalidRequestError);
    }
    expect(() =>
      messagesToCompletionParams({
        maxTokens: 10,
        messages: [{ content: "Hello", role: "user" }],
        model: "model-a",
        outputFormat: { format: { type: "json_schema" } },
      }),
    ).toThrow(/carries no JSON schema/u);
    expect(() =>
      messagesToCompletionParams({
        maxTokens: 10,
        messages: [{ content: "Hello", role: "user" }],
        model: "model-a",
        outputFormat: { schema: {}, type: "json_schema" },
      }),
    ).toThrow(/carries no JSON schema/u);
    expect(normalizeOutputConfig({ schema: { type: "object" }, type: "json_schema" })).toEqual({
      format: { schema: { type: "object" }, type: "json_schema" },
    });
    expect(normalizeOutputConfig({ effort: "high" })).toEqual({ effort: "high" });
  });

  it("keeps parallel tool-result attachments contiguous and validates media", () => {
    const result = messagesToCompletionParams({
      maxTokens: 10,
      messages: [
        {
          content: [
            {
              content: [
                { text: "one", type: "text" },
                {
                  source: { data: "abc123", mediaType: "image/png", type: "base64" },
                  type: "image",
                },
              ],
              toolUseId: "call_1",
              type: "tool_result",
            },
            {
              content: [
                { text: "two", type: "text" },
                {
                  source: { data: "cGRm", mediaType: "application/pdf", type: "base64" },
                  type: "document",
                },
              ],
              toolUseId: "call_2",
              type: "tool_result",
            },
            { text: "what is in them", type: "text" },
          ],
          role: "user",
        },
      ],
      model: "model-a",
    });
    expect(result.messages.map((message) => message.role)).toEqual(["tool", "tool", "user"]);
    expect(result.messages[2]?.content).toEqual([
      { image_url: { url: "data:image/png;base64,abc123" }, type: "image_url" },
      {
        file: { file_data: "data:application/pdf;base64,cGRm", filename: "document.pdf" },
        type: "file",
      },
      { text: "what is in them", type: "text" },
    ]);

    expect(() =>
      messagesToCompletionParams({
        maxTokens: 10,
        messages: [
          {
            content: [{ source: { type: "unknown_source" }, type: "image" }],
            role: "user",
          },
        ],
        model: "model-a",
      }),
    ).toThrow(/carries no payload/u);
  });

  it("omits a thinking signature when several thinking blocks are joined", () => {
    const params = messagesToCompletionParams({
      maxTokens: 10,
      messages: [
        {
          content: [
            { signature: "sig-1", thinking: "first ", type: "thinking" },
            { signature: "sig-2", thinking: "second", type: "thinking" },
            { text: "answer", type: "text" },
          ],
          role: "assistant",
        },
      ],
      model: "model-a",
    });
    expect(params.messages[0]).toMatchObject({
      content: "answer",
      reasoning: "first second",
    });
    expect(params.messages[0]).not.toHaveProperty("extraContent");
  });

  it("relabels a synthesized parallelToolCalls rejection", async () => {
    class RejectingProvider extends BaseProvider {
      readonly metadata = metadata;
      override completion(): Promise<ChatCompletion> {
        return Promise.reject(new UnsupportedParameterError("parallelToolCalls", metadata.name));
      }
    }
    const llm = AnyLLM.fromProvider(new RejectingProvider());
    await expect(
      llm.messages({
        maxTokens: 32,
        messages: [{ content: "hi", role: "user" }],
        model: "model-a",
        toolChoice: { disableParallelToolUse: true, type: "auto" },
        tools: [{ inputSchema: { type: "object" }, name: "t" }],
      }),
    ).rejects.toMatchObject({ parameterName: "toolChoice.disableParallelToolUse" });
    await expect(
      llm.messages({
        maxTokens: 32,
        messages: [{ content: "hi", role: "user" }],
        model: "model-a",
      }),
    ).rejects.toMatchObject({ parameterName: "parallelToolCalls" });
  });

  it("exposes the stateless Messages helper", async () => {
    registerProvider("messages-fake", () => new MessagesProvider(), {
      metadata,
      override: true,
    });
    await expect(
      messages({
        maxTokens: 10,
        messages: [{ content: "hello", role: "user" }],
        model: "messages-fake:model-b",
      }),
    ).resolves.toMatchObject({ model: "model-b", type: "message" });
  });

  it("forwards provider-native tools instead of unnamed functions", () => {
    expect(
      messagesToCompletionParams({
        maxTokens: 32,
        messages: [{ content: "search", role: "user" }],
        model: "gemini-test",
        tools: [{ google_search: {} }, { inputSchema: { type: "object" }, name: "get_weather" }],
      }).tools,
    ).toEqual([
      { google_search: {} },
      {
        function: { name: "get_weather", parameters: { type: "object" } },
        type: "function",
      },
    ]);
  });

  it("carries Gemini signatures and code execution through the Messages bridge", () => {
    const signature = { google: { thoughtSignature: "c2ln" } };
    const completion: ChatCompletion = {
      choices: [
        {
          finishReason: "tool_calls",
          index: 0,
          message: {
            content: "Checking.",
            extraContent: {
              google: {
                code_execution: [
                  { code: "print(1)", id: "exec_1", language: "PYTHON", type: "executable_code" },
                  {
                    id: "exec_1",
                    outcome: "OUTCOME_OK",
                    output: "1\n",
                    type: "code_execution_result",
                  },
                ],
                thoughtSignature: "c2ln",
              },
            },
            role: "assistant",
            toolCalls: [
              {
                extraContent: signature,
                function: { arguments: '{"city":"Paris"}', name: "get_weather" },
                id: "call_a",
                type: "function",
              },
            ],
          },
        },
      ],
      created: 0,
      id: "chatcmpl-gemini",
      model: "gemini-3-pro",
      object: "chat.completion",
      provider: "gemini",
    };
    const converted = completionToMessageResponse(completion);
    expect(converted.content).toMatchObject([
      { name: "code_execution", type: "server_tool_use" },
      { type: "code_execution_tool_result" },
      { extraContent: signature, text: "Checking.", type: "text" },
      { extraContent: signature, id: "call_a", type: "tool_use" },
    ]);

    const replayed = messagesToCompletionParams({
      maxTokens: 32,
      messages: [{ content: converted.content, role: "assistant" }],
      model: "gemini-3-pro",
    });
    expect(replayed.messages[0]?.extraContent).toMatchObject({
      google: {
        code_execution: [
          { code: "print(1)", id: "exec_1", language: "PYTHON", type: "executable_code" },
          { id: "exec_1", outcome: "OUTCOME_OK", output: "1\n", type: "code_execution_result" },
        ],
        thoughtSignature: "c2ln",
      },
    });
    expect(replayed.messages[0]?.toolCalls?.[0]?.extraContent).toEqual(signature);
  });

  it("puts cache_control breakpoints in extraContent only when asked", () => {
    const ephemeral = { ttl: "1h", type: "ephemeral" };
    const without = messagesToCompletionParams({
      cacheControl: ephemeral,
      maxTokens: 32,
      messages: [
        { content: [{ cacheControl: ephemeral, text: "Hello", type: "text" }], role: "user" },
      ],
      model: "gpt-5.6",
      system: [{ cacheControl: ephemeral, text: "Be brief.", type: "text" }],
    });
    expect(without.messages.every((message) => message.extraContent === undefined)).toBe(true);

    const withBreakpoints = messagesToCompletionParams(
      {
        cacheControl: ephemeral,
        maxTokens: 32,
        messages: [
          { content: [{ cacheControl: ephemeral, text: "Hello", type: "text" }], role: "user" },
        ],
        model: "gemini-test",
        system: [{ cacheControl: ephemeral, text: "Be brief.", type: "text" }],
      },
      { cacheBreakpoints: true },
    );
    expect(withBreakpoints.messages[0]?.extraContent).toEqual({ cache_control: ephemeral });
    expect(withBreakpoints.messages.at(-1)?.extraContent).toEqual({ cache_control: ephemeral });
  });

  it("strips extra_content and renders foreign code execution as text for native Messages", () => {
    const messages = [
      { content: "Weather?", role: "user" as const },
      {
        content: [
          {
            extra_content: { google: { thought_signature: "c2ln" } },
            text: "Checking.",
            type: "text",
          },
          {
            extra_content: { google: { thought_signature: "c2ln" } },
            id: "call_a",
            input: {},
            name: "get_weather",
            type: "tool_use",
          },
          {
            id: "exec_1",
            input: { code: "1+1", language: "python" },
            name: "code_execution",
            type: "server_tool_use",
          },
          {
            content: {
              content: [],
              return_code: 0,
              stderr: "",
              stdout: "2",
              type: "code_execution_result",
            },
            tool_use_id: "exec_1",
            type: "code_execution_tool_result",
          },
        ],
        role: "assistant" as const,
      },
    ];
    const prepared = prepareBlocksForNativeMessages(messages);
    expect(prepared[1]?.content).toEqual([
      { text: "Checking.", type: "text" },
      { id: "call_a", input: {}, name: "get_weather", type: "tool_use" },
      {
        text: "Code execution (python):\n```python\n1+1\n```\nOutput:\n2",
        type: "text",
      },
    ]);
    expect(messages[1]?.content[0]).toHaveProperty("extra_content");
  });

  it("opens streamed tool_use blocks with extraContent and emits code execution whole", async () => {
    const events: MessageStreamEvent[] = [];
    for await (const event of completionStreamToMessageEvents(
      (async function* () {
        yield chunk({
          extraContent: {
            google: {
              code_execution: [
                { code: "print(1)", id: "exec_1", language: "PYTHON", type: "executable_code" },
              ],
            },
          },
        });
        yield chunk({
          extraContent: {
            google: {
              code_execution: [
                {
                  id: "exec_1",
                  outcome: "OUTCOME_OK",
                  output: "1\n",
                  type: "code_execution_result",
                },
              ],
            },
          },
        });
        yield chunk({
          toolCalls: [
            {
              extraContent: { google: { thoughtSignature: "c2ln" } },
              function: { arguments: "{}", name: "get_weather" },
              id: "call_a",
              index: 0,
            },
          ],
        });
        yield chunk({}, "tool_calls");
      })(),
    )) {
      events.push(event);
    }
    expect(events.filter((event) => event.type === "content_block_start")).toMatchObject([
      { contentBlock: { name: "code_execution", type: "server_tool_use" }, index: 0 },
      { contentBlock: { type: "code_execution_tool_result" }, index: 1 },
      {
        contentBlock: { extraContent: { google: { thoughtSignature: "c2ln" } }, id: "call_a" },
        index: 2,
      },
    ]);
  });
});

describe("catch-up bridge replay contracts", () => {
  it("converts user PDF and search result blocks and replays synthetic thinking without a fake native signature", async () => {
    const provider = new MessagesProvider();
    const llm = AnyLLM.fromProvider(provider);
    const result = await llm.messages({
      model: "model-a",
      maxTokens: 100,
      messages: [
        {
          role: "user",
          content: [
            {
              type: "document",
              source: { type: "base64", media_type: "application/pdf", data: "JVBERi0=" },
            },
            { type: "document", source: { type: "url", url: "https://example.test/report" } },
            {
              type: "search_result",
              title: "Title",
              source: "https://example.test",
              content: [{ type: "text", text: "Body" }],
            },
          ],
        },
      ],
    });
    expect(provider.requests[0]?.messages[0]?.content).toEqual([
      {
        type: "file",
        file: { file_data: "data:application/pdf;base64,JVBERi0=", filename: "document.pdf" },
      },
      {
        type: "file",
        file: { file_data: "https://example.test/report", filename: "document.pdf" },
      },
      { type: "text", text: "Title\nhttps://example.test\nBody" },
    ]);
    expect(result.content[0]).toMatchObject({
      type: "thinking",
      signature: "any-llm:bridged-thinking",
    });
    await llm.messages({
      model: "model-a",
      maxTokens: 100,
      messages: [
        { role: "assistant", content: result.content },
        { role: "user", content: "continue" },
      ],
    });
    expect(provider.requests[1]?.messages[0]).toMatchObject({ reasoning: "checked the forecast" });
    expect(provider.requests[1]?.messages[0]?.extraContent?.anthropic).toBeUndefined();
    expect(result.content[0]).toHaveProperty("signature", "any-llm:bridged-thinking");
  });
  it("opens a distinct Messages block for a different call reusing an index", async () => {
    async function* chunks() {
      yield chunk({
        toolCalls: [{ index: 0, id: "one", function: { name: "first", arguments: "{}" } }],
      });
      yield chunk({
        toolCalls: [{ index: 0, id: "two", function: { name: "second", arguments: "{" } }],
      });
      yield chunk({ toolCalls: [{ index: 0, id: "two", function: { arguments: "}" } }] });
      yield chunk({}, "tool_calls");
    }
    const events = [];
    for await (const event of completionStreamToMessageEvents(chunks())) events.push(event);
    const starts = events.filter((event) => event.type === "content_block_start");
    expect(starts).toMatchObject([
      { index: 0, contentBlock: { id: "one" } },
      { index: 1, contentBlock: { id: "two" } },
    ]);
    expect(events.filter((event) => event.type === "content_block_stop")).toEqual([
      { index: 0, type: "content_block_stop" },
      { index: 1, type: "content_block_stop" },
    ]);
  });
  it("refuses safeguards on a plain completion bridge", async () => {
    const provider = new MessagesProvider();
    await expect(
      AnyLLM.fromProvider(provider).messages({
        model: "model",
        maxTokens: 64,
        messages: [{ role: "user", content: "hi" }],
        safeguards: [{ type: "dangerous_tool_use" }],
      }),
    ).rejects.toBeInstanceOf(UnsupportedOperationError);
    expect(provider.requests).toEqual([]);
  });
});
