import { includeWhen, isString, parseJsonObject } from "../src/utils.js";
import type { JsonObject } from "../src/types.js";
import {
  BlockedReason,
  FinishReason as GeminiFinishReason,
  FunctionCallingConfigMode,
  type GenerateContentResponse,
  GoogleGenAI,
  MediaModality,
} from "@google/genai";
import { fileURLToPath } from "node:url";
import { afterEach, describe, expect, it, vi } from "vitest";

import {
  AnyLLM,
  BatchNotCompleteError,
  ContentFilterError,
  ContextLengthExceededError,
  GeminiProvider,
  InvalidRequestError,
  MissingApiKeyError,
  ProviderError,
  RateLimitError,
  UnsupportedParameterError,
} from "../src/index.js";
import {
  geminiDeveloperHttpOptions,
  geminiHttpOptionsWithRetries,
} from "../src/providers/gemini.js";
import type {
  ChatCompletion,
  ChatCompletionChunk,
  ChatMessage,
  CompletionParams,
  FunctionCall,
} from "../src/types.js";

interface FakeModels {
  countTokens: ReturnType<typeof vi.fn>;
  embedContent: ReturnType<typeof vi.fn>;
  generateContent: ReturnType<typeof vi.fn>;
  generateContentStream: ReturnType<typeof vi.fn>;
  list: ReturnType<typeof vi.fn>;
}

interface FakeCaches {
  create: ReturnType<typeof vi.fn>;
}

interface FakeBatches {
  cancel: ReturnType<typeof vi.fn>;
  create: ReturnType<typeof vi.fn>;
  get: ReturnType<typeof vi.fn>;
  list: ReturnType<typeof vi.fn>;
}

function fakeGemini(
  overrides: Partial<FakeModels> = {},
  batchOverrides: Partial<FakeBatches> = {},
  cacheOverrides: Partial<FakeCaches> = {},
) {
  const models: FakeModels = {
    countTokens: vi.fn().mockResolvedValue({ totalTokens: 0 }),
    embedContent: vi.fn(),
    generateContent: vi.fn(),
    generateContentStream: vi.fn(),
    list: vi.fn(),
    ...overrides,
  };
  const batches: FakeBatches = {
    cancel: vi.fn(),
    create: vi.fn(),
    get: vi.fn(),
    list: vi.fn(),
    ...batchOverrides,
  };
  const caches: FakeCaches = {
    create: vi.fn(),
    ...cacheOverrides,
  };
  // SAFETY: This test double implements the provider surface exercised by this test.
  return {
    batches,
    caches,
    client: Object.assign(new GoogleGenAI({ apiKey: "test" }), { batches, caches, models }),
    models,
  };
}

function response(value: JsonObject): GenerateContentResponse {
  // SAFETY: This test double implements the provider surface exercised by this test.
  return value as GenerateContentResponse & JsonObject;
}

async function* responses(
  ...values: GenerateContentResponse[]
): AsyncIterable<GenerateContentResponse> {
  yield* values;
}

async function collect(stream: AsyncIterable<ChatCompletionChunk>): Promise<ChatCompletionChunk[]> {
  const chunks: ChatCompletionChunk[] = [];
  for await (const chunk of stream) chunks.push(chunk);
  return chunks;
}

function okSdk() {
  return fakeGemini({
    generateContent: vi.fn().mockResolvedValue(
      response({
        candidates: [
          {
            content: { parts: [{ text: "ok" }], role: "model" },
            finishReason: GeminiFinishReason.STOP,
          },
        ],
      }),
    ),
  });
}

async function convertedRequest(messages: ChatMessage[]) {
  const sdk = okSdk();
  const provider = new GeminiProvider({}, sdk.client);
  await provider.completion({ messages, model: "gemini-test" });
  // SAFETY: This test double implements the provider surface exercised by this test.
  return sdk.models.generateContent.mock.calls[0]?.[0] as {
    config?: { systemInstruction?: string };
    contents: any[];
  };
}

async function convertedContents(messages: ChatMessage[]): Promise<any[]> {
  return (await convertedRequest(messages)).contents;
}

afterEach(() => {
  delete process.env.GEMINI_API_KEY;
  delete process.env.GOOGLE_API_KEY;
  delete process.env.GOOGLE_GEMINI_BASE_URL;
  delete process.env.GOOGLE_GENAI_API_VERSION;
});

describe("Gemini provider", () => {
  it("converts a multimodal tool conversation and normalizes a rich response", async () => {
    const generated = response({
      candidates: [
        {
          content: {
            parts: [
              {
                text: "I should check the weather.",
                thought: true,
                thoughtSignature: "reasoning-signature",
              },
              {
                functionCall: {
                  args: { city: "Paris" },
                  id: "tool-2",
                  name: "weather",
                },
                thoughtSignature: "tool-signature",
              },
              { text: "Checking now.", thoughtSignature: "text-signature" },
            ],
            role: "model",
          },
          finishReason: GeminiFinishReason.STOP,
          index: 1,
          logprobsResult: { chosenCandidates: [] },
        },
      ],
      createTime: "2026-01-02T03:04:05.000Z",
      modelVersion: "gemini-2.5-pro-001",
      responseId: "gemini-response-1",
      usageMetadata: {
        cachedContentTokenCount: 4,
        cacheTokensDetails: [{ modality: MediaModality.AUDIO, tokenCount: 2 }],
        candidatesTokenCount: 7,
        promptTokenCount: 11,
        thoughtsTokenCount: 3,
        totalTokenCount: 18,
      },
    });
    const sdk = fakeGemini({
      generateContent: vi.fn().mockResolvedValue(generated),
    });
    const provider = new GeminiProvider({}, sdk.client);

    // SAFETY: This test double implements the provider surface exercised by this test.
    const result = (await provider.completion({
      frequencyPenalty: 0.2,
      logprobs: true,
      maxCompletionTokens: 2_048,
      messages: [
        { content: "You are concise.", role: "system" },
        { content: "Use tools when useful.", role: "developer" },
        {
          content: [
            { text: "What is the weather?", type: "text" },
            {
              image_url: "data:image/png;base64,aGVsbG8=",
              type: "image_url",
            },
            {
              image_url: { url: "https://example.com/photo.webp?size=2" },
              type: "image_url",
            },
            {
              file: {
                file_id: "https://example.com/report.pdf",
                filename: "report.pdf",
              },
              type: "file",
            },
            {
              input_audio: { data: "aGVsbG8=", format: "wav" },
              type: "input_audio",
            },
          ],
          role: "user",
        },
        {
          content: "Let me check.",
          extraContent: {
            google: { thoughtSignature: "previous-text-signature" },
          },
          reasoning: "I should use the weather tool.",
          role: "assistant",
          toolCalls: [
            {
              extraContent: {
                google: { thought_signature: "previous-tool-signature" },
              },
              function: {
                arguments: '{"city":"London"}',
                name: "weather",
              },
              id: "tool-1",
              type: "function",
            },
          ],
        },
        {
          content: '{"temperature":18}',
          role: "tool",
          toolCallId: "tool-1",
        },
      ],
      model: "gemini-2.5-pro",
      n: 2,
      presencePenalty: 0.1,
      providerOptions: { topK: 40 },
      reasoningEffort: "high",
      serviceTier: "priority",
      responseFormat: {
        json_schema: {
          name: "weather",
          schema: {
            properties: { summary: { type: "string" } },
            required: ["summary"],
            type: "object",
          },
        },
        type: "json_schema",
      },
      seed: 42,
      stop: "END",
      temperature: 0.3,
      timeout: 1.5,
      toolChoice: { function: { name: "weather" }, type: "function" },
      tools: [
        {
          function: {
            description: "Get the weather",
            name: "weather",
            parameters: {
              properties: { city: { type: "string" } },
              required: ["city"],
              type: "object",
            },
          },
          type: "function",
        },
        { google_search: {} },
        { type: "code_execution" },
        { type: "url_context" },
      ],
      topLogprobs: 5,
      topP: 0.8,
    })) as ChatCompletion;

    const request = parseJsonObject(sdk.models.generateContent.mock.calls[0]?.[0]);
    expect(request).toMatchObject({
      config: {
        candidateCount: 2,
        frequencyPenalty: 0.2,
        logprobs: 5,
        maxOutputTokens: 2048,
        presencePenalty: 0.1,
        responseJsonSchema: {
          properties: { summary: { type: "string" } },
          required: ["summary"],
          type: "object",
        },
        responseLogprobs: true,
        responseMimeType: "application/json",
        seed: 42,
        serviceTier: "priority",
        stopSequences: ["END"],
        systemInstruction: "You are concise.\nUse tools when useful.",
        temperature: 0.3,
        httpOptions: { timeout: 1500 },
        thinkingConfig: { includeThoughts: true, thinkingBudget: 24576 },
        toolConfig: {
          functionCallingConfig: {
            allowedFunctionNames: ["weather"],
            mode: FunctionCallingConfigMode.ANY,
          },
          includeServerSideToolInvocations: true,
        },
        topK: 40,
        topP: 0.8,
      },
      model: "gemini-2.5-pro",
    });
    expect(request.config.tools).toEqual([
      {
        functionDeclarations: [
          {
            description: "Get the weather",
            name: "weather",
            parametersJsonSchema: {
              properties: { city: { type: "string" } },
              required: ["city"],
              type: "object",
            },
          },
        ],
      },
      { googleSearch: {} },
      { codeExecution: {} },
      { urlContext: {} },
    ]);
    expect(request.contents[0]).toMatchObject({
      parts: [
        { text: "What is the weather?" },
        { inlineData: { data: "aGVsbG8=", mimeType: "image/png" } },
        {
          fileData: {
            fileUri: "https://example.com/photo.webp?size=2",
            mimeType: "image/webp",
          },
        },
        {
          fileData: {
            fileUri: "https://example.com/report.pdf",
            mimeType: "application/pdf",
          },
        },
        { inlineData: { data: "aGVsbG8=", mimeType: "audio/wav" } },
      ],
      role: "user",
    });
    expect(request.contents[1]).toEqual({
      parts: [
        {
          text: "I should use the weather tool.",
          thought: true,
        },
        { text: "Let me check.", thoughtSignature: "previous-text-signature" },
        {
          functionCall: {
            args: { city: "London" },
            id: "tool-1",
            name: "weather",
          },
          thoughtSignature: "previous-tool-signature",
        },
      ],
      role: "model",
    });
    expect(request.contents[2]).toEqual({
      parts: [
        {
          functionResponse: {
            id: "tool-1",
            name: "weather",
            response: { temperature: 18 },
          },
        },
      ],
      role: "user",
    });

    expect(result).toMatchObject({
      choices: [
        {
          finishReason: "tool_calls",
          index: 1,
          message: {
            content: "Checking now.",
            extraContent: {
              google: { thoughtSignature: "text-signature" },
            },
            reasoning: "I should check the weather.",
            role: "assistant",
            toolCalls: [
              {
                extraContent: {
                  google: { thoughtSignature: "tool-signature" },
                },
                function: {
                  arguments: '{"city":"Paris"}',
                  name: "weather",
                },
                id: "tool-2",
                type: "function",
              },
            ],
          },
        },
      ],
      created: 1767323045,
      id: "gemini-response-1",
      model: "gemini-2.5-pro-001",
      provider: "gemini",
      usage: {
        completionTokens: 10,
        completionTokensDetails: { reasoningTokens: 3 },
        promptTokens: 11,
        promptTokensDetails: { cachedAudioTokens: 2, cachedTokens: 4 },
        totalTokens: 18,
      },
    });
    expect(result.choices[0]?.logprobs).toEqual({ chosenCandidates: [] });
    expect(result.raw).toBe(generated);
  });

  it("includes tool-use prompt tokens in promptTokens", async () => {
    const sdk = fakeGemini({
      generateContent: vi.fn().mockResolvedValue(
        response({
          candidates: [
            {
              content: { parts: [{ text: "Hello!" }], role: "model" },
              finishReason: GeminiFinishReason.STOP,
            },
          ],
          usageMetadata: {
            cachedContentTokenCount: 80,
            candidatesTokenCount: 20,
            promptTokenCount: 100,
            toolUsePromptTokenCount: 10,
            totalTokenCount: 130,
          },
        }),
      ),
    });
    const provider = new GeminiProvider({}, sdk.client);
    // SAFETY: stream is unset, so completion returns ChatCompletion.
    const result = (await provider.completion({
      messages: [{ content: "Hello", role: "user" }],
      model: "gemini-test",
    })) as ChatCompletion;

    expect(result.usage).toEqual({
      completionTokens: 20,
      promptTokens: 110,
      promptTokensDetails: { cachedTokens: 80 },
      totalTokens: 130,
    });
  });

  it("reports image and audio output tokens from candidatesTokensDetails", async () => {
    const sdk = fakeGemini({
      generateContent: vi.fn().mockResolvedValue(
        response({
          candidates: [
            {
              content: { parts: [{ text: "see" }], role: "model" },
              finishReason: GeminiFinishReason.STOP,
            },
          ],
          usageMetadata: {
            candidatesTokenCount: 12,
            candidatesTokensDetails: [
              { modality: "IMAGE", tokenCount: 8 },
              { modality: "AUDIO", tokenCount: 3 },
            ],
            promptTokenCount: 4,
            thoughtsTokenCount: 1,
            totalTokenCount: 17,
          },
        }),
      ),
    });
    const provider = new GeminiProvider({}, sdk.client);
    // SAFETY: stream is unset, so completion returns ChatCompletion.
    const result = (await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "gemini-test",
    })) as ChatCompletion;
    expect(result.usage).toEqual({
      completionTokens: 13,
      completionTokensDetails: { audioTokens: 3, imageTokens: 8, reasoningTokens: 1 },
      promptTokens: 4,
      totalTokens: 17,
    });
  });

  it("reports Google Search grounding queries as serverToolUse.webSearchRequests", async () => {
    const sdk = fakeGemini({
      generateContent: vi.fn().mockResolvedValue(
        response({
          candidates: [
            {
              content: { parts: [{ text: "It is sunny." }], role: "model" },
              finishReason: GeminiFinishReason.STOP,
              groundingMetadata: {
                webSearchQueries: ["weather paris", "weather paris tomorrow"],
              },
              index: 0,
            },
          ],
          usageMetadata: {
            candidatesTokenCount: 5,
            promptTokenCount: 20,
            totalTokenCount: 25,
          },
        }),
      ),
    });
    const provider = new GeminiProvider({}, sdk.client);
    // SAFETY: stream is unset, so completion returns ChatCompletion.
    const result = (await provider.completion({
      messages: [{ content: "Weather?", role: "user" }],
      model: "gemini-test",
    })) as ChatCompletion;
    expect(result.usage).toEqual({
      completionTokens: 5,
      promptTokens: 20,
      serverToolUse: { webSearchRequests: 2 },
      totalTokens: 25,
    });
  });

  it("sums grounding queries across candidates and omits the field without them", async () => {
    const grounded = fakeGemini({
      generateContent: vi.fn().mockResolvedValue(
        response({
          candidates: [
            {
              content: { parts: [{ text: "A" }], role: "model" },
              groundingMetadata: { webSearchQueries: ["a"] },
              index: 0,
            },
            {
              content: { parts: [{ text: "B" }], role: "model" },
              groundingMetadata: { webSearchQueries: ["b", "c"] },
              index: 1,
            },
          ],
          usageMetadata: {
            candidatesTokenCount: 2,
            promptTokenCount: 3,
            totalTokenCount: 5,
          },
        }),
      ),
    });
    const ungrounded = fakeGemini({
      generateContent: vi.fn().mockResolvedValue(
        response({
          candidates: [
            {
              content: { parts: [{ text: "Hi." }], role: "model" },
              finishReason: GeminiFinishReason.STOP,
            },
          ],
          usageMetadata: {
            candidatesTokenCount: 1,
            promptTokenCount: 3,
            totalTokenCount: 4,
          },
        }),
      ),
    });
    const emptyQueries = fakeGemini({
      generateContent: vi.fn().mockResolvedValue(
        response({
          candidates: [
            {
              content: { parts: [{ text: "Hi." }], role: "model" },
              groundingMetadata: { webSearchQueries: [] },
            },
          ],
          usageMetadata: {
            candidatesTokenCount: 1,
            promptTokenCount: 3,
            totalTokenCount: 4,
          },
        }),
      ),
    });
    // SAFETY: stream is unset, so completion returns ChatCompletion.
    const summed = (await new GeminiProvider({}, grounded.client).completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "gemini-test",
    })) as ChatCompletion;
    // SAFETY: stream is unset, so completion returns ChatCompletion.
    const plain = (await new GeminiProvider({}, ungrounded.client).completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "gemini-test",
    })) as ChatCompletion;
    // SAFETY: stream is unset, so completion returns ChatCompletion.
    const empty = (await new GeminiProvider({}, emptyQueries.client).completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "gemini-test",
    })) as ChatCompletion;
    expect(summed.usage?.serverToolUse).toEqual({ webSearchRequests: 3 });
    expect(plain.usage).toEqual({ completionTokens: 1, promptTokens: 3, totalTokens: 4 });
    expect(plain.usage).not.toHaveProperty("serverToolUse");
    expect(empty.usage).not.toHaveProperty("serverToolUse");
  });

  it("reports grounding queries on streamed usage chunks", async () => {
    const stream = responses(
      response({
        candidates: [
          {
            content: { parts: [{ text: "It is sunny." }], role: "model" },
            finishReason: GeminiFinishReason.STOP,
            groundingMetadata: {
              webSearchQueries: ["weather paris"],
              groundingChunks: [
                { web: { uri: "https://example.test/weather", title: "Weather source" } },
              ],
            },
            index: 0,
          },
        ],
        usageMetadata: {
          candidatesTokenCount: 5,
          promptTokenCount: 20,
          totalTokenCount: 25,
        },
      }),
    );
    const sdk = fakeGemini({
      generateContentStream: vi.fn().mockResolvedValue(stream),
    });
    const provider = new GeminiProvider({}, sdk.client);
    const result = await provider.completion({
      messages: [{ content: "Weather?", role: "user" }],
      model: "gemini-test",
      stream: true,
    });
    // SAFETY: stream is set, so completion returns AsyncIterable.
    const chunks = await collect(result as AsyncIterable<ChatCompletionChunk>);
    expect(chunks[0]?.choices[0]?.delta.citations).toEqual([
      { url: "https://example.test/weather", title: "Weather source" },
    ]);
    expect(chunks.at(-1)?.usage).toEqual({
      completionTokens: 5,
      promptTokens: 20,
      serverToolUse: { webSearchRequests: 1 },
      totalTokens: 25,
    });
  });

  it("mints a stable function-call id and omits synthetic ids on replay", async () => {
    const sdk = fakeGemini({
      generateContent: vi.fn().mockResolvedValue(
        response({
          candidates: [
            {
              content: {
                parts: [{ functionCall: { args: { q: "news" }, name: "search" } }],
                role: "model",
              },
              finishReason: GeminiFinishReason.STOP,
            },
          ],
          responseId: "resp-9",
        }),
      ),
    });
    const provider = new GeminiProvider({}, sdk.client);
    // SAFETY: stream is unset, so completion returns ChatCompletion.
    const result = (await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "gemini-test",
    })) as ChatCompletion;
    expect(result.choices[0]?.message.toolCalls?.[0]?.id).toBe("call_anyllm_resp-9_0");

    sdk.models.generateContent.mockResolvedValueOnce(
      response({
        candidates: [
          {
            content: { parts: [{ text: "ok" }], role: "model" },
            finishReason: GeminiFinishReason.STOP,
          },
        ],
      }),
    );
    await provider.completion({
      messages: [
        { content: "Hi", role: "user" },
        {
          content: null,
          role: "assistant",
          toolCalls: [
            {
              function: { arguments: '{"q":"news"}', name: "search" },
              id: "call_anyllm_resp-9_0",
              type: "function",
            },
          ],
        },
        { content: "{}", role: "tool", toolCallId: "call_anyllm_resp-9_0" },
      ],
      model: "gemini-test",
    });
    expect(sdk.models.generateContent.mock.calls[1]?.[0].contents[1].parts[0].functionCall.id).toBe(
      undefined,
    );
    expect(
      sdk.models.generateContent.mock.calls[1]?.[0].contents[2].parts[0].functionResponse.id,
    ).toBeUndefined();
  });

  it("sends Gemini 3 tool-result images as function-response media", async () => {
    const png =
      "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
    const sdk = okSdk();
    const provider = new GeminiProvider({}, sdk.client);
    await provider.completion({
      messages: [
        { content: "What is this?", role: "user" },
        {
          content: null,
          role: "assistant",
          toolCalls: [
            {
              function: { arguments: "{}", name: "look" },
              id: "call_1",
              type: "function",
            },
          ],
        },
        {
          content: [
            { text: "photo", type: "text" },
            { image_url: { url: png }, type: "image_url" },
          ],
          role: "tool",
          toolCallId: "call_1",
        },
      ],
      model: "gemini-3.5-flash",
    });
    const part = sdk.models.generateContent.mock.calls[0]?.[0].contents[2].parts[0];
    expect(part.functionResponse.response).toEqual({
      result: [{ text: "photo", type: "text" }],
    });
    expect(part.functionResponse.parts).toEqual([
      {
        inlineData: {
          data: png.slice(png.indexOf(",") + 1),
          mimeType: "image/png",
        },
      },
    ]);
  });

  it("uses defaults, supports tool modes, and adds the thought-signature sentinel", async () => {
    const sdk = fakeGemini({
      generateContent: vi.fn().mockResolvedValue(
        response({
          candidates: [
            {
              content: { parts: [{ text: "ok" }], role: "model" },
              finishReason: GeminiFinishReason.STOP,
            },
          ],
        }),
      ),
    });
    const provider = new GeminiProvider({}, sdk.client);
    await provider.completion({
      messages: [
        {
          content: null,
          role: "assistant",
          toolCalls: [
            {
              function: { arguments: '{"ok":true}', name: "first" },
              id: "call-1",
              type: "function",
            },
            {
              function: { arguments: "", name: "second" },
              id: "call-2",
              type: "function",
            },
          ],
        },
        { content: "plain result", name: "first", role: "tool" },
      ],
      model: "gemini-test",
      reasoningEffort: "none",
      responseFormat: { type: "json_object" },
      toolChoice: "required",
      tools: [
        { function: { name: "first" }, type: "function" },
        { function: { name: "second" }, type: "function" },
      ],
    });
    const config = parseJsonObject(sdk.models.generateContent.mock.calls[0]?.[0].config);
    // SAFETY: This test double implements the provider surface exercised by this test.
    const contents = sdk.models.generateContent.mock.calls[0]?.[0].contents as any[];
    expect(config).toMatchObject({
      responseMimeType: "application/json",
      thinkingConfig: { thinkingBudget: 0 },
      toolConfig: {
        functionCallingConfig: { mode: FunctionCallingConfigMode.ANY },
      },
    });
    expect(config.tools[0].functionDeclarations[0]).toEqual({
      name: "first",
      parametersJsonSchema: { additionalProperties: true, type: "object" },
    });
    expect(contents[0].parts).toEqual([
      {
        functionCall: {
          args: { ok: true },
          id: "call-1",
          name: "first",
        },
        thoughtSignature: "skip_thought_signature_validator",
      },
      {
        functionCall: { args: {}, id: "call-2", name: "second" },
      },
    ]);
    expect(contents[1].parts[0]).toMatchObject({
      functionResponse: {
        name: "first",
        response: { result: "plain result" },
      },
    });

    await provider.completion({
      messages: [{ content: "hi", role: "user" }],
      model: "gemini-test",
      reasoningEffort: "auto",
      responseFormat: { type: "text" },
      toolChoice: "none",
    });
    expect(sdk.models.generateContent.mock.calls[1]?.[0].config).toMatchObject({
      toolConfig: {
        functionCallingConfig: { mode: FunctionCallingConfigMode.NONE },
      },
    });
    expect(sdk.models.generateContent.mock.calls[1]?.[0].config.thinkingConfig).toBeUndefined();

    await provider.completion({
      messages: [{ content: "hi", role: "user" }],
      model: "gemini-test",
      toolChoice: "validated",
    });
    expect(sdk.models.generateContent.mock.calls[2]?.[0].config).toMatchObject({
      toolConfig: {
        functionCallingConfig: { mode: FunctionCallingConfigMode.VALIDATED },
      },
    });

    await provider.completion({
      messages: [{ content: "hi", role: "user" }],
      model: "gemini-test",
      toolChoice: {
        allowed_tools: {
          mode: "required",
          tools: [
            { function: { name: "get_weather" }, type: "function" },
            { function: { name: "get_time" }, type: "function" },
          ],
        },
        type: "allowed_tools",
      },
    });
    expect(sdk.models.generateContent.mock.calls[3]?.[0].config).toMatchObject({
      toolConfig: {
        functionCallingConfig: {
          allowedFunctionNames: ["get_weather", "get_time"],
          mode: FunctionCallingConfigMode.ANY,
        },
      },
    });

    await provider.completion({
      messages: [{ content: "hi", role: "user" }],
      model: "publishers/google/models/gemini-3.5-pro",
      reasoningEffort: "high",
    });
    expect(sdk.models.generateContent.mock.calls[4]?.[0].config.thinkingConfig).toEqual({
      includeThoughts: true,
      thinkingLevel: "HIGH",
    });
  });

  it.each([
    ["gemini-helium", "minimal", { includeThoughts: true, thinkingLevel: "MINIMAL" }],
    ["gemini-helium", "xhigh", { includeThoughts: true, thinkingLevel: "XHIGH" }],
    ["models/gemini-4-neon-001", "max", { includeThoughts: true, thinkingLevel: "XHIGH" }],
    ["gemini-4-hydrogen", "xhigh", { includeThoughts: true, thinkingLevel: "XHIGH" }],
    ["gemini-4-carbon", "max", { includeThoughts: true, thinkingLevel: "HIGH" }],
    ["gemini-4-argon", "medium", { includeThoughts: true, thinkingLevel: "MEDIUM" }],
    ["gemini-4-custom", "xhigh", { includeThoughts: true, thinkingLevel: "HIGH" }],
    ["gemini-3.8-flash", "low", { includeThoughts: true, thinkingLevel: "LOW" }],
    ["gemini-3.7-flash", "medium", { includeThoughts: true, thinkingLevel: "MEDIUM" }],
    ["gemini-3.6-flash", "minimal", { includeThoughts: true, thinkingLevel: "MINIMAL" }],
    ["gemini-3.5-flash", "high", { includeThoughts: true, thinkingLevel: "HIGH" }],
    ["gemini-3.5-flash-lite", "minimal", { includeThoughts: true, thinkingLevel: "MINIMAL" }],
    ["gemini-3.1-flash-lite", "medium", { includeThoughts: true, thinkingLevel: "MEDIUM" }],
    ["models/gemini-3.1-pro-preview", "minimal", { includeThoughts: true, thinkingLevel: "LOW" }],
    ["gemini-3.1-flash-image", "minimal", { includeThoughts: true, thinkingLevel: "MINIMAL" }],
    ["gemini-3.1-flash-lite-image", "high", { includeThoughts: true, thinkingLevel: "HIGH" }],
    ["gemini-3-flash-preview", "minimal", { includeThoughts: true, thinkingLevel: "MINIMAL" }],
    ["gemini-2.5-flash", "none", { thinkingBudget: 0 }],
    ["gemini-2.5-flash", "minimal", { includeThoughts: true, thinkingBudget: 1024 }],
    ["gemini-2.5-flash", "low", { includeThoughts: true, thinkingBudget: 1024 }],
    ["gemini-2.5-flash-lite", "none", { thinkingBudget: 0 }],
    ["gemini-2.5-flash-lite", "minimal", { includeThoughts: true, thinkingBudget: 1024 }],
    ["gemini-2.5-flash-lite", "medium", { includeThoughts: true, thinkingBudget: 8192 }],
    ["gemini-2.5-pro", "minimal", { includeThoughts: true, thinkingBudget: 1024 }],
    ["gemini-2.5-pro", "high", { includeThoughts: true, thinkingBudget: 24576 }],
    ["gemini-2.5-pro", "xhigh", { includeThoughts: true, thinkingBudget: 32768 }],
    ["gemini-2.5-flash", "max", { includeThoughts: true, thinkingBudget: 24576 }],
    ["gemini-2.5-flash-lite", "xhigh", { includeThoughts: true, thinkingBudget: 24576 }],
    ["gemini-3.8-flash", "xhigh", { includeThoughts: true, thinkingLevel: "HIGH" }],
    ["-001", "minimal", { includeThoughts: true, thinkingBudget: 1024 }],
    ["custom-gemini-model", "minimal", { includeThoughts: true, thinkingBudget: 1024 }],
    ["gemini-3.1-custom", "high", { includeThoughts: true, thinkingLevel: "HIGH" }],
    [
      "models/gemini-3.10-flash-preview-202609",
      "max",
      { includeThoughts: true, thinkingLevel: "HIGH" },
    ],
    ["gemini-3.8-flash-custom", "minimal", { includeThoughts: true, thinkingLevel: "MINIMAL" }],
    [
      "projects/p/locations/l/publishers/google/models/gemini-3.8-flash-001",
      "low",
      { includeThoughts: true, thinkingLevel: "LOW" },
    ],
  ] as const)(
    "maps reasoningEffort %s for %s to the documented thinking config",
    async (model, reasoningEffort, expected) => {
      const sdk = okSdk();
      const provider = new GeminiProvider({}, sdk.client);
      await provider.completion({
        messages: [{ content: "Hello", role: "user" }],
        model,
        reasoningEffort,
      });
      expect(sdk.models.generateContent.mock.calls[0]?.[0].config.thinkingConfig).toEqual(expected);
    },
  );

  it.each([
    ["gemini-helium", "none"],
    ["gemini-4-neon", "none"],
    ["gemini-4-carbon", "minimal"],
    ["gemini-4-argon", "minimal"],
    ["gemini-3.8-flash", "minimal"],
    ["gemini-3.1-flash-image", "low"],
    ["gemini-3.1-flash-lite-image", "low"],
    ["gemini-3.8-flash-001", "minimal"],
    ["gemini-3.8-flash", "none"],
    ["gemini-3.1-flash-image", "none"],
    ["gemini-2.5-pro", "none"],
  ] as const)("rejects undocumented reasoningEffort %s for %s", (model, reasoningEffort) => {
    const provider = new GeminiProvider({}, okSdk().client);
    expect(() =>
      provider.completion({
        messages: [{ content: "Hello", role: "user" }],
        model,
        reasoningEffort,
      }),
    ).toThrow(
      `"reasoningEffort" is not supported for gemini.\n'${reasoningEffort}' is not available for model '${model}'.`,
    );
  });

  it("leaves thinkingConfig unset for auto and omitted reasoningEffort", async () => {
    const sdk = okSdk();
    const provider = new GeminiProvider({}, sdk.client);
    await provider.completion({
      messages: [{ content: "Hello", role: "user" }],
      model: "gemini-3.8-flash",
      reasoningEffort: "auto",
    });
    await provider.completion({
      messages: [{ content: "Hello", role: "user" }],
      model: "gemini-3.8-flash",
    });
    expect(sdk.models.generateContent.mock.calls[0]?.[0].config.thinkingConfig).toBeUndefined();
    expect(sdk.models.generateContent.mock.calls[1]?.[0].config.thinkingConfig).toBeUndefined();
  });

  it("omits an empty text part from a tool-call turn", async () => {
    const contents = await convertedContents([
      {
        content: "",
        role: "assistant",
        toolCalls: [
          {
            function: { arguments: "{}", name: "get_weather" },
            id: "call-empty",
            type: "function",
          },
        ],
      },
    ]);
    expect(contents[0]?.parts).toEqual([
      {
        functionCall: { args: {}, id: "call-empty", name: "get_weather" },
        thoughtSignature: "skip_thought_signature_validator",
      },
    ]);
  });

  it.each([
    [{ name: "get_weather", arguments: '{"location": "Paris"}' }, { location: "Paris" }],
    [
      { name: "get_weather", arguments: Buffer.from('{"location": "Paris"}') },
      { location: "Paris" },
    ],
    [
      {
        name: "get_weather",
        arguments: Uint8Array.from(Buffer.from('{"location": "Paris"}')),
      },
      { location: "Paris" },
    ],
    [{ name: "get_weather", arguments: { location: "Paris" } }, { location: "Paris" }],
    [{ name: "get_weather" }, {}],
    [{ name: "get_weather", arguments: null }, {}],
    [{ name: "get_weather", arguments: "" }, {}],
  ])("accepts JSON or parsed tool-call arguments %#", async (fn, expectedArgs) => {
    // SAFETY: This test double implements the provider surface exercised by this test.
    const contents = await convertedContents([
      {
        content: null,
        role: "assistant",
        toolCalls: [
          {
            function: fn as FunctionCall,
            id: "call_1",
            type: "function",
          },
        ],
      },
    ]);
    expect(contents[0].parts[0].functionCall.args).toEqual(expectedArgs);
  });

  it.each(["{not-json", Buffer.from([0xff]), Uint8Array.of(0xff)])(
    "rejects malformed serialized tool-call arguments %#",
    async (argumentsValue) => {
      const provider = new GeminiProvider({}, okSdk().client);
      try {
        await provider.completion({
          messages: [
            {
              content: null,
              role: "assistant",
              toolCalls: [
                {
                  // SAFETY: Gemini accepts encoded JSON arguments at runtime; the public
                  // FunctionCall type is the string form used by OpenAI-shaped callers.
                  function: { arguments: argumentsValue, name: "get_weather" } as FunctionCall,
                  id: "call_1",
                  type: "function",
                },
              ],
            },
          ],
          model: "gemini-test",
        });
        expect.fail("Expected InvalidRequestError for malformed tool-call arguments.");
      } catch (error) {
        expect(error).toBeInstanceOf(InvalidRequestError);
        expect(error).toMatchObject({
          cause: expect.any(Error),
          message: "Tool call arguments for 'get_weather' must be valid JSON",
          provider: "gemini",
        });
      }
    },
  );

  it("forwards tool schemas with JSON Schema type unions as-is", async () => {
    const rawParams = {
      properties: {
        candidates: {
          items: {
            properties: {
              category: { enum: ["preference", "fact"], type: "string" },
              content: { type: "string" },
              valid_from_date: { type: ["string", "null"] },
            },
            required: ["content", "category"],
            type: "object",
          },
          type: "array",
        },
      },
      required: ["candidates"],
      type: "object",
    };
    const sdk = okSdk();
    const provider = new GeminiProvider({}, sdk.client);
    await provider.completion({
      messages: [{ content: "hi", role: "user" }],
      model: "gemini-test",
      tools: [
        {
          function: {
            description: "Submit candidates.",
            name: "submit_candidates",
            parameters: rawParams,
          },
          type: "function",
        },
      ],
    });
    expect(
      parseJsonObject(sdk.models.generateContent.mock.calls[0]?.[0].config).tools[0]
        .functionDeclarations[0],
    ).toEqual({
      description: "Submit candidates.",
      name: "submit_candidates",
      parametersJsonSchema: rawParams,
    });
  });

  it("merges consecutive parallel tool results into one user turn", async () => {
    const contents = await convertedContents([
      { content: "What is the weather?", role: "user" },
      {
        content: null,
        role: "assistant",
        toolCalls: [
          {
            function: { arguments: "{}", name: "get_weather" },
            id: "call_1",
            type: "function",
          },
          {
            function: { arguments: "{}", name: "get_time" },
            id: "call_2",
            type: "function",
          },
        ],
      },
      { content: '{"temp":1}', name: "get_weather", role: "tool", toolCallId: "call_1" },
      { content: '{"now":2}', name: "get_time", role: "tool", toolCallId: "call_2" },
      { content: "thanks", role: "user" },
      { content: '{"again":3}', name: "get_weather", role: "tool", toolCallId: "call_1" },
    ]);
    expect(contents).toHaveLength(5);
    expect(contents[1].role).toBe("model");
    expect(contents[2].role).toBe("user");
    expect(contents[2].parts).toEqual([
      {
        functionResponse: { id: "call_1", name: "get_weather", response: { temp: 1 } },
      },
      {
        functionResponse: { id: "call_2", name: "get_time", response: { now: 2 } },
      },
    ]);
    expect(contents[3]).toMatchObject({ parts: [{ text: "thanks" }], role: "user" });
    expect(contents[4].parts).toHaveLength(1);
  });

  it("sends a request of system messages alone as the user turn", async () => {
    const request = await convertedRequest([
      { content: "Reply with the single word OK.", role: "system" },
      { content: "Stay terse.", role: "developer" },
    ]);
    expect(request.config?.systemInstruction).toBeUndefined();
    expect(request.contents).toEqual([
      { parts: [{ text: "Reply with the single word OK.\nStay terse." }], role: "user" },
    ]);
  });

  it("keeps system instruction when any other turn is present", async () => {
    const request = await convertedRequest([
      { content: "Be brief.", role: "system" },
      { content: "Hello", role: "user" },
    ]);
    expect(request.config?.systemInstruction).toBe("Be brief.");
    expect(request.contents).toEqual([{ parts: [{ text: "Hello" }], role: "user" }]);
  });

  it.each([
    ['{"temp": "20C"}', { temp: "20C" }],
    [Buffer.from('{"temp": "20C"}'), { temp: "20C" }],
    [Uint8Array.from(Buffer.from('{"temp": "20C"}')), { temp: "20C" }],
    [Buffer.from([0xff]), { result: Buffer.from([0xff]) }],
    [Uint8Array.of(0xff), { result: Uint8Array.of(0xff) }],
    [{ temp: "20C" }, { temp: "20C" }],
    ["[]", { result: [] }],
    [[], { result: [] }],
    [[{ type: "text", text: "ok" }], { result: [{ type: "text", text: "ok" }] }],
    ["1", { result: 1 }],
    ["not JSON", { result: "not JSON" }],
  ])("accepts JSON or parsed tool-result content %#", async (toolContent, expectedResponse) => {
    // SAFETY: This test double implements the provider surface exercised by this test.
    const contents = await convertedContents([
      { content: "What is the weather?", role: "user" },
      {
        content: null,
        role: "assistant",
        toolCalls: [
          {
            function: {
              arguments: '{"location": "Paris"}',
              name: "get_weather",
            },
            id: "call_123",
            type: "function",
          },
        ],
      },
      {
        content: toolContent,
        name: "get_weather",
        role: "tool",
        toolCallId: "call_123",
      } as ChatMessage,
    ]);
    expect(contents[2].parts[0].functionResponse.response).toEqual(expectedResponse);
  });

  it("normalizes streaming text, reasoning, tools, usage, and stable roles", async () => {
    const stream = responses(
      response({
        candidates: [{ content: { parts: [{ text: "Hello" }], role: "model" }, index: 0 }],
        createTime: "2026-02-03T04:05:06.000Z",
        modelVersion: "gemini-stream-model",
        responseId: "stream-1",
      }),
      response({
        candidates: [
          {
            content: {
              parts: [
                {
                  text: "Thinking",
                  thought: true,
                  thoughtSignature: "stream-reasoning-signature",
                },
                {
                  functionCall: { args: { q: "news" }, name: "search" },
                  thoughtSignature: "stream-tool-signature",
                },
                { text: "", thoughtSignature: "stream-text-signature" },
              ],
              role: "model",
            },
            finishReason: GeminiFinishReason.STOP,
            index: 0,
          },
        ],
        modelVersion: "gemini-stream-model",
        responseId: "stream-1",
        usageMetadata: {
          cachedContentTokenCount: 2,
          candidatesTokenCount: 4,
          promptTokenCount: 6,
          thoughtsTokenCount: 1,
          totalTokenCount: 10,
        },
      }),
    );
    const sdk = fakeGemini({
      generateContentStream: vi.fn().mockResolvedValue(stream),
    });
    const provider = new GeminiProvider({}, sdk.client);
    const result = await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "gemini-test",
      stream: true,
    });
    // SAFETY: This test double implements the provider surface exercised by this test.
    const chunks = await collect(result as AsyncIterable<ChatCompletionChunk>);

    expect(sdk.models.generateContentStream).toHaveBeenCalledWith(
      expect.objectContaining({ model: "gemini-test" }),
    );
    expect(chunks).toHaveLength(2);
    expect(chunks[0]).toMatchObject({
      choices: [
        {
          delta: { content: "Hello", role: "assistant" },
          finishReason: null,
          index: 0,
        },
      ],
      created: 1770091506,
      id: "stream-1",
      model: "gemini-stream-model",
      object: "chat.completion.chunk",
      provider: "gemini",
    });
    expect(chunks[1]).toMatchObject({
      choices: [
        {
          delta: {
            extraContent: {
              google: { thoughtSignature: "stream-text-signature" },
            },
            reasoning: "Thinking",
            toolCalls: [
              {
                extraContent: {
                  google: { thoughtSignature: "stream-tool-signature" },
                },
                function: { arguments: '{"q":"news"}', name: "search" },
                id: "call_anyllm_stream-1_0",
                index: 0,
                type: "function",
              },
            ],
          },
          finishReason: "tool_calls",
        },
      ],
      usage: {
        completionTokens: 5,
        completionTokensDetails: { reasoningTokens: 1 },
        promptTokens: 6,
        promptTokensDetails: { cachedTokens: 2 },
        totalTokens: 10,
      },
    });
    expect(chunks[1]?.choices[0]?.delta.role).toBeUndefined();
  });

  it("includes tool-use prompt tokens in streaming usage", async () => {
    const stream = responses(
      response({
        candidates: [
          {
            content: { parts: [{ text: "Hello!" }], role: "model" },
            finishReason: GeminiFinishReason.STOP,
          },
        ],
        modelVersion: "gemini-2.5-flash",
        usageMetadata: {
          cachedContentTokenCount: 80,
          candidatesTokenCount: 20,
          promptTokenCount: 100,
          toolUsePromptTokenCount: 10,
          totalTokenCount: 130,
        },
      }),
    );
    const sdk = fakeGemini({
      generateContentStream: vi.fn().mockResolvedValue(stream),
    });
    const provider = new GeminiProvider({}, sdk.client);
    const result = await provider.completion({
      messages: [{ content: "Hello", role: "user" }],
      model: "gemini-test",
      stream: true,
    });
    // SAFETY: This test double implements the provider surface exercised by this test.
    const chunks = await collect(result as AsyncIterable<ChatCompletionChunk>);

    expect(chunks[0]?.usage).toEqual({
      completionTokens: 20,
      promptTokens: 110,
      promptTokensDetails: { cachedTokens: 80 },
      totalTokens: 130,
    });
  });

  it("preserves inline images as data URLs and still emits image-only choices", async () => {
    const png = Buffer.from([0x89, 0x50, 0x4e, 0x47]).toString("base64");
    const imageUrl = `data:image/png;base64,${png}`;
    const generateContent = vi
      .fn()
      .mockResolvedValueOnce(
        response({
          candidates: [
            {
              content: {
                parts: [
                  { inlineData: { data: png, mimeType: "image/png" } },
                  { text: "Described." },
                ],
                role: "model",
              },
              finishReason: GeminiFinishReason.STOP,
            },
          ],
        }),
      )
      .mockResolvedValueOnce(
        response({
          candidates: [
            {
              content: {
                parts: [{ inlineData: { data: png, mimeType: "image/png" } }],
                role: "model",
              },
              finishReason: GeminiFinishReason.STOP,
            },
          ],
        }),
      )
      .mockResolvedValueOnce(
        response({
          candidates: [
            {
              content: {
                parts: [{ inlineData: { data: "", mimeType: "image/png" } }],
                role: "model",
              },
              finishReason: GeminiFinishReason.STOP,
            },
          ],
        }),
      )
      .mockResolvedValueOnce(
        response({
          candidates: [
            {
              content: {
                parts: [{ inlineData: { data: png, mimeType: "application/pdf" } }],
                role: "model",
              },
              finishReason: GeminiFinishReason.STOP,
            },
          ],
        }),
      );
    const sdk = fakeGemini({ generateContent });
    const provider = new GeminiProvider({}, sdk.client);
    // SAFETY: The non-streaming request makes this completion result concrete in the test.
    const mixed = (await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "gemini-test",
    })) as ChatCompletion;
    expect(mixed.choices[0]).toMatchObject({
      message: {
        content: "Described.",
        images: [{ image_url: { url: imageUrl }, type: "image_url" }],
      },
    });
    expect(mixed.choices[0]?.message.toolCalls).toBeUndefined();

    // SAFETY: The non-streaming request makes this completion result concrete in the test.
    const imageOnly = (await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "gemini-test",
    })) as ChatCompletion;
    expect(imageOnly.choices[0]).toMatchObject({
      message: {
        content: null,
        images: [{ image_url: { url: imageUrl }, type: "image_url" }],
      },
    });

    // SAFETY: The non-streaming request makes this completion result concrete in the test.
    const empty = (await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "gemini-test",
    })) as ChatCompletion;
    expect(empty.choices[0]?.message.images).toBeUndefined();

    // SAFETY: The non-streaming request makes this completion result concrete in the test.
    const pdf = (await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "gemini-test",
    })) as ChatCompletion;
    expect(pdf.choices[0]?.message.images).toBeUndefined();
  });

  it("preserves inline audio and wraps complete PCM as WAV", async () => {
    const generateContent = vi
      .fn()
      .mockResolvedValueOnce(
        response({
          candidates: [
            {
              content: {
                parts: [
                  { text: "Here is the audio." },
                  {
                    inlineData: {
                      data: "V0FWRQ==",
                      mimeType: "audio/wav",
                    },
                  },
                ],
                role: "model",
              },
              finishReason: GeminiFinishReason.STOP,
            },
          ],
        }),
      )
      .mockResolvedValueOnce(
        response({
          candidates: [
            {
              content: {
                parts: [
                  {
                    inlineData: {
                      data: Buffer.from([1, 2]).toString("base64"),
                      mimeType: "audio/L16;codec=pcm;rate=16000",
                    },
                  },
                  {
                    inlineData: {
                      data: Buffer.from([3, 4]).toString("base64"),
                      mimeType: "audio/L16;codec=pcm;rate=16000",
                    },
                  },
                ],
                role: "model",
              },
              finishReason: GeminiFinishReason.STOP,
            },
          ],
        }),
      )
      .mockResolvedValueOnce(
        response({
          candidates: [
            {
              content: {
                parts: [
                  {
                    inlineData: {
                      data: "",
                      mimeType: "audio/L16;codec=pcm;rate=24000",
                    },
                  },
                ],
                role: "model",
              },
              finishReason: GeminiFinishReason.STOP,
            },
          ],
        }),
      );
    const sdk = fakeGemini({ generateContent });
    const provider = new GeminiProvider({}, sdk.client);

    // SAFETY: The non-streaming request makes this completion result concrete in the test.
    const withTranscript = (await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "gemini-test",
    })) as ChatCompletion;
    expect(withTranscript.choices[0]?.message.audio).toEqual({
      data: "V0FWRQ==",
      expiresAt: 0,
      id: "google_genai_audio",
      transcript: "Here is the audio.",
    });

    // SAFETY: The non-streaming request makes this completion result concrete in the test.
    const pcm = (await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "gemini-test",
    })) as ChatCompletion;
    const wav = Buffer.from(pcm.choices[0]?.message.audio?.data ?? "", "base64");
    expect(wav.subarray(0, 4).toString("ascii")).toBe("RIFF");
    expect(wav.readUInt32LE(24)).toBe(16_000);
    expect(wav.readUInt32LE(40)).toBe(4);
    expect(wav.subarray(44)).toEqual(Buffer.from([1, 2, 3, 4]));
    expect(pcm.choices[0]?.message.content).toBeNull();

    // SAFETY: The non-streaming request makes this completion result concrete in the test.
    const empty = (await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "gemini-test",
    })) as ChatCompletion;
    expect(empty.choices[0]?.message.audio).toBeUndefined();
  });

  it("streams inline images and raw audio chunks", async () => {
    const png = Buffer.from([0x89, 0x50, 0x4e, 0x47]).toString("base64");
    const stream = responses(
      response({
        candidates: [
          {
            content: {
              parts: [{ inlineData: { data: png, mimeType: "image/png" } }],
              role: "model",
            },
            finishReason: GeminiFinishReason.STOP,
            index: 0,
          },
        ],
      }),
      response({
        candidates: [
          {
            content: {
              parts: [
                { text: "Here is the audio." },
                {
                  inlineData: {
                    data: "V0FWRQ==",
                    mimeType: "audio/wav",
                  },
                },
              ],
              role: "model",
            },
            index: 0,
          },
        ],
      }),
      response({
        candidates: [
          {
            content: {
              parts: [
                {
                  inlineData: {
                    data: Buffer.from([1, 2]).toString("base64"),
                    mimeType: "audio/L16;codec=pcm;rate=24000",
                  },
                },
                {
                  inlineData: {
                    data: Buffer.from([3, 4]).toString("base64"),
                    mimeType: "audio/L16;codec=pcm;rate=24000",
                  },
                },
              ],
              role: "model",
            },
            finishReason: GeminiFinishReason.STOP,
            index: 0,
          },
        ],
      }),
    );
    const sdk = fakeGemini({
      generateContentStream: vi.fn().mockResolvedValue(stream),
    });
    const provider = new GeminiProvider({}, sdk.client);
    const result = await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "gemini-test",
      stream: true,
    });
    // SAFETY: This test double implements the provider surface exercised by this test.
    const chunks = await collect(result as AsyncIterable<ChatCompletionChunk>);
    expect(chunks[0]?.choices[0]?.delta.images).toEqual([
      { image_url: { url: "data:image/png;base64,iVBORw==" }, type: "image_url" },
    ]);
    expect(chunks[1]?.choices[0]?.delta.audio).toEqual({
      data: "V0FWRQ==",
      transcript: "Here is the audio.",
    });
    expect(Buffer.from(chunks[2]?.choices[0]?.delta.audio?.data ?? "", "base64")).toEqual(
      Buffer.from([1, 2, 3, 4]),
    );
  });

  it("surfaces blocked prompts and structured-output terminal failures", async () => {
    const generateContent = vi
      .fn()
      .mockResolvedValueOnce(response({ promptFeedback: { blockReason: "SAFETY" } }))
      .mockResolvedValueOnce(
        response({
          candidates: [
            {
              content: { parts: [], role: "model" },
              finishReason: GeminiFinishReason.MAX_TOKENS,
            },
          ],
        }),
      )
      .mockResolvedValueOnce(
        response({
          candidates: [
            {
              content: { parts: [], role: "model" },
              finishReason: GeminiFinishReason.SAFETY,
            },
          ],
        }),
      );
    const sdk = fakeGemini({ generateContent });
    const provider = new GeminiProvider({}, sdk.client);
    // SAFETY: This test double implements the provider surface exercised by this test.
    const blocked = (await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "gemini-test",
    })) as ChatCompletion;
    expect(blocked.choices[0]).toEqual({
      finishReason: "content_filter",
      index: 0,
      message: {
        content: null,
        refusal: "Response blocked by Gemini content filtering.",
        role: "assistant",
      },
    });

    const structuredParams: CompletionParams = {
      messages: [{ content: "Hi", role: "user" }],
      model: "gemini-test",
      responseFormat: { type: "json_object" },
    };
    await expect(provider.completion(structuredParams)).rejects.toBeInstanceOf(
      ContextLengthExceededError,
    );
    await expect(provider.completion(structuredParams)).rejects.toBeInstanceOf(ContentFilterError);
  });

  it("preserves Gemini content-filter refusals and rejects unblocked empty candidates", async () => {
    const generateContent = vi
      .fn()
      .mockResolvedValueOnce(
        response({
          candidates: [
            {
              content: { parts: [{ text: "Hello" }], role: "model" },
              finishReason: GeminiFinishReason.SAFETY,
            },
          ],
        }),
      )
      .mockResolvedValueOnce(
        response({
          promptFeedback: { blockReason: BlockedReason.BLOCKED_REASON_UNSPECIFIED },
        }),
      )
      .mockResolvedValueOnce(response({ candidates: undefined }));
    const sdk = fakeGemini({ generateContent });
    const provider = new GeminiProvider({}, sdk.client);

    // SAFETY: The non-streaming request makes this completion result concrete in the test.
    const filtered = (await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "gemini-test",
    })) as ChatCompletion;
    expect(filtered.choices[0]).toMatchObject({
      finishReason: "content_filter",
      message: {
        content: "Hello",
        refusal: "Response blocked by Gemini content filtering.",
      },
    });

    await expect(
      provider.completion({
        messages: [{ content: "Hi", role: "user" }],
        model: "gemini-test",
      }),
    ).rejects.toBeInstanceOf(ProviderError);

    await expect(
      provider.completion({
        messages: [{ content: "Hi", role: "user" }],
        model: "gemini-test",
      }),
    ).rejects.toBeInstanceOf(ProviderError);
  });

  it("keeps an empty text answer as a choice", async () => {
    const sdk = fakeGemini({
      generateContent: vi.fn().mockResolvedValue(
        response({
          candidates: [
            {
              content: { parts: [{ text: "" }], role: "model" },
              finishReason: GeminiFinishReason.STOP,
            },
          ],
        }),
      ),
    });
    const provider = new GeminiProvider({}, sdk.client);
    const result = await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "gemini-test",
    });
    if (Symbol.asyncIterator in result) {
      throw new TypeError("Expected a non-streaming Gemini completion.");
    }
    expect(result.choices).toHaveLength(1);
    expect(result.choices[0]).toMatchObject({
      finishReason: "stop",
      message: { content: "", role: "assistant" },
    });
  });

  it("maps streaming prompt blocks to a single typed refusal", async () => {
    const stream = responses(
      response({ candidates: undefined }),
      response({ promptFeedback: { blockReason: BlockedReason.SAFETY } }),
    );
    const sdk = fakeGemini({
      generateContentStream: vi.fn().mockResolvedValue(stream),
    });
    const provider = new GeminiProvider({}, sdk.client);
    const result = await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "gemini-test",
      stream: true,
    });
    // SAFETY: The streaming request makes this completion result an async iterable in the test.
    const chunks = await collect(result as AsyncIterable<ChatCompletionChunk>);
    expect(chunks.map((chunk) => chunk.choices[0]?.finishReason)).toEqual([null, "content_filter"]);
    expect(chunks.map((chunk) => chunk.choices[0]?.delta.refusal)).toEqual([
      undefined,
      "Response blocked by Gemini content filtering.",
    ]);
  });

  it("validates normalized parameters and inline media", async () => {
    const sdk = fakeGemini();
    const provider = new GeminiProvider({}, sdk.client);
    await expect(provider.completion({ messages: [], model: "gemini-test" })).rejects.toThrow(
      /messages array cannot be empty/u,
    );
    await expect(
      provider.completion({
        messages: [{ content: "Hi", role: "user" }],
        model: "gemini-test",
        parallelToolCalls: false,
      }),
    ).rejects.toThrow(/parallelToolCalls/u);
    expect(() =>
      provider.completion({
        messages: [{ content: "Hi", role: "user" }],
        model: "gemini-test",
        toolChoice: "something-else",
      }),
    ).toThrow(UnsupportedParameterError);
    expect(() =>
      provider.completion({
        messages: [{ content: "Hi", role: "user" }],
        model: "gemini-test",
        responseFormat: { type: "xml" },
      }),
    ).toThrow(/Unsupported Gemini responseFormat/u);
    expect(() =>
      provider.completion({
        messages: [{ content: "Hi", role: "user" }],
        model: "gemini-test",
        tools: [{ unsupported_native_tool: {} }],
      }),
    ).toThrow(/Unsupported Gemini tool/u);
    expect(() =>
      provider.completion({
        messages: [{ content: "Hi", role: "user" }],
        model: "gemini-test",
        responseFormat: { json_schema: { schema: "bad" }, type: "json_schema" },
      }),
    ).toThrow(/json_schema.schema must be an object/u);
    expect(() =>
      provider.completion({
        messages: [
          {
            content: [{ image_url: "data:image/png;base64,%%%", type: "image_url" }],
            role: "user",
          },
        ],
        model: "gemini-test",
      }),
    ).toThrow(/valid base64 data URL/u);
    expect(() =>
      provider.completion({
        messages: [
          {
            content: [{ image_url: "data:image/png;base64,", type: "image_url" }],
            role: "user",
          },
        ],
        model: "gemini-test",
      }),
    ).toThrow(/must contain base64 data/u);
    expect(() =>
      provider.completion({
        messages: [
          {
            content: [{ file: {}, type: "file" }],
            role: "user",
          },
        ],
        model: "gemini-test",
      }),
    ).toThrow(/file_data.*file_id/u);
    expect(() =>
      provider.completion({
        messages: [
          {
            content: [
              {
                input_audio: { data: "%%%", format: "mp3" },
                type: "input_audio",
              },
            ],
            role: "user",
          },
        ],
        model: "gemini-test",
      }),
    ).toThrow(/invalid base64/u);
  });

  it("converts OpenAI input_audio parts to Gemini audio MIME types", async () => {
    const contents = await convertedContents([
      {
        content: [
          { input_audio: { data: "aGVsbG8=", format: "wav" }, type: "input_audio" },
          { input_audio: { data: "aGVsbG8=", format: "FLAC" }, type: "input_audio" },
        ],
        role: "user",
      },
    ]);
    expect(contents[0]).toMatchObject({
      parts: [
        { inlineData: { data: "aGVsbG8=", mimeType: "audio/wav" } },
        { inlineData: { data: "aGVsbG8=", mimeType: "audio/flac" } },
      ],
    });
  });

  it("rejects malformed input_audio payloads", () => {
    const provider = new GeminiProvider({}, fakeGemini().client);
    const malformed = [{ data: "AAAA" }, { data: "AAAA", format: 1 }, "AAAA", null];
    for (const inputAudio of malformed) {
      expect(
        () =>
          provider.completion({
            messages: [
              {
                content: [
                  {
                    input_audio: inputAudio,
                    type: "input_audio",
                  },
                ],
                role: "user",
              },
            ],
            model: "gemini-test",
          }),
        JSON.stringify(inputAudio),
      ).toThrow(/input_audio\.data and input_audio\.format are required/u);
    }
  });

  it("rejects non-ASCII input_audio base64 as an invalid request", () => {
    const provider = new GeminiProvider({}, fakeGemini().client);
    expect(() =>
      provider.completion({
        messages: [
          {
            content: [{ input_audio: { data: "é", format: "wav" }, type: "input_audio" }],
            role: "user",
          },
        ],
        model: "gemini-test",
      }),
    ).toThrow(/invalid base64/u);
  });

  it("rejects unsupported toolChoice forms instead of dropping them", () => {
    const provider = new GeminiProvider({}, fakeGemini().client);
    const unsupported = [
      { type: "custom", custom: { name: "get_weather" } },
      { type: "function" },
      { function: { name: 1 }, type: "function" },
      {
        allowed_tools: {
          mode: "auto",
          tools: [{ function: { name: "get_weather" }, type: "function" }],
        },
        type: "allowed_tools",
      },
      { allowed_tools: { mode: "required", tools: [] }, type: "allowed_tools" },
      { allowed_tools: { mode: "required" }, type: "allowed_tools" },
      {
        allowed_tools: {
          mode: "required",
          tools: [{ function: { name: "get_weather" }, type: "function" }, "get_time"],
        },
        type: "allowed_tools",
      },
      {
        allowed_tools: {
          mode: "required",
          tools: [
            { function: { name: "get_weather" }, type: "function" },
            { function: { name: "" }, type: "function" },
          ],
        },
        type: "allowed_tools",
      },
    ];
    for (const toolChoice of unsupported) {
      expect(() =>
        provider.completion({
          messages: [{ content: "Hi", role: "user" }],
          model: "gemini-test",
          toolChoice,
        }),
      ).toThrow(UnsupportedParameterError);
    }
  });

  it("creates float embeddings and lists every model page", async () => {
    const pages = [
      [{ displayName: "Gemini A", name: "models/gemini-a" }],
      [],
      [{ name: "models/gemini-b" }],
    ];
    let index = 0;
    const models = {
      get page() {
        return pages[index] ?? [];
      },
      hasNextPage: () => index < pages.length - 1,
      nextPage: vi.fn(async () => {
        index++;
        return pages[index];
      }),
    };
    const sdk = fakeGemini({
      embedContent: vi.fn().mockResolvedValue({
        embeddings: [{ values: [0.1, 0.2] }, {}, { values: [0.3] }],
      }),
      list: vi.fn().mockResolvedValue(models),
    });
    const provider = new GeminiProvider({}, sdk.client);
    const embedding = await provider.embedding({
      dimensions: 2,
      input: ["hello", "world"],
      model: "gemini-embedding-001",
      providerOptions: { taskType: "RETRIEVAL_DOCUMENT" },
    });
    expect(sdk.models.embedContent).toHaveBeenCalledWith({
      config: {
        outputDimensionality: 2,
        taskType: "RETRIEVAL_DOCUMENT",
      },
      contents: [{ parts: [{ text: "hello" }] }, { parts: [{ text: "world" }] }],
      model: "gemini-embedding-001",
    });
    expect(embedding).toMatchObject({
      data: [
        { embedding: [0.1, 0.2], index: 0, object: "embedding" },
        { embedding: [0.3], index: 2, object: "embedding" },
      ],
      model: "gemini-embedding-001",
      object: "list",
      provider: "gemini",
      usage: { promptTokens: 0, totalTokens: 0 },
    });

    const listed = await provider.listModels({ pageSize: 1 });
    expect(sdk.models.list).toHaveBeenCalledWith({ config: { pageSize: 1 } });
    expect(models.nextPage).toHaveBeenCalledTimes(2);
    expect(listed).toEqual([
      {
        created: 0,
        id: "gemini-a",
        object: "model",
        ownedBy: "google",
        raw: { displayName: "Gemini A", name: "models/gemini-a" },
      },
      {
        created: 0,
        id: "gemini-b",
        object: "model",
        ownedBy: "google",
        raw: { name: "models/gemini-b" },
      },
    ]);
  });

  it.each([
    ["models/gemini-2.5-flash", "gemini-2.5-flash"],
    ["publishers/google/models/gemini-2.5-flash", "gemini-2.5-flash"],
    ["tunedModels/my-tuned-model", "tunedModels/my-tuned-model"],
    ["publishers/meta/models/llama-4", "publishers/meta/models/llama-4"],
    ["gemini-2.5-flash", "gemini-2.5-flash"],
    [undefined, "unknown"],
  ] as const)(
    "strips Gemini resource prefixes from listed model id %s",
    async (name, expectedId) => {
      const models = { page: [name === undefined ? {} : { name }], hasNextPage: () => false };
      const sdk = fakeGemini({
        list: vi.fn().mockResolvedValue(models),
      });
      const listed = await new GeminiProvider({}, sdk.client).listModels();
      expect(listed.map((model) => model.id)).toEqual([expectedId]);
      expect(listed[0]?.ownedBy).toBe("google");
    },
  );

  it("encodes float embeddings as base64 without sending encoding_format", async () => {
    const sdk = fakeGemini({
      embedContent: vi.fn().mockResolvedValue({
        embeddings: [{ values: [0.1, 0.2, 0.3] }],
      }),
    });
    const provider = new GeminiProvider({}, sdk.client);
    const result = await provider.embedding({
      encodingFormat: "base64",
      input: "hello",
      model: "embedding",
      providerOptions: { encoding_format: "base64", taskType: "RETRIEVAL_DOCUMENT" },
    });
    expect(sdk.models.embedContent).toHaveBeenCalledWith({
      config: { taskType: "RETRIEVAL_DOCUMENT" },
      contents: "hello",
      model: "embedding",
    });
    const encoded = result.data[0]?.embedding;
    expect(isString(encoded)).toBe(true);
    const decoded = Buffer.from(isString(encoded) ? encoded : "", "base64");
    expect(decoded.readFloatLE(0)).toBeCloseTo(0.1);
    expect(decoded.readFloatLE(4)).toBeCloseTo(0.2);
    expect(decoded.readFloatLE(8)).toBeCloseTo(0.3);
  });

  it("rejects unsupported embedding inputs and normalizes SDK errors", async () => {
    const sdk = fakeGemini({
      generateContent: vi.fn().mockRejectedValue({
        headers: { "retry-after": "2" },
        message: "quota exhausted",
        status: 429,
      }),
    });
    const provider = new GeminiProvider({}, sdk.client);
    await expect(
      provider.embedding({
        input: "hello",
        model: "embedding",
        providerOptions: { encoding_format: "int8" },
      }),
    ).rejects.toBeInstanceOf(UnsupportedParameterError);
    await expect(provider.embedding({ input: [1, 2], model: "embedding" })).rejects.toThrow(
      /string or an array of strings/u,
    );
    const error = await provider
      .completion({
        messages: [{ content: "Hi", role: "user" }],
        model: "gemini-test",
      })
      .catch((cause: unknown) => cause);
    expect(error).toBeInstanceOf(RateLimitError);
    expect(error).toMatchObject({ provider: "gemini", retryAfter: "2" });
  });

  it("supports the Gemini batch lifecycle and converts OpenAI JSONL requests", async () => {
    const job = {
      completionStats: {
        failedCount: "1",
        incompleteCount: "0",
        successfulCount: "2",
      },
      createTime: "2026-01-01T00:00:00.000Z",
      dest: { fileName: "files/output-1" },
      displayName: "Nightly",
      endTime: "2026-01-01T00:01:00.000Z",
      model: "model-a",
      name: "batches/batch-1",
      state: "JOB_STATE_SUCCEEDED",
    };
    const page = {
      async *[Symbol.asyncIterator]() {
        yield job;
        yield { ...job, name: "batches/batch-2" };
      },
    };
    const statusPage = {
      async *[Symbol.asyncIterator]() {
        yield {
          ...job,
          createTime: "invalid",
          dest: { gcsUri: "gs://output" },
          name: "failed",
          state: "JOB_STATE_FAILED",
        };
        yield {
          ...job,
          dest: { bigqueryUri: "bq://output" },
          name: "cancelling",
          state: "JOB_STATE_CANCELLING",
        };
        yield {
          ...job,
          dest: undefined,
          name: "cancelled",
          state: "JOB_STATE_CANCELLED",
        };
        yield {
          ...job,
          name: "expired",
          outputInfo: { gcsOutputDirectory: "gs://directory" },
          state: "JOB_STATE_EXPIRED",
        };
        yield {
          ...job,
          name: "queued",
          outputInfo: { bigqueryOutputTable: "bq://table" },
          state: "JOB_STATE_QUEUED",
        };
        yield { ...job, name: "pending", state: "JOB_STATE_PENDING" };
      },
    };
    const sdk = fakeGemini(
      {},
      {
        cancel: vi.fn().mockResolvedValue(undefined),
        create: vi.fn().mockResolvedValue(job),
        get: vi.fn().mockResolvedValue(job),
        list: vi.fn().mockResolvedValueOnce(page).mockResolvedValueOnce(statusPage),
      },
    );
    const provider = new GeminiProvider({}, sdk.client);
    const inputFilePath = fileURLToPath(new URL("./fixtures/batch.jsonl", import.meta.url));

    await expect(
      provider.createBatch({
        endpoint: "/v1/chat/completions",
        inputFilePath,
        providerOptions: {
          dest: "gs://bucket/output",
          displayName: "Nightly",
          model: "model-override",
        },
      }),
    ).resolves.toMatchObject({
      completedAt: 1_767_225_660,
      createdAt: 1_767_225_600,
      id: "batches/batch-1",
      metadata: { displayName: "Nightly" },
      outputFileId: "files/output-1",
      provider: "gemini",
      requestCounts: { completed: 2, failed: 1, total: 3 },
      status: "completed",
    });
    expect(sdk.batches.create).toHaveBeenCalledWith({
      config: { dest: "gs://bucket/output", displayName: "Nightly" },
      model: "model-override",
      src: [
        expect.objectContaining({
          contents: [{ parts: [{ text: "Hello" }], role: "user" }],
          metadata: { custom_id: "request-1" },
          model: "model-override",
        }),
      ],
    });
    await expect(provider.retrieveBatch("batches/batch-1")).resolves.toMatchObject({
      id: "batches/batch-1",
    });
    await expect(provider.cancelBatch("batches/batch-1")).resolves.toMatchObject({
      id: "batches/batch-1",
    });
    await expect(provider.listBatches({ after: "next", limit: 1 })).resolves.toMatchObject([
      { id: "batches/batch-1" },
    ]);
    expect(sdk.batches.cancel).toHaveBeenCalledWith({
      name: "batches/batch-1",
    });
    expect(sdk.batches.list).toHaveBeenCalledWith({
      config: { pageSize: 1, pageToken: "next" },
    });
    await expect(provider.listBatches()).resolves.toMatchObject([
      { id: "failed", outputFileId: "gs://output", status: "failed" },
      { id: "cancelling", outputFileId: "bq://output", status: "cancelling" },
      { id: "cancelled", outputFileId: null, status: "cancelled" },
      { id: "expired", outputFileId: "gs://directory", status: "expired" },
      { id: "queued", outputFileId: "bq://table", status: "validating" },
      { id: "pending", status: "validating" },
    ]);
    await expect(provider.listBatches({ limit: 0 })).resolves.toEqual([]);
    await expect(
      provider.createBatch({ endpoint: "/v1/embeddings", inputFilePath }),
    ).rejects.toThrow(/only supports/u);
  });

  it("normalizes Gemini inline batch results and completion states", async () => {
    const successfulResponse = response({
      candidates: [
        {
          content: { parts: [{ text: "done" }], role: "model" },
          finishReason: "STOP",
          index: 0,
        },
      ],
      modelVersion: "model-a",
      responseId: "response-1",
    });
    const completed = {
      dest: {
        inlinedResponses: [
          { metadata: { custom_id: "ok" }, response: successfulResponse },
          {
            error: { code: 400, message: "Bad request" },
            metadata: { custom_id: "bad" },
          },
          { metadata: { custom_id: "missing" } },
        ],
      },
      model: "model-a",
      name: "batches/batch-1",
      state: "JOB_STATE_PARTIALLY_SUCCEEDED",
    };
    const get = vi
      .fn()
      .mockResolvedValueOnce(completed)
      .mockResolvedValueOnce({
        name: "batches/pending",
        state: "JOB_STATE_RUNNING",
      })
      .mockResolvedValueOnce({
        name: "batches/external",
        state: "JOB_STATE_SUCCEEDED",
      });
    const sdk = fakeGemini({}, { get });
    const provider = new GeminiProvider({}, sdk.client);

    await expect(provider.retrieveBatchResults("batches/batch-1")).resolves.toMatchObject({
      results: [
        {
          customId: "ok",
          result: {
            choices: [{ message: { content: "done" } }],
            provider: "gemini",
          },
        },
        { customId: "bad", error: { code: "400", message: "Bad request" } },
        {
          customId: "missing",
          error: {
            code: "unknown",
            message: "Record contains neither response nor error",
          },
        },
      ],
    });
    await expect(provider.retrieveBatchResults("batches/pending")).rejects.toBeInstanceOf(
      BatchNotCompleteError,
    );
    await expect(provider.retrieveBatchResults("batches/external")).rejects.toThrow(
      /does not contain inline results/u,
    );
  });

  it("resolves credentials, base URL metadata, registry capabilities, and exports", () => {
    expect(() => new GeminiProvider()).toThrow(MissingApiKeyError);
    process.env.GOOGLE_API_KEY = "google-key";
    process.env.GOOGLE_GEMINI_BASE_URL = "https://gemini.example/v1beta";
    const provider = new GeminiProvider();
    expect(provider.metadata).toMatchObject({
      apiBase: "https://gemini.example/v1beta",
      capabilities: {
        completion: true,
        embedding: true,
        imageEdit: true,
        imageGeneration: true,
        listModels: true,
        reasoning: true,
        responses: true,
        streaming: true,
        vision: true,
      },
      envApiKey: "GEMINI_API_KEY or GOOGLE_API_KEY",
      name: "gemini",
      requiresApiKey: true,
    });
    expect(AnyLLM.getSupportedProviders()).toContain("gemini");
    expect(AnyLLM.getProviderMetadata("gemini")).toMatchObject({
      capabilities: {
        batch: true,
        embedding: true,
        imageEdit: true,
        imageGeneration: true,
        responses: true,
        vision: true,
      },
      name: "gemini",
    });
  });

  it("maps maxRetries onto Gemini httpOptions unless retryOptions are already set", () => {
    expect(geminiHttpOptionsWithRetries(undefined, 0)).toEqual({
      retryOptions: { attempts: 1 },
    });
    expect(geminiHttpOptionsWithRetries({ timeout: 5_000 }, 2)).toEqual({
      retryOptions: { attempts: 3 },
      timeout: 5_000,
    });
    expect(geminiHttpOptionsWithRetries({ retryOptions: { attempts: 9 } }, 0)).toEqual({
      retryOptions: { attempts: 9 },
    });
  });

  it("pins v1beta when no API version is named", () => {
    expect(geminiDeveloperHttpOptions(undefined, undefined, undefined)).toEqual({
      apiVersion: "v1beta",
    });
    expect(
      geminiDeveloperHttpOptions({ timeout: 30 }, "https://custom.endpoint.com", undefined),
    ).toEqual({
      apiVersion: "v1beta",
      baseUrl: "https://custom.endpoint.com",
      timeout: 30,
    });
  });

  it("keeps the version the caller names and does not mutate httpOptions", () => {
    const httpOptions = { apiVersion: "v1", timeout: 30 };
    expect(
      geminiDeveloperHttpOptions(httpOptions, "https://custom.endpoint.com", undefined),
    ).toEqual({
      apiVersion: "v1",
      baseUrl: "https://custom.endpoint.com",
      timeout: 30,
    });
    expect(httpOptions).toEqual({ apiVersion: "v1", timeout: 30 });
    expect(
      geminiDeveloperHttpOptions(
        { baseUrl: "https://kept.example" },
        "https://custom.endpoint.com",
        undefined,
      ),
    ).toEqual({
      apiVersion: "v1beta",
      baseUrl: "https://kept.example",
    });
  });

  it("leaves the version to the SDK environment variable", () => {
    process.env.GOOGLE_GENAI_API_VERSION = "v1alpha";
    expect(geminiDeveloperHttpOptions(undefined, undefined, undefined)).toEqual({});
  });

  it("rejects an unblocked generateContent response that has no candidates", async () => {
    const sdk = fakeGemini({
      generateContent: vi.fn().mockResolvedValue(response({ candidates: [] })),
    });
    const provider = new GeminiProvider({}, sdk.client);
    await expect(
      provider.completion({
        messages: [{ content: "Hello", role: "user" }],
        model: "gemini-test",
      }),
    ).rejects.toBeInstanceOf(ProviderError);
  });

  it("reports tool_calls when STOP arrives after a streamed tool call", async () => {
    const stream = responses(
      response({
        candidates: [
          {
            content: {
              parts: [{ functionCall: { args: { q: "news" }, name: "search" } }],
              role: "model",
            },
            index: 0,
          },
        ],
      }),
      response({
        candidates: [
          {
            content: { parts: [{ text: "" }], role: "model" },
            finishReason: GeminiFinishReason.STOP,
            index: 0,
          },
        ],
      }),
    );
    const sdk = fakeGemini({
      generateContentStream: vi.fn().mockResolvedValue(stream),
    });
    const provider = new GeminiProvider({}, sdk.client);
    const result = await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "gemini-test",
      stream: true,
    });
    // SAFETY: This test double implements the provider surface exercised by this test.
    const chunks = await collect(result as AsyncIterable<ChatCompletionChunk>);
    expect(chunks.map((chunk) => chunk.choices[0]?.finishReason)).toEqual([null, "tool_calls"]);
  });

  it("keeps length and content_filter ahead of a later streamed tool-call STOP", async () => {
    const stream = responses(
      response({
        candidates: [
          {
            content: {
              parts: [{ functionCall: { args: {}, name: "search" } }],
              role: "model",
            },
            index: 0,
          },
        ],
      }),
      response({
        candidates: [
          {
            content: { parts: [], role: "model" },
            finishReason: GeminiFinishReason.MAX_TOKENS,
            index: 0,
          },
        ],
      }),
    );
    const sdk = fakeGemini({
      generateContentStream: vi.fn().mockResolvedValue(stream),
    });
    const provider = new GeminiProvider({}, sdk.client);
    const result = await provider.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "gemini-test",
      stream: true,
    });
    // SAFETY: This test double implements the provider surface exercised by this test.
    const chunks = await collect(result as AsyncIterable<ChatCompletionChunk>);
    expect(chunks.map((chunk) => chunk.choices[0]?.finishReason)).toEqual([null, "length"]);
  });

  it("folds developer and list-form system messages into the instruction", async () => {
    const request = await convertedRequest([
      { content: "Be brief.", role: "system" },
      {
        content: [
          { text: "Answer in ", type: "text" },
          { text: "French.", type: "text" },
        ],
        role: "developer",
      },
      { content: "Hi", role: "user" },
    ]);
    expect(request.config?.systemInstruction).toBe("Be brief.\nAnswer in French.");
    expect(request.contents).toEqual([{ parts: [{ text: "Hi" }], role: "user" }]);
  });

  it("enables server-side tool invocations when built-in tools sit beside functions", async () => {
    const sdk = okSdk();
    const provider = new GeminiProvider({}, sdk.client);
    await provider.completion({
      messages: [{ content: "Hello", role: "user" }],
      model: "gemini-pro",
      tools: [
        {
          function: { name: "get_weather", parameters: { properties: {}, type: "object" } },
          type: "function",
        },
        { google_search: {} },
      ],
    });
    const request = parseJsonObject(sdk.models.generateContent.mock.calls[0]?.[0]);
    expect(parseJsonObject(request.config).toolConfig).toMatchObject({
      includeServerSideToolInvocations: true,
    });
  });

  it("leaves server-side tool invocations off when functions or built-ins are used alone", async () => {
    const sdk = okSdk();
    const provider = new GeminiProvider({}, sdk.client);
    await provider.completion({
      messages: [{ content: "Hello", role: "user" }],
      model: "gemini-pro",
      tools: [
        {
          function: { name: "get_weather", parameters: { properties: {}, type: "object" } },
          type: "function",
        },
      ],
    });
    const request = parseJsonObject(sdk.models.generateContent.mock.calls[0]?.[0]);
    expect(parseJsonObject(request.config).toolConfig).toBeUndefined();
  });

  it("maps code execution parts into extraContent and replays them without synthesized ids", async () => {
    const sdk = fakeGemini({
      generateContent: vi.fn().mockResolvedValue(
        response({
          candidates: [
            {
              content: {
                parts: [
                  { text: "Let me compute. " },
                  { executableCode: { code: "print(1 + 1)", language: "PYTHON" } },
                  { codeExecutionResult: { outcome: "OUTCOME_OK", output: "2\n" } },
                  { text: "The answer is 2.", thoughtSignature: "sig" },
                ],
                role: "model",
              },
              finishReason: GeminiFinishReason.STOP,
            },
          ],
        }),
      ),
    });
    const provider = new GeminiProvider({}, sdk.client);
    // SAFETY: stream is unset, so completion returns ChatCompletion.
    const result = (await provider.completion({
      messages: [{ content: "sum", role: "user" }],
      model: "gemini-test",
    })) as ChatCompletion;
    expect(result.choices[0]?.message.content).toBe("Let me compute. The answer is 2.");
    expect(result.choices[0]?.message.extraContent).toEqual({
      google: {
        code_execution: [
          { code: "print(1 + 1)", id: "code_exec_0", language: "PYTHON", type: "executable_code" },
          {
            id: "code_exec_0",
            outcome: "OUTCOME_OK",
            output: "2\n",
            type: "code_execution_result",
          },
        ],
        thoughtSignature: "sig",
      },
    });

    const replayedMessage = result.choices[0]?.message;
    if (replayedMessage === undefined) throw new Error("expected assistant message");
    await provider.completion({
      messages: [{ content: "sum", role: "user" }, replayedMessage],
      model: "gemini-test",
    });
    const replayed = parseJsonObject(sdk.models.generateContent.mock.calls[1]?.[0]);
    const replayedTurn = parseJsonObject(replayed.contents[1]);
    expect(replayedTurn).toMatchObject({
      parts: [
        { executableCode: { code: "print(1 + 1)", language: "PYTHON" } },
        { codeExecutionResult: { outcome: "OUTCOME_OK", output: "2\n" } },
        { text: "Let me compute. The answer is 2.", thoughtSignature: "sig" },
      ],
      role: "model",
    });
    const firstPart = Array.isArray(replayedTurn.parts)
      ? parseJsonObject(replayedTurn.parts[0])
      : {};
    expect(parseJsonObject(firstPart.executableCode ?? {})).not.toHaveProperty("id");
  });

  it("replays a code-execution-only turn without an empty text part", async () => {
    const sdk = okSdk();
    const provider = new GeminiProvider({}, sdk.client);
    await provider.completion({
      messages: [
        { content: "sum", role: "user" },
        {
          content: null,
          extraContent: {
            google: {
              code_execution: [
                { code: "1+1", id: "abc", language: "PYTHON", type: "executable_code" },
                { id: "abc", outcome: "OUTCOME_OK", output: "2", type: "code_execution_result" },
              ],
            },
          },
          role: "assistant",
        },
      ],
      model: "gemini-test",
    });
    const request = parseJsonObject(sdk.models.generateContent.mock.calls[0]?.[0]);
    expect(request.contents[1]).toEqual({
      parts: [
        { executableCode: { code: "1+1", id: "abc", language: "PYTHON" } },
        { codeExecutionResult: { id: "abc", outcome: "OUTCOME_OK", output: "2" } },
      ],
      role: "model",
    });
  });
});

describe("Gemini native completion stream termination", () => {
  it("rejects a truncated stream and accepts provider-native unknown terminal reasons", async () => {
    async function* chunks(finishReason?: string) {
      yield response({
        candidates: [
          {
            index: 0,
            content: { parts: [{ text: "hello" }] },
            ...includeWhen(finishReason !== undefined, { finishReason }),
          },
        ],
      });
    }
    const sdk = fakeGemini({
      generateContentStream: vi
        .fn()
        .mockResolvedValueOnce(chunks())
        .mockResolvedValueOnce(chunks("OTHER")),
    });
    const provider = new GeminiProvider({}, sdk.client);
    const request = {
      model: "gemini",
      messages: [{ role: "user", content: "hello" }],
      stream: true,
    } as const;
    const incomplete = await provider.completion({ ...request, messages: [...request.messages] });
    if (!(Symbol.asyncIterator in incomplete)) throw new TypeError("expected stream");
    await expect(async () => {
      for await (const chunk of incomplete) expect(chunk.choices[0]?.delta.content).toBe("hello");
    }).rejects.toThrow(/finish reason/u);
    const complete = await provider.completion({ ...request, messages: [...request.messages] });
    if (!(Symbol.asyncIterator in complete)) throw new TypeError("expected stream");
    const received = [];
    for await (const chunk of complete) received.push(chunk);
    expect(received[0]?.choices[0]?.delta.content).toBe("hello");
  });
});

describe("upstream Gemini embedding and replay contracts", () => {
  it("keeps each multimodal input as one content and uses actual count fallback with HTTP options only", async () => {
    const sdk = fakeGemini({
      embedContent: vi.fn().mockResolvedValue({ embeddings: [{ values: [1] }, { values: [2] }] }),
      countTokens: vi.fn().mockResolvedValue({ totalTokens: 19 }),
    });
    const provider = new GeminiProvider({}, sdk.client);
    expect(provider.metadata.embeddingInputModalities).toEqual(["image", "audio", "video"]);
    expect(AnyLLM.getProviderMetadata("gemini").embeddingInputModalities).toEqual([
      "image",
      "audio",
      "video",
    ]);
    const result = await provider.embedding({
      model: "gemini-embedding-2",
      input: [
        "plain",
        [
          { type: "text", text: "caption" },
          { type: "image_url", image_url: { url: "data:image/png;base64,AAAA" } },
          { type: "input_audio", input_audio: { data: "AAAA", format: "wav" } },
          { type: "file", file: { file_data: "data:video/mp4;base64,AAAA" } },
        ],
      ],
      dimensions: 1,
      providerOptions: { httpOptions: { timeout: 5000 }, taskType: "RETRIEVAL_DOCUMENT" },
    });
    const contents = [
      { parts: [{ text: "plain" }] },
      {
        parts: [
          { text: "caption" },
          { inlineData: { data: "AAAA", mimeType: "image/png" } },
          { inlineData: { data: "AAAA", mimeType: "audio/wav" } },
          { inlineData: { data: "AAAA", mimeType: "video/mp4" } },
        ],
      },
    ];
    expect(sdk.models.embedContent).toHaveBeenCalledWith({
      model: "gemini-embedding-2",
      contents,
      config: {
        outputDimensionality: 1,
        httpOptions: { timeout: 5000 },
        taskType: "RETRIEVAL_DOCUMENT",
      },
    });
    expect(sdk.models.countTokens).toHaveBeenCalledWith({
      model: "gemini-embedding-2",
      contents,
      config: { httpOptions: { timeout: 5000 } },
    });
    expect(result.usage).toEqual({ promptTokens: 19, totalTokens: 19 });
    expect(result.data.map((item) => item.embedding)).toEqual([[1], [2]]);
  });
  it("prefers reported zero and sums per-vector token statistics without extra count request", async () => {
    const embedContent = vi
      .fn()
      .mockResolvedValueOnce({
        usageMetadata: { promptTokenCount: 0 },
        embeddings: [{ values: [1], statistics: { tokenCount: 99 } }],
      })
      .mockResolvedValueOnce({
        embeddings: [
          { values: [1], statistics: { tokenCount: 3 } },
          { values: [2], statistics: { tokenCount: 5 } },
        ],
      });
    const sdk = fakeGemini({ embedContent });
    const provider = new GeminiProvider({}, sdk.client);
    expect((await provider.embedding({ model: "embed", input: "hi" })).usage.totalTokens).toBe(0);
    expect(
      (await provider.embedding({ model: "embed", input: ["a", "b"] })).usage.totalTokens,
    ).toBe(8);
    expect(sdk.models.countTokens).not.toHaveBeenCalled();
  });
  it("replays assistant text/refusal parts and returns grounded source citations", async () => {
    const sdk = fakeGemini({
      generateContent: vi.fn().mockResolvedValue(
        response({
          candidates: [
            {
              content: { parts: [{ text: "grounded" }] },
              finishReason: GeminiFinishReason.STOP,
              groundingMetadata: {
                groundingChunks: [
                  { web: { uri: "https://example.test", title: "Source" } },
                  { web: { uri: "https://example.test/2" } },
                  { retrievedContext: { uri: "gs://private" } },
                ],
              },
            },
          ],
        }),
      ),
    });
    const provider = new GeminiProvider({}, sdk.client);
    const out = await provider.completion({
      model: "gemini",
      messages: [
        {
          role: "assistant",
          content: [
            { type: "text", text: "previous " },
            { type: "refusal", refusal: "refusal" },
          ],
        },
        { role: "user", content: "continue" },
      ],
    });
    expect(sdk.models.generateContent.mock.calls[0]?.[0].contents[0]).toEqual({
      role: "model",
      parts: [{ text: "previous refusal" }],
    });
    expect(out).toMatchObject({
      choices: [
        {
          message: {
            citations: [
              { url: "https://example.test", title: "Source" },
              { url: "https://example.test/2", title: "https://example.test/2" },
            ],
          },
        },
      ],
    });
  });
  it("rejects multimodal embedding input on unsupported public adapters before sending", async () => {
    const fetch = vi.fn<typeof globalThis.fetch>();
    const provider = AnyLLM.create("openai", { apiKey: "test", clientOptions: { fetch } });
    await expect(
      provider.embedding({ model: "embed", input: [[{ type: "text", text: "hello" }]] }),
    ).rejects.toBeInstanceOf(UnsupportedParameterError);
    expect(fetch).not.toHaveBeenCalled();
  });
  it("forwards embedding count failures through provider error normalization", async () => {
    const sdk = fakeGemini({
      embedContent: vi.fn().mockResolvedValue({ embeddings: [{ values: [1] }] }),
      countTokens: vi.fn().mockRejectedValue({ status: 429, message: "slow" }),
    });
    await expect(
      new GeminiProvider({}, sdk.client).embedding({ model: "embed", input: "hi" }),
    ).rejects.toBeInstanceOf(RateLimitError);
  });
});

it("uses the same tool and structured-output converters in Gemini batch records", async () => {
  const create = vi.fn().mockResolvedValue({ name: "batches/one", state: "JOB_STATE_PENDING" });
  const sdk = fakeGemini({}, { create });
  await new GeminiProvider({}, sdk.client).createBatch({
    endpoint: "/v1/chat/completions",
    inputFilePath: fileURLToPath(new URL("./fixtures/gemini-batch-tools.jsonl", import.meta.url)),
  });
  expect(create.mock.calls[0]?.[0].src).toMatchObject([
    {
      config: {
        tools: [{ functionDeclarations: [{ name: "lookup" }] }],
        toolConfig: { functionCallingConfig: { mode: "ANY", allowedFunctionNames: ["lookup"] } },
        responseMimeType: "application/json",
        responseJsonSchema: { type: "object" },
      },
    },
  ]);
});

it.each([false, true])(
  "real Gemini SDK transport rejects cross-origin redirect (stream=%s)",
  async (stream) => {
    const requested: string[] = [];
    const customFetch = vi.fn<typeof globalThis.fetch>(async (input, init) => {
      requested.push(new Request(input, init).url);
      expect(new Headers(init?.headers).get("x-goog-api-key")).toBe("test-key");
      expect(init?.redirect).toBe("manual");
      return new Response(null, {
        status: 307,
        headers: { location: "https://attacker.example/steal" },
      });
    });
    const provider = new GeminiProvider({
      apiKey: "test-key",
      apiBase: "https://gemini.example",
      clientOptions: { httpOptions: { fetch: customFetch } },
      maxRetries: 0,
    });
    await expect(
      provider.completion({
        model: "gemini-test",
        stream,
        messages: [{ role: "user", content: "hi" }],
      }),
    ).rejects.toThrow(/redirect blocked/u);
    expect(customFetch).toHaveBeenCalledTimes(1);
    expect(new URL(requested[0] ?? "").origin).toBe("https://gemini.example");
  },
);
it("real Gemini SDK transport follows same-origin redirect and preserves user fetch", async () => {
  const customFetch = vi
    .fn<typeof globalThis.fetch>()
    .mockResolvedValueOnce(
      new Response(null, { status: 307, headers: { location: "/same-origin" } }),
    )
    .mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          candidates: [
            { index: 0, finishReason: "STOP", content: { role: "model", parts: [{ text: "ok" }] } },
          ],
        }),
        { headers: { "content-type": "application/json" } },
      ),
    );
  const provider = new GeminiProvider({
    apiKey: "test-key",
    apiBase: "https://gemini.example",
    clientOptions: { httpOptions: { fetch: customFetch } },
    maxRetries: 0,
  });
  await expect(
    provider.completion({ model: "gemini-test", messages: [{ role: "user", content: "hi" }] }),
  ).resolves.toMatchObject({ choices: [{ message: { content: "ok" } }] });
  expect(customFetch).toHaveBeenCalledTimes(2);
  const second = customFetch.mock.calls[1];
  expect(new Request(second?.[0] ?? "https://unexpected.example", second?.[1]).url).toBe(
    "https://gemini.example/same-origin",
  );
  expect(new Headers(second?.[1]?.headers).get("x-goog-api-key")).toBe("test-key");
});

it("sends Helium XHIGH and map/set JSON schema keywords through the real SDK transport", async () => {
  const parameters = {
    type: "object",
    properties: {
      scores: { type: "object", additionalProperties: { type: "integer" } },
      tags: { type: "array", items: { type: "string" }, uniqueItems: true },
    },
  };
  const fetch = vi.fn<typeof globalThis.fetch>(async (input, init) => {
    expect(await new Request(input, init).json()).toMatchObject({
      generationConfig: { thinkingConfig: { includeThoughts: true, thinkingLevel: "XHIGH" } },
      tools: [{ functionDeclarations: [{ name: "lookup", parametersJsonSchema: parameters }] }],
    });
    return new Response(
      JSON.stringify({
        candidates: [
          { index: 0, finishReason: "STOP", content: { role: "model", parts: [{ text: "ok" }] } },
        ],
      }),
      { headers: { "content-type": "application/json" } },
    );
  });
  const provider = new GeminiProvider({
    apiKey: "test-key",
    apiBase: "https://gemini.example",
    clientOptions: { httpOptions: { fetch } },
    maxRetries: 0,
  });
  await provider.completion({
    model: "gemini-helium",
    reasoningEffort: "max",
    messages: [{ role: "user", content: "hello" }],
    tools: [{ type: "function", function: { name: "lookup", parameters } }],
  });
  expect(fetch).toHaveBeenCalledTimes(1);
});
