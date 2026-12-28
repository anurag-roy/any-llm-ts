import { parseJsonObject, parseJsonObjectArray } from "../src/utils.js";
import type { JsonObject } from "../src/types.js";
import { isAsyncIterable, isObject, isString } from "../src/utils.js";
import {
  BedrockClient,
  CreateModelInvocationJobCommand,
  GetInferenceProfileCommand,
  GetModelInvocationJobCommand,
  ListFoundationModelsCommand,
  ListInferenceProfilesCommand,
  ListModelInvocationJobsCommand,
  StopModelInvocationJobCommand,
} from "@aws-sdk/client-bedrock";
import {
  BedrockRuntimeClient,
  ConverseCommand,
  ConverseStreamCommand,
  InvokeModelCommand,
} from "@aws-sdk/client-bedrock-runtime";
import { GetObjectCommand, S3Client } from "@aws-sdk/client-s3";
import { afterEach, describe, expect, it, vi } from "vitest";

import {
  AnyLLM,
  BatchNotCompleteError,
  BedrockProvider,
  ContentFilterFinishReasonError,
  InvalidRequestError,
  UnsupportedParameterError,
} from "../src/index.js";
import type {
  BedrockClientLike,
  BedrockControlClientLike,
  BedrockProviderClients,
  BedrockS3ClientLike,
  ChatCompletion,
  ChatCompletionChunk,
  ChatMessage,
  CompletionParams,
  FunctionTool,
} from "../src/index.js";

type BedrockTestCommand =
  | ConverseCommand
  | ConverseStreamCommand
  | CreateModelInvocationJobCommand
  | GetModelInvocationJobCommand
  | GetObjectCommand
  | InvokeModelCommand
  | ListFoundationModelsCommand
  | ListInferenceProfilesCommand
  | ListModelInvocationJobsCommand
  | StopModelInvocationJobCommand;

function provider(
  runtimeSend?: ReturnType<typeof vi.fn>,
  controlSend?: ReturnType<typeof vi.fn>,
  s3Send?: ReturnType<typeof vi.fn>,
): BedrockProvider {
  const resolvedRuntime = runtimeSend ?? vi.fn().mockResolvedValue({});
  const resolvedControl = controlSend ?? vi.fn().mockResolvedValue({});
  const resolvedS3 = s3Send ?? vi.fn().mockResolvedValue({});
  const clients: BedrockProviderClients = {
    // SAFETY: Each mock implements the AWS send surface exercised by this test suite.
    control: { send: resolvedControl as BedrockControlClientLike["send"] },
    // SAFETY: Each mock implements the AWS send surface exercised by this test suite.
    runtime: { send: resolvedRuntime as BedrockClientLike["send"] },
    // SAFETY: Each mock implements the AWS send surface exercised by this test suite.
    s3: { send: resolvedS3 as BedrockS3ClientLike["send"] },
  };
  return new BedrockProvider({}, clients);
}

function job(status = "Completed", overrides: JsonObject = {}) {
  return {
    errorRecordCount: 1,
    inputDataConfig: {
      s3InputDataConfig: { s3Uri: "s3://input-bucket/batch.jsonl" },
    },
    jobArn: "arn:aws:bedrock:us-east-1:123:model-invocation-job/job-1",
    jobName: "test-job",
    modelId: "anthropic.claude-test",
    outputDataConfig: {
      s3OutputDataConfig: { s3Uri: "s3://output-bucket/results/" },
    },
    status,
    submitTime: new Date("2026-01-01T00:00:00Z"),
    successRecordCount: 2,
    totalRecordCount: 3,
    ...overrides,
  };
}

function replayedSearch(repeat = false): ChatMessage[] {
  const turns: ChatMessage[] = [{ content: "find it", role: "user" }];
  for (let index = 0; index < (repeat ? 2 : 1); index += 1) {
    const callId = `call_${index}`;
    turns.push({
      content: null,
      role: "assistant",
      toolCalls: [
        {
          function: { arguments: "{}", name: "web_search" },
          id: callId,
          type: "function",
        },
      ],
    });
    turns.push({ content: "results", role: "tool", toolCallId: callId });
  }
  turns.push({ content: "Answer now.", role: "user" });
  return turns;
}

async function* events<Value>(...values: Value[]): AsyncIterable<Value> {
  yield* values;
}

afterEach(() => {
  delete process.env.AWS_BEARER_TOKEN_BEDROCK;
  delete process.env.AWS_ENDPOINT_URL_BEDROCK_RUNTIME;
});

describe("Bedrock provider", () => {
  it("builds Converse requests for system, images, reasoning, and tools", async () => {
    const send = vi.fn(async (command: BedrockTestCommand) => {
      expect(command).toBeInstanceOf(ConverseCommand);
      return {
        output: {
          message: {
            content: [
              {
                reasoningContent: {
                  reasoningText: { text: "I should call weather." },
                },
              },
              { text: "Checking" },
              {
                toolUse: {
                  input: { city: "Paris" },
                  name: "weather",
                  toolUseId: "call-2",
                },
              },
            ],
          },
        },
        stopReason: "tool_use",
        usage: {
          cacheReadInputTokens: 0,
          cacheWriteInputTokens: 1,
          inputTokens: 10,
          outputTokens: 5,
        },
      };
    });
    const bedrock = provider(send);

    // SAFETY: This test double implements the provider surface exercised by this test.
    const result = (await bedrock.completion({
      maxCompletionTokens: 1_000,
      messages: [
        { content: "Be concise.", role: "system" },
        { content: "Use tools.", role: "developer" },
        {
          content: [
            { text: "What is the weather?", type: "text" },
            {
              image_url: {
                detail: "high",
                url: "data:image/png;base64,aGVsbG8=",
              },
              type: "image_url",
            },
          ],
          role: "user",
        },
        {
          content: "Calling",
          role: "assistant",
          toolCalls: [
            {
              function: { arguments: '{"city":"London"}', name: "weather" },
              id: "call-1",
              type: "function",
            },
          ],
        },
        { content: '{"temperature":18}', role: "tool", toolCallId: "call-1" },
        { content: "Sunny", role: "tool", toolCallId: "call-2" },
      ],
      model: "anthropic.claude-test",
      providerOptions: { performanceConfig: { latency: "optimized" } },
      reasoningEffort: "high",
      stop: "END",
      temperature: 0,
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
      ],
      topP: 0.8,
    })) as ChatCompletion;

    // SAFETY: This test double implements the provider surface exercised by this test.
    const command = send.mock.calls[0]?.[0] as ConverseCommand;
    expect(command.input).toMatchObject({
      additionalModelRequestFields: {
        reasoning_config: { budget_tokens: 24576, type: "enabled" },
      },
      inferenceConfig: {
        maxTokens: 1000,
        stopSequences: ["END"],
        temperature: 0,
        topP: 0.8,
      },
      modelId: "anthropic.claude-test",
      performanceConfig: { latency: "optimized" },
      system: [{ text: "Be concise." }, { text: "Use tools." }],
      toolConfig: {
        tools: [{ toolSpec: { name: "weather" } }],
      },
    });
    const requestMessages = parseJsonObjectArray(command.input.messages);
    const firstContent = requestMessages[0]?.content;
    const image = Array.isArray(firstContent)
      ? parseJsonObject(firstContent[1] ?? {}).image
      : undefined;
    expect(image).toMatchObject({
      format: "png",
      source: { bytes: new Uint8Array(Buffer.from("hello")) },
    });
    expect(requestMessages[1]).toMatchObject({
      content: [
        { text: "Calling" },
        { toolUse: { input: { city: "London" }, toolUseId: "call-1" } },
      ],
      role: "assistant",
    });
    expect(requestMessages[2]).toMatchObject({
      content: [
        { toolResult: { content: [{ json: { temperature: 18 } }] } },
        { toolResult: { content: [{ text: "Sunny" }] } },
      ],
      role: "user",
    });
    expect(result).toMatchObject({
      choices: [
        {
          finishReason: "tool_calls",
          message: {
            content: "Checking",
            reasoning: "I should call weather.",
            toolCalls: [{ id: "call-2" }],
          },
        },
      ],
      model: "anthropic.claude-test",
      provider: "bedrock",
      usage: {
        completionTokens: 5,
        promptTokens: 11,
        promptTokensDetails: { cachedTokens: 0 },
        totalTokens: 16,
      },
    });
  });

  it("takes the completion id from the AWS request id", async () => {
    const send = vi.fn(async () => ({
      $metadata: { requestId: "req-1" },
      output: { message: { content: [{ text: "Hello!" }] } },
      stopReason: "end_turn",
    }));
    // SAFETY: The non-streaming request makes this completion result concrete in the test.
    const result = (await provider(send).completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "model",
    })) as ChatCompletion;

    expect(result.id).toBe("req-1");
    expect(result.created).toBeGreaterThan(0);
  });

  it("mints a chatcmpl id when Converse has no request id", async () => {
    const send = vi.fn(async () => ({
      output: { message: { content: [{ text: "Hello!" }] } },
      stopReason: "end_turn",
    }));
    const bedrock = provider(send);
    // SAFETY: The non-streaming request makes this completion result concrete in the test.
    const first = (await bedrock.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "model",
    })) as ChatCompletion;
    // SAFETY: The non-streaming request makes this completion result concrete in the test.
    const second = (await bedrock.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "model",
    })) as ChatCompletion;

    expect(first.id.startsWith("chatcmpl-")).toBe(true);
    expect(first.id).not.toBe(second.id);
  });

  it("sends required toolChoice as Converse any without reasoning", async () => {
    const send = vi.fn(async (_command: BedrockTestCommand) => ({
      output: { message: { content: [{ text: "ok" }] } },
      stopReason: "end_turn",
    }));
    const bedrock = provider(send);
    await bedrock.completion({
      messages: [{ content: "Hello", role: "user" }],
      model: "anthropic.claude-test",
      toolChoice: "required",
      tools: [
        {
          function: { name: "weather" },
          type: "function",
        },
      ],
    });
    // SAFETY: This test double implements the provider surface exercised by this test.
    const command = send.mock.calls[0]?.[0] as ConverseCommand;
    expect(command.input.toolConfig).toMatchObject({
      toolChoice: { any: {} },
      tools: [{ toolSpec: { name: "weather" } }],
    });
  });

  it("rejects forced toolChoice together with manual reasoningEffort", () => {
    const bedrock = provider();
    expect(() =>
      bedrock.completion({
        messages: [{ content: "Hello", role: "user" }],
        model: "anthropic.claude-test",
        reasoningEffort: "high",
        toolChoice: "required",
        tools: [{ function: { name: "weather" }, type: "function" }],
      }),
    ).toThrow(/toolChoice with reasoningEffort/u);
  });

  it.each([
    ['{"temp": 18}', { json: { temp: 18 } }],
    ["18 degrees", { text: "18 degrees" }],
    ['[{"name": "README.md"}]', { text: '[{"name": "README.md"}]' }],
    ['"done"', { text: '"done"' }],
    ["18", { text: "18" }],
    ["null", { text: "null" }],
  ] as const)(
    "sends string tool result %s as a json object or as text",
    async (content, expected) => {
      const send = vi.fn(async (_command: BedrockTestCommand) => ({
        output: { message: { content: [{ text: "ok" }] } },
        stopReason: "end_turn",
      }));
      const bedrock = provider(send);
      await bedrock.completion({
        messages: [
          { content: "plot it", role: "user" },
          {
            content: null,
            role: "assistant",
            toolCalls: [
              { function: { arguments: "{}", name: "plot" }, id: "t1", type: "function" },
            ],
          },
          { content, role: "tool", toolCallId: "t1" },
        ],
        model: "anthropic.claude-test",
      });
      // SAFETY: This test double implements the provider surface exercised by this test.
      const command = send.mock.calls[0]?.[0] as ConverseCommand;
      expect(parseJsonObjectArray(command.input.messages)[2]).toMatchObject({
        content: [{ toolResult: { content: [expected], toolUseId: "t1" } }],
        role: "user",
      });
    },
  );

  it("sends tool-result content parts as Converse toolResult blocks", async () => {
    const send = vi.fn(async (_command: BedrockTestCommand) => ({
      output: { message: { content: [{ text: "ok" }] } },
      stopReason: "end_turn",
    }));
    const bedrock = provider(send);
    const png = `data:image/png;base64,${Buffer.from("chart bytes").toString("base64")}`;
    await bedrock.completion({
      messages: [
        { content: "plot it", role: "user" },
        {
          content: null,
          role: "assistant",
          toolCalls: [{ function: { arguments: "{}", name: "plot" }, id: "t1", type: "function" }],
        },
        {
          content: [
            { text: "done", type: "text" },
            { image_url: { url: png }, type: "image_url" },
          ],
          role: "tool",
          toolCallId: "t1",
        },
      ],
      model: "anthropic.claude-test",
    });
    // SAFETY: This test double implements the provider surface exercised by this test.
    const command = send.mock.calls[0]?.[0] as ConverseCommand;
    expect(parseJsonObjectArray(command.input.messages)[2]).toMatchObject({
      content: [
        {
          toolResult: {
            content: [
              { text: "done" },
              {
                image: {
                  format: "png",
                  source: { bytes: new Uint8Array(Buffer.from("chart bytes")) },
                },
              },
            ],
            toolUseId: "t1",
          },
        },
      ],
      role: "user",
    });
  });

  it("omits empty stop sequences and preserves system text parts", async () => {
    const send = vi.fn(async (_command: BedrockTestCommand) => ({
      output: { message: { content: [{ text: "ok" }] } },
      stopReason: "end_turn",
    }));
    const bedrock = provider(send);
    await bedrock.completion({
      messages: [
        { content: [{ text: "Be terse.", type: "text" }], role: "system" },
        { content: "Hello", role: "user" },
      ],
      model: "anthropic.claude-test",
      stop: [],
    });
    // SAFETY: This test double implements the provider surface exercised by this test.
    const command = send.mock.calls[0]?.[0] as ConverseCommand;
    expect(command.input.system).toEqual([{ text: "Be terse." }]);
    expect(command.input.inferenceConfig?.stopSequences).toBeUndefined();
  });

  it("withholds tools when toolChoice is none unless history must replay them", async () => {
    const send = vi.fn(async (_command: BedrockTestCommand) => ({
      output: { message: { content: [{ text: "ok" }] } },
      stopReason: "end_turn",
    }));
    const bedrock = provider(send);
    const tools = [{ function: { name: "lookup" }, type: "function" as const }];
    await bedrock.completion({
      messages: [{ content: "Look up the answer", role: "user" }],
      model: "anthropic.claude-test",
      toolChoice: "none",
      tools,
    });
    const withheld = send.mock.calls[0]?.[0];
    if (!(withheld instanceof ConverseCommand)) {
      throw new Error("expected a ConverseCommand");
    }
    expect(withheld.input.toolConfig).toBeUndefined();

    await bedrock.completion({
      messages: [
        { content: "Look up the answer", role: "user" },
        {
          content: null,
          role: "assistant",
          toolCalls: [
            { function: { arguments: "{}", name: "lookup" }, id: "t1", type: "function" },
          ],
        },
        { content: "The answer", role: "tool", toolCallId: "t1" },
      ],
      model: "anthropic.claude-test",
      toolChoice: "none",
      tools,
    });
    const replayed = send.mock.calls[1]?.[0];
    if (!(replayed instanceof ConverseCommand)) {
      throw new Error("expected a ConverseCommand");
    }
    expect(replayed.input.toolConfig).toMatchObject({
      tools: [{ toolSpec: { name: "lookup" } }],
    });
    expect(
      replayed.input.toolConfig === undefined ? undefined : replayed.input.toolConfig.toolChoice,
    ).toBeUndefined();
  });

  it("keeps assistant text when a non-streaming turn also calls a tool", async () => {
    const send = vi.fn(async () => ({
      output: {
        message: {
          content: [
            { text: "I will look up the weather in Paris." },
            {
              toolUse: {
                input: { location: "Paris" },
                name: "get_weather",
                toolUseId: "tool-123",
              },
            },
          ],
        },
      },
      stopReason: "tool_use",
    }));
    const bedrock = provider(send);
    // SAFETY: The non-streaming request makes this completion result concrete in the test.
    const result = (await bedrock.completion({
      messages: [{ content: "Weather?", role: "user" }],
      model: "anthropic.claude-test",
    })) as ChatCompletion;
    expect(result.choices[0]?.message.content).toBe("I will look up the weather in Paris.");
    expect(result.choices[0]?.message.toolCalls).toMatchObject([
      { function: { name: "get_weather" }, id: "tool-123" },
    ]);
    expect(result.choices[0]?.finishReason).toBe("tool_calls");
  });

  it("declares replayed tools when a request passes none", async () => {
    const send = vi.fn().mockResolvedValue({
      output: { message: { content: [{ text: "Here it is." }] } },
      stopReason: "end_turn",
    });
    await provider(send).completion({
      messages: replayedSearch(true),
      model: "nvidia.nemotron-super-3-120b",
    });
    // SAFETY: This test double implements the provider surface exercised by this test.
    const command = send.mock.calls[0]?.[0] as ConverseCommand;
    expect(command.input.toolConfig).toEqual({
      tools: [
        {
          toolSpec: {
            description: " ",
            inputSchema: { json: { properties: {}, type: "object" } },
            name: "web_search",
          },
        },
      ],
    });
  });

  it("keeps the passed tools over replayed ones", async () => {
    const send = vi.fn().mockResolvedValue({
      output: { message: { content: [{ text: "Sunny." }] } },
      stopReason: "end_turn",
    });
    await provider(send).completion({
      messages: replayedSearch(),
      model: "nvidia.nemotron-super-3-120b",
      tools: [
        {
          function: { name: "get_weather" },
          type: "function",
        },
      ],
    });
    // SAFETY: This test double implements the provider surface exercised by this test.
    const command = send.mock.calls[0]?.[0] as ConverseCommand;
    expect(command.input.toolConfig).toMatchObject({
      tools: [{ toolSpec: { name: "get_weather" } }],
    });
    expect(command.input.toolConfig?.tools).toHaveLength(1);
  });

  it("sends no toolConfig without tools or tool calls", async () => {
    const send = vi.fn().mockResolvedValue({
      output: { message: { content: [{ text: "hi" }] } },
      stopReason: "end_turn",
    });
    await provider(send).completion({
      messages: [{ content: "hi", role: "user" }],
      model: "nvidia.nemotron-super-3-120b",
    });
    // SAFETY: This test double implements the provider surface exercised by this test.
    const command = send.mock.calls[0]?.[0] as ConverseCommand;
    expect(command.input.toolConfig).toBeUndefined();
  });

  it("joins every text block before a tool call", async () => {
    const send = vi.fn(async () => ({
      output: {
        message: {
          content: [
            { text: "Let me check. " },
            { text: "Paris first." },
            {
              toolUse: {
                input: { location: "Paris" },
                name: "get_weather",
                toolUseId: "tool-456",
              },
            },
          ],
        },
      },
      stopReason: "tool_use",
    }));
    const bedrock = provider(send);
    // SAFETY: The non-streaming request makes this completion result concrete in the test.
    const result = (await bedrock.completion({
      messages: [{ content: "Weather?", role: "user" }],
      model: "anthropic.claude-test",
    })) as ChatCompletion;
    expect(result.choices[0]?.message.content).toBe("Let me check. Paris first.");
  });

  it("reports no content for a tool call that carried no text", async () => {
    const send = vi.fn(async () => ({
      output: {
        message: {
          content: [
            {
              toolUse: {
                input: { location: "Paris" },
                name: "get_weather",
                toolUseId: "tool-789",
              },
            },
          ],
        },
      },
      stopReason: "tool_use",
    }));
    const bedrock = provider(send);
    // SAFETY: The non-streaming request makes this completion result concrete in the test.
    const result = (await bedrock.completion({
      messages: [{ content: "Weather?", role: "user" }],
      model: "anthropic.claude-test",
    })) as ChatCompletion;
    expect(result.choices[0]?.message.content).toBeNull();
    expect(result.choices[0]?.message.toolCalls).not.toBeUndefined();
  });

  it("merges a user turn that follows a tool-result flush", async () => {
    const send = vi.fn(async (command: BedrockTestCommand) => {
      expect(command).toBeInstanceOf(ConverseCommand);
      return {
        output: { message: { content: [{ text: "ok" }] } },
        stopReason: "end_turn",
        usage: { inputTokens: 1, outputTokens: 1 },
      };
    });
    const bedrock = provider(send);
    await bedrock.completion({
      messages: [
        { content: "screenshot", role: "user" },
        {
          content: null,
          role: "assistant",
          toolCalls: [
            {
              function: { arguments: "{}", name: "shot" },
              id: "t1",
              type: "function",
            },
          ],
        },
        { content: "here", role: "tool", toolCallId: "t1" },
        { content: [{ text: "what is in it", type: "text" }], role: "user" },
      ],
      model: "amazon.nova-lite-v1:0",
    });
    // SAFETY: This test double implements the provider surface exercised by this test.
    const command = send.mock.calls[0]?.[0] as ConverseCommand;
    const requestMessages = parseJsonObjectArray(command.input.messages);
    expect(requestMessages.map((message) => message.role)).toEqual(["user", "assistant", "user"]);
    expect(requestMessages[2]?.content).toEqual([
      { toolResult: { content: [{ text: "here" }], toolUseId: "t1" } },
      { text: "what is in it" },
    ]);
  });

  it.each([
    "anthropic.claude-3-haiku-20240307-v1:0",
    "us.anthropic.claude-haiku-4-5-20251001-v1:0",
    "eu.anthropic.claude-haiku-4-5-20251001-v1:0",
  ])("emulates structured output for Claude model %s", async (model) => {
    const send = vi.fn(async (command: BedrockTestCommand) => {
      expect(command).toBeInstanceOf(ConverseCommand);
      return {
        output: {
          message: {
            content: [
              {
                reasoningContent: {
                  reasoningText: { text: "The capital of France is Paris." },
                },
              },
              {
                toolUse: {
                  input: { name: "Paris" },
                  name: "any_llm_structured_output",
                  toolUseId: "structured-1",
                },
              },
            ],
          },
        },
        stopReason: "tool_use",
        usage: {
          cacheReadInputTokens: 80,
          inputTokens: 100,
          outputTokens: 50,
        },
      };
    });
    const format = {
      jsonSchema: {
        properties: { name: { type: "string" } },
        required: ["name"],
        type: "object",
      },
      name: "city",
      parse<Value>(value: Value) {
        const name = isObject(value) ? parseJsonObject(value).name : undefined;
        if (!isString(name)) {
          throw new TypeError("Expected a city object.");
        }
        return { name };
      },
    };
    const result = await AnyLLM.fromProvider(provider(send)).completion({
      messages: [{ content: "What is the capital of France?", role: "user" }],
      model,
      reasoningEffort: "none",
      responseFormat: format,
      tools: [
        {
          function: {
            name: "weather",
            parameters: {
              properties: { city: { type: "string" } },
              type: "object",
            },
          },
          type: "function",
        },
      ],
    });

    // SAFETY: This test double implements the provider surface exercised by this test.
    const command = send.mock.calls[0]?.[0] as ConverseCommand;
    expect(command.input.toolConfig).toMatchObject({
      toolChoice: { tool: { name: "any_llm_structured_output" } },
      tools: [
        { toolSpec: { name: "weather" } },
        {
          toolSpec: {
            description: "Provide the response matching the required schema.",
            inputSchema: { json: format.jsonSchema },
            name: "any_llm_structured_output",
          },
        },
      ],
    });
    expect(result).toMatchObject({
      choices: [
        {
          finishReason: "stop",
          message: {
            content: '{"name":"Paris"}',
            parsed: { name: "Paris" },
            reasoning: "The capital of France is Paris.",
          },
        },
      ],
      usage: {
        completionTokens: 50,
        promptTokens: 180,
        promptTokensDetails: { cachedTokens: 80 },
        totalTokens: 230,
      },
    });
    expect(result.choices[0]?.message).not.toHaveProperty("toolCalls");
  });

  it("validates provider-specific request constraints", async () => {
    const bedrock = provider();
    expect(() =>
      bedrock.completion({
        messages: [{ content: "Hi", role: "user" }],
        model: "model",
        responseFormat: { type: "json_object" },
      }),
    ).toThrow(UnsupportedParameterError);
    expect(() =>
      bedrock.completion({
        messages: [{ content: "Hi", role: "user" }],
        model: "anthropic.claude-test",
        responseFormat: { type: "json_object" },
      }),
    ).toThrow(/json_schema/u);
    expect(() =>
      bedrock.completion({
        messages: [{ content: "Hi", role: "user" }],
        model: "anthropic.claude-test",
        responseFormat: { type: "json_schema" },
      }),
    ).toThrow(/json_schema\.schema/u);
    expect(() =>
      bedrock.completion({
        messages: [{ content: "Hi", role: "user" }],
        model: "anthropic.claude-test",
        responseFormat: {
          json_schema: { schema: { type: "object" } },
          type: "unsupported",
        },
      }),
    ).toThrow(/Unsupported Bedrock responseFormat type/u);
    expect(() =>
      bedrock.completion({
        messages: [{ content: "Hi", role: "user" }],
        model: "anthropic.claude-test",
        responseFormat: {
          json_schema: { schema: { type: "object" } },
          type: "json_schema",
        },
        stream: true,
      }),
    ).toThrow(/stream/u);
    expect(() =>
      bedrock.completion({
        messages: [{ content: "Hi", role: "user" }],
        model: "anthropic.claude-test",
        reasoningEffort: "high",
        responseFormat: {
          json_schema: { schema: { type: "object" } },
          type: "json_schema",
        },
      }),
    ).toThrow(/reasoningEffort/u);
    expect(() =>
      bedrock.completion({
        messages: [{ content: "Hi", role: "user" }],
        model: "anthropic.claude-test",
        tools: [
          {
            function: { name: "any_llm_structured_output" },
            type: "function",
          },
        ],
      }),
    ).toThrow(InvalidRequestError);
    expect(() =>
      bedrock.completion({
        messages: [
          {
            content: [{ image_url: "https://example.com/image.png", type: "image_url" }],
            role: "user",
          },
        ],
        model: "model",
      }),
    ).toThrow(InvalidRequestError);
    for (const model of ["xai.grok-4-fast", "deepseek.v3-v1:0"]) {
      expect(() =>
        bedrock.completion({
          messages: [{ content: "hi", role: "user" }],
          model,
          reasoningEffort: "low",
        }),
      ).toThrow(/reasoningEffort/u);
    }
    await expect(bedrock.completion({ messages: [], model: "model" })).rejects.toThrow(
      /cannot be empty/u,
    );
  });

  it.each(["xai.grok-4-fast", "deepseek.v3-v1:0"])(
    "refuses Claude reasoning_config for non-Claude model %s",
    (model) => {
      expect(() =>
        provider().completion({
          messages: [{ content: "hi", role: "user" }],
          model,
          reasoningEffort: "low",
        }),
      ).toThrow(/reasoningEffort/u);
    },
  );

  it.each([
    "openai.gpt-oss-20b-1:0",
    "us.openai.gpt-oss-120b-1:0",
    "openai.gpt-oss-safeguard-120b",
  ])("sends reasoning_effort for gpt-oss model %s", async (model) => {
    const send = vi.fn().mockResolvedValue({
      output: { message: { content: [{ text: "ok" }], role: "assistant" } },
      stopReason: "end_turn",
    });
    await provider(send).completion({
      messages: [{ content: "hi", role: "user" }],
      model,
      reasoningEffort: "low",
    });
    // SAFETY: This test double implements the provider surface exercised by this test.
    const command = send.mock.calls[0]?.[0] as ConverseCommand;
    expect(command.input.additionalModelRequestFields).toEqual({ reasoning_effort: "low" });
  });

  it.each(["minimal", "xhigh"] as const)(
    "refuses gpt-oss reasoningEffort %s that has no Bedrock level",
    (effort) => {
      expect(() =>
        provider().completion({
          messages: [{ content: "hi", role: "user" }],
          model: "openai.gpt-oss-20b-1:0",
          reasoningEffort: effort,
        }),
      ).toThrow(`reasoning_effort '${effort}'`);
    },
  );

  it("keeps a forced tool with gpt-oss reasoningEffort", async () => {
    const send = vi.fn().mockResolvedValue({
      output: { message: { content: [{ text: "ok" }], role: "assistant" } },
      stopReason: "end_turn",
    });
    await provider(send).completion({
      messages: [{ content: "hi", role: "user" }],
      model: "openai.gpt-oss-20b-1:0",
      reasoningEffort: "low",
      toolChoice: "required",
      tools: [
        { function: { name: "get_weather", parameters: { type: "object" } }, type: "function" },
      ],
    });
    // SAFETY: This test double implements the provider surface exercised by this test.
    const command = send.mock.calls[0]?.[0] as ConverseCommand;
    expect(command.input.toolConfig).toMatchObject({ toolChoice: { any: {} } });
    expect(command.input.additionalModelRequestFields).toEqual({ reasoning_effort: "low" });
  });

  it("refuses responseFormat for gpt-oss", () => {
    expect(() =>
      provider().completion({
        messages: [{ content: "hi", role: "user" }],
        model: "openai.gpt-oss-20b-1:0",
        responseFormat: { json_schema: { schema: { type: "object" } }, type: "json_schema" },
      }),
    ).toThrow(/responseFormat/u);
  });

  it.each([
    "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/a1b2c3d4e5f6",
    "arn:aws:bedrock:us-east-1:123456789012:provisioned-model/a1b2c3d4e5f6",
    "arn:aws:bedrock:us-east-1:123456789012:imported-model/a1b2c3d4e5f6",
  ])("keeps Claude reasoning_config for opaque ARN %s", async (model) => {
    const send = vi.fn().mockResolvedValue({
      output: { message: { content: [{ text: "ok" }], role: "assistant" } },
      stopReason: "end_turn",
    });
    const controlSend = vi.fn().mockResolvedValue({
      models: [{ modelArn: "arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-lite-v1:0" }],
    });
    await provider(send, controlSend).completion({
      messages: [{ content: "hi", role: "user" }],
      model,
      reasoningEffort: "low",
    });
    // SAFETY: This test double implements the provider surface exercised by this test.
    const command = send.mock.calls[0]?.[0] as ConverseCommand;
    expect(command.input.additionalModelRequestFields).toEqual({
      reasoning_config: { budget_tokens: 2_048, type: "enabled" },
    });
  });

  it.each(["none", "auto"] as const)(
    "sends no reasoning_config to a non-Claude model when reasoningEffort is %s",
    async (reasoningEffort) => {
      const send = vi.fn().mockResolvedValue({
        output: { message: { content: [{ text: "ok" }], role: "assistant" } },
        stopReason: "end_turn",
      });
      await provider(send).completion({
        messages: [{ content: "hi", role: "user" }],
        model: "xai.grok-4-fast",
        reasoningEffort,
      });
      // SAFETY: This test double implements the provider surface exercised by this test.
      const command = send.mock.calls[0]?.[0] as ConverseCommand;
      expect(command.input.additionalModelRequestFields).toBeUndefined();
    },
  );

  it("sends no reasoning_config to a non-Claude model when reasoningEffort is omitted", async () => {
    const send = vi.fn().mockResolvedValue({
      output: { message: { content: [{ text: "ok" }], role: "assistant" } },
      stopReason: "end_turn",
    });
    await provider(send).completion({
      messages: [{ content: "hi", role: "user" }],
      model: "xai.grok-4-fast",
    });
    // SAFETY: This test double implements the provider surface exercised by this test.
    const command = send.mock.calls[0]?.[0] as ConverseCommand;
    expect(command.input.additionalModelRequestFields).toBeUndefined();
  });

  it("normalizes Converse streaming events with stable tool indices", async () => {
    const send = vi.fn(async (command: BedrockTestCommand) => {
      expect(command).toBeInstanceOf(ConverseStreamCommand);
      return {
        stream: events(
          { messageStart: { role: "assistant" } },
          {
            contentBlockStart: {
              contentBlockIndex: 0,
              start: { reasoningContent: {} },
            },
          },
          {
            contentBlockDelta: {
              contentBlockIndex: 0,
              delta: { reasoningContent: { text: "think" } },
            },
          },
          {
            contentBlockStart: {
              contentBlockIndex: 3,
              start: { toolUse: { name: "weather", toolUseId: "call-1" } },
            },
          },
          {
            contentBlockDelta: {
              contentBlockIndex: 3,
              delta: { toolUse: { input: '{"city":' } },
            },
          },
          {
            contentBlockDelta: {
              contentBlockIndex: 4,
              delta: { text: "hello" },
            },
          },
          { messageStop: { stopReason: "tool_use" } },
          {
            metadata: {
              usage: {
                cacheReadInputTokens: 1,
                inputTokens: 2,
                outputTokens: 3,
              },
            },
          },
          { contentBlockStop: { contentBlockIndex: 4 } },
        ),
      };
    });
    const bedrock = provider(send);
    const result = await bedrock.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "model",
      stream: true,
    });
    const chunks: ChatCompletionChunk[] = [];
    // SAFETY: This test double implements the provider surface exercised by this test.
    for await (const chunk of result as AsyncIterable<ChatCompletionChunk>) chunks.push(chunk);

    expect(chunks).toHaveLength(8);
    expect(chunks[2]?.choices[0]?.delta).toMatchObject({ reasoning: "think" });
    expect(chunks[3]?.choices[0]?.delta.toolCalls).toMatchObject([{ id: "call-1", index: 0 }]);
    expect(chunks[4]?.choices[0]?.delta.toolCalls).toMatchObject([
      { function: { arguments: '{"city":' }, index: 0 },
    ]);
    expect(chunks[6]?.choices[0]?.finishReason).toBe("tool_calls");
    expect(chunks[6]?.usage).toBeUndefined();
    expect(chunks[7]?.choices).toEqual([]);
    expect(chunks[7]?.usage).toMatchObject({ promptTokens: 3, totalTokens: 6 });
  });

  it("shares the AWS request id and a creation time across Converse stream chunks", async () => {
    const send = vi.fn(async () => ({
      $metadata: { requestId: "req-1" },
      stream: events(
        { messageStart: { role: "assistant" } },
        { contentBlockDelta: { contentBlockIndex: 0, delta: { text: "hi" } } },
        { messageStop: { stopReason: "end_turn" } },
        {
          metadata: {
            metrics: {},
            usage: { inputTokens: 1, outputTokens: 1, totalTokens: 2 },
          },
        },
      ),
    }));
    const result = await provider(send).completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "model",
      stream: true,
    });
    const chunks: ChatCompletionChunk[] = [];
    // SAFETY: This test double implements the provider surface exercised by this test.
    for await (const chunk of result as AsyncIterable<ChatCompletionChunk>) chunks.push(chunk);

    expect(new Set(chunks.map((chunk) => chunk.id))).toEqual(new Set(["req-1"]));
    expect(new Set(chunks.map((chunk) => chunk.created)).size).toBe(1);
    expect(chunks[0]?.created).toBeGreaterThan(0);
  });

  it("rejects incomplete Converse stream rather than reporting success", async () => {
    const send = vi
      .fn()
      .mockResolvedValue({ stream: events({ contentBlockDelta: { delta: { text: "partial" } } }) });
    const stream = await provider(send).completion({
      messages: [{ role: "user", content: "Hi" }],
      model: "model",
      stream: true,
    });
    if (!(Symbol.asyncIterator in stream)) throw new TypeError("expected stream");
    await expect(async () => {
      for await (const chunk of stream) expect(chunk.choices[0]?.delta.content).toBe("partial");
    }).rejects.toThrow(/finish_reason/u);
  });

  it("reports streamed usage on a chunk with no choices", async () => {
    const send = vi.fn(async () => ({
      stream: events(
        { contentBlockDelta: { delta: { text: "hi" } } },
        { messageStop: { stopReason: "max_tokens" } },
        { metadata: { metrics: {}, usage: { inputTokens: 18, outputTokens: 5, totalTokens: 23 } } },
      ),
    }));
    const result = await provider(send).completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "model",
      stream: true,
    });
    const chunks: ChatCompletionChunk[] = [];
    // SAFETY: This test double implements the provider surface exercised by this test.
    for await (const chunk of result as AsyncIterable<ChatCompletionChunk>) chunks.push(chunk);

    const finish = chunks.at(-2);
    const usage = chunks.at(-1);
    expect(finish?.choices[0]?.finishReason).toBe("length");
    expect(finish?.usage).toBeUndefined();
    expect(usage?.choices).toEqual([]);
    expect(usage?.usage).toEqual({
      completionTokens: 5,
      promptTokens: 18,
      totalTokens: 23,
    });
  });

  const bedrockStopReasons = {
    content_filtered: "content_filter",
    end_turn: "stop",
    guardrail_intervened: "content_filter",
    malformed_model_output: "stop",
    malformed_tool_use: "stop",
    max_tokens: "length",
    model_context_window_exceeded: "length",
    stop_sequence: "stop",
    tool_use: "tool_calls",
  } as const;

  it.each(Object.entries(bedrockStopReasons))(
    "maps Converse stopReason %s to finishReason %s",
    async (stopReason, finishReason) => {
      const send = vi.fn(async () => ({
        output: { message: { content: [{ text: "Hello!" }] } },
        stopReason,
      }));
      // SAFETY: The non-streaming request makes this completion result concrete in the test.
      const result = (await provider(send).completion({
        messages: [{ content: "Hi", role: "user" }],
        model: "model",
      })) as ChatCompletion;
      expect(result.choices[0]?.finishReason).toBe(finishReason);
    },
  );

  it.each(Object.entries(bedrockStopReasons))(
    "maps streaming Converse stopReason %s to finishReason %s",
    async (stopReason, finishReason) => {
      const send = vi.fn(async (command: BedrockTestCommand) => {
        expect(command).toBeInstanceOf(ConverseStreamCommand);
        return { stream: events({ messageStop: { stopReason } }) };
      });
      const result = await provider(send).completion({
        messages: [{ content: "Hi", role: "user" }],
        model: "model",
        stream: true,
      });
      const chunks: ChatCompletionChunk[] = [];
      // SAFETY: This test double implements the provider surface exercised by this test.
      for await (const chunk of result as AsyncIterable<ChatCompletionChunk>) chunks.push(chunk);
      expect(chunks[0]?.choices[0]?.finishReason).toBe(finishReason);
    },
  );

  it("finishes as stop when Converse omits stopReason", async () => {
    const send = vi.fn(async () => ({
      output: { message: { content: [{ text: "Hello!" }] } },
    }));
    // SAFETY: The non-streaming request makes this completion result concrete in the test.
    const result = (await provider(send).completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "model",
    })) as ChatCompletion;
    expect(result.choices[0]?.finishReason).toBe("stop");
  });

  it("raises ContentFilterFinishReasonError when a guardrail blocks structured output", async () => {
    const send = vi.fn(async () => ({
      output: { message: { content: [{ text: "Sorry, I cannot answer that." }] } },
      stopReason: "guardrail_intervened",
    }));
    await expect(
      AnyLLM.fromProvider(provider(send)).completion({
        messages: [{ content: "Hello", role: "user" }],
        model: "us.anthropic.claude-sonnet-4-20250514-v1:0",
        responseFormat: {
          jsonSchema: {
            properties: { name: { type: "string" } },
            required: ["name"],
            type: "object",
          },
          name: "city",
          parse() {
            return { name: "Paris" };
          },
        },
      }),
    ).rejects.toBeInstanceOf(ContentFilterFinishReasonError);
  });

  it("invokes embedding models once per input", async () => {
    let invocation = 0;
    const send = vi.fn(async (command: BedrockTestCommand) => {
      expect(command).toBeInstanceOf(InvokeModelCommand);
      invocation += 1;
      return {
        body: new TextEncoder().encode(
          JSON.stringify({
            embedding: [invocation, invocation + 0.5],
            inputTextTokenCount: invocation + 1,
          }),
        ),
      };
    });
    const bedrock = provider(send);

    await expect(
      bedrock.embedding({
        dimensions: 256,
        input: ["one", "two"],
        model: "amazon.titan-embed-text-v2:0",
        providerOptions: { normalize: true },
      }),
    ).resolves.toMatchObject({
      data: [
        { embedding: [1, 1.5], index: 0 },
        { embedding: [2, 2.5], index: 1 },
      ],
      provider: "bedrock",
      usage: { promptTokens: 5, totalTokens: 5 },
    });
    // SAFETY: This test double implements the provider surface exercised by this test.
    const first = send.mock.calls[0]?.[0] as InvokeModelCommand;
    const body = first.input.body;
    expect(isString(body)).toBe(true);
    if (!isString(body)) throw new TypeError("Expected a JSON body.");
    expect(JSON.parse(body)).toEqual({
      dimensions: 256,
      inputText: "one",
      normalize: true,
    });
    await expect(bedrock.embedding({ input: [1], model: "model" })).rejects.toThrow(
      /string or an array of strings/u,
    );
    const encoded = await bedrock.embedding({
      encodingFormat: "base64",
      input: "one",
      model: "model",
      providerOptions: { encoding_format: "base64" },
    });
    expect(encoded.data[0]?.embedding).toBe("AABAQAAAYEA=");
    const command = send.mock.calls[2]?.[0];
    if (!(command instanceof InvokeModelCommand) || !isString(command.input.body))
      throw new TypeError("expected embedding request");
    expect(JSON.parse(command.input.body)).not.toHaveProperty("encoding_format");
  });

  it("lists only on-demand foundation models and system inference profiles", async () => {
    const send = vi.fn(async (command: BedrockTestCommand) => {
      if (command instanceof ListFoundationModelsCommand) {
        expect(command.input).toEqual({ byOutputModality: "TEXT" });
        return {
          modelSummaries: [
            {
              inferenceTypesSupported: ["ON_DEMAND"],
              modelId: "anthropic.claude-test",
              modelName: "Claude",
            },
            {
              inferenceTypesSupported: ["INFERENCE_PROFILE"],
              modelId: "moonshotai.kimi-k3",
            },
            { modelId: "missing-types" },
            { modelName: "missing-id" },
          ],
        };
      }
      if (command instanceof ListInferenceProfilesCommand) {
        expect(command.input).toEqual({ typeEquals: "SYSTEM_DEFINED" });
        return {
          inferenceProfileSummaries: [
            { inferenceProfileId: "us.anthropic.claude-test" },
            { inferenceProfileId: "global.moonshotai.kimi-k3" },
          ],
        };
      }
      throw new Error("Unexpected command");
    });
    await expect(
      provider(undefined, send).listModels({ byOutputModality: "TEXT" }),
    ).resolves.toMatchObject([
      { created: 0, id: "anthropic.claude-test", ownedBy: "aws" },
      { created: 0, id: "us.anthropic.claude-test", ownedBy: "aws" },
      { created: 0, id: "global.moonshotai.kimi-k3", ownedBy: "aws" },
    ]);
  });

  it("paginates inference profiles and falls back when listing them is denied", async () => {
    const send = vi.fn(async (command: BedrockTestCommand) => {
      if (command instanceof ListFoundationModelsCommand) {
        return {
          modelSummaries: [
            { inferenceTypesSupported: ["ON_DEMAND"], modelId: "amazon.titan-text" },
          ],
        };
      }
      if (command instanceof ListInferenceProfilesCommand) {
        if (command.input.nextToken === undefined) {
          return {
            inferenceProfileSummaries: [{ inferenceProfileId: "us.amazon.titan-text" }],
            nextToken: "page-2",
          };
        }
        return {
          inferenceProfileSummaries: [{ inferenceProfileId: "global.amazon.titan-text" }],
        };
      }
      throw new Error("Unexpected command");
    });
    await expect(provider(undefined, send).listModels()).resolves.toMatchObject([
      { id: "amazon.titan-text" },
      { id: "us.amazon.titan-text" },
      { id: "global.amazon.titan-text" },
    ]);

    const denied = vi.fn(async (command: BedrockTestCommand) => {
      if (command instanceof ListFoundationModelsCommand) {
        return {
          modelSummaries: [
            { inferenceTypesSupported: ["ON_DEMAND"], modelId: "amazon.titan-text" },
          ],
        };
      }
      throw Object.assign(new Error("not allowed"), { name: "AccessDeniedException" });
    });
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    await expect(provider(undefined, denied).listModels()).resolves.toMatchObject([
      { id: "amazon.titan-text" },
    ]);
    expect(warn).toHaveBeenCalledWith(expect.stringContaining("bedrock:ListInferenceProfiles"));
    warn.mockRestore();

    const failed = vi.fn(async (command: BedrockTestCommand) => {
      if (command instanceof ListFoundationModelsCommand) {
        return { modelSummaries: [] };
      }
      throw Object.assign(new Error("throttled"), { name: "ThrottlingException" });
    });
    await expect(
      new BedrockProvider(
        { unifiedExceptions: false },
        {
          // SAFETY: Each mock implements the AWS send surface exercised by this test suite.
          control: { send: failed as BedrockControlClientLike["send"] },
        },
      ).listModels(),
    ).rejects.toMatchObject({ name: "ThrottlingException" });
  });

  it("keeps an inference profile only when every routed model matches the filter", async () => {
    const send = vi.fn(async (command: BedrockTestCommand) => {
      if (command instanceof ListFoundationModelsCommand) {
        return {
          modelSummaries: [
            { inferenceTypesSupported: ["ON_DEMAND"], modelId: "anthropic.claude-test" },
          ],
        };
      }
      if (command instanceof ListInferenceProfilesCommand) {
        return {
          inferenceProfileSummaries: [
            {
              inferenceProfileId: "us.anthropic.claude-test",
              models: [
                {
                  modelArn: "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-test",
                },
              ],
            },
            {
              inferenceProfileId: "us.mixed",
              models: [
                {
                  modelArn: "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-test",
                },
                {
                  modelArn: "arn:aws:bedrock:us-east-1::foundation-model/amazon.titan-text",
                },
              ],
            },
          ],
        };
      }
      throw new Error("Unexpected command");
    });
    await expect(
      provider(undefined, send).listModels({ byProvider: "anthropic" }),
    ).resolves.toMatchObject([{ id: "anthropic.claude-test" }, { id: "us.anthropic.claude-test" }]);
  });

  it("creates, retrieves, cancels, and lists batch jobs", async () => {
    const send = vi.fn(async (command: BedrockTestCommand) => {
      if (command instanceof CreateModelInvocationJobCommand) {
        return { jobArn: job().jobArn };
      }
      if (command instanceof GetModelInvocationJobCommand) return job("Submitted");
      if (command instanceof StopModelInvocationJobCommand) return {};
      if (command instanceof ListModelInvocationJobsCommand) {
        return {
          invocationJobSummaries: [job("Completed"), job("InProgress", { jobArn: "arn:job-2" })],
        };
      }
      throw new Error("Unexpected command");
    });
    const bedrock = provider(undefined, send);

    await expect(
      bedrock.createBatch({
        endpoint: "/v1/chat/completions",
        inputFilePath: "s3://input-bucket/batch.jsonl",
        metadata: { env: "test" },
        providerOptions: {
          jobName: "my-job",
          modelId: "anthropic.claude-test",
          outputS3Uri: "s3://output-bucket/results/",
          roleArn: "arn:aws:iam::123:role/BedrockBatch",
        },
      }),
    ).resolves.toMatchObject({
      createdAt: 1_767_225_600,
      id: job().jobArn,
      inputFileId: "s3://input-bucket/batch.jsonl",
      metadata: { jobName: "test-job" },
      outputFileId: "s3://output-bucket/results/",
      provider: "bedrock",
      requestCounts: { completed: 2, failed: 1, total: 3 },
      status: "validating",
    });
    // SAFETY: This test double implements the provider surface exercised by this test.
    const create = send.mock.calls.find(
      ([command]) => command instanceof CreateModelInvocationJobCommand,
    )?.[0] as CreateModelInvocationJobCommand;
    expect(create.input).toMatchObject({
      jobName: "my-job",
      modelInvocationType: "Converse",
      roleArn: "arn:aws:iam::123:role/BedrockBatch",
      tags: [{ key: "env", value: "test" }],
    });

    await expect(provider(undefined, send).retrieveBatch("arn:job")).resolves.toMatchObject({
      status: "validating",
    });
    await expect(provider(undefined, send).cancelBatch("arn:job")).resolves.toMatchObject({
      status: "validating",
    });
    await expect(
      provider(undefined, send).listBatches({ after: "token", limit: 2 }),
    ).resolves.toMatchObject([{ status: "completed" }, { status: "in_progress" }]);
    // SAFETY: This test double implements the provider surface exercised by this test.
    const list = send.mock.calls.find(
      ([command]) => command instanceof ListModelInvocationJobsCommand,
    )?.[0] as ListModelInvocationJobsCommand;
    expect(list.input).toMatchObject({ maxResults: 2, nextToken: "token" });
  });

  it("validates batch creation inputs", async () => {
    const bedrock = provider();
    const base = {
      endpoint: "/v1/chat/completions",
      inputFilePath: "s3://bucket/input.jsonl",
    };
    await expect(bedrock.createBatch(base)).rejects.toThrow(/roleArn/u);
    await expect(
      bedrock.createBatch({
        ...base,
        providerOptions: { roleArn: "arn:role" },
      }),
    ).rejects.toThrow(/outputS3Uri/u);
    await expect(
      bedrock.createBatch({
        ...base,
        providerOptions: {
          outputS3Uri: "s3://bucket/out",
          roleArn: "arn:role",
        },
      }),
    ).rejects.toThrow(/modelId/u);
    expect(() =>
      bedrock.createBatch({
        ...base,
        inputFilePath: "local.jsonl",
        providerOptions: {
          modelId: "model",
          outputS3Uri: "s3://bucket/out",
          roleArn: "arn:role",
        },
      }),
    ).toThrow(InvalidRequestError);
  });

  it("reads completed batch output from its derived S3 key", async () => {
    const controlSend = vi.fn(async (command: BedrockTestCommand) => {
      expect(command).toBeInstanceOf(GetModelInvocationJobCommand);
      return job("PartiallyCompleted");
    });
    const s3Send = vi.fn(async (command: BedrockTestCommand) => {
      expect(command).toBeInstanceOf(GetObjectCommand);
      return {
        Body: {
          transformToString: async () =>
            [
              JSON.stringify({
                modelOutput: {
                  output: { message: { content: [{ text: "Hello" }] } },
                  stopReason: "end_turn",
                  usage: { inputTokens: 2, outputTokens: 1 },
                },
                recordId: "ok",
              }),
              JSON.stringify({
                error: { errorCode: "BadInput", errorMessage: "bad" },
                recordId: "error",
              }),
              JSON.stringify({ recordId: "missing" }),
              "not-json",
            ].join("\n"),
        },
      };
    });
    const bedrock = provider(undefined, controlSend, s3Send);

    await expect(bedrock.retrieveBatchResults("arn:job-1")).resolves.toMatchObject({
      results: [
        { customId: "ok", result: { provider: "bedrock" } },
        { customId: "error", error: { code: "BadInput", message: "bad" } },
        { customId: "missing", error: { code: "unknown" } },
      ],
    });
    // SAFETY: This test double implements the provider surface exercised by this test.
    const get = s3Send.mock.calls[0]?.[0] as GetObjectCommand;
    expect(get.input).toEqual({
      Bucket: "output-bucket",
      Key: "results/job-1/batch.jsonl.out",
    });
  });

  it("rejects results for incomplete jobs", async () => {
    const send = vi.fn(async () => job("InProgress"));
    await expect(provider(undefined, send).retrieveBatchResults("arn:job")).rejects.toBeInstanceOf(
      BatchNotCompleteError,
    );
  });

  it("is registered with AWS credential-chain metadata", () => {
    expect(AnyLLM.getSupportedProviders()).toContain("bedrock");
    expect(AnyLLM.getProviderMetadata("bedrock")).toMatchObject({
      capabilities: {
        batch: true,
        embedding: true,
        reasoning: true,
        vision: true,
      },
      name: "bedrock",
      requiresApiKey: false,
    });
  });
});

const CODE_TOOL: FunctionTool = {
  type: "function",
  function: {
    name: "code_execution",
    description: "Run Python code.",
    parameters: {
      type: "object",
      properties: { code: { type: "string" } },
      required: ["code"],
    },
  },
};
const LLAMA = "us.meta.llama3-3-70b-instruct-v1:0";
const LLAMA_TEXT_CALL =
  '{"type": "function", "name": "code_execution", "parameters": {"code": "print(1)"}}';
const LLAMA_PROFILE_ARN =
  "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123";

async function converseText(
  text: string,
  model: string,
  tools: FunctionTool[] | undefined,
  toolChoice?: string,
): Promise<ChatCompletion> {
  const runtimeSend = vi.fn(async (command: ConverseCommand) => {
    expect(command).toBeInstanceOf(ConverseCommand);
    expect(command.input.modelId).toBe(model);
    return {
      output: { message: { role: "assistant", content: [{ text }] } },
      stopReason: "end_turn",
    };
  });
  const controlSend = vi.fn(async (command: GetInferenceProfileCommand) => {
    expect(command).toBeInstanceOf(GetInferenceProfileCommand);
    return {
      models: [
        {
          modelArn: "arn:aws:bedrock:us-east-1::foundation-model/meta.llama3-3-70b-instruct-v1:0",
        },
      ],
    };
  });
  const params: CompletionParams = {
    messages: [{ content: "Run it", role: "user" }],
    model,
  };
  if (tools !== undefined) params.tools = tools;
  if (toolChoice !== undefined) params.toolChoice = toolChoice;
  const result = await provider(runtimeSend, controlSend).completion(params);
  if (isAsyncIterable(result)) {
    throw new TypeError("expected a non-streaming completion");
  }
  return result;
}

describe("Bedrock Llama text tool calls", () => {
  it.each([LLAMA, LLAMA_PROFILE_ARN])(
    "returns a Llama tool call written as text as a tool call (%s)",
    async (model) => {
      const completion = await converseText(LLAMA_TEXT_CALL, model, [CODE_TOOL]);
      const choice = completion.choices[0];
      expect(choice?.finishReason).toBe("tool_calls");
      expect(choice?.message.content).toBeNull();
      const call = choice?.message.toolCalls?.[0];
      expect(call?.id).toMatch(/^call_[0-9a-f]{32}$/u);
      expect(call?.function.name).toBe("code_execution");
      expect(JSON.parse(call?.function.arguments ?? "")).toEqual({ code: "print(1)" });
    },
  );

  it("returns a Llama tool call without a type as a tool call", async () => {
    const completion = await converseText(
      '{"name": "code_execution", "parameters": {"code": "print(1)"}}',
      LLAMA,
      [CODE_TOOL],
    );
    expect(completion.choices[0]?.finishReason).toBe("tool_calls");
  });

  it.each([
    ["prose", "The digest is 3f2a."],
    ["undeclared tool", '{"type": "function", "name": "web_search", "parameters": {"query": "x"}}'],
    [
      "extra keys",
      '{"name": "code_execution", "parameters": {"code": "print(1)"}, "note": "extra"}',
    ],
    ["parameters string", '{"name": "code_execution", "parameters": "print(1)"}'],
    ["name array", '{"name": ["code_execution"], "parameters": {}}'],
    ["NaN", '{"name": "code_execution", "parameters": {"x": NaN}}'],
    ["non-finite number", '{"name": "code_execution", "parameters": {"x": 1e400}}'],
    ["deeply nested json", "[".repeat(100_000) + "]".repeat(100_000)],
    ["embedded in a sentence", `Calling it now: ${LLAMA_TEXT_CALL}`],
  ])("leaves Llama text that is not one declared call as the answer (%s)", async (_label, text) => {
    const completion = await converseText(text, LLAMA, [CODE_TOOL]);
    const choice = completion.choices[0];
    expect(choice?.finishReason).toBe("stop");
    expect(choice?.message.content).toBe(text);
    expect(choice?.message.toolCalls).toBeUndefined();
  });

  it.each([
    [LLAMA, undefined, undefined],
    [LLAMA, [CODE_TOOL], "none"],
    ["amazon.nova-lite-v1:0", [CODE_TOOL], undefined],
  ] as const)(
    "leaves a text call alone without tools or off Llama",
    async (model, tools, toolChoice) => {
      const completion = await converseText(
        LLAMA_TEXT_CALL,
        model,
        tools === undefined ? undefined : [...tools],
        toolChoice,
      );
      const choice = completion.choices[0];
      expect(choice?.finishReason).toBe("stop");
      expect(choice?.message.content).toBe(LLAMA_TEXT_CALL);
      expect(choice?.message.toolCalls).toBeUndefined();
    },
  );

  it("returns a Llama toolUse block as Converse gave it", async () => {
    const send = vi.fn(async () => ({
      output: {
        message: {
          role: "assistant",
          content: [
            {
              toolUse: {
                toolUseId: "tooluse_1",
                name: "code_execution",
                input: { code: "1" },
              },
            },
          ],
        },
      },
      stopReason: "tool_use",
    }));
    // SAFETY: The non-streaming request makes this completion result concrete in the test.
    const completion = (await provider(send).completion({
      messages: [{ content: "Run it", role: "user" }],
      model: LLAMA,
      tools: [CODE_TOOL],
    })) as ChatCompletion;
    const choice = completion.choices[0];
    expect(choice?.finishReason).toBe("tool_calls");
    expect(choice?.message.toolCalls?.map((call) => call.id)).toEqual(["tooluse_1"]);
  });
});

describe("Bedrock upstream catch-up contracts", () => {
  const answer = {
    output: { message: { role: "assistant", content: [{ text: "hello STOP ignored" }] } },
    stopReason: "end_turn",
    usage: { inputTokens: 3, outputTokens: 6, totalTokens: 9 },
  };
  const messages: ChatMessage[] = [{ role: "user", content: "hi" }];
  it.each([
    ["amazon.ergo-1:0", { reasoning: { summary: "detailed", effort: "high", custom: true } }],
    [
      "amazon.nova-2-lite-v1:0",
      {
        reasoning: { summary: "detailed", custom: true },
        reasoningConfig: { type: "enabled", maxReasoningEffort: "high" },
      },
    ],
    ["xai.grok-4.6", { reasoning: { summary: "detailed", effort: "high", custom: true } }],
    ["xai.grok-4.7", { reasoning: { summary: "detailed", effort: "high", custom: true } }],
  ] as const)("maps reasoning for %s", async (model, fields) => {
    const send = vi.fn().mockResolvedValue(answer);
    await provider(send).completion({
      messages,
      model,
      reasoningEffort: "high",
      maxTokens: 100,
      temperature: 0.3,
      topP: 0.8,
      providerOptions: {
        additionalModelRequestFields: { reasoning: { summary: "detailed", custom: true } },
      },
    });
    const command = send.mock.calls[0]?.[0];
    if (!(command instanceof ConverseCommand)) throw new TypeError("expected Converse");
    expect(command.input.additionalModelRequestFields).toEqual(fields);
    if (model.includes("nova-2-lite")) expect(command.input.inferenceConfig).toBeUndefined();
    else
      expect(command.input.inferenceConfig).toMatchObject({
        maxTokens: 100,
        temperature: 0.3,
        topP: 0.8,
      });
  });
  it("keeps only the last four cache points and normalizes TTL after a shorter one", async () => {
    const send = vi.fn().mockResolvedValue(answer);
    const mark = { type: "ephemeral", ttl: "1h" };
    await provider(send).completion({
      model: "anthropic.claude-test",
      messages: [
        { role: "system", content: "old", cacheControl: mark },
        { role: "user", content: "first", cacheControl: { type: "ephemeral", ttl: "5m" } },
        {
          role: "assistant",
          content: [
            { type: "text", text: "" },
            { type: "text", text: "answer", cacheControl: mark },
            { type: "refusal", refusal: "no" },
          ],
          refusal: "cannot",
        },
        { role: "user", content: "second", cacheControl: mark },
        { role: "assistant", content: "ok", cacheControl: mark },
      ],
    });
    const command = send.mock.calls[0]?.[0];
    if (!(command instanceof ConverseCommand)) throw new TypeError("expected Converse");
    expect(command.input.system).toEqual([{ text: "old" }]);
    expect(command.input.messages).toEqual([
      {
        role: "user",
        content: [{ text: "first" }, { cachePoint: { type: "default", ttl: "5m" } }],
      },
      {
        role: "assistant",
        content: [
          { text: "answer" },
          { text: "no" },
          { text: "cannot" },
          { cachePoint: { type: "default" } },
        ],
      },
      { role: "user", content: [{ text: "second" }, { cachePoint: { type: "default" } }] },
      { role: "assistant", content: [{ text: "ok" }, { cachePoint: { type: "default" } }] },
    ]);
  });
  it("refuses silently dropped non-text assistant message parts", () => {
    expect(() =>
      provider().completion({
        model: "anthropic.claude-test",
        messages: [{ role: "assistant", content: [{ type: "image_url", image_url: "example" }] }],
      }),
    ).toThrow(/text and refusal/u);
  });
  it("sends native Ergo schema (without mutating caller schema) and keeps tools independent", async () => {
    expect(AnyLLM.supportsCompletionResponseFormat("bedrock", "amazon.ergo-1:0")).toBe(true);
    expect(provider().supportsCompletionResponseFormat("amazon.ergo-1:0")).toBe(true);
    const send = vi.fn().mockResolvedValue(answer);
    const schema = {
      type: "object",
      properties: { detail: { type: "object", properties: { value: { type: "string" } } } },
    };
    await provider(send).completion({
      model: "amazon.ergo-1:0",
      messages,
      reasoningEffort: "high",
      responseFormat: { type: "json_schema", json_schema: { name: "output", schema } },
      tools: [{ type: "function", function: { name: "lookup" } }],
    });
    const command = send.mock.calls[0]?.[0];
    if (!(command instanceof ConverseCommand)) throw new TypeError("expected Converse");
    expect(command.input.additionalModelRequestFields).toEqual({
      reasoning: { effort: "high", summary: "auto" },
    });
    const native = command.input.outputConfig?.textFormat?.structure?.jsonSchema;
    expect(native?.name).toBe("output");
    expect(JSON.parse(native?.schema ?? "{}")).toEqual({
      type: "object",
      additionalProperties: false,
      properties: {
        detail: {
          type: "object",
          additionalProperties: false,
          properties: { value: { type: "string" } },
        },
      },
    });
    expect(schema).not.toHaveProperty("additionalProperties");
    expect(command.input.toolConfig?.tools).toMatchObject([{ toolSpec: { name: "lookup" } }]);
  });
  it("filters unsupported Ergo cache placements and cuts nonstream and cross-chunk stop text without losing billed usage", async () => {
    const send = vi
      .fn()
      .mockResolvedValueOnce(answer)
      .mockResolvedValueOnce({
        stream: events(
          { contentBlockDelta: { delta: { text: "hello ST" } } },
          { contentBlockDelta: { delta: { text: "OP ignored" } } },
          { messageStop: { stopReason: "max_tokens" } },
          { metadata: { usage: { inputTokens: 3, outputTokens: 6, totalTokens: 9 } } },
        ),
      });
    const mark = { type: "ephemeral", ttl: "1h" };
    const input: ChatMessage[] = [
      { role: "user", content: "hi", cacheControl: mark },
      { role: "assistant", content: "ok", cacheControl: mark },
    ];
    const bedrock = provider(send);
    const result = await bedrock.completion({
      model: "amazon.ergo-1:0",
      messages: input,
      stop: "STOP",
    });
    expect(result).toMatchObject({
      choices: [{ message: { content: "hello " }, finishReason: "stop" }],
      usage: { totalTokens: 9 },
    });
    const command = send.mock.calls[0]?.[0];
    if (!(command instanceof ConverseCommand)) throw new TypeError("expected Converse");
    expect(command.input.inferenceConfig?.stopSequences).toBeUndefined();
    expect(command.input.messages).toEqual([
      { role: "user", content: [{ text: "hi" }, { cachePoint: { type: "default" } }] },
      { role: "assistant", content: [{ text: "ok" }] },
    ]);
    const stream = await bedrock.completion({
      model: "amazon.ergo-1:0",
      messages: input,
      stop: "STOP",
      stream: true,
    });
    if (!(Symbol.asyncIterator in stream)) throw new TypeError("expected stream");
    const chunks = [];
    for await (const chunk of stream) chunks.push(chunk);
    expect(chunks.map((chunk) => chunk.choices[0]?.delta.content ?? "").join("")).toBe("hello ");
    expect(chunks.at(-2)?.choices[0]?.finishReason).toBe("stop");
    expect(chunks.at(-1)?.usage?.totalTokens).toBe(9);
  });
});

it("closes an opened Converse source before the first read", async () => {
  const next = vi.fn().mockResolvedValue({
    done: false,
    value: { contentBlockDelta: { delta: { text: "should not be read" } } },
  });
  const close = vi.fn().mockResolvedValue({ done: true });
  const source = {
    next,
    return: close,
    [Symbol.asyncIterator]() {
      return this;
    },
  };
  const send = vi.fn().mockResolvedValue({ stream: source });
  const result = await provider(send).completion({
    model: "model",
    messages: [{ role: "user", content: "hi" }],
    stream: true,
  });
  if (!(Symbol.asyncIterator in result)) throw new TypeError("expected stream");
  await result[Symbol.asyncIterator]().return?.();
  expect(next).not.toHaveBeenCalled();
  expect(close).toHaveBeenCalledTimes(1);
});

it("aborts Converse HTTP ownership before closing during an in-flight read", async () => {
  let signal: AbortSignal | undefined;
  let started: () => void = () => {
    throw new Error("read reservation not initialized");
  };
  const reading = new Promise<void>((resolve) => {
    started = resolve;
  });
  const close = vi.fn().mockResolvedValue({ done: true });
  const source = {
    next() {
      started();
      return new Promise((_resolve, reject) =>
        signal?.addEventListener(
          "abort",
          () => {
            reject(new Error("request aborted"));
          },
          { once: true },
        ),
      );
    },
    return: close,
    [Symbol.asyncIterator]() {
      return this;
    },
  };
  const send = vi.fn((_command, options: { abortSignal: AbortSignal }) => {
    signal = options.abortSignal;
    return Promise.resolve({ stream: source });
  });
  const stream = await provider(send).completion({
    model: "model",
    messages: [{ role: "user", content: "hi" }],
    stream: true,
  });
  if (!(Symbol.asyncIterator in stream)) throw new Error("expected stream");
  const iterator = stream[Symbol.asyncIterator]();
  const pending = iterator.next();
  await reading;
  await iterator.return?.();
  await expect(pending).resolves.toMatchObject({ done: true });
  expect(signal?.aborted).toBe(true);
  expect(close).toHaveBeenCalledTimes(1);
});
it("closes only owned AWS clients, even on repeated disposal", async () => {
  const control = vi.spyOn(BedrockClient.prototype, "destroy").mockImplementation(() => undefined);
  const runtime = vi
    .spyOn(BedrockRuntimeClient.prototype, "destroy")
    .mockImplementation(() => undefined);
  const s3 = vi.spyOn(S3Client.prototype, "destroy").mockImplementation(() => undefined);
  try {
    const injected = new BedrockRuntimeClient({ region: "us-east-1" });
    const provider = new BedrockProvider(
      { clientOptions: { region: "us-east-1" } },
      { runtime: injected },
    );
    await Promise.all([provider.close(), provider[Symbol.asyncDispose]()]);
    expect(control).toHaveBeenCalledTimes(1);
    expect(runtime).not.toHaveBeenCalled();
    expect(s3).toHaveBeenCalledTimes(1);
  } finally {
    control.mockRestore();
    runtime.mockRestore();
    s3.mockRestore();
  }
});
