import { describe, expect, it, vi } from "vitest";

import { completeProviderMetadata } from "../src/provider-metadata.js";

import {
  AnyLLM,
  BaseProvider,
  InvalidModelSyntaxError,
  UnsupportedParameterError,
  UnsupportedOperationError,
  UnsupportedProviderError,
  completion,
  getProviderDescriptor,
  getProviderDescriptors,
  registerProvider,
} from "../src/index.js";
import type {
  ChatCompletion,
  ChatCompletionChunk,
  CompletionOperationOptions,
  CompletionParams,
  ProviderMetadata,
  ProviderOptions,
  ReasoningEffort,
} from "../src/index.js";

const fakeMetadata: ProviderMetadata = completeProviderMetadata({
  capabilities: {
    audioSpeech: false,
    audioTranscription: false,
    batch: false,
    completion: true,
    embedding: false,
    imageGeneration: false,
    listModels: false,
    messages: false,
    moderation: false,
    pdfInput: false,
    reasoning: false,
    rerank: false,
    responses: false,
    streaming: true,
    vision: false,
  },
  documentationUrl: "https://example.com/docs",
  name: "fake",
  promptCacheKeySupport: "unsupported",
  requiresApiKey: false,
  tier: "community",
});

class FakeProvider extends BaseProvider {
  readonly metadata = fakeMetadata;
  readonly operations: CompletionOperationOptions[] = [];
  readonly requests: CompletionParams[] = [];

  override completion(
    params: CompletionParams,
    operation: CompletionOperationOptions = {},
  ): Promise<AsyncIterable<ChatCompletionChunk> | ChatCompletion> {
    this.operations.push(operation);
    this.requests.push(params);
    return Promise.resolve({
      choices: [
        {
          finishReason: "stop",
          index: 0,
          message: { content: "hello", role: "assistant" },
        },
      ],
      created: 1,
      id: "completion-1",
      model: params.model,
      object: "chat.completion",
      provider: "fake",
    });
  }
}

describe("AnyLLM registry and facade", () => {
  it("lists built-in providers and returns defensive metadata copies", () => {
    expect(AnyLLM.getSupportedProviders()).toEqual(
      expect.arrayContaining(["anthropic", "deepseek", "ollama", "openai", "openrouter"]),
    );
    const metadata = AnyLLM.getProviderMetadata("openai");
    metadata.capabilities.completion = false;
    expect(AnyLLM.getProviderMetadata("openai").capabilities.completion).toBe(true);
    expect(AnyLLM.getAllProviderMetadata().length).toBe(AnyLLM.getSupportedProviders().length);
    expect(AnyLLM.getProviderMetadata("anthropic").messagesNative).toBe(true);
    expect(AnyLLM.getProviderMetadata("bedrock").messagesNative).toBe(true);
    expect(AnyLLM.getProviderMetadata("openai").messagesNative).toBe(false);
    expect(AnyLLM.getProviderMetadata("deepseek").messagesNative).toBe(true);
    expect(AnyLLM.getProviderMetadata("openai").capabilities.imageEdit).toBe(true);
    expect(AnyLLM.getProviderMetadata("bedrock").capabilities.imageEdit).toBe(true);
    expect(AnyLLM.getProviderMetadata("gemini").capabilities.imageGeneration).toBe(true);
    expect(AnyLLM.getProviderMetadata("gemini").capabilities.audioSpeech).toBe(true);
    expect(AnyLLM.getProviderMetadata("vertexai").capabilities.imageGeneration).toBe(false);
    expect(AnyLLM.getProviderMetadata("vertexai").capabilities.audioSpeech).toBe(false);
    expect(AnyLLM.getProviderMetadata("tokenhub")).toMatchObject({
      apiBase: "https://us-api.tokenhub.com/v1",
      capabilities: {
        completion: true,
        embedding: false,
        imageGeneration: false,
        listModels: true,
        messages: true,
        pdfInput: false,
        reasoning: false,
        streaming: true,
        vision: false,
      },
      documentationUrl: "https://tokenhub.com/docs",
      envApiBase: "TOKENHUB_API_BASE",
      envApiKey: "TOKENHUB_API_KEY",
      name: "tokenhub",
      requiresApiKey: true,
    });
    expect(AnyLLM.getProviderMetadata("ollama").capabilities.pdfInput).toBe(false);
    expect(AnyLLM.getProviderMetadata("tinfoil")).toMatchObject({
      capabilities: {
        embedding: true,
        reasoning: true,
        responses: true,
        streaming: true,
        vision: true,
      },
      envApiKey: "TINFOIL_API_KEY",
      name: "tinfoil",
      supportsCompletionN: false,
    });
    expect(() => AnyLLM.create("tokenhub")).toThrow(/TOKENHUB_API_KEY/u);
    expect(() => AnyLLM.create("tinfoil")).toThrow(/TINFOIL_API_KEY/u);
    expect(
      AnyLLM.servesMessagesNatively("bedrock", "us.anthropic.claude-haiku-4-5-20251001-v1:0"),
    ).toBe(true);
    expect(AnyLLM.servesMessagesNatively("bedrock", "amazon.nova-lite-v1:0")).toBe(false);
    expect(AnyLLM.supportsCompletionResponseFormat("openai", "gpt-5-nano")).toBe(true);
    expect(AnyLLM.supportsCompletionResponseFormat("inception", "any-model")).toBe(false);
    expect(AnyLLM.supportsCompletionResponseFormat("llamafile", "any-model")).toBe(false);
    expect(AnyLLM.supportsCompletionResponseFormat("minimax", "any-model")).toBe(false);
    expect(AnyLLM.supportsCompletionResponseFormat("sagemaker", "any-model")).toBe(false);
    expect(AnyLLM.supportsCompletionResponseFormat("zai", "any-model")).toBe(false);
    expect(
      AnyLLM.supportsCompletionResponseFormat(
        "bedrock",
        "us.anthropic.claude-haiku-4-5-20251001-v1:0",
      ),
    ).toBe(true);
    expect(AnyLLM.supportsCompletionResponseFormat("bedrock", "amazon.nova-lite-v1:0")).toBe(false);
    expect(AnyLLM.supportsCompletionResponseFormat("bedrock", "openai.gpt-oss-120b")).toBe(false);
    expect(
      AnyLLM.supportsCompletionResponseFormat("bedrock", "us.twelvelabs.pegasus-1-5-v1:0"),
    ).toBe(true);
  });

  it("treats cascadia, llamacpp, and vllm API keys as optional and honors their env vars", () => {
    expect(AnyLLM.getProviderMetadata("cascadia")).toMatchObject({
      envApiKey: "CASCADIA_API_KEY",
      requiresApiKey: false,
    });
    expect(AnyLLM.getProviderMetadata("llamacpp")).toMatchObject({
      envApiKey: "LLAMACPP_API_KEY",
      requiresApiKey: false,
    });
    expect(AnyLLM.getProviderMetadata("vllm")).toMatchObject({
      envApiKey: "VLLM_API_KEY",
      requiresApiKey: false,
    });
    expect(() => AnyLLM.create("cascadia")).not.toThrow();
    expect(() => AnyLLM.create("llamacpp")).not.toThrow();
    expect(() => AnyLLM.create("vllm")).not.toThrow();
  });

  it("exposes complete stable descriptors without a provider switch", () => {
    const descriptors = getProviderDescriptors();
    expect(descriptors.length).toBe(AnyLLM.getSupportedProviders().length);
    expect(descriptors.every((descriptor) => descriptor.id === descriptor.name)).toBe(true);
    expect(descriptors.every((descriptor) => descriptor.provenance.libraryVersion.length > 0)).toBe(
      true,
    );

    const openai = getProviderDescriptor("openai");
    expect(openai).toMatchObject({
      configuration: {
        additionalProperties: false,
        authenticationModes: [{ id: "api_key", kind: "stored" }],
        id: "any-llm-ts.openai.credential",
        status: "supported",
        version: 1,
      },
      displayName: "OpenAI",
      gateway: {
        completion: {
          abortSignal: "supported",
          dispatchEvidence: "provider_sdk",
          providerOptions: "normalized_fields_win",
          retryControl: "per_operation",
        },
        version: 1,
      },
      id: "openai",
      name: "openai",
      provenance: {
        adapterId: "any-llm-ts/openai",
        adapterVersion: "1",
        libraryName: "any-llm-ts",
      },
    });
    expect(getProviderDescriptor("anthropic").configuration.status).toBe("supported");
    expect(getProviderDescriptor("ollama").configuration).toEqual({
      reason: "provider_specific_contract_pending",
      status: "unavailable",
    });
    expect(AnyLLM.getProviderDescriptor("openai")).toEqual(openai);
    expect(AnyLLM.getAllProviderDescriptors().length).toBe(descriptors.length);
  });

  it("normalizes provider names and exposes the selected provider", () => {
    const llm = AnyLLM.create(" OLLAMA ");
    expect(llm.provider).toBe("ollama");
    expect(llm.metadata.apiBase).toBe("http://localhost:11434/v1");
  });

  it("creates custom OpenAI-compatible clients", () => {
    const llm = AnyLLM.createOpenAICompatible({
      apiBase: "https://gateway.example/v1",
      name: " My-Gateway ",
      requiresApiKey: false,
    });
    expect(llm.provider).toBe("my-gateway");
    expect(llm.metadata.apiBase).toBe("https://gateway.example/v1");
    expect(llm.metadata.promptCacheKeySupport).toBe("passthrough");
    expect(llm.metadata.supportsCompletionN).toBe(true);
    expect(llm.metadata.requiresApiKey).toBe(false);
    expect(() =>
      AnyLLM.createOpenAICompatible({
        apiBase: "https://example.com",
        name: "",
        requiresApiKey: false,
      }),
    ).toThrow(TypeError);

    const configured = AnyLLM.createOpenAICompatible({
      apiBase: "https://configured.example/v1",
      apiKey: "secret",
      clientOptions: { maxRetries: 0 },
      envApiBase: "CONFIGURED_BASE_URL",
      envApiKey: "CONFIGURED_API_KEY",
      metadata: {
        capabilities: fakeMetadata.capabilities,
        documentationUrl: "https://configured.example/docs",
      },
      name: "configured",
    });
    expect(configured.metadata).toMatchObject({
      documentationUrl: "https://configured.example/docs",
      envApiBase: "CONFIGURED_BASE_URL",
      envApiKey: "CONFIGURED_API_KEY",
      requiresApiKey: true,
    });
  });

  it("registers a custom provider and rejects accidental replacement", async () => {
    registerProvider("fake", () => new FakeProvider(), {
      metadata: fakeMetadata,
      override: true,
    });
    expect(() => {
      registerProvider("fake", () => new FakeProvider(), {
        metadata: fakeMetadata,
      });
    }).toThrow(/already registered/u);
    expect(() => {
      registerProvider(" ", () => new FakeProvider(), {
        metadata: fakeMetadata,
      });
    }).toThrow(TypeError);
    const incompleteDescriptors = [
      (metadata: ProviderMetadata) => {
        Reflect.deleteProperty(metadata, "gateway");
      },
      (metadata: ProviderMetadata) => {
        Reflect.deleteProperty(metadata, "requiresApiKey");
      },
      (metadata: ProviderMetadata) => {
        Reflect.deleteProperty(metadata, "messagesNative");
      },
      (metadata: ProviderMetadata) => {
        Reflect.deleteProperty(metadata.gateway.completion.normalizedOutput, "tools");
      },
    ];
    for (const [index, makeIncomplete] of incompleteDescriptors.entries()) {
      const id = `incomplete-${index}`;
      const incomplete = structuredClone(fakeMetadata);
      incomplete.id = id;
      incomplete.name = id;
      makeIncomplete(incomplete);
      expect(() => {
        registerProvider(id, () => new FakeProvider(), {
          metadata: incomplete,
        });
      }).toThrow(TypeError);
    }
    expect(() => {
      registerProvider("mismatched", () => new FakeProvider(), {
        metadata: { ...fakeMetadata, id: "different", name: "different" },
      });
    }).toThrow(/must match/u);

    const llm = AnyLLM.create("FAKE");
    const response = await llm.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "model-a",
    });
    expect(response.choices[0]?.message.content).toBe("hello");
  });

  it("constructs a facade from a provider instance", () => {
    const provider = new FakeProvider();
    expect(AnyLLM.fromProvider(provider).provider).toBe("fake");
  });

  it("drops default n and refuses extra choices when the provider cannot return them", async () => {
    const provider = new FakeProvider();
    const llm = AnyLLM.fromProvider(provider);

    await llm.completion({ messages: [{ content: "Hi", role: "user" }], model: "model-a" });
    await llm.completion({
      messages: [{ content: "Hi", role: "user" }],
      model: "model-a",
      n: 1,
    });
    expect(provider.requests.map((request) => request.n)).toEqual([undefined, undefined]);

    for (const n of [2, 0, -1]) {
      await expect(
        llm.completion({ messages: [{ content: "Hi", role: "user" }], model: "model-a", n }),
      ).rejects.toMatchObject({ parameterName: "n" });
    }
    expect(provider.requests).toHaveLength(2);
  });

  it("refuses extra choices for groq and ollama before a request is sent", async () => {
    await expect(
      AnyLLM.create("groq", { apiKey: "test" }).completion({
        messages: [{ content: "Hi", role: "user" }],
        model: "llama",
        n: 2,
      }),
    ).rejects.toBeInstanceOf(UnsupportedParameterError);
    await expect(
      AnyLLM.create("ollama").completion({
        messages: [{ content: "Hi", role: "user" }],
        model: "llama",
        n: 2,
      }),
    ).rejects.toBeInstanceOf(UnsupportedParameterError);
  });

  it("rejects prompt cache keys for providers that do not support them", async () => {
    const llm = AnyLLM.fromProvider(new FakeProvider());

    await expect(
      llm.completion({
        messages: [{ content: "Hi", role: "user" }],
        model: "model-a",
        promptCacheKey: "cache-key",
      }),
    ).rejects.toBeInstanceOf(UnsupportedParameterError);
    await expect(
      llm.responses({
        input: "Hi",
        model: "model-a",
        promptCacheKey: "cache-key",
      }),
    ).rejects.toBeInstanceOf(UnsupportedParameterError);
    await expect(
      llm.messages({
        maxTokens: 10,
        messages: [{ content: "Hi", role: "user" }],
        model: "model-a",
        promptCacheKey: "cache-key",
      }),
    ).rejects.toBeInstanceOf(UnsupportedParameterError);
  });

  it("rejects inferenceGeo for providers that do not support it", async () => {
    const llm = AnyLLM.fromProvider(new FakeProvider());
    await expect(
      llm.messages({
        inferenceGeo: "us",
        maxTokens: 10,
        messages: [{ content: "Hi", role: "user" }],
        model: "model-a",
      }),
    ).rejects.toBeInstanceOf(UnsupportedParameterError);
  });

  it("parses recommended and legacy model syntax", () => {
    expect(AnyLLM.splitModelProvider("openai:gpt-4.1")).toEqual({
      model: "gpt-4.1",
      provider: "openai",
    });
    const warning = vi.spyOn(process, "emitWarning").mockImplementation(() => undefined);
    expect(AnyLLM.splitModelProvider("openai/gpt-4.1")).toEqual({
      model: "gpt-4.1",
      provider: "openai",
    });
    expect(warning).toHaveBeenCalledWith(expect.stringContaining("deprecated"), expect.any(Object));
    warning.mockRestore();
  });

  it("does not split model IDs containing slashes unless the prefix is a provider", () => {
    expect(() => AnyLLM.splitModelProvider("org/model")).toThrow(InvalidModelSyntaxError);
    expect(() => AnyLLM.splitModelProvider("model-without-provider")).toThrow(
      InvalidModelSyntaxError,
    );
  });

  it("rejects unsupported providers", () => {
    expect(() => AnyLLM.create("not-real")).toThrow(UnsupportedProviderError);
    expect(() => AnyLLM.getProviderMetadata("not-real")).toThrow(UnsupportedProviderError);
  });

  it("delegates stateless completion and separates provider from model", async () => {
    let instance: FakeProvider | undefined;
    registerProvider(
      "direct-fake",
      (_options?: ProviderOptions) => {
        instance = new FakeProvider();
        return instance;
      },
      {
        metadata: { ...fakeMetadata, id: "direct-fake", name: "direct-fake" },
        override: true,
      },
    );
    const controller = new AbortController();
    const result = await completion(
      {
        messages: [{ content: "Hi", role: "user" }],
        model: "direct-fake:model-b",
      },
      { retryPolicy: "none", signal: controller.signal },
    );
    expect(result.model).toBe("model-b");
    expect(instance?.requests[0]?.model).toBe("model-b");
    expect(instance?.operations[0]).toEqual({
      retryPolicy: "none",
      signal: controller.signal,
    });
  });

  it.each<[string, ReasoningEffort | undefined, ReasoningEffort | undefined]>([
    ["deepseek-ai/DeepSeek-V4.1-Flash", "medium", "high"],
    ["deepseek-ai/DeepSeek-V4.1-Flash", "minimal", "low"],
    ["deepseek/deepseek-v4.1-flash", "xhigh", "high"],
    ["deepseek-v4-1-flash", "low", "low"],
    ["accounts/fireworks/models/deepseek-v4p1-flash", "max", "max"],
    ["deepseek-v4.1-flash:thinking", "high", "high"],
    ["deepseek-ai/DeepSeek-V4.1-Flash", "auto", "auto"],
    ["deepseek-ai/DeepSeek-V4.1-Flash", undefined, undefined],
    ["deepseek-ai/DeepSeek-V4-Pro", "medium", "high"],
    ["deepseek-v4-flash", "xhigh", "high"],
    ["deepseek-ai/DeepSeek-V4-Pro", "low", "low"],
    ["deepseek-v40-preview", "medium", "medium"],
    ["deepseek-ai/DeepSeek-V3.2", "medium", "medium"],
    ["gpt-5", "medium", "medium"],
  ])("maps completion reasoningEffort %s on %s to %s", async (model, requested, sent) => {
    const provider = new FakeProvider();
    const params: CompletionParams = {
      messages: [{ content: "Hi", role: "user" }],
      model,
    };
    if (requested !== undefined) params.reasoningEffort = requested;
    await AnyLLM.fromProvider(provider).completion(params);
    expect(provider.requests[0]?.reasoningEffort).toBe(sent);
  });

  it.each([
    ["deepseek-ai/DeepSeek-V4.1-Flash", "high"],
    ["deepseek-ai/DeepSeek-V4-Pro", "high"],
    ["Qwen/Qwen3-235B-A22B", "medium"],
  ] as const)(
    "maps Messages effort on %s to %s through the Completions bridge",
    async (model, sent) => {
      const provider = new FakeProvider();
      await AnyLLM.fromProvider(provider).messages({
        maxTokens: 100,
        messages: [{ content: "Hello", role: "user" }],
        model,
        outputFormat: { effort: "medium" },
      });
      expect(provider.requests[0]?.reasoningEffort).toBe(sent);
    },
  );

  it("uses default unsupported-operation implementations", async () => {
    const llm = AnyLLM.fromProvider(new FakeProvider());
    await expect(llm.embedding({ input: "hello", model: "embedding" })).rejects.toBeInstanceOf(
      UnsupportedOperationError,
    );
    await expect(llm.responses({ input: "hello", model: "response" })).rejects.toBeInstanceOf(
      UnsupportedOperationError,
    );
    await expect(llm.listModels()).rejects.toBeInstanceOf(UnsupportedOperationError);
    await expect(llm.imageGeneration({ model: "image", prompt: "hello" })).rejects.toBeInstanceOf(
      UnsupportedOperationError,
    );
    await expect(
      llm.imageEdit({ image: new Uint8Array([1]), model: "image", prompt: "hello" }),
    ).rejects.toBeInstanceOf(UnsupportedOperationError);
    await expect(llm.transcription({ file: new Blob(), model: "audio" })).rejects.toBeInstanceOf(
      UnsupportedOperationError,
    );
    await expect(
      llm.speech({ input: "hello", model: "audio", voice: "voice" }),
    ).rejects.toBeInstanceOf(UnsupportedOperationError);
    await expect(llm.moderation({ input: "hello" })).rejects.toBeInstanceOf(
      UnsupportedOperationError,
    );
    await expect(
      llm.createBatch({
        endpoint: "/v1/chat/completions",
        inputFilePath: "input.jsonl",
      }),
    ).rejects.toBeInstanceOf(UnsupportedOperationError);
    await expect(llm.retrieveBatch("batch-1")).rejects.toBeInstanceOf(UnsupportedOperationError);
    await expect(llm.cancelBatch("batch-1")).rejects.toBeInstanceOf(UnsupportedOperationError);
    await expect(llm.listBatches()).rejects.toBeInstanceOf(UnsupportedOperationError);
    await expect(llm.retrieveBatchResults("batch-1")).rejects.toBeInstanceOf(
      UnsupportedOperationError,
    );
    await expect(
      llm.rerank({ documents: ["document"], model: "rerank", query: "query" }),
    ).rejects.toBeInstanceOf(UnsupportedOperationError);
    await expect(llm.uploadFile({ file: new Uint8Array([1]) })).rejects.toBeInstanceOf(
      UnsupportedOperationError,
    );
    await expect(llm.listFiles()).rejects.toBeInstanceOf(UnsupportedOperationError);
    await expect(llm.retrieveFile({ fileId: "file-1" })).rejects.toBeInstanceOf(
      UnsupportedOperationError,
    );
    await expect(llm.deleteFile({ fileId: "file-1" })).rejects.toBeInstanceOf(
      UnsupportedOperationError,
    );
    await expect(llm.downloadFile({ fileId: "file-1" })).rejects.toBeInstanceOf(
      UnsupportedOperationError,
    );
    await expect(
      llm.messages({
        maxTokens: 10,
        messages: [{ content: "hello", role: "user" }],
        model: "claude",
      }),
    ).resolves.toMatchObject({
      content: [{ text: "hello", type: "text" }],
      role: "assistant",
      type: "message",
    });
  });
});

it("disposes all owned resources once and reports the first failure", async () => {
  class OwnedProvider extends FakeProvider {
    register(cleanup: () => Promise<void> | void) {
      const resource = { close: cleanup };
      this.ownResource(resource, cleanup);
      this.ownResource(resource, cleanup);
    }
  }
  const provider = new OwnedProvider();
  const first = new Error("first");
  const bad = vi.fn().mockRejectedValue(first);
  const good = vi.fn().mockResolvedValue(undefined);
  provider.register(bad);
  provider.register(good);
  const llm = AnyLLM.fromProvider(provider);
  await expect(llm.close()).rejects.toBe(first);
  await expect(llm[Symbol.asyncDispose]()).rejects.toBe(first);
  expect(bad).toHaveBeenCalledTimes(1);
  expect(good).toHaveBeenCalledTimes(1);
});
