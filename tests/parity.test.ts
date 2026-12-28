import { isBoolean, isFunction } from "../src/utils.js";
import { describe, expect, it } from "vitest";

import sourceParity from "../parity/python-source.json" with { type: "json" };
import * as publicApi from "../src/index.js";
import { AnyLLM } from "../src/index.js";
import type { ProviderCapabilities } from "../src/index.js";

const knownProviderGaps = [] as const;
// These post-baseline providers are individually ported in the catch-up ledger.
// Keep the old source manifest honest until every pending upstream commit is resolved.
const catchupProviders = {
  sarvam: ["completion", "listModels", "messages", "reasoning", "streaming"],
  verda: ["completion", "listModels", "messages", "reasoning", "responses", "streaming", "vision"],
} as const satisfies Record<string, readonly (keyof ProviderCapabilities)[]>;

const knownOperationGaps = [] as const;

const knownCapabilityGaps = {
  // The cloud-specific Anthropic SDK clients do not expose message batches.
  batch: ["azureanthropic", "vertexaianthropic"],
  // Voyage exposes embeddings only; the Python flag is inherited but unusable.
  messages: ["voyage"],
} satisfies Partial<Record<keyof ProviderCapabilities, readonly string[]>>;

describe("Python source parity contract", () => {
  it("tracks the exact provider-name gap", () => {
    const implemented = new Set(AnyLLM.getSupportedProviders());
    const missing = sourceParity.providers.filter((provider) => !implemented.has(provider));
    const unexpected = AnyLLM.getSupportedProviders().filter(
      (provider) => !sourceParity.providers.includes(provider),
    );

    expect(missing).toEqual(knownProviderGaps);
    expect(unexpected.toSorted()).toEqual(Object.keys(catchupProviders).toSorted());
  });

  it("tracks the exact stateless-operation gap", () => {
    // SAFETY: This test double implements the provider surface exercised by this test.
    const missing = sourceParity.operations.filter(
      (operation) => !isFunction(publicApi[operation as keyof typeof publicApi]),
    );

    expect(missing.toSorted()).toEqual([...knownOperationGaps].toSorted());
  });

  it("keeps every registered provider capability structurally complete", () => {
    for (const metadata of AnyLLM.getAllProviderMetadata()) {
      expect(Object.keys(metadata.capabilities).sort()).toEqual([
        "audioSpeech",
        "audioTranscription",
        "batch",
        "completion",
        "embedding",
        "files",
        "imageEdit",
        "imageGeneration",
        "listModels",
        "messages",
        "moderation",
        "pdfInput",
        "reasoning",
        "rerank",
        "responses",
        "streaming",
        "videoGeneration",
        "vision",
      ]);
      expect(Object.values(metadata.capabilities).every((value) => isBoolean(value))).toBe(true);
    }
  });

  it("matches the Python capability matrix except for documented unusable flags", () => {
    const metadata = AnyLLM.getAllProviderMetadata();
    for (const [rawCapability, sourceProviders] of Object.entries(sourceParity.capabilities)) {
      // SAFETY: This test double implements the provider surface exercised by this test.
      const capability = rawCapability as keyof ProviderCapabilities;
      const gaps = new Set(
        Object.hasOwn(knownCapabilityGaps, capability)
          ? // SAFETY: Object.hasOwn establishes that the capability indexes this partial gap table.
            knownCapabilityGaps[capability as keyof typeof knownCapabilityGaps]
          : [],
      );
      const expected = sourceProviders.filter((provider) => !gaps.has(provider));
      const incremental = Object.entries(catchupProviders)
        .filter(([, caps]) => caps.some((key) => key === capability))
        .map(([name]) => name);
      const actual = metadata
        .filter((provider) => provider.capabilities[capability])
        .map((provider) => provider.name)
        .toSorted();

      expect(actual, capability).toEqual(
        [
          ...new Set([
            ...expected,
            ...incremental,
            ...(capability === "vision" ? ["minimax"] : []),
          ]),
        ].toSorted(),
      );
    }
  });

  it("matches Python provider tiers", () => {
    const verified = new Set([...sourceParity.verifiedProviders, "verda"]);
    for (const metadata of AnyLLM.getAllProviderMetadata()) {
      expect(metadata.tier, metadata.name).toBe(
        verified.has(metadata.name) ? "verified" : "community",
      );
    }
  });

  it("exposes the Python prompt-cache-key support policy", () => {
    expect(AnyLLM.getProviderMetadata("openai").promptCacheKeySupport).toBe("supported");
    expect(AnyLLM.getProviderMetadata("meta").promptCacheKeySupport).toBe("supported");
    expect(AnyLLM.getProviderMetadata("mistral").promptCacheKeySupport).toBe("supported");
    expect(AnyLLM.getProviderMetadata("together").promptCacheKeySupport).toBe("supported");
    expect(AnyLLM.getProviderMetadata("otari").promptCacheKeySupport).toBe("passthrough");
    expect(AnyLLM.getProviderMetadata("anthropic").promptCacheKeySupport).toBe("unsupported");
  });

  it("exposes completion-n support for providers that can return multiple choices", () => {
    expect(AnyLLM.getProviderMetadata("openai").supportsCompletionN).toBe(true);
    expect(AnyLLM.getProviderMetadata("mistral").supportsCompletionN).toBe(true);
    expect(AnyLLM.getProviderMetadata("together").supportsCompletionN).toBe(true);
    expect(AnyLLM.getProviderMetadata("huggingface").supportsCompletionN).toBe(true);
    expect(AnyLLM.getProviderMetadata("cerebras").supportsCompletionN).toBe(true);
    expect(AnyLLM.getProviderMetadata("gemini").supportsCompletionN).toBe(true);
    expect(AnyLLM.getProviderMetadata("vertexai").supportsCompletionN).toBe(true);
    expect(AnyLLM.getProviderMetadata("azure").supportsCompletionN).toBe(true);
    expect(AnyLLM.getProviderMetadata("anthropic").supportsCompletionN).toBe(false);
    expect(AnyLLM.getProviderMetadata("cohere").supportsCompletionN).toBe(false);
    expect(AnyLLM.getProviderMetadata("groq").supportsCompletionN).toBe(false);
    expect(AnyLLM.getProviderMetadata("ollama").supportsCompletionN).toBe(false);
    expect(AnyLLM.getProviderMetadata("watsonx").supportsCompletionN).toBe(false);
    expect(AnyLLM.getProviderMetadata("bedrock").supportsCompletionN).toBe(false);
  });

  it("exposes completion responseFormat support, including Bedrock per model", () => {
    expect(AnyLLM.getProviderMetadata("openai").supportsCompletionResponseFormat).toBe(true);
    expect(AnyLLM.getProviderMetadata("bedrock").supportsCompletionResponseFormat).toBe(true);
    expect(AnyLLM.getProviderMetadata("inception").supportsCompletionResponseFormat).toBe(false);
    expect(AnyLLM.getProviderMetadata("llamafile").supportsCompletionResponseFormat).toBe(false);
    expect(AnyLLM.getProviderMetadata("minimax").supportsCompletionResponseFormat).toBe(false);
    expect(AnyLLM.getProviderMetadata("sagemaker").supportsCompletionResponseFormat).toBe(false);
    expect(AnyLLM.getProviderMetadata("zai").supportsCompletionResponseFormat).toBe(false);
    expect(
      AnyLLM.supportsCompletionResponseFormat(
        "bedrock",
        "us.anthropic.claude-haiku-4-5-20251001-v1:0",
      ),
    ).toBe(true);
    expect(AnyLLM.supportsCompletionResponseFormat("bedrock", "amazon.nova-lite-v1:0")).toBe(false);
  });

  it("matches Python native Messages providers", () => {
    const expected = new Set(sourceParity.messagesNative);
    for (const metadata of AnyLLM.getAllProviderMetadata()) {
      expect(metadata.messagesNative, metadata.name).toBe(expected.has(metadata.name));
    }
  });
});
