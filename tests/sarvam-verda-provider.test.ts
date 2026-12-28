import { isString } from "../src/utils.js";
import { afterEach, describe, expect, it, vi } from "vitest";
import { type JsonObject, AnyLLM, UnsupportedParameterError } from "../src/index.js";

const message = { role: "user", content: "hello" } as const;
const response = {
  id: "test-completion",
  object: "chat.completion",
  model: "example",
  created: 1,
  choices: [
    {
      index: 0,
      message: { role: "assistant", content: "answer", reasoning_content: "reasoning" },
      finish_reason: "stop",
    },
  ],
  usage: { prompt_tokens: 4, completion_tokens: 2, total_tokens: 6 },
};
function json(value: JsonObject) {
  return new Response(JSON.stringify(value), { headers: { "content-type": "application/json" } });
}
function streaming(events: JsonObject[]) {
  return new Response(
    events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join("") + "data: [DONE]\n\n",
    {
      headers: { "content-type": "text/event-stream" },
    },
  );
}

function requestUrl(input: Parameters<typeof globalThis.fetch>[0] | undefined) {
  if (input instanceof Request) return input.url;
  if (input instanceof URL) return input.href;
  return input;
}
function requestBody(init: RequestInit | undefined) {
  if (!isString(init?.body)) throw new TypeError("expected JSON request body");
  return JSON.parse(init.body);
}
afterEach(() => vi.unstubAllEnvs());

describe("Sarvam v2 provider", () => {
  it("uses subscription key and v2 base with completion normalization", async () => {
    const fetch = vi.fn<typeof globalThis.fetch>().mockImplementation(async () => json(response));
    vi.stubEnv("SARVAM_API_KEY", "environment-key");
    const provider = AnyLLM.create("sarvam", { clientOptions: { fetch }, maxRetries: 0 });
    expect(provider.metadata.capabilities).toMatchObject({
      reasoning: true,
      completion: true,
      embedding: false,
      responses: false,
    });
    const result = await provider.completion({
      model: "example",
      messages: [
        message,
        {
          role: "assistant",
          content: "past",
          reasoning: "prior",
          extraContent: { google: { thought: "omit" } },
        },
      ],
      maxTokens: 3,
      maxCompletionTokens: 9,
      reasoningEffort: "auto",
      streamOptions: { include_usage: true },
    });
    expect(result.choices[0]?.message).toMatchObject({ content: "answer", reasoning: "reasoning" });
    expect(result.usage?.totalTokens).toBe(6);
    const [url, init] = fetch.mock.calls[0] ?? [];
    expect(requestUrl(url)).toBe("https://api.sarvam.ai/v2/chat/completions");
    const headers = new Headers(init?.headers);
    expect(headers.get("api-subscription-key")).toBe("environment-key");
    expect(headers.get("authorization")).toBeNull();
    const body = requestBody(init);
    expect(body).toMatchObject({
      max_tokens: 3,
      messages: [message, { role: "assistant", content: "past", reasoning_content: "prior" }],
    });
    expect(body.messages[1]).not.toHaveProperty("extra_content");
    expect(body).not.toHaveProperty("max_completion_tokens");
    expect(body).not.toHaveProperty("stream_options");
    expect(body).not.toHaveProperty("reasoning_effort");
  });
  it("preserves streaming usage and rejects incomplete streams", async () => {
    const first = {
      id: "chat",
      object: "chat.completion.chunk",
      created: 1,
      model: "example",
      choices: [{ index: 0, delta: { reasoning_content: "think" }, finish_reason: null }],
    };
    const last = {
      ...first,
      choices: [{ index: 0, delta: { content: "done" }, finish_reason: "stop" }],
    };
    const usage = { ...first, choices: [], usage: response.usage };
    const fetch = vi
      .fn<typeof globalThis.fetch>()
      .mockResolvedValueOnce(streaming([first, last, usage]))
      .mockResolvedValueOnce(streaming([first]));
    const llm = AnyLLM.create("sarvam", {
      apiKey: "fake-key",
      apiBase: "https://proxy.test/v2/",
      clientOptions: { fetch },
      maxRetries: 0,
    });
    const stream = await llm.completion({
      model: "example",
      messages: [message],
      stream: true,
      maxCompletionTokens: 7,
      streamOptions: { include_usage: true },
    });
    const chunks = [];
    for await (const chunk of stream) chunks.push(chunk);
    expect(chunks[0]?.choices[0]?.delta.reasoning).toBe("think");
    expect(chunks[1]?.choices[0]?.finishReason).toBe("stop");
    expect(chunks[2]?.usage?.totalTokens).toBe(6);
    expect(requestUrl(fetch.mock.calls[0]?.[0])).toBe("https://proxy.test/v2/chat/completions");
    expect(requestBody(fetch.mock.calls[0]?.[1])).toMatchObject({
      max_tokens: 7,
      stream_options: { include_usage: true },
    });
    const unfinished = await llm.completion({
      model: "example",
      messages: [message],
      stream: true,
    });
    await expect(async () => {
      for await (const _chunk of unfinished) {
        expect(_chunk).toBeDefined();
      }
    }).rejects.toThrow(/finish_reason/u);
  });
  it("lists model details and blocks cross-origin credential and prompt redirects", async () => {
    const fetch = vi
      .fn<typeof globalThis.fetch>()
      .mockResolvedValueOnce(
        json({
          data: [
            { id: "example", object: "model", created: 1, owned_by: "sarvam", access: "standard" },
          ],
        }),
      )
      .mockResolvedValueOnce(
        new Response(null, { status: 307, headers: { location: "https://other.test/" } }),
      );
    const llm = AnyLLM.create("sarvam", {
      apiKey: "fake-key",
      clientOptions: { fetch },
      maxRetries: 0,
    });
    expect(await llm.listModels()).toMatchObject([
      { id: "example", ownedBy: "sarvam", raw: { access: "standard" } },
    ]);
    expect(requestUrl(fetch.mock.calls[0]?.[0])).toBe("https://api.sarvam.ai/v2/models");
    await expect(llm.completion({ model: "example", messages: [message] })).rejects.toBeDefined();
    expect(fetch).toHaveBeenCalledTimes(2);
    expect(fetch.mock.calls[1]?.[1]?.redirect).toBe("manual");
  });
});

describe("Verda provider", () => {
  it("has verified metadata, routes chat completions, rejects unsupported n", async () => {
    const fetch = vi.fn<typeof globalThis.fetch>().mockImplementation(async () => json(response));
    const llm = AnyLLM.create("verda", {
      apiKey: "fake-key",
      clientOptions: { fetch },
      maxRetries: 0,
    });
    expect(llm.metadata).toMatchObject({
      tier: "verified",
      supportsCompletionN: false,
      capabilities: { reasoning: true, responses: true, vision: true, embedding: false },
    });
    expect(
      (await llm.completion({ model: "example", messages: [message] })).choices[0]?.message.content,
    ).toBe("answer");
    expect(requestUrl(fetch.mock.calls[0]?.[0])).toBe(
      "https://inference.verda.com/v1/chat/completions",
    );
    await expect(
      llm.completion({ model: "example", messages: [message], n: 2 }),
    ).rejects.toBeInstanceOf(UnsupportedParameterError);
    expect(fetch).toHaveBeenCalledTimes(1);
  });
});
