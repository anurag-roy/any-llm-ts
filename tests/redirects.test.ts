import { describe, expect, it, vi } from "vitest";
import { originBoundFetch } from "../src/redirects.js";
import { AnthropicProvider, AzureAnthropicProvider, DeepseekProvider } from "../src/index.js";

describe("credential-bearing SDK redirects", () => {
  it("follows same-origin redirects without losing key, body or signal", async () => {
    const fetch = vi
      .fn<typeof globalThis.fetch>()
      .mockResolvedValueOnce(new Response(null, { status: 307, headers: { location: "/next" } }))
      .mockResolvedValueOnce(new Response("ok"));
    const controller = new AbortController();
    const result = await originBoundFetch(fetch)("https://provider.test/start", {
      method: "POST",
      body: "{}",
      headers: { "x-api-key": "fake-key" },
      signal: controller.signal,
    });
    expect(await result.text()).toBe("ok");
    expect(fetch).toHaveBeenNthCalledWith(2, new URL("https://provider.test/next"), {
      method: "POST",
      body: "{}",
      headers: { "x-api-key": "fake-key" },
      signal: controller.signal,
      redirect: "manual",
    });
  });

  it.each([
    "https://other.test/next",
    "https://provider.test:8443/next",
    "http://provider.test/next",
  ])("never contacts an unrelated origin (%s)", async (location) => {
    const fetch = vi
      .fn<typeof globalThis.fetch>()
      .mockResolvedValue(new Response(null, { status: 307, headers: { location } }));
    await expect(
      originBoundFetch(fetch)("https://provider.test/start", {
        headers: { "x-api-key": "fake-key" },
      }),
    ).rejects.toThrow(/same-origin/u);
    expect(fetch).toHaveBeenCalledTimes(1);
    expect(fetch.mock.calls[0]?.[1]?.redirect).toBe("manual");
  });

  it("preserves explicit manual redirects and supports the HTTP POST-to-GET redirect rule", async () => {
    const fetch = vi
      .fn<typeof globalThis.fetch>()
      .mockResolvedValueOnce(new Response(null, { status: 303, headers: { location: "/next" } }))
      .mockResolvedValueOnce(new Response("done"));
    const wrapped = originBoundFetch(fetch);
    await wrapped("https://provider.test/start", {
      body: "{}",
      headers: { "content-type": "application/json", "x-api-key": "fake-key" },
      method: "POST",
    });
    const request = fetch.mock.calls[1]?.[1];
    expect(request?.method).toBe("GET");
    expect(request?.body).toBeNull();
    expect(new Headers(request?.headers).has("content-type")).toBe(false);
    expect(new Headers(request?.headers).get("x-api-key")).toBe("fake-key");
    fetch
      .mockReset()
      .mockResolvedValue(
        new Response(null, { status: 307, headers: { location: "https://other.test" } }),
      );
    const response = await wrapped("https://provider.test/start", { redirect: "manual" });
    expect(response.status).toBe(307);
    expect(fetch).toHaveBeenCalledTimes(1);
  });

  it.each(["anthropic", "azureanthropic", "deepseek"] as const)(
    "the actual %s SDK is wired to a non-following transport on cross-origin redirects",
    async (providerName) => {
      const fetch = vi.fn<typeof globalThis.fetch>().mockImplementation(
        async () =>
          new Response(null, {
            status: 307,
            headers: { location: "https://untrusted.test/destination" },
          }),
      );
      const options = {
        apiKey: "fake-key",
        apiBase: "https://provider.test",
        clientOptions: { fetch },
        maxRetries: 0,
      };
      const provider =
        providerName === "anthropic"
          ? new AnthropicProvider(options)
          : providerName === "azureanthropic"
            ? new AzureAnthropicProvider(options)
            : new DeepseekProvider(options);
      await expect(
        provider.messages({
          maxTokens: 10,
          messages: [{ role: "user", content: "hi" }],
          model: "test-model",
        }),
      ).rejects.toBeDefined();
      expect(fetch).toHaveBeenCalledTimes(1);
      const [input, init] = fetch.mock.calls[0] ?? [];
      expect(input instanceof Request ? input.url : input?.toString()).toContain(
        "https://provider.test",
      );
      expect(init?.redirect).toBe("manual");
      const headers = new Headers(init?.headers);
      expect(headers.get("x-api-key") ?? headers.get("api-key")).toBe("fake-key");
    },
  );
});
