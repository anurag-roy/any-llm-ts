import { describe, expect, it } from "vitest";

import {
  AnyLLMError,
  AuthenticationError,
  ContentFilterError,
  ContextLengthExceededError,
  GatewayTimeoutError,
  InsufficientFundsError,
  InvalidRequestError,
  ModelNotFoundError,
  ProviderError,
  ProviderFileNotFoundError,
  RateLimitError,
  UpstreamProviderError,
} from "../src/index.js";
import { normalizeProviderError } from "../src/errors.js";

describe("provider error normalization", () => {
  it.each([
    [401, AuthenticationError],
    [403, AuthenticationError],
    [402, InsufficientFundsError],
    [404, ModelNotFoundError],
    [400, InvalidRequestError],
    [500, ProviderError],
    [502, UpstreamProviderError],
    [504, GatewayTimeoutError],
  ])("maps HTTP %i to %s", (status, ErrorType) => {
    const original = {
      error: {
        code: "bad",
        message: "Request failed",
        param: "model",
        type: "api",
      },
      status,
    };
    const normalized = normalizeProviderError(original, "test");
    expect(normalized).toBeInstanceOf(ErrorType);
    expect(normalized).toMatchObject({
      code: "bad",
      errorType: "api",
      message: "Request failed",
      param: "model",
      provider: "test",
      statusCode: status,
    });
    expect(normalized.cause).toBe(original);
  });

  it("recognizes AWS JS service and stream exception metadata", () => {
    expect(
      normalizeProviderError(
        Object.assign(new Error("denied"), {
          name: "AccessDeniedException",
          $metadata: { httpStatusCode: 403 },
        }),
        "bedrock",
      ),
    ).toMatchObject({
      name: "AuthenticationError",
      code: "AccessDeniedException",
      statusCode: 403,
    });
    expect(
      normalizeProviderError(
        Object.assign(new Error("slow"), {
          name: "ThrottlingException",
          $metadata: { httpStatusCode: 429 },
        }),
        "sagemaker",
      ),
    ).toBeInstanceOf(RateLimitError);
    expect(
      normalizeProviderError(
        Object.assign(new Error("slow"), { name: "ThrottlingException" }),
        "bedrock",
      ),
    ).toBeInstanceOf(RateLimitError);
  });

  it("classifies file-operation 404s as ProviderFileNotFoundError", () => {
    const normalized = normalizeProviderError(
      { message: "File not found", status: 404 },
      "anthropic",
      {
        fileOperation: true,
      },
    );
    expect(normalized).toBeInstanceOf(ProviderFileNotFoundError);
    expect(normalized.statusCode).toBe(404);
    expect(normalizeProviderError({ message: "missing", status: 404 }, "anthropic")).toBeInstanceOf(
      ModelNotFoundError,
    );
  });

  it("preserves retry-after details on rate limits", () => {
    const normalized = normalizeProviderError(
      {
        headers: new Headers({ "retry-after": "12" }),
        message: "Slow down",
        statusCode: 429,
      },
      "test",
    );
    expect(normalized).toBeInstanceOf(RateLimitError);
    // SAFETY: This test double implements the provider surface exercised by this test.
    expect((normalized as RateLimitError).retryAfter).toBe("12");

    // SAFETY: This test double implements the provider surface exercised by this test.
    const fromRecord = normalizeProviderError(
      {
        headers: { "retry-after": "Wed, 21 Oct 2026 07:28:00 GMT" },
        message: "Slow down",
        status: 429,
      },
      "test",
    ) as RateLimitError;
    expect(fromRecord.retryAfter).toBe("Wed, 21 Oct 2026 07:28:00 GMT");
  });

  it.each([
    [{ "retry-after-ms": "1500" }, "1.5"],
    [{ "Retry-After-Ms": "2000" }, "2"],
    [{ "retry-after-ms": 250 }, "0.25"],
    [{ "retry-after-ms": "0" }, "0"],
    [{ "retry-after": "30", "retry-after-ms": "1500" }, "30"],
  ])("falls back to retry-after-ms when retry-after is absent: %j", (headers, expected) => {
    const normalized = normalizeProviderError(
      {
        headers,
        message: "Rate limit exceeded",
        status: 429,
      },
      "openai",
    );
    expect(normalized).toBeInstanceOf(RateLimitError);
    // SAFETY: This test double implements the provider surface exercised by this test.
    expect((normalized as RateLimitError).retryAfter).toBe(expected);
  });

  it("prefers Retry-After on the response over retry-after-ms on the error", () => {
    const normalized = normalizeProviderError(
      {
        headers: { "retry-after-ms": "1500" },
        message: "slow down",
        response: { headers: { "retry-after": "9" } },
        status: 429,
      },
      "test",
    );
    expect(normalized).toBeInstanceOf(RateLimitError);
    // SAFETY: This test double implements the provider surface exercised by this test.
    expect((normalized as RateLimitError).retryAfter).toBe("9");
  });

  it.each(["soon", "-5", "nan", "inf", "", true, 1.5, {}])(
    "ignores unusable retry-after-ms values: %j",
    (value) => {
      const normalized = normalizeProviderError(
        {
          headers: { "retry-after-ms": value },
          message: "Rate limit exceeded",
          status: 429,
        },
        "openai",
      );
      expect(normalized).toBeInstanceOf(RateLimitError);
      // SAFETY: This test double implements the provider surface exercised by this test.
      expect((normalized as RateLimitError).retryAfter).toBeUndefined();
    },
  );

  it.each([
    ["20s", "20"],
    ["0.125s", "0.125"],
    ["0s", "0"],
    ["-1s", undefined],
    ["soon", undefined],
  ])("maps Gemini's JSON RetryInfo for %s", (delay, expected) => {
    const message = JSON.stringify({
      error: {
        details: [{ "@type": "type.googleapis.com/google.rpc.RetryInfo", retryDelay: delay }],
      },
    });
    const err = normalizeProviderError({ message, status: 429 }, "gemini");
    expect(err).toBeInstanceOf(RateLimitError);
    if (err instanceof RateLimitError) expect(err.retryAfter).toBe(expected);
    const withHeader = normalizeProviderError(
      { message, status: 429, headers: { "retry-after": "42" } },
      "gemini",
    );
    if (withHeader instanceof RateLimitError) expect(withHeader.retryAfter).toBe("42");
  });

  it("recognizes context and content-filter errors without a status", () => {
    expect(
      normalizeProviderError(new Error("Maximum context token length exceeded"), "test"),
    ).toBeInstanceOf(ContextLengthExceededError);
    expect(
      normalizeProviderError(new Error("prompt is too long: 200000 tokens"), "anthropic"),
    ).toBeInstanceOf(ContextLengthExceededError);
    expect(
      normalizeProviderError(
        new Error("The input token count exceeds the maximum number of tokens allowed."),
        "gemini",
      ),
    ).toBeInstanceOf(ContextLengthExceededError);
    expect(
      normalizeProviderError({ code: "content_filter", message: "Blocked" }, "test"),
    ).toBeInstanceOf(ContentFilterError);
  });

  it("falls back to a provider error and stringifies unknown values", () => {
    expect(normalizeProviderError("boom", "test")).toMatchObject({
      message: "The provider request failed.",
      provider: "test",
    });
    expect(
      normalizeProviderError({ error: { message: "nested", status: 503 } }, "test"),
    ).toMatchObject({
      message: "nested",
      statusCode: 503,
    });
  });

  it("reads the HTTP status off an attached response object", () => {
    const aiohttpStyle = {
      message: "Invalid request",
      response: { status: 400 },
    };
    expect(normalizeProviderError(aiohttpStyle, "gemini")).toMatchObject({
      message: "Invalid request",
      provider: "gemini",
      statusCode: 400,
    });
    expect(normalizeProviderError(aiohttpStyle, "gemini")).toBeInstanceOf(InvalidRequestError);

    const withStatusCode = {
      message: "Invalid request",
      response: { status: 500, statusCode: 400 },
    };
    expect(normalizeProviderError(withStatusCode, "gemini")).toMatchObject({
      statusCode: 400,
    });
    expect(normalizeProviderError(withStatusCode, "gemini")).toBeInstanceOf(InvalidRequestError);
  });

  it("does not wrap an AnyLLMError twice", () => {
    const original = new AnyLLMError("already normalized");
    expect(normalizeProviderError(original, "test")).toBe(original);
  });
});
