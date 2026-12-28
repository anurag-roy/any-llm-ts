import { isJsonObject, isNumber, isObject, isString } from "./utils.js";
import type { ParsedChatCompletion } from "./types.js";

interface AnyLLMErrorOptions {
  cause?: unknown;
  code?: string;
  errorType?: string;
  param?: string;
  provider?: string;
  statusCode?: number;
}

export class AnyLLMError extends Error {
  readonly code: string | undefined;
  readonly errorType: string | undefined;
  readonly param: string | undefined;
  readonly provider: string | undefined;
  readonly statusCode: number | undefined;

  constructor(message: string, options: AnyLLMErrorOptions = {}) {
    super(message, { cause: options.cause });
    this.name = new.target.name;
    this.code = options.code;
    this.errorType = options.errorType;
    this.param = options.param;
    this.provider = options.provider;
    this.statusCode = options.statusCode;
  }
}

export class AuthenticationError extends AnyLLMError {}
export class ContentFilterError extends AnyLLMError {}
export class ContextLengthExceededError extends AnyLLMError {}
export class GatewayTimeoutError extends AnyLLMError {}
export class InsufficientFundsError extends AnyLLMError {}
export class InvalidRequestError extends AnyLLMError {}
export class ModelNotFoundError extends AnyLLMError {}
export class ProviderFileNotFoundError extends AnyLLMError {}
export class ProviderError extends AnyLLMError {}
export class UpstreamProviderError extends AnyLLMError {}

export class RateLimitError extends AnyLLMError {
  readonly retryAfter: string | undefined;

  constructor(message: string, options: AnyLLMErrorOptions & { retryAfter?: string } = {}) {
    super(message, options);
    this.retryAfter = options.retryAfter;
  }
}

export class MissingApiKeyError extends AnyLLMError {
  readonly envApiKey: string;

  constructor(provider: string, envApiKey: string) {
    super(
      `No ${provider} API key was provided. Pass apiKey or set the ${envApiKey} environment variable.`,
      { provider },
    );
    this.envApiKey = envApiKey;
  }
}

export class UnsupportedProviderError extends AnyLLMError {
  readonly providerKey: string;
  readonly supportedProviders: string[];

  constructor(providerKey: string, supportedProviders: string[]) {
    super(
      `Unsupported provider "${providerKey}". Supported providers: ${supportedProviders.join(", ")}.`,
    );
    this.providerKey = providerKey;
    this.supportedProviders = supportedProviders;
  }
}

export class UnsupportedOperationError extends AnyLLMError {
  readonly operation: string;

  constructor(operation: string, provider: string) {
    super(`The ${provider} provider does not support ${operation}.`, {
      provider,
    });
    this.operation = operation;
  }
}

export class InvalidModelSyntaxError extends AnyLLMError {}

export class UnsupportedParameterError extends AnyLLMError {
  readonly parameterName: string;

  constructor(parameterName: string, provider: string, additionalMessage?: string) {
    super(
      `"${parameterName}" is not supported for ${provider}` +
        (additionalMessage === undefined ? "." : `.\n${additionalMessage}`),
      { provider },
    );
    this.parameterName = parameterName;
  }
}

abstract class FinishReasonError<T> extends AnyLLMError {
  readonly completion: ParsedChatCompletion<T>;

  constructor(message: string, completion: ParsedChatCompletion<T>) {
    super(message);
    this.completion = completion;
  }
}

export class LengthFinishReasonError<T = unknown> extends FinishReasonError<T> {
  constructor(completion: ParsedChatCompletion<T>) {
    super("Could not parse response content because the length limit was reached.", completion);
  }
}

export class ContentFilterFinishReasonError<T = unknown> extends FinishReasonError<T> {
  constructor(completion: ParsedChatCompletion<T>) {
    super(
      "Could not parse response content because the request was rejected by a content filter.",
      completion,
    );
  }
}

export class BatchNotCompleteError extends AnyLLMError {
  readonly batchId: string;
  readonly batchStatus: string;

  constructor(batchId: string, batchStatus: string, provider?: string) {
    super(
      `Batch "${batchId}" is not yet complete (status: ${batchStatus}). ` +
        "Call retrieveBatch() to check the current status.",
      provider === undefined ? {} : { provider },
    );
    this.batchId = batchId;
    this.batchStatus = batchStatus;
  }
}

type RetryAfterHeaderName = "retry-after" | "Retry-After" | "retry-after-ms" | "Retry-After-Ms";

interface ErrorRecord {
  $metadata?: { httpStatusCode?: number };
  name?: string;
  "Retry-After"?: string | number;
  "Retry-After-Ms"?: string | number;
  "retry-after"?: string | number;
  "retry-after-ms"?: string | number;
  code?: string;
  error?: ErrorRecord;
  headers?: Headers | ErrorRecord;
  message?: string;
  param?: string;
  response?: ErrorRecord;
  status?: number;
  statusCode?: number;
  type?: string;
}

function asRecord(cause: unknown): ErrorRecord | undefined {
  // SAFETY: Consumers read only the optional provider-error fields declared above.
  return isObject(cause) ? cause : undefined;
}

function stringValue(value: string | undefined): string | undefined {
  return isString(value) && value.length > 0 ? value : undefined;
}

function numberValue(value: number | undefined): number | undefined {
  return isNumber(value) && Number.isFinite(value) ? value : undefined;
}

function usableHeaderValue(value: string | number | undefined): string | undefined {
  if (isString(value)) return value;
  if (isNumber(value) && Number.isInteger(value)) return String(value);
  return undefined;
}

function readHeader(
  headers: ErrorRecord["headers"],
  names: readonly RetryAfterHeaderName[],
): string | undefined {
  if (headers instanceof Headers) {
    for (const name of names) {
      const value = headers.get(name);
      if (value !== null) return value;
    }
    return undefined;
  }
  const record = asRecord(headers);
  if (record === undefined) return undefined;
  for (const name of names) {
    const value = usableHeaderValue(record[name]);
    if (value !== undefined) return value;
  }
  return undefined;
}

function headerValue(
  record: ErrorRecord | undefined,
  names: readonly RetryAfterHeaderName[],
): string | undefined {
  if (record === undefined) return undefined;
  return readHeader(record.headers, names) ?? readHeader(asRecord(record.response)?.headers, names);
}

function millisecondsToSeconds(value: string): string | undefined {
  const trimmed = value.trim();
  if (trimmed.length === 0) return undefined;
  const milliseconds = Number(trimmed);
  if (!Number.isFinite(milliseconds) || milliseconds < 0) return undefined;
  return String(milliseconds / 1000);
}

// The JavaScript Google Gen AI SDK serializes its JSON error body into ApiError.message.
function googleRetryDelay(record: ErrorRecord | undefined): string | undefined {
  if (!isString(record?.message)) return undefined;
  try {
    // SAFETY: The JSON value is validated before any fields are used.
    const body = JSON.parse(record.message) as unknown;
    if (!isJsonObject(body) || !isJsonObject(body.error) || !Array.isArray(body.error.details))
      return undefined;
    for (const detail of body.error.details) {
      if (!isJsonObject(detail) || detail["@type"] !== "type.googleapis.com/google.rpc.RetryInfo")
        continue;
      if (!isString(detail.retryDelay) || !/^\d+(?:\.\d{1,9})?s$/u.test(detail.retryDelay))
        continue;
      const seconds = Number(detail.retryDelay.slice(0, -1));
      if (Number.isFinite(seconds) && seconds <= 315_576_000_000) return String(seconds);
    }
    return undefined;
  } catch {
    return undefined;
  }
}

function retryAfterHint(record: ErrorRecord | undefined, provider: string): string | undefined {
  const retryAfter = headerValue(record, ["retry-after", "Retry-After"]);
  if (retryAfter !== undefined && retryAfter.length > 0) return retryAfter;
  const retryAfterMs = headerValue(record, ["retry-after-ms", "Retry-After-Ms"]);
  if (retryAfterMs !== undefined) return millisecondsToSeconds(retryAfterMs);
  return provider === "gemini" || provider === "vertexai" ? googleRetryDelay(record) : undefined;
}

export function normalizeProviderError(
  cause: unknown,
  provider: string,
  conversion: { fileOperation?: boolean } = {},
): AnyLLMError {
  if (cause instanceof AnyLLMError) {
    return cause;
  }

  const record = asRecord(cause);
  const nested = asRecord(record?.error);
  const response = asRecord(record?.response);
  const aws = provider === "bedrock" || provider === "sagemaker";
  const statusCode =
    numberValue(record?.status) ??
    numberValue(record?.statusCode) ??
    numberValue(nested?.status) ??
    numberValue(response?.statusCode) ??
    numberValue(response?.status) ??
    (aws ? numberValue(record?.$metadata?.httpStatusCode) : undefined);
  const code =
    stringValue(nested?.code) ??
    stringValue(record?.code) ??
    (aws ? stringValue(record?.name) : undefined);
  const param = stringValue(nested?.param) ?? stringValue(record?.param);
  const errorType = stringValue(nested?.type) ?? stringValue(record?.type);
  const message =
    stringValue(nested?.message) ??
    stringValue(record?.message) ??
    (cause instanceof Error ? cause.message : "The provider request failed.");
  const options: AnyLLMErrorOptions = { cause, provider };
  if (code !== undefined) options.code = code;
  if (errorType !== undefined) options.errorType = errorType;
  if (param !== undefined) options.param = param;
  if (statusCode !== undefined) options.statusCode = statusCode;

  if (statusCode === 401 || statusCode === 403) {
    return new AuthenticationError(message, options);
  }
  if (statusCode === 402) {
    return new InsufficientFundsError(message, options);
  }
  if (statusCode === 404) {
    return conversion.fileOperation === true
      ? new ProviderFileNotFoundError(message, options)
      : new ModelNotFoundError(message, options);
  }
  if (statusCode === 429 || (aws && statusCode === undefined && code === "ThrottlingException")) {
    const retryAfter = retryAfterHint(record, provider);
    return new RateLimitError(
      message,
      retryAfter === undefined ? options : { ...options, retryAfter },
    );
  }
  if (statusCode === 502) {
    return new UpstreamProviderError(message, options);
  }
  if (statusCode === 504) {
    return new GatewayTimeoutError(message, options);
  }
  if (statusCode !== undefined && statusCode >= 500) {
    return new ProviderError(message, options);
  }

  const lowered = `${code ?? ""} ${errorType ?? ""} ${message}`.toLowerCase();
  if (
    (lowered.includes("context") && (lowered.includes("length") || lowered.includes("token"))) ||
    lowered.includes("prompt is too long") ||
    lowered.includes("exceeds the maximum number of tokens")
  ) {
    return new ContextLengthExceededError(message, options);
  }
  if (lowered.includes("content_filter") || lowered.includes("content filter")) {
    return new ContentFilterError(message, options);
  }
  if (statusCode !== undefined && statusCode >= 400) {
    return new InvalidRequestError(message, options);
  }
  return new ProviderError(message, options);
}
