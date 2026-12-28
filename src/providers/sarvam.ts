import OpenAI, { type ClientOptions } from "openai";
import { MissingApiKeyError } from "../errors.js";
import { originBoundFetch } from "../redirects.js";
import type { CompletionParams, ProviderOptions } from "../types.js";
import { getEnvironmentVariable, includeWhen, resolvedMaxRetries } from "../utils.js";
import { OpenAIProvider, type OpenAIProviderConfig } from "./openai.js";

const config: OpenAIProviderConfig = {
  apiBase: "https://api.sarvam.ai",
  capabilities: {
    completion: true,
    embedding: false,
    listModels: true,
    messages: true,
    moderation: false,
    pdfInput: false,
    reasoning: true,
    responses: false,
    streaming: true,
    vision: false,
  },
  documentationUrl: "https://docs.sarvam.ai/",
  envApiBase: "SARVAM_API_BASE",
  envApiKey: "SARVAM_API_KEY",
  name: "sarvam",
  supportsCompletionN: false,
};

/** Sarvam v2 uses OpenAI's JSON/SSE format, but requires subscription-key authentication. */
export class SarvamProvider extends OpenAIProvider {
  constructor(options: ProviderOptions = {}) {
    const apiKey = options.apiKey ?? getEnvironmentVariable(config.envApiKey);
    if (apiKey === undefined) throw new MissingApiKeyError("sarvam", "SARVAM_API_KEY");
    const apiBase = (
      options.apiBase ??
      getEnvironmentVariable(config.envApiBase) ??
      "https://api.sarvam.ai"
    ).replace(/\/+$/u, "");
    const versionedBase = apiBase.endsWith("/v2") ? apiBase : `${apiBase}/v2`;
    const origin = new URL(versionedBase).origin;
    // SAFETY: ProviderOptions.clientOptions supplies this adapter's SDK options.
    const sdkOptions = (options.clientOptions ?? {}) as ClientOptions;
    const safeFetch = originBoundFetch(sdkOptions.fetch);
    const maxRetries = resolvedMaxRetries(options);
    const client = new OpenAI({
      ...sdkOptions,
      apiKey,
      baseURL: versionedBase,
      ...includeWhen(maxRetries !== undefined, { maxRetries }),
      fetch: async (input, init) => {
        const url = new URL(input instanceof Request ? input.url : String(input));
        if (url.origin !== origin)
          throw new TypeError("Sarvam request origin does not match API base.");
        const headers = new Headers(
          init?.headers ?? (input instanceof Request ? input.headers : undefined),
        );
        headers.delete("authorization");
        headers.set("api-subscription-key", apiKey);
        return safeFetch(input, { ...init, headers });
      },
    });
    super(config, { ...options, apiBase }, client);
  }

  protected override completionRequest(params: CompletionParams) {
    // Sarvam uses reasoning_content, but does not understand any-llm-ts's extra_content.
    const messages = params.messages.map(({ extraContent: _extraContent, ...message }) => ({
      ...message,
      ...includeWhen(message.toolCalls !== undefined, {
        toolCalls: message.toolCalls?.map(({ extraContent: _toolExtraContent, ...tool }) => tool),
      }),
    }));
    const request = super.completionRequest({ ...params, messages });
    const limit = params.maxTokens ?? params.maxCompletionTokens;
    delete request.max_completion_tokens;
    if (limit !== undefined) Object.assign(request, { max_tokens: limit });
    if (params.stream !== true) delete request.stream_options;
    return request;
  }
}
