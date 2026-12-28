import { isNumber, isObject, parseJsonObject } from "./utils.js";
import type { CompletionUsage, JsonObject } from "./types.js";

/** Carry explicit cache and reasoning counts, including zero, without discarding provider fields. */
export function withUsageDetails(normalized: CompletionUsage, usage: JsonObject): CompletionUsage {
  const completionTokensDetails = usage.completion_tokens_details ?? usage.completionTokensDetails;
  const promptTokensDetails = usage.prompt_tokens_details ?? usage.promptTokensDetails;
  if (isObject(completionTokensDetails)) {
    normalized.completionTokensDetails = parseJsonObject(completionTokensDetails);
  }
  if (isObject(promptTokensDetails)) {
    normalized.promptTokensDetails = parseJsonObject(promptTokensDetails);
  }
  const reasoningTokens =
    normalized.completionTokensDetails?.reasoningTokens ??
    normalized.completionTokensDetails?.reasoning_tokens;
  if (isNumber(reasoningTokens) && normalized.completionTokensDetails !== undefined) {
    normalized.completionTokensDetails.reasoningTokens = reasoningTokens;
  }
  const detailsCached =
    normalized.promptTokensDetails?.cachedTokens ?? normalized.promptTokensDetails?.cached_tokens;
  const cachedTokens =
    detailsCached ?? usage.cached_tokens ?? usage.cachedTokens ?? usage.prompt_cache_hit_tokens;
  if (isNumber(cachedTokens)) {
    if (normalized.promptTokensDetails === undefined) {
      normalized.promptTokensDetails = { cachedTokens };
    } else {
      normalized.promptTokensDetails.cachedTokens = cachedTokens;
    }
  }
  return normalized;
}
