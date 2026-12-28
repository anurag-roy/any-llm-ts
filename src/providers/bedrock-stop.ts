import { iterateClosing, isString, produceClosingAsyncIterable } from "../utils.js";
import type { ChatCompletion, ChatCompletionChunk } from "../types.js";

export function earliestStop(text: string, stops: string[]): number | undefined {
  const matches = stops.map((stop) => text.indexOf(stop)).filter((index) => index >= 0);
  return matches.length === 0 ? undefined : Math.min(...matches);
}

function unresolvedTail(text: string, stops: string[]): number {
  const longest = Math.max(...stops.map((stop) => stop.length));
  for (let i = Math.max(0, text.length - longest + 1); i < text.length; i++) {
    const suffix = text.slice(i);
    if (stops.some((stop) => suffix.length < stop.length && stop.startsWith(suffix))) return i;
  }
  return text.length;
}

export function cutAtStop(completion: ChatCompletion, stops: string[]): ChatCompletion {
  for (const choice of completion.choices) {
    if (!isString(choice.message.content)) continue;
    const match = earliestStop(choice.message.content, stops);
    if (match !== undefined) {
      choice.message.content = choice.message.content.slice(0, match);
      delete choice.message.toolCalls;
      choice.finishReason = "stop";
    }
  }
  return completion;
}

/** Hold only an undecided suffix; continue consuming the source to retain actual billed usage. */
export function cutStreamAtStop(
  stream: AsyncIterable<ChatCompletionChunk>,
  stops: string[],
): AsyncIterable<ChatCompletionChunk> {
  return produceClosingAsyncIterable(stream, async function* (source) {
    let pending = "";
    let stopped = false;
    for await (const chunk of iterateClosing(source)) {
      const choice = chunk.choices[0];
      if (choice === undefined) {
        yield chunk;
        continue;
      }
      const delta = choice.delta;
      if (stopped) {
        delete delta.content;
        delete delta.reasoning;
        delete delta.toolCalls;
        if (choice.finishReason !== null) choice.finishReason = "stop";
        if (choice.finishReason !== null || chunk.usage !== undefined) yield chunk;
        continue;
      }
      pending += delta.content ?? "";
      const textOver = (delta.toolCalls?.length ?? 0) > 0 || choice.finishReason !== null;
      const settled = textOver ? pending.length : unresolvedTail(pending, stops);
      const match = earliestStop(pending, stops);
      if (match !== undefined && match <= settled) {
        const text = pending.slice(0, match);
        delta.content = text.length > 0 ? text : null;
        delete delta.toolCalls;
        pending = "";
        stopped = true;
        if (choice.finishReason !== null) choice.finishReason = "stop";
      } else {
        const text = pending.slice(0, settled);
        delta.content = text.length > 0 ? text : null;
        pending = pending.slice(settled);
      }
      yield chunk;
    }
  });
}
