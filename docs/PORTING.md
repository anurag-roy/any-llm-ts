# Porting any-llm to TypeScript

## What the source project is trying to accomplish

The primary goal of `mozilla-ai/any-llm` is to remove provider selection from application logic. An application should be able to send the same conversation, tool definition, or embedding request to different LLM providers without adopting a framework, routing traffic through a proxy, or rewriting its integration for each SDK.

The source repository achieves that with four main ideas:

1. A public facade offers both stateless helper functions and reusable provider instances.
2. Provider classes isolate SDK initialization and request/response translation.
3. Responses converge on familiar OpenAI-shaped types, including streamed deltas, reasoning, and tool calls.
4. A registry turns configuration-only OpenAI-compatible services into data rather than one nearly empty class per provider.

Its breadth of operations is important, but the central value is the boundary: application code depends on `any-llm`, while provider SDK details stay behind adapters.

## What this port preserves

The TypeScript port keeps that boundary and the source project's deliberately thin character:

- It uses official SDKs instead of reimplementing HTTP clients.
- `completion({...})` is convenient for scripts and bootstrapping.
- `AnyLLM.create(provider)` creates a reusable client for production code.
- `provider:model` is supported alongside separate `provider` and `model` fields.
- OpenAI-compatible providers are registry rows with capability metadata.
- Anthropic messages, tools, tool results, reasoning, usage, and streams are normalized into the common chat types.
- Custom endpoints and custom provider adapters are first-class extension points.
- SDK errors and errors raised during stream iteration share one provider-independent hierarchy.

## Deliberate TypeScript differences

This is not a transliteration of Python classes and decorators.

| Python design                                              | TypeScript port                                                                                              |
| ---------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| Separate sync and async APIs                               | Promise-first methods only; JavaScript has no useful blocking network primitive                              |
| Snake-cased keyword arguments                              | A single camel-cased options object                                                                          |
| Runtime overload behavior                                  | Compile-time overloads and conditional streaming return types                                                |
| Abstract provider subclasses returned from `AnyLLM.create` | A stable facade composed with an internal adapter                                                            |
| Pydantic response models                                   | Structural TypeScript interfaces with normalized runtime objects                                             |
| Python iterators and async iterators                       | `AsyncIterable` for all streams                                                                              |
| Dynamic module imports based on class names                | Explicit factories in a typed registry                                                                       |
| Provider-specific `**kwargs`                               | `providerOptions` for request fields and `clientOptions` for SDK construction                                |
| Pydantic model classes for structured output               | Provider JSON-schema objects; schema-library integration can be added without coupling core to one validator |

Composition keeps the public client stable even when a provider adapter has a completely different native SDK. It also avoids the circular module initialization that a static factory on the adapter base class would create in ESM.

## Current scope

The last fully resolved source baseline is commit `4b963dfcb23b979a2061d62bff8d23ad4eeb00d3` with:

- the same 58 registered provider names and the same stateless operation set
  (`typesafe` is omitted: Python-only SDK and a `decide` API, not chat completions);
- native adapters for Anthropic, Google Gen AI, Bedrock, SageMaker, Azure AI Inference, Cohere,
  DeepSeek, DeepInfra, GitHub Models, Hugging Face, Liner, Meta, Mistral, OpenRouter, Otari, Tinfoil, Together, Voyage, and watsonx;
- normalized completions, Messages compatibility, streaming, tools, structured output, Responses,
  embeddings, models, batches, reranking, images, audio, moderation, video generation, and
  provider-hosted files;
- provider-specific request and response behavior for compatible providers rather than empty marker
  classes;
- provider tiers, prompt-cache-key policy, native Messages metadata, PDF and image capability
  metadata, normalized errors, and dual ESM/CommonJS output.

The machine-readable source manifest in `parity/python-source.json` and `tests/parity.test.ts` keep
provider names, operations, capability flags, and verification tiers from drifting. Two inherited
Python batch flags are intentionally disabled for Azure and Vertex Anthropic because those SDK
clients do not expose message batches. Voyage's inherited Messages flag is also disabled because
that SDK provides embeddings only.

### Upstream catch-up ledger and historical batches

The source manifest above records the fully resolved fixed cutoff. The separate
[`parity/upstream-sync.json`](../parity/upstream-sync.json) records the current first-parent
upstream inventory, including ported, already-covered, not-applicable and pending commits.
All 145 first-parent commits from the original baseline are dispositioned: 99 ported, 20
already covered, 26 not applicable. This is a code-and-mock-test scope, not evidence of live
provider compatibility. Future pending entries should be assessed against the
TypeScript architecture, ported when relevant, and tested before advancing the source manifest.
The December 30 batch includes Anthropic schema-failure handling, Gemini 4 and Helium thinking
levels, text-part and stop normalization, and streamed tool-call repairs for Nebius and watsonx.
Gemini tool map/set schemas were already forwarded verbatim in TypeScript; Python callable type
reflection has no TypeScript counterpart.
Prioritize credential/redirect safety and stream correctness; then review new providers,
request conversions, usage accounting, Messages bridges and docs.

This batch preserves SageMaker system messages in the chat message list, supports its
streamed tool-call fragments, maps the Google Gen AI retry hint from its JavaScript JSON error,
keeps Gemini cached-audio usage, preserves Azure streamed tool indexes, and corrects
Hugging Face reasoning controls and Together video resolution casing. No live provider
tests are claimed; the package's tests use mock clients.

The second batch hardens redirects in library-created Anthropic-family SDKs and the Azure
JS inference pipeline. It refuses cross-origin redirects rather than forwarding credentials
to a redirect target. Same-origin HTTP redirects remain supported by the Anthropic fetch
wrapper; explicit manual redirects remain manual. Custom SDK instances and transports must
honor their own redirect security contract. At the time of that batch the installed Google Gen AI SDK had no public redirect hook. The ninth
batch updates it to the first supported same-major version and resolves the issue.

Completion streams on OpenAI-compatible adapters, Azure and Hugging Face now report naturally
exhausted unfinished choices as provider errors while allowing a caller to cancel. A trailing
usage event cannot reopen a finished choice. Anthropic-family native streams similarly require
`message_stop` upon natural exhaustion. Error payloads arriving as OpenAI-compatible stream
events are mapped to provider errors rather than empty chunks. These checks do not prove a
live provider's transport behavior.

The third catch-up batch adds Sarvam and Verda (58 registered providers including these
post-baseline additions). Sarvam uses the existing OpenAI-compatible SDK wire format for its
versioned REST API, with subscription-key authentication and origin-bound requests, not a Python
SDK dependency. Verda is a registry-defined compatible provider. The reconciled parity manifest includes both providers; neither adapter has been
verified against a live provider by this run.

The fourth batch updates the Groq, Nebius, MiniMax, Together, xAI and Ollama provider contracts;
allows clients to opt out of configured environment API keys; and improves SDK-shaped AWS errors,
explicit cache-read zero counts, and normalized cached/reasoning-token details. Hugging Face and
watsonx streams retain one completion ID, and watsonx rejects naturally exhausted unfinished
choices. The reconciled capability matrix includes MiniMax vision.

The fifth catch-up batch covers Bedrock Converse and Pegasus, Liner and Otari completion stream
termination, plus native Gemini finish reasons and empty-page model pagination. Bedrock now
translates cache marks to limited checkpoints, validates replayed assistant parts, and implements
Ergo, Nova 2 Lite and Grok reasoning wire formats, native Ergo JSON schema and local stop cutting.
Bedrock and SageMaker encode requested base64 embeddings using the common float32 helper.

The sixth catch-up batch covers Messages bridge replay, PDF and search-result conversion,
per-call stream identity, typed safeguards on native Anthropic requests and verdicts, Responses
incomplete stop reasons, strict tool declarations and structured-output commentary. Anthropic
server tool events stay separate from client tool calls; server usage and native declarations
are retained, and batch records forward tool/stop/thinking options. Mistral replays normalized
reasoning as native thinking content. The bridge thinking marker is a synthetic client-side
identifier, not an authenticated signature, and is stripped before provider dispatch.

The seventh catch-up batch adds Gemini content-part embedding inputs, usage fallback via
countTokens, normalized grounded citations, assistant text/refusal replay and complete batch
tool/output options. Cohere batches text-only lists with per-index validation; SambaNova,
Together and LM Studio return locally encoded float32 base64 data without forwarding an unsupported
encoding parameter; SageMaker accepts bare TEI vectors. Voyage API-base handling is covered by
SDK wire regression.

The eighth catch-up batch adds Mistral seed, service tier, reasoning effort and narrow pre-stream
sampling retry; SageMaker incremental streaming records and usage-only chunks; XML trailing
choice ordering; the Inception wind-down warning and clearer provider errors.

The ninth batch completes the fixed inventory. @google/genai 2.23.0 introduces public
HttpOptions.fetch (the first 2.x version with that hook); library-created Gemini and Vertex
clients wrap the configured/default fetch to block cross-origin redirects. Interactions and
credential-bearing direct file/video downloads also reject redirects. Injected SDK instances
remain caller-owned. Tinfoil routing labels are intentionally plaintext to the proxy, while
completion bodies still traverse enclave-attested transport. Model listing uses a separate
public HTTPS catalog and verification remains lazy. AWS Converse cancellation aborts the owned
HTTP request, including pre-first-read and in-flight reads. Explicit close()/async disposal
releases library-owned SDK clients that expose a public close or destroy operation; injected
clients remain caller-owned. Video polling applies one budget across requests and waits.

## Adding the next native adapter

1. Extend `BaseProvider` and implement `completion`.
2. Translate the provider's native messages and tools at the adapter boundary.
3. Normalize non-streaming and streaming output into `ChatCompletion` and `ChatCompletionChunk`.
4. Override only operations the native SDK actually supports.
5. Add conservative `ProviderMetadata` and register a factory.
6. Cover request conversion, response conversion, every stream event used, tool calls, and error paths with SDK-mocked unit tests.
7. Add credential-gated integration tests before advertising live verification.

When the Python source adds another provider or operation, update the parity manifest first. That
makes the missing surface explicit before implementing the next adapter.
