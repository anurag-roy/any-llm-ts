// The Anthropic SDK passes provider-specific API keys as headers that Fetch does
// not remove when following a cross-origin redirect. Keep redirects on the
// original origin instead of forwarding a credential-bearing request elsewhere.
type Fetch = typeof globalThis.fetch;

const redirectStatuses = new Set([301, 302, 303, 307, 308]);

export function originBoundFetch(fetchImplementation: Fetch = globalThis.fetch): Fetch {
  return async (input, init) => {
    const initial = input instanceof Request ? input.url : String(input);
    let url = new URL(initial);
    let target: Request | string | URL = input;
    let options = { ...init, redirect: "manual" as const };
    const originalRedirect =
      init?.redirect ?? (input instanceof Request ? input.redirect : "follow");
    const originalOrigin = url.origin;
    let method = (init?.method ?? (input instanceof Request ? input.method : "GET")).toUpperCase();
    for (let hop = 0; hop <= 20; hop += 1) {
      const response = await fetchImplementation(target, options);
      if (!redirectStatuses.has(response.status)) return response;
      // Preserve explicit manual semantics. Error semantics must not follow.
      if (originalRedirect === "manual") return response;
      const location = response.headers.get("location");
      if (location === null && originalRedirect !== "error") return response;
      let next: URL | undefined;
      if (location !== null) {
        try {
          next = new URL(location, url);
        } catch {
          // An invalid Location must not fall back to automatic redirection.
        }
      }
      await response.body?.cancel();
      if (
        originalRedirect === "error" ||
        next === undefined ||
        next.origin !== originalOrigin ||
        next.username !== "" ||
        next.password !== ""
      ) {
        throw new TypeError("Provider redirect blocked: only same-origin redirects are allowed.");
      }
      if (hop === 20) throw new TypeError("Provider redirect limit exceeded.");
      const rewrite =
        ((response.status === 301 || response.status === 302) && method === "POST") ||
        (response.status === 303 && method !== "GET" && method !== "HEAD");
      if (rewrite) {
        method = "GET";
        const headers = new Headers(
          init?.headers ?? (input instanceof Request ? input.headers : undefined),
        );
        for (const header of [
          "content-encoding",
          "content-language",
          "content-length",
          "content-location",
          "content-type",
        ])
          headers.delete(header);
        options = { ...options, body: null, headers, method };
      } else if (
        options.body instanceof ReadableStream ||
        (input instanceof Request && input.body !== null && init?.body === undefined)
      ) {
        // Fetch cannot safely replay an already-consumed streaming body on 307/308.
        throw new TypeError("Provider redirect cannot replay a streaming request body.");
      } else {
        options = { ...options, method };
        if (input instanceof Request && init?.headers === undefined)
          options.headers = input.headers;
      }
      // Preserve the caller's request signal for subsequent hops.
      if (input instanceof Request && init?.signal === undefined) options.signal = input.signal;
      url = next;
      target = url;
    }
    throw new TypeError("Provider redirect limit exceeded.");
  };
}
