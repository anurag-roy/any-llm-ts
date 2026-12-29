---
"any-llm-ts": minor
---

Fix TypeScript CommonJS consumers by resolving the CommonJS declaration file separately from the ESM declaration file. Correct the supported Node.js versions to match provider SDK requirements: Node.js 22.23.4+ within 22.x, 24.22.1+ within 24.x, or 26.12.1+. Node.js 20 is no longer supported.
