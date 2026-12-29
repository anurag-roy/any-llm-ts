import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import console from "node:console";
import { mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import process from "node:process";
import { fileURLToPath, URL } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const npm = process.env.npm_execpath;
assert.ok(npm, "Run this script using npm run package:check.");

const temp = mkdtempSync(join(tmpdir(), "any-llm-ts-package-"));
try {
  // Pack the built artifact rather than testing source files or workspace resolution.
  execFileSync(process.execPath, [npm, "pack", "--ignore-scripts", "--pack-destination", temp], {
    cwd: root,
    stdio: "inherit",
  });
  const archives = readdirSync(temp).filter((name) => name.endsWith(".tgz"));
  assert.equal(archives.length, 1);
  const archive = archives[0];
  assert.ok(archive);

  const consumer = join(temp, "consumer");
  mkdirSync(consumer);
  writeFileSync(
    join(consumer, "package.json"),
    JSON.stringify({ name: "any-llm-ts-package-check", version: "1.0.0", private: true }),
  );
  execFileSync(
    process.execPath,
    [
      npm,
      "install",
      "--engine-strict",
      "--ignore-scripts",
      "--no-audit",
      "--no-fund",
      "--no-package-lock",
      "--save-exact",
      join(temp, archive),
    ],
    { cwd: consumer, stdio: "inherit" },
  );

  // Runtime and declaration resolution are separate contracts; check both without calling a provider.
  writeFileSync(
    join(consumer, "esm.mjs"),
    'import assert from "node:assert/strict";\nimport { completion } from "any-llm-ts";\nassert.equal(typeof completion, "function");\n',
  );
  writeFileSync(
    join(consumer, "cjs.cjs"),
    'const assert = require("node:assert/strict");\nconst { completion } = require("any-llm-ts");\nassert.equal(typeof completion, "function");\n',
  );
  writeFileSync(
    join(consumer, "esm.mts"),
    'import { completion } from "any-llm-ts";\nexport const completionFn: typeof completion = completion;\n',
  );
  writeFileSync(
    join(consumer, "cjs.cts"),
    'import sdk = require("any-llm-ts");\nexport const completionFn: typeof sdk.completion = sdk.completion;\n',
  );

  for (const file of ["esm.mjs", "cjs.cjs"]) {
    execFileSync(process.execPath, [file], { cwd: consumer, stdio: "inherit" });
  }
  const tsc = join(root, "node_modules", "typescript", "bin", "tsc");
  for (const mode of ["node16", "nodenext"]) {
    execFileSync(
      process.execPath,
      [
        tsc,
        "--noEmit",
        "--strict",
        "--skipLibCheck",
        "--module",
        mode,
        "--moduleResolution",
        mode,
        "esm.mts",
        "cjs.cts",
      ],
      { cwd: consumer, stdio: "inherit" },
    );
  }

  console.log(
    "Packed consumer: strict install, ESM/CommonJS runtime and TypeScript checks passed.",
  );
} finally {
  rmSync(temp, { recursive: true, force: true });
}
