// Exercise the browser entry point against generated web glue, not wasm-bindgen's separate Node glue.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { basename } from "node:path";
import { fileURLToPath } from "node:url";

const mode = process.argv[2];
assert(["relaxed", "simd", "scalar", "fallback"].includes(mode), "pass an engine variant or fallback");
const folder = process.argv[3] ?? "site";
assert(["site", "docs"].includes(folder), "pass site or docs");
const url = new URL(`../${folder}/worker.js`, import.meta.url);
if (mode !== "fallback") url.searchParams.set("engine", mode);
const worker = await import(url);
const files = [];
globalThis.fetch = async (input) => {
  const file = fileURLToPath(input);
  files.push(basename(file));
  if (mode === "fallback" && files.length === 1) return new Response("first engine unavailable", { status: 404 });
  return new Response(readFileSync(file), { headers: { "Content-Type": "application/wasm" } });
};
const [hello, info] = await Promise.all([
  worker.handle({ id: 1, op: "hello" }),
  worker.handle({ id: 2, op: "describe", text: "x,y\n1,2\n3,4\n" }),
]);
const expected = mode === "fallback" ? "simd" : mode;
assert.equal(hello.ok, true, hello.error);
assert.equal(hello.result.build, expected);
assert.equal(info.ok, true, info.error);
assert.deepEqual(files, mode === "fallback" ? [worker.BUILDS.relaxed, worker.BUILDS.simd] : [worker.BUILDS[mode]]);
console.log(`ok ${folder}/${mode}: ${expected} engine loaded, expected downloads only, and concurrent requests succeeded`);
