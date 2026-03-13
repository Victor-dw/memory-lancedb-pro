import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import jitiFactory from "jiti";

const jiti = jitiFactory(import.meta.url, { interopDefault: true });

function embedText(text, dim = 24) {
  const vector = Array(dim).fill(0);
  const tokens = String(text).toLowerCase().match(/[a-z0-9\u4e00-\u9fff]+/g) || [];
  for (const token of tokens) {
    let hash = 0;
    for (const char of token) hash = (hash * 33 + char.charCodeAt(0)) >>> 0;
    vector[hash % dim] += 1;
  }
  const norm = Math.sqrt(vector.reduce((sum, value) => sum + value * value, 0));
  return norm > 0 ? vector.map((value) => value / norm) : vector;
}

async function main() {
  const { MemoryStore } = jiti("../src/store.ts");
  const { createRetriever } = jiti("../src/retriever.ts");
  const { extractAtomicMemory } = jiti("../src/atomic-memory.ts");
  const { extractAutoCaptureCandidates, storeAutoCaptureCandidates } = jiti("../src/auto-capture.ts");

  const workDir = mkdtempSync(path.join(tmpdir(), "memory-lancedb-pro-capture-"));

  try {
    const store = new MemoryStore({ dbPath: path.join(workDir, "db"), vectorDim: 24 });
    const embedder = {
      async embedPassage(text) { return embedText(text); },
      async embedQuery(text) { return embedText(text); },
    };
    const retriever = createRetriever(store, embedder, {
      mode: "vector",
      rerank: "none",
      minScore: 0.1,
      hardMinScore: 0.05,
      filterNoise: false,
    });

    const messages = [
      { role: "user", content: "记住：我偏好中文、简洁、分阶段汇报。" },
      { role: "user", content: "记住：我希望进度汇报里直接给结论，不要太散。" },
      { role: "assistant", content: "我们决定 P3 先用 metadata 承载原子记忆。" },
      { role: "user", content: [{ type: "text", text: "重要：Gateway PATH 少了 node bin 会导致 skill eligibility 偏差。" }] },
      { role: "assistant", content: "好的" },
    ];

    const userOnly = extractAutoCaptureCandidates(messages, { captureAssistant: false });
    assert.equal(userOnly.length, 3);
    assert(userOnly.every((candidate) => candidate.sourceKind === "user"));
    assert.equal(
      userOnly.find((candidate) => candidate.text.includes("我希望进度汇报里直接给结论"))?.unitType,
      "preference"
    );

    const allCandidates = extractAutoCaptureCandidates(messages, { captureAssistant: true });
    assert.equal(allCandidates.length, 4);
    assert.equal(
      allCandidates.find((candidate) => candidate.text.includes("P3 先用 metadata 承载原子记忆"))?.sourceKind,
      "agent"
    );

    const stored = await storeAutoCaptureCandidates({
      candidates: allCandidates,
      store,
      embedder,
      scope: "global",
      importance: 0.7,
      limit: 4,
    });

    assert.equal(stored.length, 4);

    const storedPreference = stored.find((entry) => entry.text.includes("偏好中文、简洁、分阶段汇报"));
    const storedHopePreference = stored.find((entry) => entry.text.includes("我希望进度汇报里直接给结论"));
    const storedDecision = stored.find((entry) => entry.text.includes("P3 先用 metadata 承载原子记忆"));
    const storedEnvironment = stored.find((entry) => entry.text.includes("Gateway PATH 少了 node bin"));
    assert.equal(extractAtomicMemory(storedPreference?.metadata)?.sourceKind, "user");
    assert.equal(extractAtomicMemory(storedPreference?.metadata)?.unitType, "preference");
    assert.equal(extractAtomicMemory(storedHopePreference?.metadata)?.unitType, "preference");
    assert.equal(extractAtomicMemory(storedDecision?.metadata)?.sourceKind, "agent");
    assert.equal(extractAtomicMemory(storedDecision?.metadata)?.unitType, "decision");
    assert.equal(extractAtomicMemory(storedEnvironment?.metadata)?.sourceKind, "user");
    assert.equal(extractAtomicMemory(storedEnvironment?.metadata)?.unitType, "environment");

    const recall = await retriever.retrieve({ query: "中文 简洁 汇报 偏好", limit: 3, scopeFilter: ["global"] });
    assert(recall.length >= 1);
    assert.equal(extractAtomicMemory(recall[0].entry.metadata)?.sourceKind, "user");

    console.log("OK: auto-capture atomic validation passed");
    console.log(JSON.stringify({
      storedCount: stored.length,
      stored: stored.map((entry) => ({ id: entry.id, text: entry.text, atomic: extractAtomicMemory(entry.metadata) })),
      recallTop: { text: recall[0].entry.text, atomic: extractAtomicMemory(recall[0].entry.metadata) },
    }, null, 2));
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
}

main().catch((error) => {
  console.error("FAIL: auto-capture atomic validation failed");
  console.error(error);
  process.exit(1);
});