import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";

import { Command } from "commander";
import jitiFactory from "jiti";

const jiti = jitiFactory(import.meta.url, { interopDefault: true });

function embedText(text, dim = 24) {
  const vector = Array(dim).fill(0);
  const tokens = String(text).toLowerCase().match(/[a-z0-9\u4e00-\u9fff]+/g) || [];
  for (const token of tokens) {
    let hash = 0;
    for (const char of token) hash = (hash * 31 + char.charCodeAt(0)) >>> 0;
    vector[hash % dim] += 1;
  }
  const norm = Math.sqrt(vector.reduce((sum, value) => sum + value * value, 0));
  return norm > 0 ? vector.map((value) => value / norm) : vector;
}

async function buildContext(dbPath) {
  const { MemoryStore } = jiti("../src/store.ts");
  const { createRetriever } = jiti("../src/retriever.ts");
  const { createScopeManager } = jiti("../src/scopes.ts");

  const store = new MemoryStore({ dbPath, vectorDim: 24 });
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
  const scopeManager = createScopeManager({ default: "global" });
  return { store, retriever, scopeManager, migrator: {}, embedder };
}

async function runCli(context, argv, capture) {
  const { createMemoryCLI } = jiti("../cli.ts");
  const program = new Command();
  program.exitOverride();
  createMemoryCLI(context)({ program });

  const originalLog = console.log;
  try {
    console.log = (...args) => capture.push(args.join(" "));
    await program.parseAsync(argv);
  } finally {
    console.log = originalLog;
  }
}

async function main() {
  const { buildAtomicMemoryMetadata, extractAtomicMemory } = jiti("../src/atomic-memory.ts");

  const workDir = mkdtempSync(path.join(tmpdir(), "memory-lancedb-pro-roundtrip-"));
  try {
    const sourceDb = path.join(workDir, "source-db");
    const targetDb = path.join(workDir, "target-db");
    const exportFile = path.join(workDir, "export.json");

    const source = await buildContext(sourceDb);
    const target = await buildContext(targetDb);

    await source.store.store({
      text: "Decision: keep Phase 3 small and validate before entering Phase 4.",
      vector: embedText("Decision: keep Phase 3 small and validate before entering Phase 4."),
      importance: 0.93,
      category: "decision",
      scope: "agent:main",
      metadata: buildAtomicMemoryMetadata("decision", {
        unitType: "decision",
        sourceKind: "agent",
        confidence: 0.93,
        sourceRef: "p3-roundtrip",
        tags: ["phase3", "validation"],
      }),
    });

    await source.store.store({
      text: "Environment fact: the local shell is zsh.",
      vector: embedText("Environment fact: the local shell is zsh."),
      importance: 1,
      category: "fact",
      scope: "global",
      metadata: buildAtomicMemoryMetadata("fact", {
        unitType: "environment",
        sourceKind: "tool",
        confidence: 1,
        sourceRef: "shell-check",
      }),
    });

    const exportLogs = [];
    await runCli(source, ["node", "openclaw", "memory-pro", "export", "--output", exportFile], exportLogs);
    assert(exportLogs.some((line) => line.includes("Exported 2 memories")));

    const exported = JSON.parse(readFileSync(exportFile, "utf-8"));
    assert.equal(exported.count, 2);
    const exportedDecision = exported.memories.find((memory) => memory.text.includes("Phase 3 small"));
    const exportedEnvironment = exported.memories.find((memory) => memory.text.includes("local shell is zsh"));
    assert(exportedDecision && exportedEnvironment, "expected exported decision and environment memories");
    assert.equal(extractAtomicMemory(exportedEnvironment.metadata)?.unitType, "environment");
    assert.equal(extractAtomicMemory(exportedDecision.metadata)?.unitType, "decision");

    const importLogs = [];
    await runCli(target, ["node", "openclaw", "memory-pro", "import", exportFile], importLogs);
    assert(importLogs.some((line) => line.includes("Import completed: 2 imported, 0 skipped")));

    const imported = await target.store.list(undefined, undefined, 10, 0);
    assert.equal(imported.length, 2);
    const importedDecision = imported.find((entry) => entry.text.includes("Phase 3 small"));
    const importedEnvironment = imported.find((entry) => entry.text.includes("local shell is zsh"));
    assert(importedDecision && importedEnvironment, "expected imported decision and environment memories");
    assert.equal(extractAtomicMemory(importedEnvironment.metadata)?.unitType, "environment");
    assert.equal(extractAtomicMemory(importedEnvironment.metadata)?.sourceKind, "tool");
    assert.equal(extractAtomicMemory(importedDecision.metadata)?.unitType, "decision");
    assert.equal(extractAtomicMemory(importedDecision.metadata)?.sourceRef, "p3-roundtrip");
    assert.equal(importedEnvironment.scope, "global");
    assert.equal(importedDecision.scope, "agent:main");

    const stats = await target.store.stats();
    assert.equal(stats.atomicCount, 2);
    assert.equal(stats.atomicUnitTypeCounts.environment, 1);
    assert.equal(stats.atomicUnitTypeCounts.decision, 1);

    console.log("OK: import/export atomic roundtrip passed");
    console.log(JSON.stringify({
      exportCount: exported.count,
      importedCount: imported.length,
      importedScopes: imported.map((entry) => entry.scope),
      importedAtomic: imported.map((entry) => extractAtomicMemory(entry.metadata)),
    }, null, 2));
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
}

main().catch((error) => {
  console.error("FAIL: import/export atomic roundtrip failed");
  console.error(error);
  process.exit(1);
});