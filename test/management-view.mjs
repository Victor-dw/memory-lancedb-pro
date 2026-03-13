import assert from "node:assert/strict";
import { existsSync, mkdtempSync, rmSync } from "node:fs";
import Module from "node:module";
import { tmpdir } from "node:os";
import path from "node:path";

import { Command } from "commander";
import jitiFactory from "jiti";

const jiti = jitiFactory(import.meta.url, { interopDefault: true });

function ensureOpenClawSdkResolution() {
  const candidates = [
    path.resolve(path.dirname(process.execPath), "../lib/node_modules"),
    path.resolve(process.env.HOME || "", ".local/node-v22.22.0/lib/node_modules"),
  ];
  const found = candidates.find((dir) => existsSync(path.join(dir, "openclaw")));
  if (!found) return;

  const current = (process.env.NODE_PATH || "")
    .split(path.delimiter)
    .filter(Boolean);
  if (!current.includes(found)) {
    process.env.NODE_PATH = [...current, found].join(path.delimiter);
    Module._initPaths();
  }
}

ensureOpenClawSdkResolution();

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

function createFakeApi() {
  const tools = new Map();
  return {
    tools,
    registerTool(definition) {
      tools.set(definition.name, definition);
    },
  };
}

async function main() {
  const { MemoryStore } = jiti("../src/store.ts");
  const { createRetriever } = jiti("../src/retriever.ts");
  const { createScopeManager } = jiti("../src/scopes.ts");
  const { registerMemoryStoreTool, registerMemoryListTool, registerMemoryStatsTool } = jiti("../src/tools.ts");
  const { createMemoryCLI } = jiti("../cli.ts");

  const workDir = mkdtempSync(path.join(tmpdir(), "memory-lancedb-pro-management-"));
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
    const scopeManager = createScopeManager({ default: "global" });

    const api = createFakeApi();
    const toolContext = { store, retriever, scopeManager, embedder, agentId: "main" };
    registerMemoryStoreTool(api, toolContext);
    registerMemoryListTool(api, toolContext);
    registerMemoryStatsTool(api, toolContext);

    const memoryStore = api.tools.get("memory_store");
    const memoryList = api.tools.get("memory_list");
    const memoryStats = api.tools.get("memory_stats");
    assert(memoryStore && memoryList && memoryStats, "management tools should be registered");

    await memoryStore.execute("store-1", {
      text: "Victor prefers concise Chinese progress updates with clear stage summaries.",
      category: "preference",
      importance: 0.9,
      atomic: { unitType: "preference", sourceKind: "user", confidence: 0.95, tags: ["reporting"] },
    });
    await memoryStore.execute("store-2", {
      text: "Decision: Phase 3 should use metadata as the minimal atomic memory carrier.",
      category: "decision",
      importance: 0.92,
      atomic: { unitType: "decision", sourceKind: "agent", confidence: 0.92, sourceRef: "planning" },
    });

    const listResult = await memoryList.execute("list-test", { limit: 10 });
    assert.equal(listResult.details.count, 2);
    assert.equal(listResult.details.memories[0].knowledgeUnit.atomic.unitType, "decision");
    assert.equal(listResult.details.memories[1].knowledgeUnit.atomic.unitType, "preference");
    assert.equal(listResult.details.knowledgeUnits.length, 2);

    const statsResult = await memoryStats.execute("stats-test", {});
    assert.equal(statsResult.details.stats.atomicCount, 2);
    assert.equal(statsResult.details.stats.atomicUnitTypeCounts.decision, 1);
    assert.equal(statsResult.details.stats.atomicUnitTypeCounts.preference, 1);
    assert.equal(statsResult.details.stats.atomicSourceKindCounts.agent, 1);
    assert.equal(statsResult.details.stats.atomicSourceKindCounts.user, 1);

    const capturedLogs = [];
    const originalLog = console.log;
    try {
      console.log = (...args) => capturedLogs.push(args.join(" "));
      const program = new Command();
      program.exitOverride();
      createMemoryCLI({
        store,
        retriever,
        scopeManager,
        migrator: {},
        embedder,
      })({ program });

      await program.parseAsync(["node", "openclaw", "memory-pro", "list", "--json", "--limit", "10"]);
      await program.parseAsync(["node", "openclaw", "memory-pro", "stats", "--json"]);
    } finally {
      console.log = originalLog;
    }

    const jsonLines = capturedLogs.filter((line) => {
      const trimmed = line.trim();
      return trimmed.startsWith("[") || trimmed.startsWith("{");
    });
    assert.equal(jsonLines.length, 2, "expected JSON outputs for list and stats");
    const parsed = JSON.parse(jsonLines[0]);
    const statsJson = JSON.parse(jsonLines[1]);
    assert.equal(parsed.length, 2);
    assert.equal(parsed[0].knowledgeUnit.atomic.unitType, "decision");
    assert.equal(parsed[1].knowledgeUnit.atomic.sourceKind, "user");
    assert.equal(statsJson.memory.atomicCount, 2);
    assert.equal(statsJson.memory.atomicUnitTypeCounts.decision, 1);
    assert.equal(statsJson.memory.atomicSourceKindCounts.agent, 1);

    console.log("OK: management atomic visibility passed");
    console.log(JSON.stringify({
      toolListCount: listResult.details.count,
      cliListCount: parsed.length,
      toolAtomicCount: statsResult.details.stats.atomicCount,
      cliAtomicCount: statsJson.memory.atomicCount,
      topToolUnit: listResult.details.memories[0].knowledgeUnit.atomic,
      topCliUnit: parsed[0].knowledgeUnit.atomic,
    }, null, 2));
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
}

main().catch((error) => {
  console.error("FAIL: management atomic visibility failed");
  console.error(error);
  process.exit(1);
});