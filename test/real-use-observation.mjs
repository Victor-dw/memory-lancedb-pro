import assert from "node:assert/strict";
import { existsSync, mkdtempSync, rmSync } from "node:fs";
import Module from "node:module";
import { tmpdir } from "node:os";
import path from "node:path";

import { Command } from "commander";
import jitiFactory from "jiti";

function ensureOpenClawSdkResolution() {
  const candidates = [
    path.resolve(path.dirname(process.execPath), "../lib/node_modules"),
    path.resolve(process.env.HOME || "", ".local/node-v22.22.0/lib/node_modules"),
  ];
  const found = candidates.find((dir) => existsSync(path.join(dir, "openclaw")));
  if (!found) return;
  const current = (process.env.NODE_PATH || "").split(path.delimiter).filter(Boolean);
  if (!current.includes(found)) {
    process.env.NODE_PATH = [...current, found].join(path.delimiter);
    Module._initPaths();
  }
}

ensureOpenClawSdkResolution();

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
  return { store, retriever, scopeManager, embedder, migrator: {} };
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

async function runCli(context, argv) {
  const { createMemoryCLI } = jiti("../cli.ts");
  const program = new Command();
  program.exitOverride();
  createMemoryCLI(context)({ program });

  const logs = [];
  const originalLog = console.log;
  try {
    console.log = (...args) => logs.push(args.join(" "));
    await program.parseAsync(argv);
  } finally {
    console.log = originalLog;
  }
  return logs;
}

async function main() {
  const {
    registerMemoryStoreTool,
    registerMemoryRecallTool,
    registerMemoryUpdateTool,
    registerMemoryListTool,
    registerMemoryStatsTool,
  } = jiti("../src/tools.ts");
  const { extractAutoCaptureCandidates, storeAutoCaptureCandidates } = jiti("../src/auto-capture.ts");
  const { extractAtomicMemory } = jiti("../src/atomic-memory.ts");

  const workDir = mkdtempSync(path.join(tmpdir(), "memory-lancedb-pro-observe-"));
  try {
    const sourceDb = path.join(workDir, "source-db");
    const targetDb = path.join(workDir, "target-db");
    const exportFile = path.join(workDir, "export.json");

    const source = await buildContext(sourceDb);
    const target = await buildContext(targetDb);

    const api = createFakeApi();
    const toolContext = { ...source, agentId: "main" };
    registerMemoryStoreTool(api, toolContext);
    registerMemoryRecallTool(api, toolContext);
    registerMemoryUpdateTool(api, toolContext);
    registerMemoryListTool(api, toolContext);
    registerMemoryStatsTool(api, toolContext);

    const memoryStore = api.tools.get("memory_store");
    const memoryRecall = api.tools.get("memory_recall");
    const memoryUpdate = api.tools.get("memory_update");
    const memoryList = api.tools.get("memory_list");
    const memoryStats = api.tools.get("memory_stats");
    assert(memoryStore && memoryRecall && memoryUpdate && memoryList && memoryStats);

    const explicitMemories = [
      {
        text: "Victor prefers concise Chinese progress updates with clear phase summaries.",
        category: "preference",
        importance: 0.9,
        atomic: { unitType: "preference", sourceKind: "user", confidence: 0.95, tags: ["reporting"] },
      },
      {
        text: "Environment fact: the local shell is zsh and PATH-sensitive tools depend on node bin visibility.",
        category: "fact",
        importance: 1,
        atomic: { unitType: "environment", sourceKind: "tool", confidence: 1, sourceRef: "shell-check" },
      },
      {
        text: "Decision: keep Phase 3 small, validate it in real usage, and delay Phase 4/5 governance.",
        category: "decision",
        importance: 0.94,
        atomic: { unitType: "decision", sourceKind: "agent", confidence: 0.94, sourceRef: "p3-observation" },
      },
    ];

    const created = [];
    for (const sample of explicitMemories) {
      const result = await memoryStore.execute("store", sample);
      created.push(result.details.id);
    }

    const messages = [
      { role: "user", content: "记住：我希望进度汇报里直接给结论，不要太散。" },
      { role: "assistant", content: "我们决定先停在 P3，等真实使用观察后再考虑 P4/P5。" },
      { role: "user", content: [{ type: "text", text: "重要：Gateway PATH 少了 node bin 会让 playwright-local 这类技能消失。" }] },
    ];
    const candidates = extractAutoCaptureCandidates(messages, { captureAssistant: true });
    const autoCaptured = await storeAutoCaptureCandidates({
      candidates,
      store: source.store,
      embedder: source.embedder,
      scope: "global",
      importance: 0.7,
      limit: 3,
    });
    assert.equal(autoCaptured.length, 3);

    await memoryUpdate.execute("update", {
      memoryId: created[2],
      atomic: { tags: ["phase3", "observe"], sourceRef: "post-observation" },
    });

    const recallQueries = [
      "how should progress updates be structured",
      "what environment issue affected skill visibility",
      "should we move to Phase 4 now",
    ];
    const recallResults = [];
    for (const query of recallQueries) {
      const result = await memoryRecall.execute("recall", { query, limit: 3 });
      recallResults.push({
        query,
        top: result.details.knowledgeUnits[0],
      });
    }

    const listResult = await memoryList.execute("list", { limit: 10 });
    const statsResult = await memoryStats.execute("stats", {});
    assert.equal(listResult.details.count, 6);
    assert.equal(statsResult.details.stats.atomicCount, 6);

    const cliListLogs = await runCli(source, ["node", "openclaw", "memory-pro", "list", "--json", "--limit", "10"]);
    const cliStatsLogs = await runCli(source, ["node", "openclaw", "memory-pro", "stats", "--json"]);
    const cliSearchLogs = await runCli(source, ["node", "openclaw", "memory-pro", "search", "Phase 4 governance", "--json", "--limit", "3"]);
    const cliExportLogs = await runCli(source, ["node", "openclaw", "memory-pro", "export", "--output", exportFile]);

    assert(cliExportLogs.some((line) => line.includes("Exported 6 memories")));

    const cliListJson = JSON.parse(cliListLogs.find((line) => line.trim().startsWith("[")));
    const cliStatsJson = JSON.parse(cliStatsLogs.find((line) => line.trim().startsWith("{")));
    const cliSearchJson = JSON.parse(cliSearchLogs.find((line) => line.trim().startsWith("[")));

    assert.equal(cliListJson.length, 6);
    assert.equal(cliStatsJson.memory.atomicCount, 6);
    assert(cliSearchJson.length >= 1);

    const importLogs = await runCli(target, ["node", "openclaw", "memory-pro", "import", exportFile]);
    assert(importLogs.some((line) => line.includes("Import completed: 6 imported, 0 skipped")));

    const imported = await target.store.list(undefined, undefined, 10, 0);
    const importedStats = await target.store.stats();
    assert.equal(imported.length, 6);
    assert.equal(importedStats.atomicCount, 6);

    const decisionAfterImport = imported.find((entry) => entry.text.includes("keep Phase 3 small"));
    const environmentAfterImport = imported.find((entry) => entry.text.includes("local shell is zsh"));
    assert.equal(extractAtomicMemory(decisionAfterImport.metadata)?.sourceRef, "post-observation");
    assert.equal(extractAtomicMemory(environmentAfterImport.metadata)?.unitType, "environment");

    console.log("OK: real-use observation passed");
    console.log(JSON.stringify({
      totalMemories: listResult.details.count,
      atomicCount: statsResult.details.stats.atomicCount,
      atomicUnitTypeCounts: statsResult.details.stats.atomicUnitTypeCounts,
      atomicSourceKindCounts: statsResult.details.stats.atomicSourceKindCounts,
      recallResults,
      cliSearchTop: {
        text: cliSearchJson[0].entry.text,
        atomic: extractAtomicMemory(cliSearchJson[0].entry.metadata),
      },
      importedAtomicCount: importedStats.atomicCount,
      importedDecisionAtomic: extractAtomicMemory(decisionAfterImport.metadata),
    }, null, 2));
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
}

main().catch((error) => {
  console.error("FAIL: real-use observation failed");
  console.error(error);
  process.exit(1);
});