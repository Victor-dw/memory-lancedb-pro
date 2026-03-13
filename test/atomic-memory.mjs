import assert from "node:assert/strict";
import { existsSync, mkdtempSync, rmSync } from "node:fs";
import Module from "node:module";
import { tmpdir } from "node:os";
import path from "node:path";
import jitiFactory from "jiti";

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

const jiti = jitiFactory(import.meta.url, { interopDefault: true });

function embedText(text, dim = 24) {
  const vector = Array(dim).fill(0);
  const tokens = String(text).toLowerCase().match(/[a-z0-9]+/g) || [];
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
    const { registerMemoryRecallTool, registerMemoryStoreTool, registerMemoryUpdateTool } = jiti("../src/tools.ts");

  const workDir = mkdtempSync(path.join(tmpdir(), "memory-lancedb-pro-atomic-"));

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
    const context = { store, retriever, scopeManager, embedder, agentId: "main" };

    registerMemoryStoreTool(api, context);
    registerMemoryRecallTool(api, context);
    registerMemoryUpdateTool(api, context);

    const memoryStore = api.tools.get("memory_store");
    const memoryRecall = api.tools.get("memory_recall");
    const memoryUpdate = api.tools.get("memory_update");
    assert(memoryStore && memoryRecall && memoryUpdate, "memory tools should be registered");

    const samples = [
      {
        text: "Victor prefers concise Chinese progress updates with clear stage summaries.",
        importance: 0.9,
        category: "preference",
        atomic: { unitType: "preference", sourceKind: "user", confidence: 0.95, tags: ["reporting"] },
      },
      {
        text: "Tool verified environment fact: the local shell is zsh.",
        importance: 1,
        category: "fact",
        atomic: { unitType: "environment", sourceKind: "tool", confidence: 1, sourceRef: "local-shell-check" },
      },
      {
        text: "Pitfall: missing ~/.local/node/bin in gateway PATH hides playwright-local and other PATH-dependent skills.",
        importance: 0.95,
        category: "other",
        scope: "global",
        atomic: { unitType: "lesson", sourceKind: "tool", confidence: 0.95, tags: ["path", "gateway"] },
      },
      {
        text: "Decision: Phase 3 should use memory-lancedb-pro metadata as the minimal atomic memory carrier.",
        importance: 0.92,
        category: "decision",
        atomic: { unitType: "decision", sourceKind: "agent", confidence: 0.92, sourceRef: "p3-planning" },
      },
    ];

    for (const sample of samples) {
      const result = await memoryStore.execute("store-test", sample);
      assert.equal(result.details.action, "created");
      assert(result.details.knowledgeUnit, "store should return a knowledge unit");
    }

    const inferredPreference = await memoryStore.execute("store-inferred-preference", {
      text: "Victor prefers continuous execution with fewer interruptions during normal in-scope work.",
      importance: 0.95,
      category: "preference",
    });
    assert.equal(inferredPreference.details.action, "created");
    assert.equal(inferredPreference.details.atomic.unitType, "preference");
    assert.equal(inferredPreference.details.atomic.sourceKind, "user");

    const inferredEnvironment = await memoryStore.execute("store-inferred-environment", {
      text: "Tool-verified environment fact: gateway PATH is missing ~/.local/node/bin.",
      importance: 0.9,
      category: "fact",
    });
    assert.equal(inferredEnvironment.details.action, "created");
    assert.equal(inferredEnvironment.details.atomic.unitType, "environment");
    assert.equal(inferredEnvironment.details.atomic.sourceKind, "tool");

    const plainOther = await memoryStore.execute("store-plain-other", {
      text: "Mixed scratch note that should remain a plain other memory unless explicitly structured.",
      importance: 0.7,
      category: "other",
    });
    assert.equal(plainOther.details.action, "created");
    assert.equal(plainOther.details.atomic, undefined);

    const stored = await store.list(["global", "agent:main"], undefined, 10, 0);
    assert.equal(stored.length, 7);
    assert.equal(
      stored.filter((entry) => entry.metadata && JSON.parse(entry.metadata).atomic).length,
      6
    );
    assert.equal(
      stored.filter((entry) => !entry.metadata || !JSON.parse(entry.metadata).atomic).length,
      1
    );

    const decisionEntry = stored.find((entry) => entry.text.includes("Phase 3 should use memory-lancedb-pro metadata"));
    assert(decisionEntry, "expected to find stored decision entry");

    const updateResult = await memoryUpdate.execute("update-test", {
      memoryId: decisionEntry.id,
      atomic: {
        sourceRef: "follow-up-update",
        tags: ["reporting", "cn"],
      },
    });
    assert.equal(updateResult.details.action, "updated");
    assert.deepEqual(updateResult.details.fieldsUpdated, ["atomic"]);
    assert.equal(updateResult.details.atomic.unitType, "decision");
    assert.equal(updateResult.details.atomic.sourceKind, "agent");
    assert.equal(updateResult.details.atomic.confidence, 0.92);
    assert.equal(updateResult.details.atomic.sourceRef, "follow-up-update");

    const checks = [
      { query: "concise Chinese progress updates preference", unitType: "preference", sourceKind: "user" },
      { query: "local shell zsh environment", unitType: "environment", sourceKind: "tool" },
      { query: "gateway PATH missing node bin pitfall", unitType: "lesson", sourceKind: "tool" },
      { query: "Phase 3 metadata carrier decision", unitType: "decision", sourceKind: "agent", sourceRef: "follow-up-update" },
    ];

    const summary = [];
    for (const check of checks) {
      const result = await memoryRecall.execute("recall-test", { query: check.query, limit: 3 });
      assert(result.details.count >= 1, `expected recall hit for ${check.query}`);
      const top = result.details.knowledgeUnits[0];
      assert(top.atomic, `expected atomic knowledge unit for ${check.query}`);
      assert.equal(top.atomic.unitType, check.unitType);
      assert.equal(top.atomic.sourceKind, check.sourceKind);
      if (check.sourceRef) {
        assert.equal(top.atomic.sourceRef, check.sourceRef);
      }
      summary.push({ query: check.query, top });
    }

    console.log("OK: atomic memory validation passed");
    console.log(JSON.stringify({ storedCount: stored.length, checks: summary }, null, 2));
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
}

main().catch((error) => {
  console.error("FAIL: atomic memory validation failed");
  console.error(error);
  process.exit(1);
});