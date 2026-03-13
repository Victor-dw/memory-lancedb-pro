import assert from "node:assert/strict";
import { existsSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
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

async function runCli(context, argv) {
  const { createMemoryCLI } = jiti("../cli.ts");
  const program = new Command();
  program.exitOverride();
  createMemoryCLI(context)({ program });

  const logs = [];
  const errors = [];
  const originalLog = console.log;
  const originalError = console.error;
  try {
    console.log = (...args) => logs.push(args.join(" "));
    console.error = (...args) => errors.push(args.join(" "));
    await program.parseAsync(argv);
  } finally {
    console.log = originalLog;
    console.error = originalError;
  }
  return { logs, errors };
}

async function main() {
  const workDir = mkdtempSync(path.join(tmpdir(), "memory-lancedb-pro-observe-search-"));
  try {
    const context = await buildContext(path.join(workDir, "db"));
    const casesFile = path.join(workDir, "cases.json");

    const memories = [
      {
        text: "User preference: keep progress updates concise, in Chinese, and focused on key phases.",
        category: "preference",
        scope: "agent:main",
        importance: 0.95,
        atomic: { unitType: "preference", sourceKind: "user", confidence: 0.96, sourceRef: "user-direct" },
      },
      {
        text: "Rule: any position strategy must stop out immediately once loss exceeds -5 percent.",
        category: "decision",
        scope: "agent:main",
        importance: 0.9,
        atomic: { unitType: "decision", sourceKind: "user", confidence: 0.9, sourceRef: "risk-rule" },
      },
      {
        text: "Environment fact: push2.eastmoney.com is unavailable on this host, so use fallback data sources.",
        category: "fact",
        scope: "agent:main",
        importance: 0.9,
        atomic: { unitType: "environment", sourceKind: "tool", confidence: 0.88, sourceRef: "env-check" },
      },
      {
        text: "Conversation info (untrusted metadata): sender_id=123, sender=test-user",
        category: "fact",
        scope: "agent:main",
        importance: 0.2,
      },
    ];

    for (const memory of memories) {
      await context.store.store({
        text: memory.text,
        vector: await context.embedder.embedPassage(memory.text),
        category: memory.category,
        scope: memory.scope,
        importance: memory.importance,
        metadata: memory.atomic ? JSON.stringify({ atomic: { schema: "openclaw.atomic-memory/v1", ...memory.atomic } }) : "{}",
      });
    }

    writeFileSync(casesFile, JSON.stringify({
      cases: [
        {
          id: "workflow",
          query: "concise Chinese key phase updates",
          expected: {
            category: "preference",
            unitType: "preference",
            sourceKind: "user",
            topAtomic: true,
            textIncludes: ["Chinese", "key phases"],
            maxArchiveNoiseInTopK: 1,
            minTopScore: 0.25,
          },
        },
        {
          id: "stoploss",
          query: "stop out once loss exceeds -5 percent",
          expected: {
            category: "decision",
            unitType: "decision",
            sourceKind: "user",
            topAtomic: true,
            maxArchiveNoiseInTopK: 1,
          },
        },
        {
          id: "eastmoney",
          query: "push2 eastmoney unavailable fallback",
          expected: {
            category: "fact",
            unitType: "environment",
            sourceKind: "tool",
            topAtomic: true,
            maxArchiveNoiseInTopK: 1,
          },
        },
        {
          id: "noise",
          query: "conversation info sender_id 123 sender test-user",
          expected: {
            category: "fact",
            topAtomic: false,
            textIncludes: ["Conversation info"],
            maxArchiveNoiseInTopK: 1,
          },
        },
      ],
    }, null, 2));

    const { logs, errors } = await runCli(context, [
      "node",
      "openclaw",
      "memory-pro",
      "observe-search",
      casesFile,
      "--scope",
      "agent:main",
      "--json",
      "--limit",
      "3",
    ]);

    assert.equal(errors.length, 0, errors.join("\n"));
    const report = JSON.parse(logs.find((line) => line.trim().startsWith("{")));
    assert.equal(report.summary.totalCases, 4);
    assert.equal(report.summary.expectationCases, 4);
    assert.equal(report.summary.passedCases, 4);
    assert.equal(report.summary.failedCases, 0);
    assert.equal(report.summary.topAtomicCount, 3);
    assert.equal(report.summary.topArchiveNoiseCount, 1);
    assert.equal(report.summary.casesWithArchiveNoiseInTopK, 4);
    assert.equal(report.cases.find((item) => item.id === "workflow").topHit.atomic.unitType, "preference");
    assert.equal(report.cases.find((item) => item.id === "noise").topHit.archiveNoiseReasons.length > 0, true);

    console.log("OK: search observation passed");
    console.log(JSON.stringify({
      summary: report.summary,
      workflowTop: report.cases.find((item) => item.id === "workflow").topHit,
      noiseTop: report.cases.find((item) => item.id === "noise").topHit,
    }, null, 2));
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
}

main().catch((error) => {
  console.error("FAIL: search observation failed");
  console.error(error);
  process.exit(1);
});