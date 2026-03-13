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

async function main() {
  const { MemoryStore } = jiti("../src/store.ts");
  const { createRetriever } = jiti("../src/retriever.ts");
  const { createScopeManager } = jiti("../src/scopes.ts");
  const { createMemoryCLI } = jiti("../cli.ts");

  const workDir = mkdtempSync(path.join(tmpdir(), "memory-lancedb-pro-governance-"));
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

    const memories = [
      {
        text: "Victor prefers concise Chinese progress updates with clear phase summaries.",
        category: "preference",
        scope: "agent:main",
        importance: 0.92,
        atomic: { unitType: "preference", sourceKind: "user", confidence: 0.96, sourceRef: "user-direct" },
      },
      {
        text: "Decision: keep P3 small and delay risky governance automation until observation is complete.",
        category: "decision",
        scope: "agent:main",
        importance: 0.88,
        atomic: { unitType: "decision", sourceKind: "agent", confidence: 0.72 },
      },
      {
        text: "Conversation info",
        category: "other",
        scope: "agent:main",
        importance: 0.2,
      },
      {
        text: "Pitfall: broad history recall mixed problem, cause, fix, and prevention in one long summary.",
        category: "other",
        scope: "agent:main",
        importance: 0.7,
      },
      {
        text: "Playwright waits should prefer locator.waitFor or expect visibility before click.",
        category: "fact",
        scope: "agent:main",
        importance: 0.86,
        atomic: { unitType: "environment", sourceKind: "tool", confidence: 0.93, sourceRef: "pw-check" },
      },
      {
        text: "Playwright waits should prefer locator.waitFor or expect visibility before click when clicking elements.",
        category: "fact",
        scope: "agent:main",
        importance: 0.8,
      },
    ];

    for (const memory of memories) {
      const vector = await embedder.embedPassage(memory.text);
      await store.store({
        text: memory.text,
        vector,
        category: memory.category,
        scope: memory.scope,
        importance: memory.importance,
        metadata: memory.atomic ? JSON.stringify({ atomic: { schema: "openclaw.atomic-memory/v1", ...memory.atomic } }) : "{}",
      });
    }

    const capturedLogs = [];
    const originalLog = console.log;
    try {
      console.log = (...args) => capturedLogs.push(args.join(" "));
      const program = new Command();
      program.exitOverride();
      createMemoryCLI({ store, retriever, scopeManager, migrator: {}, embedder })({ program });
      await program.parseAsync(["node", "openclaw", "memory-pro", "governance-report", "--scope", "agent:main", "--json"]);
    } finally {
      console.log = originalLog;
    }

    const report = JSON.parse(capturedLogs.find((line) => line.trim().startsWith("{")));
    assert.equal(report.summary.totalCount, 6);
    assert.equal(report.summary.atomicCount, 3);
    assert.equal(report.summary.highValueAtomicCount, 2);
    assert.equal(report.summary.verifyCandidateCount, 1);
    assert.equal(report.summary.archiveNoiseCandidateCount, 1);
    assert.equal(report.summary.plainRiskCounts.hold, 1);
    assert.equal(report.summary.plainRiskCounts.noise, 1);
    assert.equal(report.summary.mergeCandidateCount, 1);
    assert.equal(report.summary.plainRiskCounts.ready, 1);

    const verifyEntry = report.buckets.verifyCandidates[0];
    assert.equal(verifyEntry.knowledgeUnit.atomic.sourceKind, "agent");
    assert(report.buckets.mergeCandidates[0].reasons.some((reason) => reason.includes("重叠度")));

    console.log("OK: governance report passed");
    console.log(JSON.stringify({
      summary: report.summary,
      verifyTop: verifyEntry.knowledgeUnit.atomic,
      mergeTop: report.buckets.mergeCandidates[0],
    }, null, 2));
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
}

main().catch((error) => {
  console.error("FAIL: governance report failed");
  console.error(error);
  process.exit(1);
});