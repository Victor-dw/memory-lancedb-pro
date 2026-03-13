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
  const workDir = mkdtempSync(path.join(tmpdir(), "memory-lancedb-pro-review-packet-"));
  try {
    const context = await buildContext(path.join(workDir, "db"));
    const memories = [
      {
        text: "User preference: keep key stage updates concise.",
        category: "preference",
        scope: "agent:main",
        importance: 0.95,
        metadata: JSON.stringify({ atomic: { schema: "openclaw.atomic-memory/v1", unitType: "preference", sourceKind: "user", confidence: 0.94, sourceRef: "user-direct" } }),
      },
      {
        text: "Decision principle: when progress is in scope, keep executing and reduce interruptions.",
        category: "decision",
        scope: "agent:main",
        importance: 0.9,
        metadata: JSON.stringify({ atomic: { schema: "openclaw.atomic-memory/v1", unitType: "decision", sourceKind: "agent", confidence: 0.62 } }),
      },
      {
        text: "Conversation info (untrusted metadata): sender_id=123, sender=test-user, message_id=456",
        category: "fact",
        scope: "agent:main",
        importance: 0.2,
        metadata: "{}",
      },
    ];

    for (const memory of memories) {
      await context.store.store({
        text: memory.text,
        vector: await context.embedder.embedPassage(memory.text),
        category: memory.category,
        scope: memory.scope,
        importance: memory.importance,
        metadata: memory.metadata,
      });
    }

    const { logs, errors } = await runCli(context, [
      "node",
      "openclaw",
      "memory-pro",
      "review-packet",
      "--scope",
      "agent:main",
      "--json",
      "--limit",
      "5",
    ]);

    assert.equal(errors.length, 0, errors.join("\n"));
    const packet = JSON.parse(logs.find((line) => line.trim().startsWith("{")));
    assert.equal(packet.summary.mode, "all");
    assert.equal(packet.summary.verifyCount, 1);
    assert.equal(packet.summary.archiveCount, 1);
    assert.equal(packet.summary.totalReviewItems, 2);
    assert.equal(packet.queues.verify[0].proposedAction, "metadata-verify");
    assert.equal(packet.queues.verify[0].riskLevel, "low");
    assert.equal(packet.queues.archive[0].proposedAction, "archive-review");
    assert.equal(packet.queues.archive[0].riskLevel, "medium");
    assert.equal(packet.queues.archive[0].reasons.includes("命中噪声/会话元信息规则"), true);

    console.log("OK: review packet passed");
    console.log(JSON.stringify(packet.summary, null, 2));
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
}

main().catch((error) => {
  console.error("FAIL: review packet failed");
  console.error(error);
  process.exit(1);
});