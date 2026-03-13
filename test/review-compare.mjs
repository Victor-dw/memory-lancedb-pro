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

async function runCli(argv) {
  const { createMemoryCLI } = jiti("../cli.ts");
  const program = new Command();
  program.exitOverride();
  createMemoryCLI({ store: {}, retriever: {}, scopeManager: {}, migrator: {} })({ program });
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
  const workDir = mkdtempSync(path.join(tmpdir(), "memory-lancedb-pro-review-compare-"));
  try {
    const beforePath = path.join(workDir, "before.json");
    const afterPath = path.join(workDir, "after.json");

    writeFileSync(beforePath, JSON.stringify({
      summary: { mode: "all", verifyCount: 1, archiveCount: 2, totalReviewItems: 3 },
      verify: [
        { id: "v1", category: "preference", proposedAction: "metadata-verify", riskLevel: "low", reasons: ["missing sourceRef"], textLead: "v1" },
      ],
      archive: [
        { id: "a1", category: "fact", proposedAction: "archive-review", riskLevel: "medium", reasons: ["noise"], textLead: "a1" },
        { id: "a2", category: "fact", proposedAction: "archive-review", riskLevel: "medium", reasons: ["noise"], textLead: "a2" },
      ],
    }, null, 2));

    writeFileSync(afterPath, JSON.stringify({
      summary: { mode: "all", verifyCount: 2, archiveCount: 2, totalReviewItems: 4 },
      queues: {
        verify: [
          { id: "v1", category: "preference", scope: "agent:main", importance: 0.9, text: "v1", reasons: ["missing sourceRef"], proposedAction: "metadata-verify", riskLevel: "low" },
          { id: "v2", category: "decision", scope: "agent:main", importance: 0.8, text: "v2", reasons: ["weak confidence"], proposedAction: "metadata-verify", riskLevel: "low" },
        ],
        archive: [
          { id: "a2", category: "fact", scope: "agent:main", importance: 0.2, text: "a2", reasons: ["noise"], proposedAction: "archive-review", riskLevel: "medium" },
          { id: "a3", category: "entity", scope: "agent:main", importance: 0.1, text: "a3", reasons: ["noise"], proposedAction: "archive-review", riskLevel: "medium" },
        ],
      },
    }, null, 2));

    const { logs, errors } = await runCli([
      "node",
      "openclaw",
      "memory-pro",
      "review-compare",
      beforePath,
      afterPath,
      "--json",
    ]);

    assert.equal(errors.length, 0, errors.join("\n"));
    const report = JSON.parse(logs.find((line) => line.trim().startsWith("{")));
    assert.equal(report.queues.verify.beforeCount, 1);
    assert.equal(report.queues.verify.afterCount, 2);
    assert.equal(report.queues.verify.overlapCount, 1);
    assert.equal(report.queues.verify.addedCount, 1);
    assert.equal(report.queues.verify.removedCount, 0);
    assert.equal(report.queues.archive.beforeCount, 2);
    assert.equal(report.queues.archive.afterCount, 2);
    assert.equal(report.queues.archive.overlapCount, 1);
    assert.equal(report.queues.archive.addedCount, 1);
    assert.equal(report.queues.archive.removedCount, 1);
    assert.deepEqual(report.queues.verify.retainedIds, ["v1"]);
    assert.deepEqual(report.queues.archive.retainedIds, ["a2"]);

    console.log("OK: review compare passed");
    console.log(JSON.stringify(report.queues, null, 2));
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
}

main().catch((error) => {
  console.error("FAIL: review compare failed");
  console.error(error);
  process.exit(1);
});