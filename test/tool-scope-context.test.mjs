import { afterEach, beforeEach, describe, it } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import jitiFactory from "jiti";

const testDir = path.dirname(fileURLToPath(import.meta.url));
const pluginSdkStubPath = path.resolve(testDir, "helpers", "openclaw-plugin-sdk-stub.mjs");
const jiti = jitiFactory(import.meta.url, {
  interopDefault: true,
  alias: {
    "openclaw/plugin-sdk": pluginSdkStubPath,
  },
});

const pluginModule = jiti("../index.ts");
const memoryLanceDBProPlugin = pluginModule.default || pluginModule;
const {
  registerMemoryRecallTool,
  registerMemoryStoreTool,
  registerMemoryStatsTool,
  registerMemoryListTool,
} = jiti("../src/tools.ts");
const { MemoryRetriever } = jiti("../src/retriever.ts");

function createHarness(context) {
  const factories = new Map();
  const api = {
    registerTool(factory, meta) {
      factories.set(meta?.name || "", factory);
    },
  };

  registerMemoryRecallTool(api, context);
  registerMemoryStoreTool(api, context);
  registerMemoryStatsTool(api, context);
  registerMemoryListTool(api, context);

  return {
    tool(name, toolCtx = {}) {
      const factory = factories.get(name);
      assert.ok(factory, `tool not registered: ${name}`);
      return factory(toolCtx);
    },
  };
}

function createPluginApiHarness({ pluginConfig, resolveRoot }) {
  const eventHandlers = new Map();

  const api = {
    pluginConfig,
    resolvePath(target) {
      if (typeof target !== "string") return target;
      if (path.isAbsolute(target)) return target;
      return path.join(resolveRoot, target);
    },
    logger: {
      info() {},
      warn() {},
      debug() {},
    },
    registerTool() {},
    registerCli() {},
    registerService() {},
    on(eventName, handler, meta) {
      const list = eventHandlers.get(eventName) || [];
      list.push({ handler, meta });
      eventHandlers.set(eventName, list);
    },
    registerHook() {},
  };

  return { api, eventHandlers };
}

describe("tool scope context fallback", () => {
  let workspaceDir;
  let originalRetrieve;

  beforeEach(() => {
    workspaceDir = mkdtempSync(path.join(tmpdir(), "tool-scope-context-test-"));
    originalRetrieve = MemoryRetriever.prototype.retrieve;
  });

  afterEach(() => {
    MemoryRetriever.prototype.retrieve = originalRetrieve;
    rmSync(workspaceDir, { recursive: true, force: true });
  });

  it("keeps agent scope from toolCtx when runtimeCtx omits agent information", async () => {
    const scopeManager = {
      getAccessibleScopes(agentId) {
        return agentId ? ["global", `agent:${agentId}`] : ["global"];
      },
      isAccessible(scope, agentId) {
        return this.getAccessibleScopes(agentId).includes(scope);
      },
      getDefaultScope(agentId) {
        return agentId ? `agent:${agentId}` : "global";
      },
      getStats() {
        return {
          totalScopes: 2,
          agentsWithCustomAccess: 1,
          scopesByType: {
            global: 1,
            agent: 1,
            custom: 0,
            project: 0,
            user: 0,
            other: 0,
          },
        };
      },
    };

    const calls = {
      recall: 0,
      list: 0,
      stats: 0,
      store: 0,
    };

    const context = {
      retriever: {
        async retrieve(params) {
          calls.recall += 1;
          assert.deepEqual(params.scopeFilter, ["global", "agent:main"]);
          return [
            {
              entry: {
                id: "fact-1",
                text: "Main agent fact memory",
                category: "fact",
                scope: "agent:main",
                importance: 0.7,
                timestamp: 101,
                metadata: "{}",
              },
              score: 0.91,
              sources: { vector: { score: 0.91, rank: 1 } },
            },
          ];
        },
        getConfig() {
          return { mode: "hybrid", rerankApiKey: undefined };
        },
      },
      store: {
        hasFtsSupport: true,
        async patchMetadata() {
          return true;
        },
        async stats(scopeFilter) {
          calls.stats += 1;
          assert.deepEqual(scopeFilter, ["global", "agent:main"]);
          return {
            totalCount: 2,
            atomicCount: 0,
            scopeCounts: { global: 1, "agent:main": 1 },
            categoryCounts: { fact: 1, preference: 1 },
            atomicUnitTypeCounts: {},
            atomicSourceKindCounts: {},
          };
        },
        async list(scopeFilter) {
          calls.list += 1;
          assert.deepEqual(scopeFilter, ["global", "agent:main"]);
          return [
            {
              id: "pref-1",
              text: "Main agent preference memory",
              category: "preference",
              scope: "agent:main",
              importance: 0.8,
              timestamp: 100,
              metadata: "{}",
            },
          ];
        },
        async vectorSearch(_vector, _limit, _threshold, scopeFilter) {
          assert.deepEqual(scopeFilter, ["agent:main"]);
          return [];
        },
        async store(entry) {
          calls.store += 1;
          assert.equal(entry.scope, "agent:main");
          return {
            id: "stored-1",
            ...entry,
            timestamp: 200,
          };
        },
      },
      scopeManager,
      embedder: {
        async embedPassage() {
          return [0.1, 0.2, 0.3];
        },
      },
      mdMirror: null,
    };

    const harness = createHarness(context);

    const recallTool = harness.tool("memory_recall", { agentId: "main" });
    await recallTool.execute("tc-1", { query: "main workflow" }, {}, {}, {});

    const statsTool = harness.tool("memory_stats", { agentId: "main" });
    await statsTool.execute("tc-2", {}, {}, {}, {});

    const listTool = harness.tool("memory_list", { agentId: "main" });
    await listTool.execute("tc-3", { limit: 5 }, {}, {}, {});

    const storeTool = harness.tool("memory_store", { agentId: "main" });
    await storeTool.execute("tc-4", {
      text: "Main agent preference",
      category: "preference",
      importance: 0.9,
    }, {}, {}, {});

    assert.equal(calls.recall, 1);
    assert.equal(calls.stats, 1);
    assert.equal(calls.list, 1);
    assert.equal(calls.store, 1);
  });

  it("parses agent scope from sessionKey in before_agent_start when ctx.agentId is missing", async () => {
    MemoryRetriever.prototype.retrieve = async function retrieve(params) {
      assert.deepEqual(params.scopeFilter, ["global", "agent:quant-trader"]);
      return [
        {
          entry: {
            id: "qt-1",
            text: "Quant trader scoped memory",
            category: "fact",
            scope: "agent:quant-trader",
            importance: 0.8,
            timestamp: Date.now(),
          },
          score: 0.88,
          sources: {
            vector: { score: 0.88, rank: 1 },
          },
        },
      ];
    };

    const harness = createPluginApiHarness({
      resolveRoot: workspaceDir,
      pluginConfig: {
        dbPath: path.join(workspaceDir, "db"),
        embedding: { apiKey: "test-api-key" },
        smartExtraction: false,
        autoCapture: false,
        autoRecall: true,
        autoRecallMinLength: 1,
        selfImprovement: { enabled: false, beforeResetNote: false, ensureLearningFiles: false },
      },
    });

    memoryLanceDBProPlugin.register(harness.api);

    const hooks = harness.eventHandlers.get("before_agent_start") || [];
    assert.equal(hooks.length, 1, "expected exactly one before_agent_start hook for this config");
    const [{ handler: autoRecallHook }] = hooks;
    assert.equal(typeof autoRecallHook, "function");

    const output = await autoRecallHook(
      { prompt: "Recall the current trading setup.", sessionKey: "agent:quant-trader:session:abc123" },
      { sessionId: "abc123", sessionKey: "agent:quant-trader:session:abc123" },
    );

    assert.ok(output);
    assert.match(output.prependContext, /Quant trader scoped memory/);
  });
});
