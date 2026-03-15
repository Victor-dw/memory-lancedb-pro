/**
 * Agent Tool Definitions
 * Memory management tools for AI agents
 */

import { Type } from "@sinclair/typebox";
import { stringEnum } from "openclaw/plugin-sdk";
import type { OpenClawPluginApi } from "openclaw/plugin-sdk";
import type { MemoryRetriever, RetrievalResult } from "./retriever.js";
import type { MemoryStore } from "./store.js";
import {
  ATOMIC_MEMORY_SOURCE_KINDS,
  ATOMIC_MEMORY_UNIT_TYPES,
  buildAtomicMemoryMetadata,
  describeKnowledgeUnit,
  extractAtomicMemory,
  type AtomicMemoryInput,
} from "./atomic-memory.js";
import { isNoise } from "./noise-filter.js";
import type { MemoryScopeManager } from "./scopes.js";
import type { Embedder } from "./embedder.js";
import type { createMemoryNormalizer } from "./normalizer.js";
import type { NormalizedMemoryDraft } from "./normalization-types.js";

// ============================================================================
// Types
// ============================================================================

export const MEMORY_CATEGORIES = ["preference", "fact", "decision", "entity", "other"] as const;

interface ToolContext {
  retriever: MemoryRetriever;
  store: MemoryStore;
  scopeManager: MemoryScopeManager;
  embedder: Embedder;
  normalizer?: ReturnType<typeof createMemoryNormalizer> | null;
  agentId?: string;
}

// ============================================================================
// Utility Functions
// ============================================================================

function clampInt(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  return Math.min(max, Math.max(min, Math.floor(value)));
}

function clamp01(value: number, fallback = 0.7): number {
  if (!Number.isFinite(value)) return fallback;
  return Math.min(1, Math.max(0, value));
}

function looksEnvironmentFact(text: string): boolean {
  return /\b(path|shell|node|npm|pnpm|zsh|bash|launchd|gateway|workspace|env|environment|runtime|cli|curl|python|log|logs|test|tests|playwright)\b|环境|環境|路径|路徑|运行时|運行時|终端|終端|日志|日誌|测试|測試|命令/.test(text.toLowerCase());
}

function inferAtomicForStore(
  category: string,
  text: string,
  confidence: number,
): AtomicMemoryInput | undefined {
  switch (category) {
    case "preference":
      return { unitType: "preference", sourceKind: "user", confidence };
    case "decision":
      return { unitType: "decision", sourceKind: "user", confidence };
    case "entity":
      return { unitType: "entity", sourceKind: "user", confidence };
    case "fact":
      if (looksEnvironmentFact(text)) {
        return { unitType: "environment", sourceKind: "tool", confidence };
      }
      return { unitType: "fact", sourceKind: "agent", confidence };
    default:
      return undefined;
  }
}

const atomicMemoryInputSchema = Type.Object(
  {
    unitType: Type.Optional(stringEnum(ATOMIC_MEMORY_UNIT_TYPES)),
    sourceKind: Type.Optional(stringEnum(ATOMIC_MEMORY_SOURCE_KINDS)),
    confidence: Type.Optional(Type.Number({ description: "Confidence score 0-1 (defaults to importance)" })),
    sourceRef: Type.Optional(Type.String({ description: "Optional source reference for this atomic memory" })),
    tags: Type.Optional(Type.Array(Type.String({ description: "Short keyword tag" }))),
  },
  { additionalProperties: false }
);

function formatAtomicBadge(metadata?: string): string {
  const atomic = extractAtomicMemory(metadata);
  if (!atomic) return "";
  return `, unit=${atomic.unitType}, source=${atomic.sourceKind}, confidence=${Math.round(atomic.confidence * 100)}%`;
}

function sanitizeMemoryForSerialization(results: RetrievalResult[]) {
  return results.map((r) => {
    const atomic = extractAtomicMemory(r.entry.metadata);
    return {
      id: r.entry.id,
      text: r.entry.text,
      category: r.entry.category,
      scope: r.entry.scope,
      importance: r.entry.importance,
      score: r.score,
      sources: r.sources,
      ...(atomic ? { atomic } : {}),
      knowledgeUnit: describeKnowledgeUnit(r.entry),
    };
  });
}

async function storeDrafts(
  drafts: NormalizedMemoryDraft[],
  context: Pick<ToolContext, "store" | "embedder">,
  targetScope: string,
  defaultImportance = 0.7,
) {
  const stored = [];

  for (const draft of drafts) {
    const vector = await context.embedder.embedPassage(draft.canonicalText);
    const existing = await context.store.vectorSearch(vector, 1, 0.1, [targetScope]);
    if (existing.length > 0 && existing[0].score > 0.98) {
      continue;
    }

    const metadata = buildAtomicMemoryMetadata(draft.category, {
      unitType: draft.atomic.unitType,
      sourceKind: draft.atomic.sourceKind,
      confidence: draft.atomic.confidence ?? defaultImportance,
      sourceRef: draft.atomic.sourceRef,
      tags: draft.atomic.tags,
    });

    const entry = await context.store.store({
      text: draft.canonicalText,
      vector,
      importance: defaultImportance,
      category: draft.category,
      scope: targetScope,
      ...(metadata ? { metadata } : {}),
    });

    stored.push(entry);
  }

  return stored;
}

// ============================================================================
// Core Tools (Backward Compatible)
// ============================================================================

export function registerMemoryRecallTool(api: OpenClawPluginApi, context: ToolContext) {
  api.registerTool(
    {
      name: "memory_recall",
      label: "Memory Recall",
      description: "Search through long-term memories using hybrid retrieval (vector + keyword search). Use when you need context about user preferences, past decisions, or previously discussed topics.",
      parameters: Type.Object({
        query: Type.String({ description: "Search query for finding relevant memories" }),
        limit: Type.Optional(Type.Number({ description: "Max results to return (default: 5, max: 20)" })),
        scope: Type.Optional(Type.String({ description: "Specific memory scope to search in (optional)" })),
        category: Type.Optional(stringEnum(MEMORY_CATEGORIES)),
      }),
      async execute(_toolCallId, params) {
        const { query, limit = 5, scope, category } = params as {
          query: string;
          limit?: number;
          scope?: string;
          category?: string;
        };

        try {
          const safeLimit = clampInt(limit, 1, 20);

          // Determine accessible scopes
          let scopeFilter = context.scopeManager.getAccessibleScopes(context.agentId);
          if (scope) {
            if (context.scopeManager.isAccessible(scope, context.agentId)) {
              scopeFilter = [scope];
            } else {
              return {
                content: [{ type: "text", text: `Access denied to scope: ${scope}` }],
                details: { error: "scope_access_denied", requestedScope: scope },
              };
            }
          }

          const results = await context.retriever.retrieve({
            query,
            limit: safeLimit,
            scopeFilter,
            category,
            source: "manual",
          });

          if (results.length === 0) {
            return {
              content: [{ type: "text", text: "No relevant memories found." }],
              details: { count: 0, query, scopes: scopeFilter },
            };
          }

          const text = results
            .map((r, i) => {
              const sources = [];
              if (r.sources.vector) sources.push("vector");
              if (r.sources.bm25) sources.push("BM25");
              if (r.sources.reranked) sources.push("reranked");

              return `${i + 1}. [${r.entry.id}] [${r.entry.category}:${r.entry.scope}] ${r.entry.text} (${(r.score * 100).toFixed(0)}%${sources.length > 0 ? `, ${sources.join('+')}` : ''}${formatAtomicBadge(r.entry.metadata)})`;
            })
            .join("\n");

          const serializedMemories = sanitizeMemoryForSerialization(results);

          return {
            content: [{ type: "text", text: `Found ${results.length} memories:\n\n${text}` }],
            details: {
              count: results.length,
              memories: serializedMemories,
              knowledgeUnits: serializedMemories.map((memory) => memory.knowledgeUnit),
              query,
              scopes: scopeFilter,
              retrievalMode: context.retriever.getConfig().mode,
            },
          };
        } catch (error) {
          return {
            content: [{ type: "text", text: `Memory recall failed: ${error instanceof Error ? error.message : String(error)}` }],
            details: { error: "recall_failed", message: String(error) },
          };
        }
      },
    },
    { name: "memory_recall" }
  );
}

export function registerMemoryStoreTool(api: OpenClawPluginApi, context: ToolContext) {
  api.registerTool(
    {
      name: "memory_store",
      label: "Memory Store",
      description: "Save important information in long-term memory. Use for preferences, facts, decisions, and other notable information.",
      parameters: Type.Object({
        text: Type.String({ description: "Information to remember" }),
        importance: Type.Optional(Type.Number({ description: "Importance score 0-1 (default: 0.7)" })),
        category: Type.Optional(stringEnum(MEMORY_CATEGORIES)),
        scope: Type.Optional(Type.String({ description: "Memory scope (optional, defaults to agent scope)" })),
        atomic: Type.Optional(atomicMemoryInputSchema),
      }),
      async execute(_toolCallId, params) {
        const {
          text,
          importance = 0.7,
          category = "other",
          scope,
          atomic,
        } = params as {
          text: string;
          importance?: number;
          category?: string;
          scope?: string;
          atomic?: AtomicMemoryInput;
        };

        try {
          // Determine target scope
          let targetScope = scope || context.scopeManager.getDefaultScope(context.agentId);

          // Validate scope access
          if (!context.scopeManager.isAccessible(targetScope, context.agentId)) {
            return {
              content: [{ type: "text", text: `Access denied to scope: ${targetScope}` }],
              details: { error: "scope_access_denied", requestedScope: targetScope },
            };
          }

          // Reject noise before wasting an embedding API call
          if (isNoise(text)) {
            return {
              content: [{ type: "text", text: `Skipped: text detected as noise (greeting, boilerplate, or meta-question)` }],
              details: { action: "noise_filtered", text: text.slice(0, 60) },
            };
          }

          const safeImportance = clamp01(importance, 0.7);
          const inferredAtomic = inferAtomicForStore(category, text, safeImportance);
          const effectiveAtomic = atomic ?? inferredAtomic;

          if (atomic || !context.normalizer) {
            const vector = await context.embedder.embedPassage(text);

            // Check for duplicates using raw vector similarity (bypasses importance/recency weighting)
            const existing = await context.store.vectorSearch(vector, 1, 0.1, [targetScope]);

            if (existing.length > 0 && existing[0].score > 0.98) {
              return {
                content: [
                  {
                    type: "text",
                    text: `Similar memory already exists: "${existing[0].entry.text}"`,
                  },
                ],
                details: {
                  action: "duplicate",
                  existingId: existing[0].entry.id,
                  existingText: existing[0].entry.text,
                  existingScope: existing[0].entry.scope,
                  similarity: existing[0].score,
                  existingKnowledgeUnit: describeKnowledgeUnit(existing[0].entry),
                },
              };
            }

            const metadata = effectiveAtomic
              ? buildAtomicMemoryMetadata(category, {
                  ...effectiveAtomic,
                  confidence: effectiveAtomic.confidence ?? safeImportance,
                })
              : undefined;

            const entry = await context.store.store({
              text,
              vector,
              importance: safeImportance,
              category: category as any,
              scope: targetScope,
              ...(metadata ? { metadata } : {}),
            });

            const atomicMemory = extractAtomicMemory(entry.metadata);
            const knowledgeUnit = describeKnowledgeUnit(entry);

            return {
              content: [{ type: "text", text: `Stored: "${text.slice(0, 100)}${text.length > 100 ? '...' : ''}" in scope '${targetScope}'` }],
              details: {
                action: "created",
                id: entry.id,
                scope: entry.scope,
                category: entry.category,
                importance: entry.importance,
                ...(atomicMemory ? { atomic: atomicMemory } : {}),
                knowledgeUnit,
              },
            };
          }

          const normalizedEntries = await context.normalizer.normalizeCandidate({
            text,
            role: "user",
            sourceKind: effectiveAtomic?.sourceKind ?? "user",
            category: category as any,
            unitType: effectiveAtomic?.unitType ?? (inferredAtomic?.unitType ?? "other"),
          }, {
            agentId: context.agentId,
            scope: targetScope,
            source: "memory_store",
            confidence: safeImportance,
            sourceRef: "memory_store",
          });

          const created = await storeDrafts(normalizedEntries, context, targetScope, safeImportance);

          if (created.length === 0) {
            return {
              content: [{ type: "text", text: `No new memory stored. Normalized result matched existing memories in scope '${targetScope}'.` }],
              details: {
                action: "duplicate_after_normalization",
                scope: targetScope,
                normalized: normalizedEntries.map((entry) => ({
                  text: entry.canonicalText,
                  category: entry.category,
                  atomic: entry.atomic,
                })),
              },
            };
          }

          const knowledgeUnits = created.map((entry) => describeKnowledgeUnit(entry));
          return {
            content: [{
              type: "text",
              text: created.length === 1
                ? `Stored normalized memory in scope '${targetScope}': "${created[0].text.slice(0, 100)}${created[0].text.length > 100 ? "..." : ""}"`
                : `Stored ${created.length} normalized memories in scope '${targetScope}'.`,
            }],
            details: {
              action: created.length === 1 ? "created" : "created_batch",
              count: created.length,
              ids: created.map((entry) => entry.id),
              memories: created.map((entry) => ({
                id: entry.id,
                text: entry.text,
                category: entry.category,
                scope: entry.scope,
                importance: entry.importance,
                atomic: extractAtomicMemory(entry.metadata),
              })),
              knowledgeUnits,
              normalization: normalizedEntries.map((entry) => ({
                canonicalText: entry.canonicalText,
                category: entry.category,
                atomic: entry.atomic,
                normalizationMode: entry.normalizationMode,
                reason: entry.reason,
              })),
            },
          };
        } catch (error) {
          return {
            content: [{ type: "text", text: `Memory storage failed: ${error instanceof Error ? error.message : String(error)}` }],
            details: { error: "store_failed", message: String(error) },
          };
        }
      },
    },
    { name: "memory_store" }
  );
}

export function registerMemoryForgetTool(api: OpenClawPluginApi, context: ToolContext) {
  api.registerTool(
    {
      name: "memory_forget",
      label: "Memory Forget",
      description: "Delete specific memories. Supports both search-based and direct ID-based deletion.",
      parameters: Type.Object({
        query: Type.Optional(Type.String({ description: "Search query to find memory to delete" })),
        memoryId: Type.Optional(Type.String({ description: "Specific memory ID to delete" })),
        scope: Type.Optional(Type.String({ description: "Scope to search/delete from (optional)" })),
      }),
      async execute(_toolCallId, params) {
        const { query, memoryId, scope } = params as {
          query?: string;
          memoryId?: string;
          scope?: string;
        };

        try {
          // Determine accessible scopes
          let scopeFilter = context.scopeManager.getAccessibleScopes(context.agentId);
          if (scope) {
            if (context.scopeManager.isAccessible(scope, context.agentId)) {
              scopeFilter = [scope];
            } else {
              return {
                content: [{ type: "text", text: `Access denied to scope: ${scope}` }],
                details: { error: "scope_access_denied", requestedScope: scope },
              };
            }
          }

          if (memoryId) {
            const deleted = await context.store.delete(memoryId, scopeFilter);
            if (deleted) {
              return {
                content: [{ type: "text", text: `Memory ${memoryId} forgotten.` }],
                details: { action: "deleted", id: memoryId },
              };
            } else {
              return {
                content: [{ type: "text", text: `Memory ${memoryId} not found or access denied.` }],
                details: { error: "not_found", id: memoryId },
              };
            }
          }

          if (query) {
            const results = await context.retriever.retrieve({
              query,
              limit: 5,
              scopeFilter,
            });

            if (results.length === 0) {
              return {
                content: [{ type: "text", text: "No matching memories found." }],
                details: { found: 0, query },
              };
            }

            if (results.length === 1 && results[0].score > 0.9) {
              const deleted = await context.store.delete(results[0].entry.id, scopeFilter);
              if (deleted) {
                return {
                  content: [{ type: "text", text: `Forgotten: "${results[0].entry.text}"` }],
                  details: { action: "deleted", id: results[0].entry.id },
                };
              }
            }

            const list = results
              .map(r => `- [${r.entry.id.slice(0, 8)}] ${r.entry.text.slice(0, 60)}${r.entry.text.length > 60 ? '...' : ''}`)
              .join("\n");

            return {
              content: [
                {
                  type: "text",
                  text: `Found ${results.length} candidates. Specify memoryId to delete:\n${list}`,
                },
              ],
              details: {
                action: "candidates",
                candidates: sanitizeMemoryForSerialization(results),
              },
            };
          }

          return {
            content: [{ type: "text", text: "Provide either 'query' to search for memories or 'memoryId' to delete specific memory." }],
            details: { error: "missing_param" },
          };
        } catch (error) {
          return {
            content: [{ type: "text", text: `Memory deletion failed: ${error instanceof Error ? error.message : String(error)}` }],
            details: { error: "delete_failed", message: String(error) },
          };
        }
      },
    },
    { name: "memory_forget" }
  );
}

// ============================================================================
// Update Tool
// ============================================================================

export function registerMemoryUpdateTool(api: OpenClawPluginApi, context: ToolContext) {
  api.registerTool(
    {
      name: "memory_update",
      label: "Memory Update",
      description: "Update an existing memory in-place. Preserves original timestamp. Use when correcting outdated info or adjusting importance/category without losing creation date.",
      parameters: Type.Object({
        memoryId: Type.String({ description: "ID of the memory to update (full UUID or 8+ char prefix)" }),
        text: Type.Optional(Type.String({ description: "New text content (triggers re-embedding)" })),
        importance: Type.Optional(Type.Number({ description: "New importance score 0-1" })),
        category: Type.Optional(stringEnum(MEMORY_CATEGORIES)),
        atomic: Type.Optional(atomicMemoryInputSchema),
      }),
      async execute(_toolCallId, params) {
        const { memoryId, text, importance, category, atomic } = params as {
          memoryId: string;
          text?: string;
          importance?: number;
          category?: string;
          atomic?: AtomicMemoryInput;
        };

        try {
          if (!text && importance === undefined && !category && !atomic) {
            return {
              content: [{ type: "text", text: "Nothing to update. Provide at least one of: text, importance, category, atomic." }],
              details: { error: "no_updates" },
            };
          }

          // Determine accessible scopes
          const scopeFilter = context.scopeManager.getAccessibleScopes(context.agentId);

          // Resolve memoryId: if it doesn't look like a UUID, try search
          let resolvedId = memoryId;
          const uuidLike = /^[0-9a-f]{8}(-[0-9a-f]{4}){0,4}/i.test(memoryId);
          if (!uuidLike) {
            // Treat as search query
            const results = await context.retriever.retrieve({
              query: memoryId,
              limit: 3,
              scopeFilter,
            });
            if (results.length === 0) {
              return {
                content: [{ type: "text", text: `No memory found matching "${memoryId}".` }],
                details: { error: "not_found", query: memoryId },
              };
            }
            if (results.length === 1 || results[0].score > 0.85) {
              resolvedId = results[0].entry.id;
            } else {
              const list = results
                .map(r => `- [${r.entry.id.slice(0, 8)}] ${r.entry.text.slice(0, 60)}${r.entry.text.length > 60 ? '...' : ''}`)
                .join("\n");
              return {
                content: [{ type: "text", text: `Multiple matches. Specify memoryId:\n${list}` }],
                details: { action: "candidates", candidates: sanitizeMemoryForSerialization(results) },
              };
            }
          }

          // If text changed, re-embed; reject noise
          let newVector: number[] | undefined;
          if (text) {
            if (isNoise(text)) {
              return {
                content: [{ type: "text", text: "Skipped: updated text detected as noise" }],
                details: { action: "noise_filtered" },
              };
            }
            newVector = await context.embedder.embedPassage(text);
          }

          const current = atomic ? await context.store.getById(resolvedId, scopeFilter) : null;
          if (atomic && !current) {
            return {
              content: [{ type: "text", text: `Memory ${resolvedId.slice(0, 8)}... not found or access denied.` }],
              details: { error: "not_found", id: resolvedId },
            };
          }

          const updates: Record<string, any> = {};
          const fieldsUpdated: string[] = [];
          if (text) updates.text = text;
          if (text) fieldsUpdated.push("text");
          if (newVector) updates.vector = newVector;
          if (importance !== undefined) {
            updates.importance = clamp01(importance, 0.7);
            fieldsUpdated.push("importance");
          }
          if (category) {
            updates.category = category;
            fieldsUpdated.push("category");
          }
          if (atomic && current) {
            const metadata = buildAtomicMemoryMetadata(category ?? current.category, atomic, current.metadata);
            if (metadata) {
              updates.metadata = metadata;
              fieldsUpdated.push("atomic");
            }
          }

          const updated = await context.store.update(resolvedId, updates, scopeFilter);

          if (!updated) {
            return {
              content: [{ type: "text", text: `Memory ${resolvedId.slice(0, 8)}... not found or access denied.` }],
              details: { error: "not_found", id: resolvedId },
            };
          }

          const atomicMemory = extractAtomicMemory(updated.metadata);
          const knowledgeUnit = describeKnowledgeUnit(updated);
          return {
            content: [{ type: "text", text: `Updated memory ${updated.id.slice(0, 8)}...: "${updated.text.slice(0, 80)}${updated.text.length > 80 ? '...' : ''}"` }],
            details: {
              action: "updated",
              id: updated.id,
              scope: updated.scope,
              category: updated.category,
              importance: updated.importance,
              ...(atomicMemory ? { atomic: atomicMemory } : {}),
              knowledgeUnit,
              fieldsUpdated,
            },
          };
        } catch (error) {
          return {
            content: [{ type: "text", text: `Memory update failed: ${error instanceof Error ? error.message : String(error)}` }],
            details: { error: "update_failed", message: String(error) },
          };
        }
      },
    },
    { name: "memory_update" }
  );
}

// ============================================================================
// Management Tools (Optional)
// ============================================================================

export function registerMemoryStatsTool(api: OpenClawPluginApi, context: ToolContext) {
  api.registerTool(
    {
      name: "memory_stats",
      label: "Memory Statistics",
      description: "Get statistics about memory usage, scopes, and categories.",
      parameters: Type.Object({
        scope: Type.Optional(Type.String({ description: "Specific scope to get stats for (optional)" })),
      }),
      async execute(_toolCallId, params) {
        const { scope } = params as { scope?: string };

        try {
          // Determine accessible scopes
          let scopeFilter = context.scopeManager.getAccessibleScopes(context.agentId);
          if (scope) {
            if (context.scopeManager.isAccessible(scope, context.agentId)) {
              scopeFilter = [scope];
            } else {
              return {
                content: [{ type: "text", text: `Access denied to scope: ${scope}` }],
                details: { error: "scope_access_denied", requestedScope: scope },
              };
            }
          }

          const stats = await context.store.stats(scopeFilter);
          const scopeManagerStats = context.scopeManager.getStats();
          const retrievalConfig = context.retriever.getConfig();

          const text = [
            `Memory Statistics:`,
            `• Total memories: ${stats.totalCount}`,
            `• Atomic memories: ${stats.atomicCount}`,
            `• Available scopes: ${scopeManagerStats.totalScopes}`,
            `• Retrieval mode: ${retrievalConfig.mode}`,
            `• FTS support: ${context.store.hasFtsSupport ? 'Yes' : 'No'}`,
            ``,
            `Memories by scope:`,
            ...Object.entries(stats.scopeCounts).map(([s, count]) => `  • ${s}: ${count}`),
            ``,
            `Memories by category:`,
            ...Object.entries(stats.categoryCounts).map(([c, count]) => `  • ${c}: ${count}`),
            ``,
            `Atomic memories by unit type:`,
            ...(Object.keys(stats.atomicUnitTypeCounts).length > 0
              ? Object.entries(stats.atomicUnitTypeCounts).map(([c, count]) => `  • ${c}: ${count}`)
              : [`  • none`]),
            ``,
            `Atomic memories by source kind:`,
            ...(Object.keys(stats.atomicSourceKindCounts).length > 0
              ? Object.entries(stats.atomicSourceKindCounts).map(([c, count]) => `  • ${c}: ${count}`)
              : [`  • none`]),
          ].join('\n');

          return {
            content: [{ type: "text", text }],
            details: {
              stats,
              scopeManagerStats,
              retrievalConfig: {
                ...retrievalConfig,
                rerankApiKey: retrievalConfig.rerankApiKey ? "***" : undefined,
              },
              hasFtsSupport: context.store.hasFtsSupport,
            },
          };
        } catch (error) {
          return {
            content: [{ type: "text", text: `Failed to get memory stats: ${error instanceof Error ? error.message : String(error)}` }],
            details: { error: "stats_failed", message: String(error) },
          };
        }
      },
    },
    { name: "memory_stats" }
  );
}

export function registerMemoryListTool(api: OpenClawPluginApi, context: ToolContext) {
  api.registerTool(
    {
      name: "memory_list",
      label: "Memory List",
      description: "List recent memories with optional filtering by scope and category.",
      parameters: Type.Object({
        limit: Type.Optional(Type.Number({ description: "Max memories to list (default: 10, max: 50)" })),
        scope: Type.Optional(Type.String({ description: "Filter by specific scope (optional)" })),
        category: Type.Optional(stringEnum(MEMORY_CATEGORIES)),
        offset: Type.Optional(Type.Number({ description: "Number of memories to skip (default: 0)" })),
      }),
      async execute(_toolCallId, params) {
        const {
          limit = 10,
          scope,
          category,
          offset = 0,
        } = params as {
          limit?: number;
          scope?: string;
          category?: string;
          offset?: number;
        };

        try {
          const safeLimit = clampInt(limit, 1, 50);
          const safeOffset = clampInt(offset, 0, 1000);

          // Determine accessible scopes
          let scopeFilter = context.scopeManager.getAccessibleScopes(context.agentId);
          if (scope) {
            if (context.scopeManager.isAccessible(scope, context.agentId)) {
              scopeFilter = [scope];
            } else {
              return {
                content: [{ type: "text", text: `Access denied to scope: ${scope}` }],
                details: { error: "scope_access_denied", requestedScope: scope },
              };
            }
          }

          const entries = await context.store.list(scopeFilter, category, safeLimit, safeOffset);

          if (entries.length === 0) {
            return {
              content: [{ type: "text", text: "No memories found." }],
              details: { count: 0, filters: { scope, category, limit: safeLimit, offset: safeOffset } },
            };
          }

          const text = entries
            .map((entry, i) => {
              const date = new Date(entry.timestamp).toISOString().split('T')[0];
              return `${safeOffset + i + 1}. [${entry.id}] [${entry.category}:${entry.scope}] ${entry.text.slice(0, 100)}${entry.text.length > 100 ? '...' : ''} (${date}${formatAtomicBadge(entry.metadata)})`;
            })
            .join('\n');

          const memories = entries.map((entry) => {
            const atomic = extractAtomicMemory(entry.metadata);
            return {
              id: entry.id,
              text: entry.text,
              category: entry.category,
              scope: entry.scope,
              importance: entry.importance,
              timestamp: entry.timestamp,
              ...(atomic ? { atomic } : {}),
              knowledgeUnit: describeKnowledgeUnit(entry),
            };
          });

          return {
            content: [{ type: "text", text: `Recent memories (showing ${entries.length}):\n\n${text}` }],
            details: {
              count: entries.length,
              memories,
              knowledgeUnits: memories.map((memory) => memory.knowledgeUnit),
              filters: { scope, category, limit: safeLimit, offset: safeOffset },
            },
          };
        } catch (error) {
          return {
            content: [{ type: "text", text: `Failed to list memories: ${error instanceof Error ? error.message : String(error)}` }],
            details: { error: "list_failed", message: String(error) },
          };
        }
      },
    },
    { name: "memory_list" }
  );
}

// ============================================================================
// Tool Registration Helper
// ============================================================================

export function registerAllMemoryTools(
  api: OpenClawPluginApi,
  context: ToolContext,
  options: {
    enableManagementTools?: boolean;
  } = {}
) {
  // Core tools (always enabled)
  registerMemoryRecallTool(api, context);
  registerMemoryStoreTool(api, context);
  registerMemoryForgetTool(api, context);
  registerMemoryUpdateTool(api, context);

  // Management tools (optional)
  if (options.enableManagementTools) {
    registerMemoryStatsTool(api, context);
    registerMemoryListTool(api, context);
  }
}
