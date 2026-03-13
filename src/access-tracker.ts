import type { MemoryStore } from "./store.js";

export interface AccessMetadata {
  readonly accessCount: number;
  readonly lastAccessedAt: number;
}

export interface AccessTrackerOptions {
  readonly store: MemoryStore;
  readonly logger: {
    warn: (...args: unknown[]) => void;
    info?: (...args: unknown[]) => void;
  };
  readonly debounceMs?: number;
}

const MIN_ACCESS_COUNT = 0;
const MAX_ACCESS_COUNT = 10_000;
const ACCESS_DECAY_HALF_LIFE_DAYS = 30;

function clampAccessCount(value: number): number {
  if (!Number.isFinite(value)) return MIN_ACCESS_COUNT;
  return Math.min(MAX_ACCESS_COUNT, Math.max(MIN_ACCESS_COUNT, Math.floor(value)));
}

export function parseAccessMetadata(metadata: string | undefined): AccessMetadata {
  if (metadata === undefined || metadata === "") {
    return { accessCount: 0, lastAccessedAt: 0 };
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(metadata);
  } catch {
    return { accessCount: 0, lastAccessedAt: 0 };
  }

  if (typeof parsed !== "object" || parsed === null) {
    return { accessCount: 0, lastAccessedAt: 0 };
  }

  const obj = parsed as Record<string, unknown>;
  const rawCount = typeof obj.accessCount === "number" ? obj.accessCount : 0;
  const rawLastAccessed = typeof obj.lastAccessedAt === "number" ? obj.lastAccessedAt : 0;

  return {
    accessCount: clampAccessCount(rawCount),
    lastAccessedAt: Number.isFinite(rawLastAccessed) && rawLastAccessed >= 0 ? rawLastAccessed : 0,
  };
}

export function buildUpdatedMetadata(existingMetadata: string | undefined, accessDelta: number): string {
  let existing: Record<string, unknown> = {};

  if (existingMetadata !== undefined && existingMetadata !== "") {
    try {
      const parsed = JSON.parse(existingMetadata);
      if (typeof parsed === "object" && parsed !== null) {
        existing = { ...parsed };
      }
    } catch {
      // Ignore malformed JSON and rebuild from scratch.
    }
  }

  const prev = parseAccessMetadata(existingMetadata);
  const newCount = clampAccessCount(prev.accessCount + accessDelta);

  return JSON.stringify({
    ...existing,
    accessCount: newCount,
    lastAccessedAt: Date.now(),
  });
}

export function computeEffectiveHalfLife(
  baseHalfLife: number,
  accessCount: number,
  lastAccessedAt: number,
  reinforcementFactor: number,
  maxMultiplier: number,
): number {
  if (reinforcementFactor === 0 || accessCount <= 0) {
    return baseHalfLife;
  }

  const now = Date.now();
  const daysSinceLastAccess = Math.max(0, (now - lastAccessedAt) / (1000 * 60 * 60 * 24));
  const accessFreshness = Math.exp(-daysSinceLastAccess * (Math.LN2 / ACCESS_DECAY_HALF_LIFE_DAYS));
  const effectiveAccessCount = accessCount * accessFreshness;
  const extension = baseHalfLife * reinforcementFactor * Math.log1p(effectiveAccessCount);
  const cap = baseHalfLife * maxMultiplier;
  return Math.min(baseHalfLife + extension, cap);
}

export class AccessTracker {
  private readonly pending: Map<string, number> = new Map();
  private debounceTimer: ReturnType<typeof setTimeout> | null = null;
  private flushPromise: Promise<void> | null = null;
  private readonly debounceMs: number;
  private readonly store: MemoryStore;
  private readonly logger: {
    warn: (...args: unknown[]) => void;
    info?: (...args: unknown[]) => void;
  };

  constructor(options: AccessTrackerOptions) {
    this.store = options.store;
    this.logger = options.logger;
    this.debounceMs = options.debounceMs ?? 5_000;
  }

  recordAccess(ids: readonly string[]): void {
    for (const id of ids) {
      const current = this.pending.get(id) ?? 0;
      this.pending.set(id, current + 1);
    }
    this.resetTimer();
  }

  getPendingUpdates(): Map<string, number> {
    return new Map(this.pending);
  }

  async flush(): Promise<void> {
    this.clearTimer();

    if (this.flushPromise) {
      await this.flushPromise;
      if (this.pending.size > 0) {
        return this.flush();
      }
      return;
    }

    this.flushPromise = this.doFlush();
    try {
      await this.flushPromise;
    } finally {
      this.flushPromise = null;
    }

    if (this.pending.size > 0) {
      return this.flush();
    }
  }

  destroy(): void {
    this.clearTimer();
    this.pending.clear();
  }

  private resetTimer(): void {
    this.clearTimer();
    this.debounceTimer = setTimeout(() => {
      void this.flush().catch((err) => {
        this.logger.warn("memory-lancedb-pro: access tracker flush failed", err);
      });
    }, this.debounceMs);
  }

  private clearTimer(): void {
    if (this.debounceTimer) {
      clearTimeout(this.debounceTimer);
      this.debounceTimer = null;
    }
  }

  private async doFlush(): Promise<void> {
    if (this.pending.size === 0) return;

    const batch = Array.from(this.pending.entries());
    this.pending.clear();

    let updated = 0;
    for (const [id, accessDelta] of batch) {
      try {
        const current = await this.store.getById(id);
        if (!current) continue;
        const metadata = buildUpdatedMetadata(current.metadata, accessDelta);
        const result = await this.store.update(id, { metadata });
        if (result) updated++;
      } catch (err) {
        this.logger.warn(`memory-lancedb-pro: failed to update access metadata for ${id}`, err);
      }
    }

    if (updated > 0 && this.logger.info) {
      this.logger.info(`memory-lancedb-pro: access tracker flushed ${updated} memory updates`);
    }
  }
}
