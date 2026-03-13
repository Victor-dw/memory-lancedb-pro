/**
 * Adaptive Retrieval
 * Determines whether a query needs memory retrieval at all.
 * Skips retrieval for greetings, commands, simple instructions, and system messages.
 * Saves embedding API calls and reduces noise injection.
 */

// Queries that are clearly NOT memory-retrieval candidates
const SKIP_PATTERNS = [
  // Greetings & pleasantries
  /^(hi|hello|hey|good\s*(morning|afternoon|evening|night)|greetings|yo|sup|howdy|what'?s up)\b/i,
  // System/bot commands
  /^\//,  // slash commands
  /^(run|build|test|ls|cd|git|npm|pip|docker|curl|cat|grep|find|make|sudo)\b/i,
  /^(assistant:|system:|user:)\s*/i,
  // Chinese command-like local requests (should usually use local tools/files, not long-term memory)
  /^(试试|試試|看下|看一下|看看|查下|查一下|列下|列一下|列出|帮我看下|帮我看一下|帮我查下|帮我查一下|帮我列下|帮我列一下|给我看下|给我看一下|给我查下|给我查一下|给我列下|给我列一下)/,
  // Simple affirmations/negations
  /^(yes|no|yep|nope|ok|okay|sure|fine|thanks|thank you|thx|ty|got it|understood|cool|nice|great|good|perfect|awesome|👍|👎|✅|❌)\s*[.!]?$/i,
  // Continuation prompts
  /^(go ahead|continue|proceed|do it|start|begin|next|实施|實施|开始|開始|继续|繼續|好的|可以|行)\s*[.!]?$/i,
  /^continue where you left off\b/i,
  // Pure emoji
  /^[\p{Emoji}\s]+$/u,
  // Heartbeat/system (match anywhere, not just at start, to handle prefixed formats)
  /HEARTBEAT/i,
  /^\[System/i,
  /^TOOLS\.md/i,
  /^\(use `\//i,
  // Single-word utility pings
  /^(ping|pong|test|debug)\s*[.!?]?$/i,
];

const CONTROL_PROMPT_SKIP_PATTERNS = [
  /^You are /i,
  /^Available tools:/i,
  /^When you are using tool/i,
  /^IMPORTANT:/i,
  /^# /,
  /^## /,
];

// Queries that should prefer L0 -> L1 -> L2 routing over auto-injected semantic recall.
// This only affects auto-recall gating; the agent can still explicitly call memory_recall
// later if it discovers a narrow atomic continuity question inside the broader task.
const BROAD_HISTORY_ROUTE_PATTERNS = [
  /\b(where did we leave off|current stage|what stage are we in|next step|what'?s next)\b/i,
  /\b(topic continuity|broad history|history layer|source backtrace)\b/i,
  /\bwhich (layer|l2 files?|sources?) (did you use|did you read|did you check)\b/i,
  /(推进到哪一步|到哪一步了|当前阶段|下一步|接下来做什么|按哪一层|哪一层来源|回源|历史层|L0|L1|L2)/i,
  /(前几天|之前|上次).{0,16}(推进|处理|做到|聊到|进行到).{0,16}(哪一步|哪里)/i,
];

// Queries that SHOULD trigger retrieval even if short
const FORCE_RETRIEVE_PATTERNS = [
  /\b(remember|recall|forgot|memory|memories)\b/i,
  /\b(last time|before|previously|earlier|yesterday|ago)\b/i,
  /\b(my (name|email|phone|address|birthday|preference))\b/i,
  /\b(what did (i|we)|did i (tell|say|mention))\b/i,
  /(你记得|[你妳]記得|之前|上次|以前|还记得|還記得|提到过|提到過|说过|說過)/i,
];

/**
 * Normalize the raw prompt before applying skip/force rules.
 *
 * OpenClaw may wrap cron prompts like:
 *   "[cron:<jobId> <jobName>] run ..."
 *
 * We strip such prefixes so command-style prompts are properly detected and we
 * can skip auto-recall injection (saves tokens).
 */
function normalizeQuery(query: string): string {
  let s = query.trim();

  // Strip OpenClaw cron wrapper prefix.
  s = s.replace(/^\[cron:[^\]]+\]\s*/i, "");

  // Strip OpenClaw timestamp prefix [Mon 2026-03-02 04:21 GMT+8].
  s = s.replace(/^\[[A-Za-z]{3}\s\d{4}-\d{2}-\d{2}\s\d{2}:\d{2}\s[^\]]+\]\s*/, "");

  s = s
    .replace(/^Conversation info \(untrusted metadata\):[\s\S]*?\n\s*\n/i, "")
    .replace(/^Sender \(untrusted metadata\):[\s\S]*?\n\s*\n/i, "")
    .replace(/^Conversation info \(untrusted metadata\):\s*/i, "")
    .replace(/^Sender \(untrusted metadata\):\s*/i, "");

  return s.trim();
}

/**
 * Determine if a query should skip memory retrieval.
 * Returns true if retrieval should be skipped.
 * @param query The raw prompt text
 * @param minLength Optional minimum length override (if set, overrides built-in thresholds)
 */
export function shouldSkipRetrieval(query: string, minLength?: number): boolean {
  const trimmed = normalizeQuery(query);

  // Broad history / project continuity prompts should route through L0/L1/L2 first
  // instead of being pre-filled by auto-recall. This keeps broad semantic recall from
  //抢跑 and preserves the Phase 2 routing boundary.
  if (BROAD_HISTORY_ROUTE_PATTERNS.some(p => p.test(trimmed))) return true;

  if (CONTROL_PROMPT_SKIP_PATTERNS.some(p => p.test(trimmed))) return true;

  // Force retrieve if query has memory-related intent (checked FIRST,
  // before length check, so short CJK queries like "你记得吗" aren't skipped)
  if (FORCE_RETRIEVE_PATTERNS.some(p => p.test(trimmed))) return false;

  // Too short to be meaningful
  if (trimmed.length < 5) return true;

  // Skip if matches any skip pattern
  if (SKIP_PATTERNS.some(p => p.test(trimmed))) return true;

  // If caller provides a custom minimum length, use it
  if (minLength !== undefined && minLength > 0) {
    if (trimmed.length < minLength && !trimmed.includes('?') && !trimmed.includes('？')) return true;
    return false;
  }

  // Skip very short non-question messages (likely commands or affirmations)
  // CJK characters carry more meaning per character, so use a lower threshold
  const hasCJK = /[\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff\uac00-\ud7af]/.test(trimmed);
  const defaultMinLength = hasCJK ? 6 : 15;
  if (trimmed.length < defaultMinLength && !trimmed.includes('?') && !trimmed.includes('？')) return true;

  // Default: do retrieve
  return false;
}
