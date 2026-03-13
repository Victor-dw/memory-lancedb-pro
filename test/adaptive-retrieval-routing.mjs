import assert from "node:assert/strict";
import jitiFactory from "jiti";

const jiti = jitiFactory(import.meta.url, { interopDefault: true });
const { shouldSkipRetrieval } = jiti("../src/adaptive-retrieval.ts");

const cases = [
  {
    name: "broad history Chinese prompt skips auto-recall",
    query: "我们之前推进 main agent 记忆系统 到哪一步了？下一步是什么？",
    expected: true,
  },
  {
    name: "broad history English prompt skips auto-recall",
    query: "Where did we leave off on the memory system, and what is the next step?",
    expected: true,
  },
  {
    name: "atomic preference prompt still allows retrieval",
    query: "你还记得我对结构化总结输出格式的长期偏好吗？",
    expected: false,
  },
  {
    name: "atomic decision prompt still allows retrieval",
    query: "What did we decide last time about using memory_recall for atomic questions?",
    expected: false,
  },
  {
    name: "command-like prompt still skips retrieval",
    query: "run tests",
    expected: true,
  },
];

for (const testCase of cases) {
  assert.equal(
    shouldSkipRetrieval(testCase.query),
    testCase.expected,
    testCase.name,
  );
}

console.log("OK: adaptive retrieval routing test passed");