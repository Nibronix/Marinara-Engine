// ──────────────────────────────────────────────
// Knowledge Retrieval Agent — Chunked RAG Pipeline
// ──────────────────────────────────────────────
// Scans lorebook entries (or other reference material) for information
// relevant to the current conversation. If the material doesn't fit in
// a single LLM context window, it splits it into chunks and runs
// multiple extraction passes, then consolidates the results.
// ──────────────────────────────────────────────
import {
  estimateTextTokens,
  sliceTextToTokenBudget,
  type AgentContext,
  type AgentResult,
} from "@marinara-engine/shared";
import { settleAgentJobsWithConcurrencyLimit } from "./agent-concurrency.js";
import type { BaseLLMProvider } from "../llm/base-provider.js";
import { executeAgent, type AgentExecConfig } from "./agent-executor.js";

/**
 * Rough token estimate: ~4 characters per token for English text.
 * We leave headroom for the system prompt + context block.
 */
function estimateTokens(text: string): number {
  return estimateTextTokens(text);
}

function normalizeSourceContextBudget(value: unknown, fallback = 6000): number {
  const parsed = typeof value === "number" ? value : typeof value === "string" && value.trim() ? Number(value) : NaN;
  if (!Number.isFinite(parsed) || parsed < 256) return fallback;
  return Math.max(256, Math.floor(parsed));
}

function splitOversizedEntry(text: string, maxTokens: number): string[] {
  const chunks: string[] = [];
  let remaining = text.trim();

  while (remaining) {
    const window = sliceTextToTokenBudget(remaining, maxTokens);
    if (window.length === remaining.length) {
      chunks.push(remaining);
      break;
    }
    const splitAt = Math.max(window.lastIndexOf("\n"), window.lastIndexOf(". "), window.lastIndexOf("; "));
    const cut = splitAt > window.length * 0.5 ? splitAt + 1 : window.length;
    chunks.push(remaining.slice(0, cut).trim());
    remaining = remaining.slice(cut).trim();
  }

  return chunks;
}

/**
 * Split text into chunks of approximately `maxTokens` tokens each.
 * Splits on double-newlines (entry boundaries) to keep entries intact.
 */
function chunkText(text: string, maxTokens: number): string[] {
  const entries = text.split(/\n\n+/);
  const chunks: string[] = [];
  let current = "";

  for (const entry of entries) {
    if (estimateTokens(entry) > maxTokens) {
      if (current.trim()) {
        chunks.push(current.trim());
        current = "";
      }
      chunks.push(...splitOversizedEntry(entry, maxTokens));
      continue;
    }

    const combined = current ? current + "\n\n" + entry : entry;
    if (estimateTokens(combined) > maxTokens && current) {
      chunks.push(current.trim());
      current = entry;
    } else {
      current = combined;
    }
  }
  if (current.trim()) {
    chunks.push(current.trim());
  }
  return chunks.length > 0 ? chunks : [text];
}

/**
 * Execute the knowledge-retrieval agent with automatic chunking.
 *
 * If the source material fits the agent's context budget, runs a single pass.
 * Otherwise, splits into chunks and runs:
 *   - Parallel extraction calls, within the connection's limit of up to 16
 *   - The final chunk, which also consolidates prior extractions
 *
 * Returns the standard AgentResult with type "context_injection".
 */
export async function executeKnowledgeRetrieval(
  config: AgentExecConfig & { maxParallelJobs?: number },
  baseContext: AgentContext,
  provider: BaseLLMProvider,
  model: string,
  sourceMaterial: string,
): Promise<AgentResult> {
  // Reserve tokens for system prompt (~600) and context block (~1500).
  // Rough budget for source material: whatever's left
  const requestedContextBudget = normalizeSourceContextBudget(config.settings.sourceContextBudget);
  const providerContextBudget = provider.maxContextValue
    ? Math.max(256, provider.maxContextValue - 2500)
    : requestedContextBudget;
  const contextBudget = Math.min(requestedContextBudget, providerContextBudget);

  const materialTokens = estimateTokens(sourceMaterial);

  // ── Single-pass: material fits in one call ──
  if (materialTokens <= contextBudget) {
    const context: AgentContext = {
      ...baseContext,
      memory: {
        ...baseContext.memory,
        _sourceMaterial: sourceMaterial,
      },
    };
    return executeAgent(config, context, provider, model);
  }

  // ── Multi-pass: split into chunks ──
  const chunks = chunkText(sourceMaterial, contextBudget);
  const startedAt = Date.now();
  const finalIndex = chunks.length - 1;
  const concurrency = baseContext.sequentialExecution ? 1 : Math.min(16, config.maxParallelJobs ?? 1);
  let totalTokens = 0;
  const failures: string[] = [];

  const runChunk = (source: string, index: number, previousExtractions: string[] = []) =>
    executeAgent(
      config,
      {
        ...baseContext,
        memory: {
          ...baseContext.memory,
          _sourceMaterial: source,
          _chunkInfo: { current: index + 1, total: chunks.length },
          ...(previousExtractions.length > 0 ? { _previousExtractions: previousExtractions } : {}),
        },
      },
      provider,
      model,
    );

  const readExtraction = (result: AgentResult, index: number): string | null => {
    totalTokens += result.tokensUsed;
    if (!result.success) {
      failures.push(result.error || `chunk ${index + 1} failed`);
      return null;
    }
    const text = typeof result.data === "string" ? result.data : ((result.data as { text?: string })?.text ?? "");
    return text && text !== "No relevant information found." ? text : null;
  };

  // The worker pool returns results in source order even if requests finish out of order.
  const partialResults = await settleAgentJobsWithConcurrencyLimit(chunks.slice(0, finalIndex), concurrency, runChunk);
  const extractions = partialResults.flatMap((result, index) => {
    if (result.status === "rejected") throw result.reason;
    const text = readExtraction(result.value, index);
    return text ? [text] : [];
  });

  // Keep the final chunk and consolidation together, as in the sequential scan.
  const finalResult = await runChunk(chunks[finalIndex]!, finalIndex, extractions);
  const finalText = readExtraction(finalResult, finalIndex) ?? extractions.join("\n\n");

  const failedPasses = failures.length;
  return {
    agentId: config.id,
    agentType: config.type,
    type: "context_injection",
    data: { text: finalText },
    tokensUsed: totalTokens,
    durationMs: Date.now() - startedAt,
    success: failedPasses === 0,
    error:
      failedPasses > 0
        ? `${failedPasses}/${chunks.length} knowledge retrieval extraction passes failed: ${failures[0]}`
        : null,
  };
}
