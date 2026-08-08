/**
 * Semantic compliance screening via embedding similarity against reviewed
 * examples — ported from `src/compliance/embedding_layer.py` +
 * `src/memory/sqlite_vector_store.py`.
 *
 * Differences from the Python original:
 * - embeddings come from an OpenAI-compatible provider
 *   (text-embedding-3-small) instead of Ollama;
 * - examples + vectors live in the local `compliance_examples` table;
 * - when no embedding provider is configured the layer degrades
 *   gracefully: score() returns null and the engine falls back to
 *   rules (+ judge where scores exist) only.
 *
 * Threshold semantics are unchanged (immediate flag ≥ 0.82, judge zone
 * 0.45–0.82, ignore < 0.25) — they live in compliance/index.ts.
 */
import { asc, eq } from "drizzle-orm";
import type { Db } from "../../db/client";
import { complianceExamples } from "../../db/schema";
import { postJson, ProviderError } from "../providers/types";

export const COMPLIANCE_EMBEDDING_MODEL = "text-embedding-3-small";
export const OPENAI_EMBEDDINGS_URL = "https://api.openai.com/v1/embeddings";

/** Highest semantic similarity scores by compliance category. */
export interface EmbeddingScores {
  dnc: number;
  legalThreat: number;
  abuse: number;
  severeHardship: number;
}

export interface EmbeddingClient {
  embed(text: string): Promise<number[]>;
}

/** OpenAI embeddings client (raw fetch). */
export function createOpenAiEmbeddingClient(
  apiKey: string,
  model: string = COMPLIANCE_EMBEDDING_MODEL,
  baseUrl: string = OPENAI_EMBEDDINGS_URL,
): EmbeddingClient {
  return {
    async embed(text: string): Promise<number[]> {
      const json = await postJson(
        "openai",
        baseUrl,
        { authorization: `Bearer ${apiKey}` },
        { model, input: text },
      );
      const data = json.data as Record<string, unknown>[] | undefined;
      const embedding = data?.[0]?.embedding;
      if (!Array.isArray(embedding)) {
        throw new ProviderError("openai embeddings response is missing the vector.", "openai");
      }
      return embedding.map((value) => Number(value));
    },
  };
}

/** Map engine categories to the stored example categories (Python aliases). */
const CATEGORY_ALIASES = {
  dnc: "dnc",
  legalThreat: "legal",
  abuse: "abuse",
  severeHardship: "hardship",
} as const;

type EngineCategory = keyof typeof CATEGORY_ALIASES;

function denseCosineSimilarity(left: number[], right: number[]): number {
  if (left.length === 0 || right.length === 0 || left.length !== right.length) return 0;
  let numerator = 0;
  let leftNorm = 0;
  let rightNorm = 0;
  for (let index = 0; index < left.length; index += 1) {
    numerator += left[index] * right[index];
    leftNorm += left[index] * left[index];
    rightNorm += right[index] * right[index];
  }
  if (leftNorm === 0 || rightNorm === 0) return 0;
  return numerator / (Math.sqrt(leftNorm) * Math.sqrt(rightNorm));
}

function tokenVector(text: string): Map<string, number> {
  const vector = new Map<string, number>();
  for (const token of text.toLowerCase().split(/\s+/).filter(Boolean)) {
    vector.set(token, (vector.get(token) ?? 0) + 1);
  }
  return vector;
}

function tokenCosineSimilarity(left: Map<string, number>, right: Map<string, number>): number {
  if (left.size === 0 || right.size === 0) return 0;
  let numerator = 0;
  for (const [token, count] of left) {
    numerator += count * (right.get(token) ?? 0);
  }
  const norm = (vector: Map<string, number>) =>
    Math.sqrt([...vector.values()].reduce((sum, value) => sum + value * value, 0));
  const leftNorm = norm(left);
  const rightNorm = norm(right);
  if (leftNorm === 0 || rightNorm === 0) return 0;
  return numerator / (leftNorm * rightNorm);
}

interface StoredExample {
  text: string;
  embedding: number[] | null;
}

/** Computes similarity of a message against compliance example clusters. */
export class EmbeddingComplianceLayer {
  constructor(
    private readonly db: Db,
    private readonly client: EmbeddingClient | null,
  ) {}

  /** Whether an embedding provider is configured for this layer. */
  get configured(): boolean {
    return this.client !== null;
  }

  /**
   * Per-category semantic similarity scores, or null when no embedding
   * provider is configured (the engine then degrades to rules + judge).
   */
  async score(text: string): Promise<EmbeddingScores | null> {
    if (!this.client) return null;
    const queryEmbedding = await this.client.embed(text);
    return {
      dnc: await this.topSimilarity("dnc", text, queryEmbedding),
      legalThreat: await this.topSimilarity("legalThreat", text, queryEmbedding),
      abuse: await this.topSimilarity("abuse", text, queryEmbedding),
      severeHardship: await this.topSimilarity("severeHardship", text, queryEmbedding),
    };
  }

  /** Top cosine similarity for text against one category cluster. */
  async topSimilarity(
    category: EngineCategory,
    text: string,
    queryEmbedding: number[] | null = null,
  ): Promise<number> {
    const examples = this.listExamplesWithEmbeddings(category);
    if (examples.length === 0) return 0;
    if (queryEmbedding !== null) {
      const embeddingScores = examples
        .filter((example) => example.embedding !== null)
        .map((example) => denseCosineSimilarity(queryEmbedding, example.embedding!));
      if (embeddingScores.length > 0) return Math.max(...embeddingScores);
    }
    const queryVector = tokenVector(text);
    return Math.max(
      ...examples.map((example) =>
        tokenCosineSimilarity(queryVector, tokenVector(example.text)),
      ),
    );
  }

  /** Persist a reviewed positive example into the cluster store. */
  async addVerifiedExample(category: EngineCategory, text: string): Promise<void> {
    const normalizedCategory = CATEGORY_ALIASES[category];
    const normalizedText = text.trim();
    if (!normalizedCategory) throw new Error("category must be non-empty.");
    if (!normalizedText) throw new Error("text must be non-empty.");
    const embedding = this.client ? await this.client.embed(normalizedText) : null;
    this.upsertExample(normalizedCategory, normalizedText, embedding);
  }

  /** Insert-or-update an example (dedupe on category + text). */
  upsertExample(category: string, text: string, embedding: number[] | null): void {
    const existing = this.db
      .select()
      .from(complianceExamples)
      .where(eq(complianceExamples.category, category))
      .all()
      .find((row) => row.text === text);
    if (existing) {
      if (embedding !== null) {
        this.db
          .update(complianceExamples)
          .set({ embeddingJson: JSON.stringify(embedding) })
          .where(eq(complianceExamples.id, existing.id))
          .run();
      }
      return;
    }
    this.db
      .insert(complianceExamples)
      .values({
        category,
        text,
        embeddingJson: embedding ? JSON.stringify(embedding) : null,
        createdAt: new Date().toISOString(),
      })
      .run();
  }

  listExamples(category: EngineCategory): string[] {
    return this.listExamplesWithEmbeddings(category).map((example) => example.text);
  }

  private listExamplesWithEmbeddings(category: EngineCategory): StoredExample[] {
    const rows = this.db
      .select()
      .from(complianceExamples)
      .where(eq(complianceExamples.category, CATEGORY_ALIASES[category]))
      .orderBy(asc(complianceExamples.id))
      .all();
    return rows.map((row) => ({
      text: row.text,
      embedding: row.embeddingJson
        ? (JSON.parse(row.embeddingJson) as number[]).map(Number)
        : null,
    }));
  }
}
