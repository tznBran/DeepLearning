import type { Question } from "@/lib/quiz-data";

export type AttnVariantHyperparams = {
  hidden: number;        // d_model
  numHeads: number;      // Q heads
  numKVHeads: number;    // K/V heads (numHeads → MHA, 1 → MQA, in between → GQA)
  seqLen: number;
  windowSize: number;    // 0 = full attention
  variant: "mha" | "mqa" | "gqa" | "sliding" | "linear" | "flash";
  precision: "fp16" | "bf16" | "fp8";
};

export const ATTN_PRESET_MHA: AttnVariantHyperparams = {
  hidden: 4096, numHeads: 32, numKVHeads: 32, seqLen: 4096,
  windowSize: 0, variant: "mha", precision: "bf16",
};
export const ATTN_PRESET_GQA: AttnVariantHyperparams = {
  hidden: 4096, numHeads: 32, numKVHeads: 8, seqLen: 4096,
  windowSize: 0, variant: "gqa", precision: "bf16",
};
export const ATTN_PRESET_MQA: AttnVariantHyperparams = {
  hidden: 4096, numHeads: 32, numKVHeads: 1, seqLen: 4096,
  windowSize: 0, variant: "mqa", precision: "bf16",
};
export const ATTN_PRESET_SLIDING: AttnVariantHyperparams = {
  hidden: 4096, numHeads: 32, numKVHeads: 8, seqLen: 32768,
  windowSize: 4096, variant: "sliding", precision: "bf16",
};

export function attnKVCacheBytes(hp: AttnVariantHyperparams): number {
  const headDim = hp.hidden / hp.numHeads;
  const bytesPerEl = hp.precision === "fp8" ? 1 : 2;
  // KV cache = 2 (K and V) × seqLen × numKVHeads × headDim × bytesPerEl
  return 2 * hp.seqLen * hp.numKVHeads * headDim * bytesPerEl;
}
export function attnComputeFlops(hp: AttnVariantHyperparams): number {
  // QK^T + softmax(...)V = 4·n²·d for full; n·w·d for sliding (w=window); n·d² for linear (in d, not n)
  const d = hp.hidden;
  const n = hp.seqLen;
  if (hp.variant === "linear") return 4 * n * d * d / 100;
  if (hp.variant === "sliding" && hp.windowSize > 0) return 4 * n * Math.min(n, hp.windowSize) * d;
  return 4 * n * n * d;
}
export function attnMemoryBytes(hp: AttnVariantHyperparams): number {
  // Naive attn: stores n×n attention matrix per head in fp16
  const n = hp.seqLen;
  if (hp.variant === "flash") return 0; // tile-based, no full matrix
  if (hp.variant === "linear") return 0;
  if (hp.variant === "sliding") return 2 * n * Math.min(n, hp.windowSize) * hp.numHeads;
  return 2 * n * n * hp.numHeads;
}

export function attnQualityScore(hp: AttnVariantHyperparams): number {
  let s = 40;
  // GQA wins on inference, MHA on quality
  if (hp.variant === "mha") s += 12;
  if (hp.variant === "gqa") s += 14; // best quality/cost
  if (hp.variant === "mqa") s += 6;  // some quality drop
  if (hp.variant === "flash") s += 12; // exact, just faster
  if (hp.variant === "sliding") s += 6; // bias toward locality
  if (hp.variant === "linear") s += 2;  // approximation
  if (hp.numKVHeads >= 4) s += 5;
  if (hp.precision === "bf16") s += 3;
  return Math.max(0, Math.min(100, Math.round(s)));
}
export function attnValidate(hp: AttnVariantHyperparams): string[] {
  const w: string[] = [];
  if (hp.numKVHeads > hp.numHeads) w.push("KV heads cannot exceed Q heads.");
  if (hp.numHeads % hp.numKVHeads !== 0) w.push("numHeads should be divisible by numKVHeads for clean GQA grouping.");
  if (hp.variant === "sliding" && hp.windowSize === 0) w.push("Sliding-window attention with window=0 is degenerate.");
  if (hp.variant === "mqa" && hp.numKVHeads !== 1) w.push("MQA expects exactly one KV head.");
  if (hp.variant === "mha" && hp.numKVHeads !== hp.numHeads) w.push("MHA has the same number of K/V heads as Q heads.");
  return w;
}

export const ATTN_QUIZZES: Record<string, Question[]> = {
  intro: [
    {
      q: "Why is plain self-attention expensive at long context?",
      options: [
        "Softmax is slow",
        "It's O(n²) in sequence length: every token attends to every other — both compute and the n×n attention matrix grow quadratically",
        "Embeddings are too large",
        "Backprop is non-linear",
      ],
      answer: 1,
      explain: "n=8k → 64M attention scores per head per layer.",
    },
    {
      q: "FlashAttention's main idea is…",
      options: [
        "Approximate the softmax",
        "Fuse the entire attention into a tiled, IO-aware kernel that never materializes the full n×n matrix in HBM",
        "Use less precision",
        "Skip some queries",
      ],
      answer: 1,
      explain: "Dao et al. (2022). Same outputs, dramatically faster, far less memory. Now standard.",
    },
  ],
  kvshare: [
    {
      q: "What does Multi-Query Attention (MQA) share?",
      options: [
        "Q across heads",
        "All heads share a single K and V projection — Q stays per-head",
        "Embeddings",
        "Layer norm",
      ],
      answer: 1,
      explain: "Drastically shrinks the KV cache during autoregressive decoding.",
    },
    {
      q: "Group-Query Attention (GQA) sits between…",
      options: [
        "RNN and CNN",
        "MHA (full per-head K/V) and MQA (one shared K/V) — groups of Q heads share a K/V head",
        "Encoder and decoder",
        "Pretrain and finetune",
      ],
      answer: 1,
      explain: "Used by LLaMA-2-70B (8 KV heads), Mistral, Falcon — best quality / cost tradeoff.",
    },
  ],
  long: [
    {
      q: "Sliding-window attention restricts each query to attend to…",
      options: [
        "All previous tokens",
        "A local window of w tokens around its position — O(n·w) total instead of O(n²)",
        "Random tokens",
        "Future tokens",
      ],
      answer: 1,
      explain: "Mistral, Longformer use this. Often combined with periodic 'global' tokens for long-range info.",
    },
    {
      q: "Linear attention approximates softmax(QKᵀ)V by…",
      options: [
        "Doing nothing",
        "Replacing softmax with a kernel that lets you compute (QKᵀ)V as Q(KᵀV) — O(n·d²) instead of O(n²·d)",
        "Adding more parameters",
        "A larger softmax",
      ],
      answer: 1,
      explain: "Performer, Linear Transformer. Trades exactness for asymptotic gain; sometimes hurts quality.",
    },
  ],
};

export const ATTN_FINAL: Question[] = [
  ...ATTN_QUIZZES.intro,
  ...ATTN_QUIZZES.kvshare,
  ...ATTN_QUIZZES.long,
  {
    q: "Which variant is exact (mathematically equivalent to MHA) and is essentially universally adopted?",
    options: [
      "Linear attention",
      "FlashAttention — same outputs, just an IO-aware kernel",
      "Sliding window",
      "MoE",
    ],
    answer: 1,
    explain: "FlashAttention 1/2/3 are now in PyTorch, JAX, vLLM, etc.",
  },
  {
    q: "Why do GQA and MQA matter most at inference?",
    options: [
      "They speed up training",
      "Autoregressive decoding stores K, V for every previous token (the KV cache); shrinking K/V heads shrinks that cache linearly",
      "They reduce embeddings",
      "They have no effect at inference",
    ],
    answer: 1,
    explain: "KV cache is often the dominant memory cost at long context — GQA/MQA target this directly.",
  },
];
