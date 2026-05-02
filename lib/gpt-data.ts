import type { Question } from "@/lib/quiz-data";

export type GPTHyperparams = {
  layers: number;
  hidden: number;
  heads: number;
  ffnMult: number;
  vocab: number;
  ctx: number;
  trainTokens: number; // in billions
  dropout: number;
};

export const GPT_PRESET_SMALL: GPTHyperparams = {
  layers: 12, hidden: 768, heads: 12, ffnMult: 4, vocab: 50257, ctx: 1024, trainTokens: 40, dropout: 0.1,
};
export const GPT_PRESET_MEDIUM: GPTHyperparams = {
  layers: 24, hidden: 1024, heads: 16, ffnMult: 4, vocab: 50257, ctx: 1024, trainTokens: 40, dropout: 0.1,
};
export const GPT_PRESET_XL: GPTHyperparams = {
  layers: 48, hidden: 1600, heads: 25, ffnMult: 4, vocab: 50257, ctx: 1024, trainTokens: 40, dropout: 0.1,
};

export function gptParamCount(hp: GPTHyperparams): number {
  const emb = hp.vocab * hp.hidden + hp.ctx * hp.hidden;
  const ffn = hp.ffnMult * hp.hidden;
  // Per layer: attn (4 d^2) + FFN (2 d * ffn) + norms (4d)
  const per = 4 * hp.hidden * hp.hidden + 2 * hp.hidden * ffn + 4 * hp.hidden;
  return emb + hp.layers * per;
}
export function gptFlopsPerToken(hp: GPTHyperparams): number {
  return 6 * gptParamCount(hp); // standard 6N approximation for training
}
export function gptComputeDays(hp: GPTHyperparams, gpuFlops = 312e12): number {
  // A100 ~312 TFLOPS bf16. totalFLOPs = 6 N D (training).
  const total = 6 * gptParamCount(hp) * hp.trainTokens * 1e9;
  return total / (gpuFlops * 86400);
}
export function gptChinchillaOptimalTokens(hp: GPTHyperparams): number {
  // Chinchilla ratio ~20 tokens/param
  return 20 * gptParamCount(hp);
}
export function gptQualityScore(hp: GPTHyperparams): number {
  let s = 25;
  s += Math.min(25, Math.log2(gptParamCount(hp) / 1e6) * 2.5);
  // Chinchilla sweet spot
  const ratio = (hp.trainTokens * 1e9) / Math.max(1, gptParamCount(hp));
  const optimalRatio = 20;
  s += Math.max(-15, 15 - Math.abs(Math.log(ratio / optimalRatio)) * 6);
  if (hp.hidden % hp.heads === 0) s += 5;
  if (hp.ctx >= 1024) s += 3;
  return Math.max(0, Math.min(100, Math.round(s)));
}
export function gptValidate(hp: GPTHyperparams): string[] {
  const w: string[] = [];
  if (hp.hidden % hp.heads !== 0) w.push(`hidden (${hp.hidden}) must be divisible by heads (${hp.heads}).`);
  const ratio = (hp.trainTokens * 1e9) / Math.max(1, gptParamCount(hp));
  if (ratio < 5) w.push(`Only ~${ratio.toFixed(1)} tokens per param — severely under-trained. Chinchilla suggests ~20×.`);
  if (ratio > 200) w.push(`Enormous data-to-param ratio (${ratio.toFixed(0)}×). You're probably paying for diminishing returns; a bigger model would do better.`);
  if (hp.ctx < 64) w.push("Context < 64 tokens cripples most language tasks.");
  return w;
}

export const GPT_QUIZZES: Record<string, Question[]> = {
  intro: [
    {
      q: "What is the GPT training objective?",
      options: [
        "Masked language modeling",
        "Next-token prediction: given all previous tokens, predict the next one",
        "Contrastive learning",
        "Image classification",
      ],
      answer: 1,
      explain: "GPT is an autoregressive language model: P(x_t | x_<t). Decoder-only Transformer with causal attention.",
    },
    {
      q: "Which part of the original Transformer does GPT use?",
      options: ["Encoder only", "Decoder only", "Both", "Neither"],
      answer: 1,
      explain: "GPT is a causally masked Transformer decoder stack (no cross-attention, no encoder).",
    },
  ],
  causal: [
    {
      q: "Causal (masked) attention means…",
      options: [
        "Random tokens are hidden",
        "Each token can only attend to positions ≤ its own (no looking ahead)",
        "Attention is computed only on the last token",
        "Heads are removed",
      ],
      answer: 1,
      explain: "A lower-triangular mask zeroes out future positions in the QKᵀ scores before softmax.",
    },
    {
      q: "Why not use bidirectional attention for generation?",
      options: [
        "It's slower",
        "You don't have the future tokens at inference time — causality is required for autoregressive decoding",
        "It uses more memory",
        "It doesn't converge",
      ],
      answer: 1,
      explain: "At step t you're generating token t; tokens > t don't exist yet.",
    },
  ],
  sampling: [
    {
      q: "What does temperature do in sampling?",
      options: [
        "Scales the logits; lower = sharper / more deterministic; higher = flatter / more random",
        "Changes the model weights",
        "Resets the KV cache",
        "Limits context length",
      ],
      answer: 0,
      explain: "p_i ∝ exp(logit_i / T). T→0 → argmax; T→∞ → uniform.",
    },
    {
      q: "Top-p (nucleus) sampling chooses from…",
      options: [
        "The top p most probable tokens, where p is a count",
        "The smallest set of tokens whose cumulative probability ≥ p",
        "A random subset",
        "All tokens with probability > 1/p",
      ],
      answer: 1,
      explain: "Nucleus sampling adapts the candidate set to the distribution's shape.",
    },
  ],
  scaling: [
    {
      q: "The Chinchilla finding (2022) suggested…",
      options: [
        "Bigger is always better",
        "For a fixed compute budget, smaller models trained on more data often beat larger models",
        "Training data doesn't matter",
        "RNNs beat Transformers at scale",
      ],
      answer: 1,
      explain: "Hoffmann et al. showed ~20 tokens per parameter is roughly compute-optimal.",
    },
    {
      q: "KV cache at inference stores…",
      options: [
        "The full training set",
        "Per-layer keys and values for all previous tokens so we don't recompute them each step",
        "The loss gradient",
        "Attention entropy",
      ],
      answer: 1,
      explain: "The KV cache makes autoregressive decoding O(n) per new token rather than O(n²).",
    },
  ],
};

export const GPT_FINAL: Question[] = [
  ...GPT_QUIZZES.intro,
  ...GPT_QUIZZES.causal,
  ...GPT_QUIZZES.sampling,
  ...GPT_QUIZZES.scaling,
  {
    q: "Which is NOT a common modern change to the original GPT block?",
    options: [
      "Pre-LayerNorm instead of post-LayerNorm",
      "Rotary positional embeddings (RoPE)",
      "SwiGLU FFN activation",
      "Bidirectional attention",
    ],
    answer: 3,
    explain: "Bidirectional attention would break causality. The other three are all modern GPT-style tweaks.",
  },
];
