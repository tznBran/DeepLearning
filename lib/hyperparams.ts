export type Hyperparams = {
  N: number;         // number of enc/dec layers
  dModel: number;
  dFF: number;
  h: number;
  dK: number;
  dV: number;
  pDrop: number;
  warmup: number;
  vocab: number;
  seqLen: number;
};

export const PRESET_BASE: Hyperparams = {
  N: 6, dModel: 512, dFF: 2048, h: 8, dK: 64, dV: 64,
  pDrop: 0.1, warmup: 4000, vocab: 37000, seqLen: 100,
};
export const PRESET_BIG: Hyperparams = {
  N: 6, dModel: 1024, dFF: 4096, h: 16, dK: 64, dV: 64,
  pDrop: 0.3, warmup: 4000, vocab: 37000, seqLen: 100,
};
export const PRESET_TINY: Hyperparams = {
  N: 2, dModel: 128, dFF: 512, h: 4, dK: 32, dV: 32,
  pDrop: 0.1, warmup: 1000, vocab: 8000, seqLen: 64,
};

// Simplified parameter count (illustrative, not exact).
// Per attention block: 4 * dModel * (h*dK)   (W_Q,W_K,W_V,W_O)
// Per FFN: 2 * dModel * dFF
// Per LN: ~2 * dModel (ignored for brevity)
// Encoder layer ≈ attn + ffn; Decoder layer ≈ 2*attn + ffn.
export function paramCount(hp: Hyperparams) {
  const attn = 4 * hp.dModel * hp.h * hp.dK;
  const ffn = 2 * hp.dModel * hp.dFF;
  const enc = hp.N * (attn + ffn);
  const dec = hp.N * (2 * attn + ffn);
  const emb = hp.vocab * hp.dModel; // shared in/out
  return enc + dec + emb;
}

// FLOPs per training step (very rough; proportional).
export function flopsPerStep(hp: Hyperparams, batchTokens = 25000) {
  const perToken =
    hp.N * (
      // attn: O(seqLen * dModel * h * dK) + O(seqLen^2 * dModel)
      hp.seqLen * hp.dModel * hp.h * hp.dK +
      hp.seqLen * hp.seqLen * hp.dModel +
      // ffn
      2 * hp.dModel * hp.dFF
    );
  return batchTokens * perToken * 3; // enc+dec+decattn approx
}

// Relative train speed vs base (1.0 = base, higher = faster).
export function relativeSpeed(hp: Hyperparams) {
  const base = flopsPerStep(PRESET_BASE);
  return base / flopsPerStep(hp);
}

// Rough memory (GB) — order-of-magnitude for activations + params (fp32).
export function memoryGB(hp: Hyperparams, batchTokens = 25000) {
  const params = paramCount(hp) * 4; // bytes
  const act = batchTokens * hp.dModel * hp.N * 16; // crude
  return (params + act) / 1e9;
}

export function validate(hp: Hyperparams): string[] {
  const warnings: string[] = [];
  if (hp.dModel % hp.h !== 0) warnings.push(`d_model (${hp.dModel}) is not divisible by h (${hp.h}).`);
  if (hp.dK * hp.h !== hp.dModel) warnings.push(`Typically h · d_k = d_model. You have ${hp.h}·${hp.dK} = ${hp.h*hp.dK}, but d_model = ${hp.dModel}.`);
  if (hp.dFF < hp.dModel) warnings.push(`d_ff (${hp.dFF}) is smaller than d_model (${hp.dModel}); usually d_ff ≈ 4·d_model.`);
  if (hp.pDrop > 0.5) warnings.push(`Dropout ${hp.pDrop} is very high; model may underfit.`);
  if (hp.N > 24) warnings.push(`N=${hp.N} layers is unusually deep; training will be slow.`);
  if (hp.warmup < 100) warnings.push(`Warmup steps ${hp.warmup} is very low; training may be unstable.`);
  return warnings;
}

// Quality heuristic (0..100). Based loosely on Table 3 trends.
export function qualityScore(hp: Hyperparams) {
  // Favor d_model and depth up to a point, penalize tiny d_k, reward correct h.
  const capacity = Math.log2(hp.dModel) * 4 + Math.log2(hp.dFF) * 2 + hp.N * 1.2;
  const headBonus = hp.h >= 4 && hp.h <= 16 ? 3 : 0;
  const dkPenalty = hp.dK < 32 ? -4 : 0;
  const dropPenalty = hp.pDrop === 0 ? -3 : hp.pDrop > 0.4 ? -4 : 0;
  const divPenalty = hp.dModel % hp.h !== 0 ? -5 : 0;
  const raw = capacity + headBonus + dkPenalty + dropPenalty + divPenalty;
  // Normalize: base ≈ reference
  const baseCapacity = Math.log2(512) * 4 + Math.log2(2048) * 2 + 6 * 1.2 + 3;
  const score = 60 + (raw - baseCapacity) * 1.8;
  return Math.max(0, Math.min(100, Math.round(score)));
}

export type Scenario = {
  id: string;
  title: string;
  prompt: string;
  rubric: (hp: Hyperparams) => { score: number; feedback: string[] };
};

export const SCENARIOS: Scenario[] = [
  {
    id: "low-compute",
    title: "Low-compute deployment",
    prompt:
      "You only have a single consumer GPU and need a small Transformer for a chatbot. Prioritize speed and size over peak quality.",
    rubric: (hp) => {
      const f: string[] = [];
      let s = 0;
      if (hp.dModel <= 256) { s += 25; f.push("✓ Small d_model keeps it light."); } else f.push("✗ d_model is too large for this budget.");
      if (hp.N <= 4) { s += 25; f.push("✓ Few layers → fast."); } else f.push("✗ Too many layers.");
      if (hp.dFF <= 1024) { s += 20; f.push("✓ Modest FFN size."); } else f.push("✗ FFN is bulky.");
      if (hp.h >= 2 && hp.h <= 8 && hp.dModel % hp.h === 0) { s += 15; f.push("✓ Reasonable head count."); } else f.push("✗ Heads mis-sized.");
      if (hp.pDrop >= 0.1 && hp.pDrop <= 0.2) { s += 15; f.push("✓ Sensible dropout."); } else f.push("✗ Dropout is off-range.");
      return { score: s, feedback: f };
    },
  },
  {
    id: "max-quality",
    title: "Max quality, compute is no issue",
    prompt:
      "You have a cluster of GPUs for a machine translation task. Push BLEU as high as possible; you can afford 3.5 days of training.",
    rubric: (hp) => {
      const f: string[] = [];
      let s = 0;
      if (hp.dModel >= 1024) { s += 25; f.push("✓ Big d_model helps quality."); } else f.push("✗ Increase d_model.");
      if (hp.dFF >= 4096) { s += 20; f.push("✓ Wide FFN."); } else f.push("✗ Widen d_ff.");
      if (hp.h >= 16) { s += 15; f.push("✓ Many heads for rich attention."); } else f.push("✗ Too few heads for a big model.");
      if (hp.N >= 6) { s += 15; f.push("✓ Enough depth."); } else f.push("✗ Add more layers.");
      if (hp.pDrop >= 0.2) { s += 15; f.push("✓ Higher dropout for large models."); } else f.push("✗ Increase dropout for regularization.");
      if (hp.dModel % hp.h === 0) { s += 10; f.push("✓ Dimensions compatible."); } else f.push("✗ d_model must be divisible by h.");
      return { score: s, feedback: f };
    },
  },
  {
    id: "long-seq",
    title: "Long input sequences",
    prompt:
      "Your inputs are long documents (seq_len ≈ 2048). Balance quality with the quadratic cost of attention.",
    rubric: (hp) => {
      const f: string[] = [];
      let s = 0;
      if (hp.dModel <= 512) { s += 25; f.push("✓ Moderate d_model keeps per-token cost sane."); } else f.push("✗ d_model too large given n² cost.");
      if (hp.N <= 6) { s += 20; f.push("✓ Reasonable depth."); } else f.push("✗ Consider fewer layers.");
      if (hp.h >= 8) { s += 15; f.push("✓ Enough heads to specialize."); } else f.push("✗ More heads help.");
      if (hp.dK >= 64) { s += 15; f.push("✓ Large enough d_k."); } else f.push("✗ Tiny d_k hurts compatibility scoring.");
      if (hp.pDrop >= 0.1) { s += 15; f.push("✓ Regularization present."); } else f.push("✗ Add some dropout.");
      if (hp.warmup >= 4000) { s += 10; f.push("✓ Sufficient warmup for stability."); } else f.push("✗ Increase warmup.");
      return { score: s, feedback: f };
    },
  },
];
