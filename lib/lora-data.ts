import type { Question } from "@/lib/quiz-data";

export type LoRAHyperparams = {
  baseParams: number;    // in billions
  hidden: number;        // model hidden size (d)
  layers: number;        // for coverage estimate
  rank: number;          // LoRA rank r
  alpha: number;         // LoRA alpha scaling
  dropout: number;
  targetModules: "qv" | "qkv" | "qkvo" | "all"; // which linears to adapt
  quantization: "none" | "int8" | "nf4";
  trainTokens: number;   // in millions
};

export const LORA_PRESET_LLAMA7B_QLORA: LoRAHyperparams = {
  baseParams: 7, hidden: 4096, layers: 32, rank: 16, alpha: 32, dropout: 0.05,
  targetModules: "qkvo", quantization: "nf4", trainTokens: 50,
};
export const LORA_PRESET_LLAMA7B_LORA: LoRAHyperparams = {
  baseParams: 7, hidden: 4096, layers: 32, rank: 8, alpha: 16, dropout: 0.0,
  targetModules: "qv", quantization: "none", trainTokens: 20,
};
export const LORA_PRESET_LLAMA70B_QLORA: LoRAHyperparams = {
  baseParams: 70, hidden: 8192, layers: 80, rank: 64, alpha: 128, dropout: 0.1,
  targetModules: "all", quantization: "nf4", trainTokens: 500,
};

function targetFactor(t: LoRAHyperparams["targetModules"]): number {
  // Rough number of d×d linears adapted per layer
  switch (t) {
    case "qv": return 2;
    case "qkv": return 3;
    case "qkvo": return 4;
    case "all": return 7; // qkvo + 3 FFN linears (gate/up/down)
  }
}

export function loraTrainableParams(hp: LoRAHyperparams): number {
  // Per adapted linear: 2 * d * r (A: r×d, B: d×r)
  const factor = targetFactor(hp.targetModules);
  return hp.layers * factor * 2 * hp.hidden * hp.rank;
}

export function loraPercentOfBase(hp: LoRAHyperparams): number {
  const base = hp.baseParams * 1e9;
  return (loraTrainableParams(hp) / base) * 100;
}

export function loraVRAMFullFinetuneGB(hp: LoRAHyperparams): number {
  // Weights (fp16) + grads + optimizer states (Adam: 2x m,v) ≈ 16 bytes/param with fp16+fp32 master
  const bytes = hp.baseParams * 1e9 * 16;
  return bytes / (1024 ** 3);
}

export function loraVRAMLoRAGB(hp: LoRAHyperparams): number {
  // Frozen base in given precision + trainable LoRA params' full state (Adam)
  const baseBytes =
    hp.quantization === "nf4" ? hp.baseParams * 1e9 * 0.5 :
    hp.quantization === "int8" ? hp.baseParams * 1e9 * 1 :
    hp.baseParams * 1e9 * 2; // fp16
  const adapterBytes = loraTrainableParams(hp) * 16; // full Adam state for adapters
  // + activations + gradient checkpointing overhead — ignore, rough estimate
  return (baseBytes + adapterBytes) / (1024 ** 3);
}

export function loraQualityScore(hp: LoRAHyperparams): number {
  let s = 35;
  // Rank sweet spot: r=8..64
  if (hp.rank >= 4 && hp.rank <= 64) s += 15;
  else if (hp.rank > 64) s += 8;
  // Alpha sweet spot: alpha ~= 2*r
  const ratio = hp.alpha / Math.max(1, hp.rank);
  if (ratio >= 1 && ratio <= 4) s += 10;
  // Coverage: more modules → better quality, up to diminishing returns
  s += { qv: 4, qkv: 8, qkvo: 12, all: 14 }[hp.targetModules];
  if (hp.quantization === "nf4") s += 6; // QLoRA preserves quality well
  if (hp.quantization === "int8") s += 2;
  if (hp.dropout >= 0.0 && hp.dropout <= 0.1) s += 3;
  if (hp.trainTokens >= 10) s += 5;
  return Math.max(0, Math.min(100, Math.round(s)));
}

export function loraValidate(hp: LoRAHyperparams): string[] {
  const w: string[] = [];
  if (hp.rank < 4) w.push("Rank < 4 is extremely restrictive; many fine-tunes plateau early.");
  if (hp.rank > 128) w.push("Rank > 128 loses LoRA's efficiency advantage over full fine-tuning.");
  if (hp.alpha / Math.max(1, hp.rank) > 10) w.push("Alpha/rank ratio is very large — effective learning rate is huge. Scale down or clip grads.");
  if (hp.targetModules === "qv" && hp.rank > 32) w.push("High rank but only Q,V targets — you might get better ROI by increasing coverage instead of rank.");
  if (hp.quantization === "nf4" && hp.rank > 64) w.push("QLoRA typically pairs 4-bit base with moderate rank (8–64).");
  return w;
}

export const LORA_QUIZZES: Record<string, Question[]> = {
  intro: [
    {
      q: "The core idea of LoRA is…",
      options: [
        "Distill the big model into a small one",
        "Freeze the base weights W and learn a low-rank update ΔW = BA with r ≪ d",
        "Prune the model",
        "Train from scratch",
      ],
      answer: 1,
      explain: "Hu et al. (2021): W ← W + BA where B is d×r and A is r×d, r much smaller than d.",
    },
    {
      q: "Why does LoRA use less memory than full fine-tuning?",
      options: [
        "The base model is smaller",
        "Only the small A and B matrices need optimizer states and gradients — the frozen base has neither",
        "It uses int8",
        "It skips backprop",
      ],
      answer: 1,
      explain: "Adam needs 2× float states per trainable parameter; freezing the base eliminates that 99%+ of cost.",
    },
  ],
  rank: [
    {
      q: "What determines the capacity of a LoRA adapter?",
      options: [
        "The alpha",
        "The rank r — higher rank = more expressive adapter",
        "Dropout",
        "The number of layers",
      ],
      answer: 1,
      explain: "Rank r sets the dimension of the bottleneck. Alpha scales, doesn't add capacity.",
    },
    {
      q: "Typical sweet-spot rank for LLM fine-tuning is…",
      options: ["1", "8–64", "1024", "Same as hidden"],
      answer: 1,
      explain: "Most tasks find diminishing returns past r=64. Common choices: 8, 16, 32.",
    },
  ],
  qlora: [
    {
      q: "QLoRA's key additions over LoRA are…",
      options: [
        "Higher rank",
        "4-bit NormalFloat quantization of the base + double quantization + paged optimizers — lets 65B models fit on a single 48GB GPU",
        "RNN layers",
        "Smaller batches",
      ],
      answer: 1,
      explain: "Dettmers et al. (2023) made fine-tuning 65B feasible on one A6000.",
    },
    {
      q: "NF4 (NormalFloat 4-bit) is designed to…",
      options: [
        "Use uniform spacing",
        "Match the quantile distribution of weights in a pretrained neural net — hence 'normal float'",
        "Store 8-bit signed values",
        "Compress activations",
      ],
      answer: 1,
      explain: "NF4 places quantization levels at the quantiles of a unit Gaussian — optimal for the empirical weight distribution.",
    },
  ],
};

export const LORA_FINAL: Question[] = [
  ...LORA_QUIZZES.intro,
  ...LORA_QUIZZES.rank,
  ...LORA_QUIZZES.qlora,
  {
    q: "At inference time, a LoRA adapter can be…",
    options: [
      "Used only separately",
      "Merged into the base weights (W' = W + BA) so there's zero inference overhead",
      "Ignored",
      "Recomputed each step",
    ],
    answer: 1,
    explain: "Merging happens once and costs nothing at inference — a big practical advantage over prompt tuning.",
  },
  {
    q: "Why initialize A with Gaussian and B with zero?",
    options: [
      "Tradition",
      "BA starts at zero, so the adapted model begins identical to the base — safer starting point",
      "It's faster",
      "It isn't necessary",
    ],
    answer: 1,
    explain: "Training starts from the pretrained model; the adapter learns the delta from there.",
  },
];
