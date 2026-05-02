import type { Question } from "@/lib/quiz-data";

export type CNNHyperparams = {
  inputSize: number;
  inputChannels: number;
  layers: number;
  baseFilters: number;
  kernel: number;
  stride: number;
  padding: number;
  pooling: "max" | "avg" | "none";
  dropout: number;
  bn: boolean;
};

export const CNN_PRESET_TINY: CNNHyperparams = {
  inputSize: 28, inputChannels: 1, layers: 2, baseFilters: 16, kernel: 3, stride: 1, padding: 1,
  pooling: "max", dropout: 0, bn: false,
};
export const CNN_PRESET_BASE: CNNHyperparams = {
  inputSize: 32, inputChannels: 3, layers: 4, baseFilters: 64, kernel: 3, stride: 1, padding: 1,
  pooling: "max", dropout: 0.2, bn: true,
};
export const CNN_PRESET_BIG: CNNHyperparams = {
  inputSize: 224, inputChannels: 3, layers: 8, baseFilters: 64, kernel: 3, stride: 1, padding: 1,
  pooling: "max", dropout: 0.3, bn: true,
};

export function cnnParamCount(hp: CNNHyperparams): number {
  // Rough: each conv layer: in_ch × out_ch × k × k + out_ch (bias). Doubles filters every 2 layers.
  let total = 0;
  let inCh = hp.inputChannels;
  let filters = hp.baseFilters;
  for (let i = 0; i < hp.layers; i++) {
    total += inCh * filters * hp.kernel * hp.kernel + filters;
    if (hp.bn) total += 2 * filters;
    inCh = filters;
    if (i % 2 === 1) filters = Math.min(1024, filters * 2);
  }
  return total;
}

export function cnnFeatureMapSize(hp: CNNHyperparams): number {
  let s = hp.inputSize;
  for (let i = 0; i < hp.layers; i++) {
    s = Math.floor((s + 2 * hp.padding - hp.kernel) / hp.stride) + 1;
    if (hp.pooling !== "none" && i % 2 === 1) s = Math.floor(s / 2);
    if (s < 1) return 0;
  }
  return s;
}

export function cnnReceptiveField(hp: CNNHyperparams): number {
  let r = 1;
  let s = 1;
  for (let i = 0; i < hp.layers; i++) {
    r += (hp.kernel - 1) * s;
    if (hp.pooling !== "none" && i % 2 === 1) {
      r += s;
      s *= 2;
    }
  }
  return r;
}

export function cnnRelativeSpeed(hp: CNNHyperparams): number {
  const baseFlops =
    cnnParamCount(CNN_PRESET_BASE) * CNN_PRESET_BASE.inputSize * CNN_PRESET_BASE.inputSize;
  const flops = cnnParamCount(hp) * hp.inputSize * hp.inputSize;
  return baseFlops / flops;
}

export function cnnQualityScore(hp: CNNHyperparams): number {
  let s = 30;
  s += Math.min(20, hp.layers * 3);
  s += Math.min(20, Math.log2(hp.baseFilters / 16) * 6);
  if (hp.bn) s += 6;
  if (hp.dropout >= 0.1 && hp.dropout <= 0.4) s += 6;
  if (hp.kernel === 3) s += 4;
  if (hp.pooling === "max") s += 4;
  if (hp.pooling === "none" && hp.stride === 1) s -= 4;
  if (cnnFeatureMapSize(hp) === 0) s -= 30;
  return Math.max(0, Math.min(100, Math.round(s)));
}

export function cnnValidate(hp: CNNHyperparams): string[] {
  const w: string[] = [];
  if (cnnFeatureMapSize(hp) === 0) {
    w.push("Configuration shrinks feature maps below 1×1. Add padding, fewer layers, or smaller stride.");
  }
  if (hp.kernel % 2 === 0) {
    w.push("Even-sized kernels can't be centered. Most CNNs use 3, 5, or 7.");
  }
  if (hp.dropout > 0.5) w.push("Dropout > 0.5 is rarely useful in CNNs.");
  if (hp.stride > hp.kernel) w.push("Stride larger than kernel size skips pixels — usually a mistake.");
  return w;
}

export const CNN_QUIZZES: Record<string, Question[]> = {
  intro: [
    {
      q: "Why does a CNN beat a fully-connected network on images?",
      options: [
        "Because images are smaller than text",
        "Locality: nearby pixels matter more — and translation invariance via weight sharing.",
        "CNNs have more parameters",
        "Convolutions are random",
      ],
      answer: 1,
      explain: "A 3×3 filter applied everywhere learns 'an edge' once and detects it anywhere — far fewer params than a dense layer.",
    },
    {
      q: "What is a feature map?",
      options: [
        "The label vector",
        "The output of one filter applied across the input — a spatial activation pattern",
        "The kernel itself",
        "An attention score matrix",
      ],
      answer: 1,
      explain: "Each filter produces one channel of output; the stack of all filters is the feature map.",
    },
  ],
  convolution: [
    {
      q: "Output spatial size after conv with input N, kernel K, padding P, stride S?",
      options: ["⌊(N − K + 2P) / S⌋ + 1", "N − K", "N × S", "(N − K) × P"],
      answer: 0,
      explain: "Standard convolution arithmetic.",
    },
    {
      q: "Same padding means…",
      options: [
        "No padding",
        "Padding = K, so output is 2× input",
        "Padding chosen so output spatial size equals input (with stride 1)",
        "Random padding",
      ],
      answer: 2,
      explain: "P = (K − 1) / 2 for stride 1 and odd K.",
    },
  ],
  pooling: [
    {
      q: "What is max pooling for?",
      options: [
        "Increase feature map size",
        "Add nonlinearity by picking the max in each window — provides translation invariance and downsampling",
        "Replace activations with their average",
        "Train faster only",
      ],
      answer: 1,
      explain: "Max pooling reduces spatial size, summarizes local activity, and adds robustness to small shifts.",
    },
    {
      q: "Modern architectures often replace pooling with…",
      options: ["Global mean", "Strided convolutions", "Dropout", "Attention"],
      answer: 1,
      explain: "Strided convs are learnable downsamplers; many recent CNNs (and ViTs) skip pooling entirely.",
    },
  ],
};

export const CNN_FINAL: Question[] = [
  ...CNN_QUIZZES.intro,
  ...CNN_QUIZZES.convolution,
  ...CNN_QUIZZES.pooling,
  {
    q: "Why does the receptive field grow with depth?",
    options: [
      "Because pooling adds it",
      "Each conv extends the receptive field by (K−1) per layer; striding/pooling multiplies it",
      "Random",
      "It doesn't",
    ],
    answer: 1,
    explain: "Receptive field is recursive across layers — a key idea for hierarchical features.",
  },
  {
    q: "Where does Batch Normalization usually go in a CNN block?",
    options: ["After the loss", "Between Conv and ReLU", "Only at the input", "After softmax"],
    answer: 1,
    explain: "Conv → BN → ReLU is the canonical block from BN's original paper.",
  },
];
