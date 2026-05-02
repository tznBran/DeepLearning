import type { Question } from "@/lib/quiz-data";

export type SwinHyperparams = {
  imageSize: number;
  patchSize: number;
  windowSize: number;
  embedDim: number;
  depths: [number, number, number, number];
  heads: [number, number, number, number];
  classes: number;
};

export const SWIN_PRESET_TINY: SwinHyperparams = {
  imageSize: 224, patchSize: 4, windowSize: 7, embedDim: 96,
  depths: [2, 2, 6, 2], heads: [3, 6, 12, 24], classes: 1000,
};
export const SWIN_PRESET_SMALL: SwinHyperparams = {
  imageSize: 224, patchSize: 4, windowSize: 7, embedDim: 96,
  depths: [2, 2, 18, 2], heads: [3, 6, 12, 24], classes: 1000,
};
export const SWIN_PRESET_BASE: SwinHyperparams = {
  imageSize: 224, patchSize: 4, windowSize: 7, embedDim: 128,
  depths: [2, 2, 18, 2], heads: [4, 8, 16, 32], classes: 1000,
};

export function swinStageResolutions(hp: SwinHyperparams): number[] {
  const base = Math.floor(hp.imageSize / hp.patchSize);
  return [base, base / 2, base / 4, base / 8];
}
export function swinStageDims(hp: SwinHyperparams): number[] {
  return [hp.embedDim, hp.embedDim * 2, hp.embedDim * 4, hp.embedDim * 8];
}
export function swinWindowsPerStage(hp: SwinHyperparams): number[] {
  return swinStageResolutions(hp).map((r) => {
    const w = Math.max(1, Math.floor(r / hp.windowSize));
    return w * w;
  });
}
export function swinAttnCost(hp: SwinHyperparams): number {
  // Sum over stages: windowsPerStage * (W^2)^2 * dim
  const dims = swinStageDims(hp);
  return swinWindowsPerStage(hp).reduce((s, w, i) => s + w * Math.pow(hp.windowSize, 4) * dims[i], 0);
}
export function vitEquivalentCost(hp: SwinHyperparams): number {
  // Compare to global attention over stage-0 tokens
  const n = Math.pow(hp.imageSize / hp.patchSize, 2);
  return n * n * hp.embedDim;
}
export function swinParamCount(hp: SwinHyperparams): number {
  const patchEmbed = 3 * hp.patchSize * hp.patchSize * hp.embedDim;
  const dims = swinStageDims(hp);
  let total = patchEmbed;
  for (let s = 0; s < 4; s++) {
    const d = dims[s];
    const blocks = hp.depths[s];
    // each block ~ 4d^2 + 2d*(4d) + norms
    total += blocks * (4 * d * d + 8 * d * d + 4 * d);
    // patch merging at boundaries
    if (s < 3) total += 4 * d * (2 * d) + 2 * d;
  }
  total += dims[3] * hp.classes;
  return total;
}
export function swinQualityScore(hp: SwinHyperparams): number {
  let s = 40;
  const totalBlocks = hp.depths.reduce((a, b) => a + b, 0);
  s += Math.min(20, totalBlocks * 1.5);
  s += Math.min(15, Math.log2(hp.embedDim / 48) * 5);
  if (hp.windowSize >= 4 && hp.windowSize <= 12) s += 5;
  if (hp.imageSize % (hp.patchSize * hp.windowSize) === 0) s += 5;
  return Math.max(0, Math.min(100, Math.round(s)));
}
export function swinValidate(hp: SwinHyperparams): string[] {
  const w: string[] = [];
  const res = swinStageResolutions(hp);
  if (res[0] % hp.windowSize !== 0) {
    w.push(`Stage-0 resolution (${res[0]}) is not divisible by window size (${hp.windowSize}). Original Swin pads/crops; adjust for clean divisibility.`);
  }
  if (hp.heads.some((h, i) => swinStageDims(hp)[i] % h !== 0)) {
    w.push("Some stage head count doesn't divide the stage dim cleanly.");
  }
  return w;
}

export const SWIN_QUIZZES: Record<string, Question[]> = {
  intro: [
    {
      q: "What's the main problem Swin addresses vs. vanilla ViT?",
      options: [
        "Slow training",
        "Attention is O(N²) in the number of patches — infeasible at high resolution for dense tasks",
        "Not enough classes",
        "ViT doesn't use attention",
      ],
      answer: 1,
      explain: "Swin restricts attention to local windows, making it linear in image size and suitable for segmentation/detection.",
    },
    {
      q: "Swin is designed to be a…",
      options: [
        "Decoder-only Transformer",
        "Hierarchical, general-purpose vision backbone (like ResNet) for classification AND dense tasks",
        "Convolutional network",
        "Recurrent model",
      ],
      answer: 1,
      explain: "The hierarchical feature maps plug into FPN-style heads for detection/segmentation.",
    },
  ],
  windows: [
    {
      q: "Window attention means…",
      options: [
        "Attention is skipped",
        "Attention is computed only among patches inside small M×M windows, not the whole image",
        "Attention happens once per image",
        "Each patch attends to exactly one other",
      ],
      answer: 1,
      explain: "With M=7, each window has 49 tokens; attention is O(M²·N) rather than O(N²).",
    },
    {
      q: "Why shift windows between layers?",
      options: [
        "For efficiency",
        "So tokens that were in different windows in one layer can interact in the next — gives cross-window connection",
        "To reduce parameters",
        "Randomization only",
      ],
      answer: 1,
      explain: "Without shifting, windows are disjoint forever. Shifting by M/2 creates a communication bridge layer-to-layer.",
    },
  ],
  hierarchy: [
    {
      q: "How does Swin build a multi-scale feature hierarchy?",
      options: [
        "Larger kernels at deeper stages",
        "Patch merging: concatenate 2×2 neighboring patches, project — halves resolution, doubles channels",
        "Random pooling",
        "Upsample between stages",
      ],
      answer: 1,
      explain: "Each of the 4 stages halves resolution and doubles channels, just like a ResNet pyramid.",
    },
    {
      q: "What makes Swin work well for segmentation and detection?",
      options: [
        "It's cheaper than ViT",
        "Produces multi-scale feature maps at different resolutions — drops into FPN / Mask-R-CNN heads",
        "More parameters",
        "Better initialization",
      ],
      answer: 1,
      explain: "ViT has a single spatial resolution; Swin's pyramid matches what dense-prediction heads expect.",
    },
  ],
};

export const SWIN_FINAL: Question[] = [
  ...SWIN_QUIZZES.intro,
  ...SWIN_QUIZZES.windows,
  ...SWIN_QUIZZES.hierarchy,
  {
    q: "Swin's attention complexity is…",
    options: [
      "Quadratic in image area",
      "Linear in image area (for fixed window size)",
      "Constant",
      "Cubic",
    ],
    answer: 1,
    explain: "Each window is M² tokens with M²·M² = M⁴ attention; total = (N/M²) windows · M⁴ = N·M², linear in N.",
  },
  {
    q: "Swin V2 added what notable changes?",
    options: [
      "Removed patch merging",
      "Scaled cosine attention + log-spaced continuous position bias for training stability at higher resolution",
      "Added LSTM layers",
      "Removed normalization",
    ],
    answer: 1,
    explain: "Swin V2 (Liu et al., 2022) makes scaling to 3B params and 1536×1536 images stable.",
  },
];
