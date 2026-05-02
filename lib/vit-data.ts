import type { Question } from "@/lib/quiz-data";

export type ViTHyperparams = {
  imageSize: number;
  patchSize: number;
  layers: number;
  hidden: number;
  heads: number;
  ffnMult: number;
  classes: number;
};

export const VIT_PRESET_TINY: ViTHyperparams = {
  imageSize: 224, patchSize: 16, layers: 12, hidden: 192, heads: 3, ffnMult: 4, classes: 1000,
};
export const VIT_PRESET_BASE: ViTHyperparams = {
  imageSize: 224, patchSize: 16, layers: 12, hidden: 768, heads: 12, ffnMult: 4, classes: 1000,
};
export const VIT_PRESET_LARGE: ViTHyperparams = {
  imageSize: 224, patchSize: 16, layers: 24, hidden: 1024, heads: 16, ffnMult: 4, classes: 1000,
};

export function vitNumPatches(hp: ViTHyperparams): number {
  const n = Math.floor(hp.imageSize / hp.patchSize);
  return n * n;
}
export function vitSeqLen(hp: ViTHyperparams): number {
  return vitNumPatches(hp) + 1; // +1 for the [CLS] token
}
export function vitParamCount(hp: ViTHyperparams): number {
  // Patch projection: 3 * P^2 * d (linear on flattened patches)
  const patchProj = 3 * hp.patchSize * hp.patchSize * hp.hidden + hp.hidden;
  const pos = (vitNumPatches(hp) + 1) * hp.hidden; // learned pos embed
  const cls = hp.hidden;
  const ffn = hp.ffnMult * hp.hidden;
  const perLayer = 4 * hp.hidden * hp.hidden + 2 * hp.hidden * ffn + 4 * hp.hidden;
  const head = hp.hidden * hp.classes;
  return patchProj + pos + cls + hp.layers * perLayer + head;
}
export function vitAttnCost(hp: ViTHyperparams): number {
  // Attention cost scales with seq_len^2 * d
  const s = vitSeqLen(hp);
  return s * s * hp.hidden;
}
export function vitQualityScore(hp: ViTHyperparams): number {
  let s = 30;
  s += Math.min(20, hp.layers * 1.2);
  s += Math.min(20, Math.log2(hp.hidden / 96) * 6);
  if (hp.hidden % hp.heads === 0) s += 5;
  if (hp.ffnMult === 4) s += 5;
  if (hp.patchSize >= 8 && hp.patchSize <= 32) s += 5;
  if (vitNumPatches(hp) >= 64) s += 5;
  if (vitNumPatches(hp) > 1000) s -= 10; // O(N^2) attention cost
  return Math.max(0, Math.min(100, Math.round(s)));
}
export function vitValidate(hp: ViTHyperparams): string[] {
  const w: string[] = [];
  if (hp.imageSize % hp.patchSize !== 0) w.push(`imageSize (${hp.imageSize}) must be divisible by patchSize (${hp.patchSize}).`);
  if (hp.hidden % hp.heads !== 0) w.push(`hidden (${hp.hidden}) must be divisible by heads (${hp.heads}).`);
  const np = vitNumPatches(hp);
  if (np > 1024) w.push(`${np} patches → attention is O(${np}²). Consider larger patches or hierarchical attention (Swin).`);
  if (np < 16) w.push(`Only ${np} patches — spatial resolution is very coarse.`);
  return w;
}

export const VIT_QUIZZES: Record<string, Question[]> = {
  intro: [
    {
      q: "The core insight of ViT is…",
      options: [
        "Convolutions are unnecessary",
        "Treat an image as a sequence of patch embeddings and feed it to a standard Transformer encoder",
        "Use larger kernels",
        "Attention over pixels",
      ],
      answer: 1,
      explain: "Dosovitskiy et al. (2020) showed that with enough data, pure attention over patches matches CNNs.",
    },
    {
      q: "How big is a ViT-B/16 patch?",
      options: ["8×8", "16×16", "32×32", "224×224"],
      answer: 1,
      explain: "B/16 = base model, 16×16 pixel patches. A 224×224 image → 14×14 = 196 patch tokens.",
    },
  ],
  patches: [
    {
      q: "How many patch tokens for a 224×224 image with 16×16 patches?",
      options: ["14", "16", "196", "224"],
      answer: 2,
      explain: "14 × 14 = 196 non-overlapping patches. Plus a [CLS] token → sequence length 197.",
    },
    {
      q: "What does the [CLS] token do in ViT?",
      options: [
        "Nothing",
        "Its final hidden state is used as the image representation for classification",
        "It's the pixel average",
        "It masks random patches",
      ],
      answer: 1,
      explain: "Borrowed from BERT. One learned vector attends over all patches and gets classified.",
    },
  ],
  data: [
    {
      q: "Why does ViT need lots of data?",
      options: [
        "Attention is slow",
        "Without CNN's inductive biases (locality, translation equivariance), it has to learn them from scratch",
        "Patches are too big",
        "GPUs are slow",
      ],
      answer: 1,
      explain: "CNNs bake in useful priors. ViT doesn't, so it needs ~100M+ images before it really shines.",
    },
    {
      q: "Which training recipe lets ViTs match CNNs at ImageNet scale?",
      options: [
        "Larger batch size only",
        "Strong augmentations (RandAugment, mixup, cutmix) + regularization + long training",
        "Dropping the [CLS] token",
        "Removing FFN",
      ],
      answer: 1,
      explain: "DeiT and later ViT training recipes are the reason modern ViT-B/16 matches a ResNet-50 on 1.3M images.",
    },
  ],
};

export const VIT_FINAL: Question[] = [
  ...VIT_QUIZZES.intro,
  ...VIT_QUIZZES.patches,
  ...VIT_QUIZZES.data,
  {
    q: "How does ViT encode positional information?",
    options: [
      "Sinusoidal encoding",
      "A learned vector added to each patch embedding for each position",
      "No positional encoding",
      "Via convolutions",
    ],
    answer: 1,
    explain: "Original ViT uses 1D learned positional embeddings. Later work uses 2D or rotary variants.",
  },
  {
    q: "What's the big downside of naive ViT for dense tasks like segmentation?",
    options: [
      "Too few parameters",
      "Attention is O(N²) in the number of patches — expensive at high resolution",
      "Patches are overlapping",
      "It can't use pretraining",
    ],
    answer: 1,
    explain: "This is the exact problem Swin Transformer solves with hierarchical windowed attention.",
  },
];
