import type { Question } from "@/lib/quiz-data";

export type ResNetHyperparams = {
  depth: 18 | 34 | 50 | 101 | 152;
  bottleneck: boolean;
  baseWidth: number;
  inputSize: number;
  bn: boolean;
  preActivation: boolean;
};

export const RESNET_PRESET_18: ResNetHyperparams = {
  depth: 18, bottleneck: false, baseWidth: 64, inputSize: 224, bn: true, preActivation: false,
};
export const RESNET_PRESET_50: ResNetHyperparams = {
  depth: 50, bottleneck: true, baseWidth: 64, inputSize: 224, bn: true, preActivation: false,
};
export const RESNET_PRESET_152: ResNetHyperparams = {
  depth: 152, bottleneck: true, baseWidth: 64, inputSize: 224, bn: true, preActivation: false,
};

// Reference numbers from the paper (Top-1 accuracy on ImageNet, single-crop)
const PAPER_TABLE: Record<number, { params: number; flops: number; top1: number }> = {
  18:  { params: 11.7e6, flops: 1.8e9,  top1: 69.8 },
  34:  { params: 21.8e6, flops: 3.7e9,  top1: 73.3 },
  50:  { params: 25.6e6, flops: 4.1e9,  top1: 76.0 },
  101: { params: 44.5e6, flops: 7.8e9,  top1: 77.4 },
  152: { params: 60.2e6, flops: 11.6e9, top1: 78.3 },
};

function nearestDepth(d: any): keyof typeof PAPER_TABLE {
  const allowed = [18, 34, 50, 101, 152];
  const x = Number(d);
  if (!Number.isFinite(x)) return 50;
  return allowed.reduce((best, cur) => (Math.abs(cur - x) < Math.abs(best - x) ? cur : best), 50) as keyof typeof PAPER_TABLE;
}

export function resnetParamCount(hp: ResNetHyperparams): number {
  const d = nearestDepth(hp.depth);
  const base = PAPER_TABLE[d].params;
  return Math.round(base * (hp.baseWidth / 64) ** 2);
}
export function resnetFlops(hp: ResNetHyperparams): number {
  const d = nearestDepth(hp.depth);
  const base = PAPER_TABLE[d].flops;
  return Math.round(base * (hp.inputSize / 224) ** 2 * (hp.baseWidth / 64) ** 2);
}
export function resnetTop1(hp: ResNetHyperparams): number {
  const d = nearestDepth(hp.depth);
  let t = PAPER_TABLE[d].top1;
  if (!hp.bn) t -= 5;             // No BN: harder to optimize
  if (hp.preActivation) t += 0.4; // pre-activation helps slightly especially for very deep
  if (hp.baseWidth < 64) t -= 1.0;
  if (hp.baseWidth > 80) t += 0.5;
  return Math.max(0, Math.min(95, +t.toFixed(1)));
}
export function resnetValidate(hp: ResNetHyperparams): string[] {
  const w: string[] = [];
  const d = nearestDepth(hp.depth);
  if (!hp.bn) w.push("Removing BatchNorm makes deep ResNets very hard to train. Don't do it without replacement (e.g., GroupNorm).");
  if (!hp.bottleneck && d >= 50) w.push("Depths ≥ 50 use bottleneck blocks in the original paper. Without them parameters explode.");
  if (hp.bottleneck && d < 50) w.push("Bottleneck blocks are unusual below 50 layers — basic blocks are simpler and just as good.");
  if (hp.inputSize < 64) w.push("ImageNet ResNets expect ~224×224. Below 64 you'll lose most spatial signal at the early stride.");
  return w;
}

export const RESNET_QUIZZES: Record<string, Question[]> = {
  intro: [
    {
      q: "What problem does ResNet solve?",
      options: [
        "Vanishing gradients in RNNs",
        "Degradation: deeper plain CNNs perform worse than shallower ones, even on training data",
        "Lack of nonlinearity",
        "Slow inference",
      ],
      answer: 1,
      explain: "Pre-ResNet, plain 56-layer CNNs trained worse than 20-layer ones — an optimization problem, not overfitting.",
    },
    {
      q: "The defining feature of a ResNet block is…",
      options: [
        "Recurrence",
        "An identity skip connection that adds the input to the output of the layers",
        "Convolutions only at the output",
        "No nonlinearity",
      ],
      answer: 1,
      explain: "y = F(x) + x lets the layers learn a residual function, with a clean gradient highway through the identity.",
    },
  ],
  vanishing: [
    {
      q: "Why do skip connections help training?",
      options: [
        "They double the parameters",
        "They give gradients a direct path back to the input through the identity, sidestepping deep multiplicative chains",
        "They remove the need for backprop",
        "They use pooling",
      ],
      answer: 1,
      explain: "∂y/∂x = I + ∂F/∂x — the identity term keeps gradient signals alive even when ∂F/∂x is tiny.",
    },
    {
      q: "What's a 'bottleneck' block?",
      options: [
        "A block with one 3×3 conv",
        "1×1 → 3×3 → 1×1 with the middle conv at lower channels — much cheaper for deep nets",
        "A single linear layer",
        "Dropout in the residual",
      ],
      answer: 1,
      explain: "Bottleneck blocks reduce FLOPs while preserving representational power. Used in ResNet-50, -101, -152.",
    },
  ],
  residual: [
    {
      q: "If F(x) is what the residual branch computes, what does the block output?",
      options: ["F(x)", "x", "F(x) + x (after a final ReLU)", "F(x) − x"],
      answer: 2,
      explain: "y = ReLU(F(x) + x). 'Pre-activation ResNet' moves the BN/ReLU before F instead.",
    },
    {
      q: "What happens when input and output channels differ in a residual block?",
      options: [
        "It can't work",
        "Use a 1×1 conv (called a 'projection shortcut') to match dimensions on the skip path",
        "Pad with zeros only",
        "Use attention",
      ],
      answer: 1,
      explain: "1×1 projection shortcuts handle channel/stride mismatches. Otherwise the identity shortcut is used.",
    },
  ],
};

export const RESNET_FINAL: Question[] = [
  ...RESNET_QUIZZES.intro,
  ...RESNET_QUIZZES.vanishing,
  ...RESNET_QUIZZES.residual,
  {
    q: "ResNet was the first model to surpass human-level accuracy on…",
    options: ["MNIST", "CIFAR-10", "ImageNet (top-5)", "COCO segmentation"],
    answer: 2,
    explain: "ResNet-152 ensembled won ILSVRC 2015 with ~3.6% top-5 error — below the ~5% human estimate.",
  },
  {
    q: "Pre-activation ResNet (He et al., 2016) reorders the block to…",
    options: [
      "BN → ReLU → Conv inside F",
      "Conv → BN → ReLU",
      "Just removes BN",
      "Adds attention",
    ],
    answer: 0,
    explain: "Pre-activation puts BN/ReLU before the conv inside the residual branch — improves training of very deep nets.",
  },
];
