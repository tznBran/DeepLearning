import type { Question } from "@/lib/quiz-data";

export type MLPHyperparams = {
  inputDim: number;
  hidden: number[];   // layer sizes
  activation: "relu" | "gelu" | "tanh" | "sigmoid";
  outputDim: number;
  optimizer: "sgd" | "momentum" | "adam";
  lr: number;
  initScheme: "kaiming" | "xavier" | "naive";
};

export const MLP_PRESET_TINY: MLPHyperparams = {
  inputDim: 2, hidden: [16, 16], activation: "relu", outputDim: 1,
  optimizer: "sgd", lr: 0.01, initScheme: "kaiming",
};
export const MLP_PRESET_MNIST: MLPHyperparams = {
  inputDim: 784, hidden: [256, 128], activation: "relu", outputDim: 10,
  optimizer: "adam", lr: 1e-3, initScheme: "kaiming",
};
export const MLP_PRESET_DEEP: MLPHyperparams = {
  inputDim: 1024, hidden: [2048, 2048, 2048, 2048], activation: "gelu", outputDim: 1024,
  optimizer: "adam", lr: 3e-4, initScheme: "kaiming",
};

export function mlpParams(hp: MLPHyperparams): number {
  let total = 0;
  let prev = hp.inputDim;
  for (const h of hp.hidden) {
    total += prev * h + h;
    prev = h;
  }
  total += prev * hp.outputDim + hp.outputDim;
  return total;
}
export function mlpFlopsPerSample(hp: MLPHyperparams): number {
  return 2 * mlpParams(hp);
}
export function mlpQualityScore(hp: MLPHyperparams): number {
  let s = 30;
  if (hp.activation === "relu" || hp.activation === "gelu") s += 12;
  if (hp.activation === "tanh") s += 6;
  if (hp.activation === "sigmoid") s += 2;
  if (hp.initScheme === "kaiming" && (hp.activation === "relu" || hp.activation === "gelu")) s += 12;
  if (hp.initScheme === "xavier" && (hp.activation === "tanh" || hp.activation === "sigmoid")) s += 12;
  if (hp.initScheme === "naive") s -= 8;
  if (hp.optimizer === "adam") s += 10;
  if (hp.optimizer === "momentum") s += 6;
  if (hp.lr > 1e-2 && hp.optimizer !== "sgd") s -= 8;
  if (hp.lr < 1e-5) s -= 6;
  if (hp.hidden.length >= 2 && hp.hidden.length <= 6) s += 8;
  if (hp.hidden.length > 8) s -= 6;
  return Math.max(0, Math.min(100, Math.round(s)));
}
export function mlpValidate(hp: MLPHyperparams): string[] {
  const w: string[] = [];
  if (hp.activation === "sigmoid" && hp.hidden.length > 3) w.push("Deep MLPs with sigmoid suffer from vanishing gradients. Use ReLU/GELU.");
  if (hp.initScheme === "naive") w.push("Naive (e.g., U(-1,1)) init explodes or vanishes activations in deep nets — use Kaiming/Xavier.");
  if (hp.optimizer === "sgd" && hp.lr < 1e-4) w.push("Plain SGD with LR < 1e-4 trains glacially.");
  if (hp.lr > 1e-1) w.push("Very high learning rate likely diverges.");
  return w;
}

export const MLP_QUIZZES: Record<string, Question[]> = {
  intro: [
    {
      q: "A neuron computes…",
      options: [
        "Just an addition",
        "y = activation( w · x + b ) — a weighted sum followed by a nonlinearity",
        "A logarithm",
        "Random output",
      ],
      answer: 1,
      explain: "Linear projection plus a fixed nonlinear function. Stack many of these and you can approximate basically any function.",
    },
    {
      q: "Why do MLPs need a nonlinear activation?",
      options: [
        "Without one, stacking linear layers collapses to a single linear layer — no extra expressive power",
        "It speeds up training",
        "It saves memory",
        "It enables backprop",
      ],
      answer: 0,
      explain: "Linear ∘ Linear = Linear. Activations are what make depth matter.",
    },
  ],
  backprop: [
    {
      q: "Backpropagation is…",
      options: [
        "A second forward pass",
        "An efficient algorithm to compute ∂Loss/∂θ for every parameter θ via the chain rule, traversing the computation graph backwards",
        "A separate optimizer",
        "Random search",
      ],
      answer: 1,
      explain: "Rumelhart et al. (1986). Reverse-mode auto-differentiation specialized to neural nets.",
    },
    {
      q: "Why is reverse-mode differentiation preferred over forward-mode for neural networks?",
      options: [
        "It's mathematically different",
        "Loss has 1 output and many parameters — reverse-mode costs O(1) forward pass per gradient regardless of parameter count",
        "It's faster on GPUs only",
        "It can't compute second derivatives",
      ],
      answer: 1,
      explain: "Forward-mode would require one extra pass per parameter — millions of passes for a real model.",
    },
  ],
  training: [
    {
      q: "What does Kaiming/He initialization fix?",
      options: [
        "It speeds up matmul",
        "Variance of activations across layers, preventing them from exploding or vanishing in deep ReLU nets",
        "Memory usage",
        "Overfitting",
      ],
      answer: 1,
      explain: "Scale weights by √(2/fan_in) for ReLU. Xavier/Glorot uses √(1/fan_in_avg) for tanh/sigmoid.",
    },
    {
      q: "Adam combines…",
      options: [
        "Two losses",
        "Per-parameter momentum (1st moment) with adaptive learning rates from squared gradients (2nd moment)",
        "SGD with weight decay only",
        "Newton's method",
      ],
      answer: 1,
      explain: "Adam is SGD-with-momentum + RMSProp. Default optimizer for almost everything in 2014–2024.",
    },
  ],
};

export const MLP_FINAL: Question[] = [
  ...MLP_QUIZZES.intro,
  ...MLP_QUIZZES.backprop,
  ...MLP_QUIZZES.training,
  {
    q: "The universal approximation theorem says…",
    options: [
      "A 2-layer MLP with enough hidden units can approximate any continuous function on a compact domain",
      "MLPs always converge",
      "Deeper is always better",
      "MLPs solve any problem perfectly",
    ],
    answer: 0,
    explain: "Cybenko (1989), Hornik (1991). It's about expressivity, not learnability — finding the right weights is the hard part.",
  },
  {
    q: "Why are MLPs alone not used for images, sequences, or graphs?",
    options: [
      "They don't work",
      "MLPs ignore structure (locality, ordering, edges) — specialized architectures (CNN, RNN/Transformer, GNN) inject that prior and learn far more efficiently",
      "MLPs are too slow",
      "MLPs need more data",
    ],
    answer: 1,
    explain: "MLPs are universal approximators but data-hungry without structure. Transformers, CNNs, etc. encode useful inductive biases.",
  },
];
