import type { Question } from "@/lib/quiz-data";

export type AEHyperparams = {
  inputDim: number;
  encoderDims: number[];
  bottleneck: number;
  decoderDims: number[];
  activation: "relu" | "tanh" | "gelu";
  variant: "vanilla" | "denoising" | "sparse" | "contractive";
  noiseLevel: number;        // for denoising
  sparsityWeight: number;    // for sparse
  tied: boolean;             // tied weights
};

export const AE_PRESET_MNIST: AEHyperparams = {
  inputDim: 784, encoderDims: [256], bottleneck: 32, decoderDims: [256],
  activation: "relu", variant: "vanilla", noiseLevel: 0, sparsityWeight: 0, tied: false,
};
export const AE_PRESET_DENOISING: AEHyperparams = {
  inputDim: 784, encoderDims: [400], bottleneck: 64, decoderDims: [400],
  activation: "relu", variant: "denoising", noiseLevel: 0.3, sparsityWeight: 0, tied: true,
};
export const AE_PRESET_SPARSE: AEHyperparams = {
  inputDim: 784, encoderDims: [512], bottleneck: 256, decoderDims: [512],
  activation: "relu", variant: "sparse", noiseLevel: 0, sparsityWeight: 1e-3, tied: false,
};

export function aeParams(hp: AEHyperparams): number {
  let total = 0;
  let prev = hp.inputDim;
  for (const h of hp.encoderDims) {
    total += prev * h + h;
    prev = h;
  }
  total += prev * hp.bottleneck + hp.bottleneck;
  if (!hp.tied) {
    prev = hp.bottleneck;
    for (const h of hp.decoderDims) {
      total += prev * h + h;
      prev = h;
    }
    total += prev * hp.inputDim + hp.inputDim;
  }
  return total;
}
export function aeCompressionRatio(hp: AEHyperparams): number {
  return hp.inputDim / hp.bottleneck;
}
export function aeQualityScore(hp: AEHyperparams): number {
  let s = 30;
  // Compression sweet spot
  const r = aeCompressionRatio(hp);
  if (r >= 4 && r <= 64) s += 15;
  else if (r > 64) s -= 5; // too aggressive — high reconstruction error
  if (hp.activation === "relu" || hp.activation === "gelu") s += 8;
  if (hp.variant === "denoising") s += 12;
  if (hp.variant === "sparse" && hp.sparsityWeight >= 1e-4 && hp.sparsityWeight <= 1e-2) s += 10;
  if (hp.encoderDims.length >= 1 && hp.encoderDims.length <= 4) s += 5;
  if (hp.tied) s += 4; // fewer params, mild regularization
  return Math.max(0, Math.min(100, Math.round(s)));
}
export function aeValidate(hp: AEHyperparams): string[] {
  const w: string[] = [];
  if (hp.bottleneck >= hp.inputDim) w.push("Bottleneck ≥ input dim — the model can just copy. Add noise/sparsity or shrink the bottleneck.");
  if (hp.bottleneck < 4) w.push("Bottleneck < 4 dims usually loses too much information.");
  if (hp.variant === "denoising" && hp.noiseLevel === 0) w.push("Denoising AE with no noise = vanilla AE.");
  if (hp.variant === "sparse" && hp.sparsityWeight === 0) w.push("Sparse AE with weight 0 = vanilla AE.");
  return w;
}

export const AE_QUIZZES: Record<string, Question[]> = {
  intro: [
    {
      q: "An autoencoder is trained to…",
      options: [
        "Classify images",
        "Reconstruct its input — encoder compresses to a bottleneck, decoder reconstructs from the bottleneck",
        "Predict the next word",
        "Generate from noise",
      ],
      answer: 1,
      explain: "Hinton & Salakhutdinov (2006). Self-supervised — labels are the inputs themselves.",
    },
    {
      q: "Why is the bottleneck necessary?",
      options: [
        "It's required by backprop",
        "Without compression, the model can learn the identity function and learn nothing useful",
        "It runs faster",
        "It uses less memory",
      ],
      answer: 1,
      explain: "If bottleneck dim ≥ input dim, the network can just pass inputs through. The compression forces meaningful structure.",
    },
  ],
  variants: [
    {
      q: "A denoising autoencoder differs by…",
      options: [
        "Adding noise to the encoder weights",
        "Corrupting the input (e.g., add Gaussian noise or random masks) and asking the model to reconstruct the CLEAN version",
        "Removing the bottleneck",
        "Training on labeled data",
      ],
      answer: 1,
      explain: "Vincent et al. (2008). Forces the model to learn robust features that capture the data manifold.",
    },
    {
      q: "Sparse autoencoders add a penalty that…",
      options: [
        "Removes layers",
        "Encourages most bottleneck units to be near zero on most inputs — features become more interpretable and overcomplete bottlenecks become useful",
        "Reduces training time",
        "Adds momentum",
      ],
      answer: 1,
      explain: "L1 or KL-to-Bernoulli prior. Recently revived by Anthropic for interpretability of LLM activations.",
    },
  ],
  uses: [
    {
      q: "How does a vanilla AE differ from a VAE?",
      options: [
        "VAE is shallower",
        "VAE outputs a distribution (μ, σ) at the bottleneck and adds a KL regularizer — making the latent space smooth and sampleable",
        "AE is generative, VAE isn't",
        "VAE has no decoder",
      ],
      answer: 1,
      explain: "Vanilla AE: just a deterministic compression. VAE: probabilistic, can sample new data.",
    },
    {
      q: "Why are autoencoders not the dominant generative model anymore?",
      options: [
        "Too slow",
        "Vanilla AEs make poor generators — random points in latent space don't decode to plausible data. VAEs, GANs, and diffusion solve this differently",
        "They're too memory-heavy",
        "They were patented",
      ],
      answer: 1,
      explain: "AEs are amazing for representation learning, denoising, anomaly detection — just not for sampling.",
    },
  ],
};

export const AE_FINAL: Question[] = [
  ...AE_QUIZZES.intro,
  ...AE_QUIZZES.variants,
  ...AE_QUIZZES.uses,
  {
    q: "Anomaly detection with autoencoders relies on…",
    options: [
      "A classifier",
      "Training on normal data; an unusually high reconstruction error on a new sample flags it as anomalous",
      "A fixed threshold",
      "Random sampling",
    ],
    answer: 1,
    explain: "Anomalies don't fit the learned manifold and reconstruct poorly.",
  },
  {
    q: "Sparse autoencoders for LLM interpretability (Anthropic, 2023+) work by…",
    options: [
      "Replacing the LLM",
      "Training a wide sparse AE on the residual stream activations to find interpretable, monosemantic features in superposition",
      "Adding more layers",
      "Pruning weights",
    ],
    answer: 1,
    explain: "Bricken et al. (2023). Decompose activations into a sparse code where each feature corresponds to a meaningful concept.",
  },
];
