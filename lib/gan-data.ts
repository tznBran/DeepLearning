import type { Question } from "@/lib/quiz-data";

export type GANHyperparams = {
  zDim: number;
  gChannels: number; // base generator channels
  dChannels: number; // base discriminator channels
  imageSize: number;
  batchSize: number;
  lrG: number;
  lrD: number;
  loss: "vanilla" | "lsgan" | "wgan-gp" | "hinge";
  spectralNorm: boolean;
};

export const GAN_PRESET_DCGAN: GANHyperparams = {
  zDim: 100, gChannels: 64, dChannels: 64, imageSize: 64, batchSize: 128,
  lrG: 2e-4, lrD: 2e-4, loss: "vanilla", spectralNorm: false,
};
export const GAN_PRESET_WGAN: GANHyperparams = {
  zDim: 128, gChannels: 64, dChannels: 64, imageSize: 64, batchSize: 64,
  lrG: 1e-4, lrD: 1e-4, loss: "wgan-gp", spectralNorm: false,
};
export const GAN_PRESET_STYLEGAN_LITE: GANHyperparams = {
  zDim: 512, gChannels: 128, dChannels: 128, imageSize: 128, batchSize: 32,
  lrG: 2e-4, lrD: 2e-4, loss: "hinge", spectralNorm: true,
};

export function ganParamCount(hp: GANHyperparams): number {
  // Rough: each model ~ sum over stages of doubling channels
  const stages = Math.log2(hp.imageSize / 4);
  let g = hp.zDim * hp.gChannels * 4 * 4;
  let d = hp.dChannels * 3 * 4 * 4;
  for (let s = 0; s < stages; s++) {
    const ch = hp.gChannels * (1 << Math.min(3, stages - s - 1));
    g += 3 * 3 * ch * ch * 2;
    d += 3 * 3 * hp.dChannels * (1 << Math.min(3, s)) * hp.dChannels * (1 << Math.min(3, s + 1));
  }
  return g + d;
}

export function ganStabilityScore(hp: GANHyperparams): number {
  let s = 25;
  // Loss matters a lot for stability
  s += { vanilla: 2, lsgan: 10, "wgan-gp": 20, hinge: 15 }[hp.loss];
  if (hp.spectralNorm) s += 10;
  // Balanced learning rates
  if (Math.abs(Math.log10(hp.lrG / hp.lrD)) < 0.5) s += 10;
  // Small batch is hard for BN-based GANs
  if (hp.batchSize >= 64) s += 8;
  if (hp.zDim >= 100) s += 5;
  if (hp.imageSize <= 128) s += 10;
  return Math.max(0, Math.min(100, Math.round(s)));
}

export function ganValidate(hp: GANHyperparams): string[] {
  const w: string[] = [];
  if (hp.loss === "vanilla" && !hp.spectralNorm) w.push("Vanilla BCE GANs are notoriously unstable without spectral norm or WGAN-GP.");
  if (hp.lrG / hp.lrD > 5 || hp.lrD / hp.lrG > 5) w.push("Very imbalanced learning rates — one network will dominate.");
  if (hp.batchSize < 16) w.push("Tiny batch size hurts batch-norm based GANs especially.");
  if (hp.imageSize > 256 && hp.loss === "vanilla") w.push("Going past 256×256 with vanilla loss almost always collapses. Use progressive growing or StyleGAN tricks.");
  return w;
}

export const GAN_QUIZZES: Record<string, Question[]> = {
  intro: [
    {
      q: "A GAN consists of…",
      options: [
        "One neural network trained by backprop",
        "A generator that creates fake samples and a discriminator that tries to tell real from fake — trained adversarially",
        "An encoder-decoder pair like a VAE",
        "Recurrent cells",
      ],
      answer: 1,
      explain: "Goodfellow et al. (2014) framed generation as a minimax game between G and D.",
    },
    {
      q: "What is the generator's input?",
      options: [
        "Real data",
        "A random vector z from a simple prior (e.g., Gaussian)",
        "Labels",
        "The discriminator's weights",
      ],
      answer: 1,
      explain: "z is noise. The generator learns a mapping from the simple prior to the complex data distribution.",
    },
  ],
  objective: [
    {
      q: "The original GAN minimax objective is…",
      options: [
        "min_G max_D  E[log D(x)] + E[log(1 − D(G(z)))]",
        "A contrastive loss",
        "Cross-entropy between labels",
        "A reconstruction MSE",
      ],
      answer: 0,
      explain: "D maximizes the log-likelihood of classifying correctly; G minimizes it.",
    },
    {
      q: "What's 'mode collapse'?",
      options: [
        "The discriminator wins",
        "The generator produces a very limited variety of outputs — ignoring many modes of the data distribution",
        "Gradients explode",
        "The latent space shrinks",
      ],
      answer: 1,
      explain: "G finds one 'safe' output that fools D and sticks with it, losing diversity.",
    },
  ],
  stability: [
    {
      q: "Why is the Wasserstein loss (WGAN) more stable?",
      options: [
        "It has no gradients",
        "It provides a smoother, more informative gradient signal even when D perfectly separates real/fake",
        "It removes the discriminator",
        "It doesn't need training",
      ],
      answer: 1,
      explain: "Vanilla BCE saturates when D is too strong, starving G of gradient. Wasserstein distance doesn't.",
    },
    {
      q: "Spectral normalization constrains…",
      options: [
        "Batch sizes",
        "The Lipschitz constant of the discriminator by dividing weights by their largest singular value",
        "The number of layers",
        "Random noise",
      ],
      answer: 1,
      explain: "Keeping D 1-Lipschitz prevents it from dominating and helps G train.",
    },
  ],
};

export const GAN_FINAL: Question[] = [
  ...GAN_QUIZZES.intro,
  ...GAN_QUIZZES.objective,
  ...GAN_QUIZZES.stability,
  {
    q: "Conditional GANs (cGANs) differ by…",
    options: [
      "Using RNNs",
      "Feeding class labels (or other conditioning) to both G and D, enabling controllable generation",
      "Dropping the discriminator",
      "Using reinforcement learning",
    ],
    answer: 1,
    explain: "cGANs let you generate 'cat' or 'dog' on demand by conditioning both networks.",
  },
  {
    q: "What was StyleGAN's defining innovation?",
    options: [
      "A new loss",
      "Mapping z through a non-linear mapping network, then injecting the resulting style vector via AdaIN at every layer",
      "RNN generators",
      "Gradient penalty",
    ],
    answer: 1,
    explain: "Karras et al. (2019) disentangled style (global appearance) from stochastic detail — the famous 'photorealistic faces'.",
  },
];
