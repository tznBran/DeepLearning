import type { Question } from "@/lib/quiz-data";

export type VAEHyperparams = {
  inputDim: number;       // flattened pixel count (e.g., 784 for MNIST)
  hidden: number;
  latentDim: number;
  klWeight: number;       // β in β-VAE
  recLoss: "mse" | "bce";
  likelihood: "bernoulli" | "gaussian";
};

export const VAE_PRESET_MNIST: VAEHyperparams = {
  inputDim: 784, hidden: 400, latentDim: 20, klWeight: 1.0, recLoss: "bce", likelihood: "bernoulli",
};
export const VAE_PRESET_BETA: VAEHyperparams = {
  inputDim: 784, hidden: 400, latentDim: 10, klWeight: 4.0, recLoss: "bce", likelihood: "bernoulli",
};
export const VAE_PRESET_CIFAR: VAEHyperparams = {
  inputDim: 3 * 32 * 32, hidden: 1024, latentDim: 128, klWeight: 1.0, recLoss: "mse", likelihood: "gaussian",
};

export function vaeParamCount(hp: VAEHyperparams): number {
  // Encoder: input → hidden → 2·latent (mu, logvar)
  const enc = hp.inputDim * hp.hidden + hp.hidden + hp.hidden * 2 * hp.latentDim + 2 * hp.latentDim;
  // Decoder: latent → hidden → input
  const dec = hp.latentDim * hp.hidden + hp.hidden + hp.hidden * hp.inputDim + hp.inputDim;
  return enc + dec;
}
export function vaeQualityScore(hp: VAEHyperparams): number {
  let s = 40;
  // KL weight sweet spot: mild β
  if (hp.klWeight >= 0.5 && hp.klWeight <= 2) s += 15;
  else if (hp.klWeight > 2 && hp.klWeight <= 10) s += 8; // β-VAE disentanglement, blurrier
  else if (hp.klWeight < 0.1) s -= 10; // posterior collapse unlikely but no regularization
  // Latent dim
  if (hp.latentDim >= 8 && hp.latentDim <= 256) s += 10;
  // Hidden capacity
  s += Math.min(15, Math.log2(hp.hidden / 64) * 4);
  // Loss match
  if (hp.recLoss === "bce" && hp.likelihood === "bernoulli") s += 8;
  if (hp.recLoss === "mse" && hp.likelihood === "gaussian") s += 8;
  return Math.max(0, Math.min(100, Math.round(s)));
}
export function vaeValidate(hp: VAEHyperparams): string[] {
  const w: string[] = [];
  if (hp.klWeight > 10) w.push("Very large β → posterior collapse: encoder ignores input, q(z|x) ≈ N(0, I).");
  if (hp.klWeight < 0.05) w.push("KL ~ 0 disables the regularizer — just an autoencoder.");
  if (hp.recLoss === "bce" && hp.likelihood !== "bernoulli") w.push("BCE reconstruction pairs with Bernoulli likelihood.");
  if (hp.recLoss === "mse" && hp.likelihood !== "gaussian") w.push("MSE reconstruction pairs with Gaussian likelihood.");
  if (hp.latentDim > 512) w.push("Very high latent dim often under-uses capacity — the model doesn't need all those dims.");
  return w;
}

export const VAE_QUIZZES: Record<string, Question[]> = {
  intro: [
    {
      q: "What distinguishes a VAE from a plain autoencoder?",
      options: [
        "VAE has no decoder",
        "The encoder outputs a probability distribution q(z|x) (a Gaussian, parameterized by μ, σ), and training adds a KL regularizer so the latent space is smooth and sampleable",
        "VAE uses an RNN",
        "It's trained with cross-entropy only",
      ],
      answer: 1,
      explain: "Kingma & Welling (2013). The latent is a distribution, not a point — sampling from N(0,I) generates new data.",
    },
    {
      q: "A VAE's ELBO has two terms:",
      options: [
        "Two reconstruction terms",
        "Reconstruction log-likelihood + KL divergence from q(z|x) to the prior p(z)",
        "MSE + cross-entropy",
        "Only KL",
      ],
      answer: 1,
      explain: "ELBO = E_q[log p(x|z)] − KL(q(z|x)‖p(z)). Maximize → reconstructs well AND keeps q close to the prior.",
    },
  ],
  reparam: [
    {
      q: "Why the reparameterization trick?",
      options: [
        "To make the latent integer",
        "Sampling is non-differentiable; rewriting z = μ + σ·ε lets gradients flow through μ and σ to the encoder",
        "It compresses the model",
        "It replaces backprop",
      ],
      answer: 1,
      explain: "Pushing the stochasticity onto an independent ε ∼ N(0,I) makes the path through μ/σ deterministic and differentiable.",
    },
    {
      q: "In z = μ + σ ⊙ ε, where does ε come from?",
      options: [
        "From the decoder",
        "A standard normal N(0, I) independent of the input",
        "Learned",
        "Uniform",
      ],
      answer: 1,
      explain: "ε provides the randomness. Gradients don't need to flow through ε.",
    },
  ],
  latent: [
    {
      q: "What does the KL term push the encoder to do?",
      options: [
        "Produce μ, σ that match the prior N(0, I) — a smooth, regularized latent space",
        "Memorize the inputs",
        "Output large values",
        "Nothing useful",
      ],
      answer: 0,
      explain: "Without KL, the encoder could place each input at its own tiny island — no smoothness between samples.",
    },
    {
      q: "Posterior collapse is when…",
      options: [
        "The posterior explodes",
        "The encoder's q(z|x) becomes the prior regardless of x, so z carries no info",
        "The decoder overfits",
        "KL goes to infinity",
      ],
      answer: 1,
      explain: "Happens when β (KL weight) is too large or the decoder is too powerful (it ignores z entirely).",
    },
  ],
};

export const VAE_FINAL: Question[] = [
  ...VAE_QUIZZES.intro,
  ...VAE_QUIZZES.reparam,
  ...VAE_QUIZZES.latent,
  {
    q: "β-VAE (Higgins et al., 2017) reweights the ELBO to…",
    options: [
      "Remove the KL term",
      "Multiply the KL term by β > 1, encouraging disentangled (factorized) latent dims at the cost of blurrier reconstructions",
      "Add a second decoder",
      "Use RNNs",
    ],
    answer: 1,
    explain: "β > 1 trades reconstruction quality for cleaner independent factors.",
  },
  {
    q: "Vector-Quantized VAE (VQ-VAE) replaces the continuous latent with…",
    options: [
      "A scalar",
      "A discrete codebook — each latent is snapped to the nearest code — enabling autoregressive priors over tokens",
      "No latent",
      "A Gaussian mixture",
    ],
    answer: 1,
    explain: "VQ-VAE enables discrete latent spaces, used heavily in DALL-E, MaskGIT, audio codecs.",
  },
];
