import type { Question } from "@/lib/quiz-data";

export type DiffusionHyperparams = {
  imageSize: number;
  baseChannels: number;
  attnResolutions: number; // resolution at which attention kicks in
  numSteps: number;        // T training steps
  inferenceSteps: number;  // sampler steps at inference
  sampler: "ddpm" | "ddim" | "dpm++" | "euler";
  guidance: number;        // classifier-free guidance scale
  objective: "epsilon" | "v" | "x0";
};

export const DIFF_PRESET_DDPM: DiffusionHyperparams = {
  imageSize: 64, baseChannels: 128, attnResolutions: 16, numSteps: 1000,
  inferenceSteps: 1000, sampler: "ddpm", guidance: 1, objective: "epsilon",
};
export const DIFF_PRESET_DDIM: DiffusionHyperparams = {
  imageSize: 256, baseChannels: 192, attnResolutions: 16, numSteps: 1000,
  inferenceSteps: 50, sampler: "ddim", guidance: 5, objective: "epsilon",
};
export const DIFF_PRESET_SD: DiffusionHyperparams = {
  imageSize: 512, baseChannels: 320, attnResolutions: 32, numSteps: 1000,
  inferenceSteps: 28, sampler: "dpm++", guidance: 7.5, objective: "epsilon",
};

export function diffParamCount(hp: DiffusionHyperparams): number {
  // Very rough U-Net param estimate: depends on channels and number of stages
  const stages = Math.max(1, Math.floor(Math.log2(hp.imageSize / hp.attnResolutions)));
  let total = 0;
  for (let s = 0; s < stages; s++) {
    const ch = hp.baseChannels * (1 << Math.min(3, s));
    total += 3 * 3 * ch * ch * 4; // a few conv layers per stage
    if (s >= stages - 2) total += 4 * ch * ch; // attention at deep stages
  }
  return total * 2; // down + up path
}

export function diffTotalFlopsPerSample(hp: DiffusionHyperparams): number {
  return diffParamCount(hp) * hp.inferenceSteps * hp.imageSize * hp.imageSize / 1000;
}

export function diffQualityScore(hp: DiffusionHyperparams): number {
  let s = 30;
  s += Math.min(20, Math.log2(hp.baseChannels / 32) * 6);
  if (hp.inferenceSteps >= 20 && hp.inferenceSteps <= 100) s += 15;
  if (hp.inferenceSteps > 500 && hp.sampler === "ddpm") s += 5; // classical fidelity
  if (hp.guidance >= 3 && hp.guidance <= 8) s += 10;
  if (hp.objective === "v") s += 5; // v-prediction better for wide noise range
  if (hp.sampler !== "ddpm") s += 5; // faster samplers
  if (hp.attnResolutions >= 8 && hp.attnResolutions <= 32) s += 5;
  return Math.max(0, Math.min(100, Math.round(s)));
}

export function diffValidate(hp: DiffusionHyperparams): string[] {
  const w: string[] = [];
  if (hp.inferenceSteps < 10 && hp.sampler === "ddim") w.push("DDIM with <10 steps usually looks rough. Try DPM-Solver++ for better quality at low step counts.");
  if (hp.guidance > 15) w.push("Very high CFG (>15) tends to over-saturate and over-simplify images.");
  if (hp.guidance < 1.5) w.push("CFG < 1.5 produces weak conditioning — prompts may be ignored.");
  if (hp.sampler === "ddpm" && hp.inferenceSteps < 200) w.push("DDPM expects ~1000 steps; it degrades fast below ~200.");
  return w;
}

export const DIFF_QUIZZES: Record<string, Question[]> = {
  intro: [
    {
      q: "The forward (noising) diffusion process does what?",
      options: [
        "Denoises the image gradually",
        "Adds Gaussian noise to x₀ over T steps until x_T is (approximately) pure noise",
        "Compresses the image",
        "Uses convolutions",
      ],
      answer: 1,
      explain: "x_t = √ᾱ_t · x_0 + √(1−ᾱ_t) · ε — a closed-form for arbitrary t.",
    },
    {
      q: "What does the neural network actually predict at each timestep?",
      options: [
        "The next frame",
        "The noise ε that was added (ε-prediction), or equivalently the clean image x₀, or a 'v' parameterization",
        "A probability distribution over pixels",
        "The entire forward chain",
      ],
      answer: 1,
      explain: "DDPM (Ho et al., 2020) showed predicting ε with MSE loss is simple and effective.",
    },
  ],
  schedule: [
    {
      q: "A noise schedule β_t controls…",
      options: [
        "The learning rate",
        "How much noise is added at each step; cumulative product ᾱ_t = Π(1−β_s) governs x_t's signal-to-noise ratio",
        "The batch size",
        "The number of classes",
      ],
      answer: 1,
      explain: "Linear, cosine, and 'EDM' schedules differ in how fast signal is destroyed.",
    },
    {
      q: "Why use a cosine schedule instead of linear?",
      options: [
        "Fewer parameters",
        "Linear destroys signal too fast at the end; cosine keeps signal longer, improving sample quality",
        "Cosine is cheaper",
        "It has no math difference",
      ],
      answer: 1,
      explain: "Nichol & Dhariwal (2021) showed cosine schedules improve FID noticeably.",
    },
  ],
  sampling: [
    {
      q: "DDIM samples from the same model as DDPM but…",
      options: [
        "Adds more noise",
        "Uses a deterministic (non-Markovian) reverse process, enabling high-quality generation in ~50 steps instead of 1000",
        "Requires retraining",
        "Uses a different loss",
      ],
      answer: 1,
      explain: "Song et al. (2020). Same weights, faster sampling, deterministic paths enable interpolation.",
    },
    {
      q: "Classifier-free guidance (CFG) trades off…",
      options: [
        "Speed and memory",
        "Sample diversity vs. prompt fidelity — higher scale = closer to prompt but less diverse and often over-saturated",
        "Training cost",
        "Nothing",
      ],
      answer: 1,
      explain: "ε̂ = (1+w)·ε_cond − w·ε_uncond. Higher w pushes outputs toward the conditioning.",
    },
  ],
};

export const DIFF_FINAL: Question[] = [
  ...DIFF_QUIZZES.intro,
  ...DIFF_QUIZZES.schedule,
  ...DIFF_QUIZZES.sampling,
  {
    q: "Latent Diffusion (Stable Diffusion) trains the diffusion model in…",
    options: [
      "Pixel space",
      "A compressed latent space from a pretrained VAE — 8× smaller spatially, massive compute savings",
      "A graph representation",
      "Token space only",
    ],
    answer: 1,
    explain: "Rombach et al. (2022). Diffusion in latent space is 64× cheaper per spatial unit; same visual fidelity.",
  },
  {
    q: "The U-Net in a diffusion model takes as input…",
    options: [
      "Just the noisy image",
      "The noisy image x_t, timestep embedding t, and (optionally) conditioning like text embeddings",
      "Only the timestep",
      "The prompt tokens",
    ],
    answer: 1,
    explain: "Timestep is embedded (sinusoidal) and injected via AdaLN or FiLM; conditioning via cross-attention.",
  },
];
