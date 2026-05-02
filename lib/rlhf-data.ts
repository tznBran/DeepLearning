import type { Question } from "@/lib/quiz-data";

export type RLHFHyperparams = {
  baseModelB: number;     // base policy size (B params)
  rmModelB: number;       // reward model size (B params)
  preferenceN: number;    // number of preference comparisons
  klBeta: number;         // KL regularization weight
  ppoEpochs: number;
  rolloutBatch: number;
  lr: number;
  method: "ppo" | "dpo" | "ipo" | "kto" | "rejection";
};

export const RLHF_PRESET_INSTRUCTGPT: RLHFHyperparams = {
  baseModelB: 175, rmModelB: 6, preferenceN: 33000,
  klBeta: 0.02, ppoEpochs: 4, rolloutBatch: 256, lr: 1e-6,
  method: "ppo",
};
export const RLHF_PRESET_DPO: RLHFHyperparams = {
  baseModelB: 13, rmModelB: 0, preferenceN: 100000,
  klBeta: 0.1, ppoEpochs: 0, rolloutBatch: 0, lr: 5e-7,
  method: "dpo",
};
export const RLHF_PRESET_LLAMA2_CHAT: RLHFHyperparams = {
  baseModelB: 70, rmModelB: 70, preferenceN: 1500000,
  klBeta: 0.01, ppoEpochs: 4, rolloutBatch: 512, lr: 1e-6,
  method: "ppo",
};

export function rlhfQualityScore(hp: RLHFHyperparams): number {
  let s = 30;
  if (hp.preferenceN >= 10000) s += 12;
  if (hp.preferenceN >= 100000) s += 6;
  if (hp.method === "ppo" && hp.klBeta >= 0.01 && hp.klBeta <= 0.2) s += 10;
  if (hp.method === "dpo" && hp.klBeta >= 0.05 && hp.klBeta <= 0.3) s += 12;
  if (hp.method === "kto") s += 8;
  if (hp.method === "rejection") s += 4;
  if (hp.lr <= 1e-5) s += 8;
  if (hp.method === "ppo" && hp.rmModelB >= hp.baseModelB / 4) s += 8;
  if (hp.method === "dpo" && hp.rmModelB === 0) s += 5; // no separate RM, that's the point
  return Math.max(0, Math.min(100, Math.round(s)));
}
export function rlhfValidate(hp: RLHFHyperparams): string[] {
  const w: string[] = [];
  if (hp.method === "ppo" && hp.rmModelB === 0) w.push("PPO needs a reward model — set rmModelB > 0.");
  if (hp.method === "dpo" && hp.rmModelB > 0) w.push("DPO has no separate reward model. Set rmModelB = 0.");
  if (hp.klBeta === 0) w.push("KL = 0 lets the policy drift far from the reference — usually catastrophic.");
  if (hp.klBeta > 1) w.push("Very high KL anchors the policy too tightly — preferences can't move it.");
  if (hp.preferenceN < 1000) w.push("Under 1k pairs, preference signal is too noisy.");
  if (hp.lr > 1e-4) w.push("RLHF/DPO learning rate above 1e-4 typically diverges.");
  return w;
}

export const RLHF_QUIZZES: Record<string, Question[]> = {
  intro: [
    {
      q: "Why isn't supervised next-token prediction (pretraining) enough for a chat assistant?",
      options: [
        "It's too slow",
        "Pretraining models the data distribution — including unhelpful, unsafe, or unaligned text. Fine-tuning on instructions and human preferences nudges behavior toward what humans actually want",
        "Pretrained models can't write text",
        "It's too expensive",
      ],
      answer: 1,
      explain: "Capable ≠ aligned. RLHF / DPO add a preference signal on top of capability.",
    },
    {
      q: "The standard RLHF pipeline has three stages. What are they (in order)?",
      options: [
        "SFT → reward model → RL fine-tune",
        "RL → SFT → reward model",
        "Reward model → SFT → RL",
        "Just SFT",
      ],
      answer: 0,
      explain: "Ouyang et al. (2022). 1) Supervised fine-tune on demonstrations. 2) Train reward model on preference pairs. 3) PPO against the RM with KL anchor.",
    },
  ],
  reward: [
    {
      q: "How is the reward model trained?",
      options: [
        "On regression labels",
        "On pairs of model outputs (y_w, y_l) where humans labeled y_w as preferred — the RM learns r(x,y_w) > r(x,y_l) via the Bradley-Terry log-likelihood",
        "On reinforcement signals",
        "On the LM loss",
      ],
      answer: 1,
      explain: "Bradley-Terry: P(y_w ≻ y_l) = σ(r_w − r_l). Maximize log-likelihood of human-labeled pairs.",
    },
    {
      q: "Why use a separate reward model rather than asking humans for rewards directly?",
      options: [
        "Humans are slow",
        "Humans give consistent pairwise preferences but inconsistent absolute scores; the RM amortizes their judgement and provides cheap, dense reward signals during RL",
        "It's safer",
        "It's required by PPO",
      ],
      answer: 1,
      explain: "Pairwise > Likert. Once the RM is trained, you can score billions of policy rollouts cheaply.",
    },
  ],
  ppo: [
    {
      q: "Why is the KL term against a reference policy crucial?",
      options: [
        "To regularize gradients",
        "Without it, the policy 'reward-hacks' the RM — drifting into degenerate regions of language space where the RM is wrong but happy",
        "To improve speed",
        "To balance batches",
      ],
      answer: 1,
      explain: "RM is trained on near-distribution outputs; far-from-pretraining policies exploit RM blind spots. KL keeps policy near the reference.",
    },
    {
      q: "What does PPO's clipping objective do?",
      options: [
        "Clips gradients",
        "Clips the policy ratio π/π_old to [1−ε, 1+ε], preventing destructive updates from rare large advantage estimates",
        "Removes outliers",
        "Adds noise",
      ],
      answer: 1,
      explain: "Schulman et al. (2017). The clip prevents the policy from changing too much in one update step.",
    },
  ],
  dpo: [
    {
      q: "DPO's central trick is…",
      options: [
        "A new optimizer",
        "Algebraically inverting the optimal RLHF policy: the implicit reward = β·log(π/π_ref). Plug into Bradley-Terry → a simple supervised loss directly on preference pairs",
        "Removing preferences",
        "Bigger reward models",
      ],
      answer: 1,
      explain: "Rafailov et al. (2023). Same theoretical optimum as PPO + RM, no rollouts, no separate RM, no PPO. Pure SFT-style training.",
    },
    {
      q: "Compared to PPO + RM, DPO's main practical advantage is…",
      options: [
        "Higher quality always",
        "Drastically simpler & cheaper: one model, no reward model, no online rollouts, no PPO machinery",
        "Faster inference",
        "Smaller models",
      ],
      answer: 1,
      explain: "DPO has become the default for many open-source preference fine-tunes (Zephyr, Tulu, Mistral-Instruct).",
    },
  ],
};

export const RLHF_FINAL: Question[] = [
  ...RLHF_QUIZZES.intro,
  ...RLHF_QUIZZES.reward,
  ...RLHF_QUIZZES.ppo,
  ...RLHF_QUIZZES.dpo,
  {
    q: "Constitutional AI / RLAIF replaces…",
    options: [
      "The base model",
      "Human labelers with another (often the same) AI model that generates preferences according to a written 'constitution'",
      "PPO with SGD",
      "Embeddings",
    ],
    answer: 1,
    explain: "Anthropic 2022. AI labels its own outputs against principles like 'avoid harmful advice' — scales preference data far beyond human bandwidth.",
  },
  {
    q: "Why is alignment not 'solved' even with RLHF + DPO?",
    options: [
      "It is solved",
      "Reward models are imperfect, preferences are inconsistent, the policy can game the RM, optimization pressure can produce sycophancy / deception, and we lack guarantees that 'good on training prompts' implies 'good on novel prompts'",
      "Compute is too expensive",
      "Models are too small",
    ],
    answer: 1,
    explain: "An entire research area (scalable oversight, debate, weak-to-strong, mechanistic interpretability) is still grappling with this.",
  },
];
