import type { Question } from "@/lib/quiz-data";

export type MoEHyperparams = {
  hidden: number;        // d_model
  ffnHidden: number;     // d_ff per expert
  numExperts: number;    // total experts
  topK: number;          // experts activated per token
  layers: number;
  capacityFactor: number; // tokens per expert per batch / (tokens / experts)
  routingLoss: "load_balance" | "z_loss" | "both" | "none";
  router: "top-k" | "expert-choice" | "switch";
};

export const MOE_PRESET_SWITCH: MoEHyperparams = {
  hidden: 1024, ffnHidden: 4096, numExperts: 32, topK: 1,
  layers: 12, capacityFactor: 1.25, routingLoss: "load_balance", router: "switch",
};
export const MOE_PRESET_MIXTRAL: MoEHyperparams = {
  hidden: 4096, ffnHidden: 14336, numExperts: 8, topK: 2,
  layers: 32, capacityFactor: 1.25, routingLoss: "both", router: "top-k",
};
export const MOE_PRESET_GLAM: MoEHyperparams = {
  hidden: 8192, ffnHidden: 32768, numExperts: 64, topK: 2,
  layers: 64, capacityFactor: 1.25, routingLoss: "load_balance", router: "top-k",
};

export function moeTotalParams(hp: MoEHyperparams): number {
  // Per layer: attention (~4·d²) + router (d·E) + experts (E · 2·d·d_ff) + LN
  const attn = 4 * hp.hidden * hp.hidden;
  const router = hp.hidden * hp.numExperts;
  const expert = 2 * hp.hidden * hp.ffnHidden;
  const layer = attn + router + hp.numExperts * expert;
  return layer * hp.layers;
}
export function moeActiveParams(hp: MoEHyperparams): number {
  const attn = 4 * hp.hidden * hp.hidden;
  const router = hp.hidden * hp.numExperts;
  const expert = 2 * hp.hidden * hp.ffnHidden;
  const layer = attn + router + hp.topK * expert;
  return layer * hp.layers;
}
export function moeFlopsPerToken(hp: MoEHyperparams): number {
  // ~ 2× active params for dense forward
  return 2 * moeActiveParams(hp);
}

export function moeQualityScore(hp: MoEHyperparams): number {
  let s = 30;
  // Total capacity scales quality
  s += Math.min(20, Math.log2(hp.numExperts) * 4);
  // Top-k=2 generally wins; top-k=1 is faster but more brittle
  if (hp.topK === 2) s += 10;
  if (hp.topK === 1) s += 4;
  if (hp.topK >= 4) s -= 5;
  if (hp.routingLoss === "both") s += 8;
  else if (hp.routingLoss !== "none") s += 5;
  if (hp.capacityFactor >= 1.0 && hp.capacityFactor <= 2.0) s += 8;
  if (hp.router === "expert-choice") s += 6;
  return Math.max(0, Math.min(100, Math.round(s)));
}
export function moeValidate(hp: MoEHyperparams): string[] {
  const w: string[] = [];
  if (hp.topK > hp.numExperts) w.push("top-k cannot exceed the number of experts.");
  if (hp.topK >= hp.numExperts) w.push("top-k = numExperts means dense — defeats MoE.");
  if (hp.routingLoss === "none") w.push("Without auxiliary load-balance loss, a few experts get all the tokens (collapse).");
  if (hp.capacityFactor < 1) w.push("Capacity < 1 means many tokens get dropped (overflow).");
  if (hp.capacityFactor > 4) w.push("Very large capacity wastes compute on padding.");
  if (hp.numExperts > 256) w.push("Past ~256 experts the router itself becomes a bottleneck and load balancing harder.");
  return w;
}

export const MOE_QUIZZES: Record<string, Question[]> = {
  intro: [
    {
      q: "The core idea of Mixture of Experts is…",
      options: [
        "Train many models and average them",
        "Replace the dense FFN with N experts; a router sends each token to k of them — most parameters are inactive per token",
        "Use multiple GPUs",
        "Pre-train then fine-tune",
      ],
      answer: 1,
      explain: "MoE decouples model capacity (total params) from per-token compute (active params).",
    },
    {
      q: "If you have 32 experts and top-k = 1, the model uses…",
      options: [
        "All experts every step",
        "Only one expert per token — same per-token FLOPs as a single-expert model, but the model holds 32× the FFN parameters total",
        "Random experts",
        "No experts",
      ],
      answer: 1,
      explain: "Switch Transformer: top-k=1 is the cheapest variant.",
    },
  ],
  routing: [
    {
      q: "What does the router output?",
      options: [
        "A scalar",
        "Logits over experts; softmax → mixture weights, then top-k selection picks which experts run",
        "A class label",
        "Random noise",
      ],
      answer: 1,
      explain: "Router is just a small linear layer: hidden → numExperts.",
    },
    {
      q: "Why an auxiliary load-balancing loss?",
      options: [
        "It regularizes the model",
        "Without it, the router collapses to using only a few experts — most experts get no gradient signal",
        "It improves attention",
        "It helps the optimizer",
      ],
      answer: 1,
      explain: "Add a loss that penalizes uneven expert utilization across the batch.",
    },
  ],
  scaling: [
    {
      q: "Why does MoE scale better than dense?",
      options: [
        "It's smaller",
        "You can grow total parameters (capacity) without growing per-token FLOPs — more knowledge for the same compute budget",
        "It uses RNNs",
        "It removes attention",
      ],
      answer: 1,
      explain: "GShard, Switch, GLaM, Mixtral all leverage this. Quality keeps improving with experts at fixed FLOPs.",
    },
    {
      q: "The biggest practical headache with MoE training is…",
      options: [
        "Slow optimizer",
        "All-to-all communication for routing tokens between devices, plus load imbalance",
        "Lack of data",
        "Embedding lookup",
      ],
      answer: 1,
      explain: "Each token may need to travel to a GPU holding its chosen expert — expensive comms.",
    },
  ],
};

export const MOE_FINAL: Question[] = [
  ...MOE_QUIZZES.intro,
  ...MOE_QUIZZES.routing,
  ...MOE_QUIZZES.scaling,
  {
    q: "Mixtral 8×7B has roughly how many active parameters per token?",
    options: [
      "56B (all experts)",
      "About 12–13B — top-2 of 8 experts in each MoE layer (plus shared attention)",
      "7B",
      "1B",
    ],
    answer: 1,
    explain: "8 experts of ~7B FFN each; top-2 means ~2 experts active. Active count is ~12–13B for inference.",
  },
  {
    q: "Expert-choice routing flips the assignment by…",
    options: [
      "Letting each expert choose its top-c tokens, guaranteeing perfect load balance",
      "Using random experts",
      "Removing the router",
      "Adding more experts",
    ],
    answer: 0,
    explain: "Zhou et al. (2022). Each expert greedily picks its preferred tokens — every expert gets exactly its capacity worth.",
  },
];
