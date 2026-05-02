import type { Question } from "@/lib/quiz-data";

// ---------------- Hyperparameters ----------------
export type RNNHyperparams = {
  vocab: number;
  embed: number;
  hidden: number;
  layers: number;
  bidirectional: boolean;
  dropout: number;
  seqLen: number;
  cellType: "vanilla" | "tanh" | "relu";
};

export const RNN_PRESET_TINY: RNNHyperparams = {
  vocab: 5000, embed: 64, hidden: 64, layers: 1, bidirectional: false, dropout: 0, seqLen: 32, cellType: "tanh",
};
export const RNN_PRESET_BASE: RNNHyperparams = {
  vocab: 10000, embed: 128, hidden: 256, layers: 2, bidirectional: false, dropout: 0.2, seqLen: 64, cellType: "tanh",
};
export const RNN_PRESET_BIG: RNNHyperparams = {
  vocab: 30000, embed: 256, hidden: 512, layers: 3, bidirectional: true, dropout: 0.3, seqLen: 128, cellType: "tanh",
};

export function rnnParamCount(hp: RNNHyperparams): number {
  const dirs = hp.bidirectional ? 2 : 1;
  const embed = hp.vocab * hp.embed;
  let rec = 0;
  for (let i = 0; i < hp.layers; i++) {
    const inSize = i === 0 ? hp.embed : hp.hidden * dirs;
    rec += dirs * (inSize * hp.hidden + hp.hidden * hp.hidden + hp.hidden);
  }
  const out = hp.hidden * dirs * hp.vocab;
  return embed + rec + out;
}

export function rnnRelativeSpeed(hp: RNNHyperparams): number {
  const baseFlops =
    rnnParamCount(RNN_PRESET_BASE) * RNN_PRESET_BASE.seqLen;
  const flops = rnnParamCount(hp) * hp.seqLen;
  return baseFlops / flops;
}

export function rnnQualityScore(hp: RNNHyperparams): number {
  let s = 30;
  s += Math.min(20, Math.log2(hp.hidden / 32) * 5);
  s += Math.min(15, hp.layers * 5);
  if (hp.bidirectional) s += 8;
  if (hp.dropout >= 0.1 && hp.dropout <= 0.4) s += 8;
  if (hp.cellType === "tanh") s += 5;
  if (hp.cellType === "relu" && hp.layers >= 2) s -= 5;
  if (hp.seqLen >= 64) s += 4;
  if (hp.seqLen >= 256) s -= 8; // vanishing gradient pain
  return Math.max(0, Math.min(100, Math.round(s)));
}

export function rnnValidate(hp: RNNHyperparams): string[] {
  const w: string[] = [];
  if (hp.cellType === "relu" && hp.seqLen > 32) {
    w.push("ReLU recurrence + long sequences = exploding activations. Consider tanh or LSTM.");
  }
  if (hp.layers >= 4 && hp.dropout < 0.1) {
    w.push("Deep stacked RNN with no dropout often overfits or plateaus.");
  }
  if (hp.seqLen > 200) {
    w.push("Vanilla RNNs struggle past ~100 timesteps due to vanishing gradients. Try LSTM/GRU.");
  }
  if (hp.bidirectional && hp.layers === 1 && hp.hidden < 64) {
    w.push("Bidirectional but very small — each direction has too little capacity.");
  }
  return w;
}

// ---------------- Quizzes ----------------
export const RNN_QUIZZES: Record<string, Question[]> = {
  intro: [
    {
      q: "What is the defining feature of a recurrent neural network?",
      options: [
        "It applies the same function at each timestep, passing a hidden state forward",
        "It uses convolutional filters",
        "It has no parameters",
        "It only works on images",
      ],
      answer: 0,
      explain: "RNNs share parameters across timesteps; the hidden state h_t = f(h_{t-1}, x_t) carries memory.",
    },
    {
      q: "Why do RNNs struggle with long sequences?",
      options: [
        "They have too many parameters",
        "Repeated multiplication by the recurrent weight matrix can shrink (or blow up) gradients",
        "They cannot process variable-length input",
        "They only see one token at a time",
      ],
      answer: 1,
      explain: "Backprop through time multiplies many Jacobians; eigenvalues < 1 vanish, > 1 explode.",
    },
  ],
  math: [
    {
      q: "In the recurrence h_t = tanh(W_xh x_t + W_hh h_{t-1} + b), which matrix learns about timing/order?",
      options: ["W_xh", "W_hh", "Both", "Neither"],
      answer: 2,
      explain: "W_xh maps the new input in; W_hh decides how to mix the past with the new input.",
    },
    {
      q: "What's the output dimension of a single RNN cell with hidden size H, given an input of size D?",
      options: ["D", "H", "D + H", "D × H"],
      answer: 1,
      explain: "Each cell outputs a hidden vector of size H regardless of input size.",
    },
  ],
  vanishing: [
    {
      q: "Replacing tanh with ReLU in a vanilla RNN tends to cause…",
      options: [
        "Vanishing gradients only",
        "Exploding activations / unstable training",
        "No effect",
        "Faster convergence with no downsides",
      ],
      answer: 1,
      explain: "ReLU has no upper bound; recurrent multiplication can blow up.",
    },
    {
      q: "Which fix actually helps long-range dependencies, beyond gradient clipping?",
      options: [
        "Bigger learning rate",
        "Gated recurrence (LSTM/GRU)",
        "Removing nonlinearities",
        "Initializing all weights to zero",
      ],
      answer: 1,
      explain: "Gates create an additive path for the cell state, sidestepping the vanishing chain.",
    },
  ],
};

export const RNN_FINAL: Question[] = [
  ...RNN_QUIZZES.intro,
  ...RNN_QUIZZES.math,
  ...RNN_QUIZZES.vanishing,
  {
    q: "Bidirectional RNNs are useful when…",
    options: [
      "You're generating text autoregressively",
      "You have the full sequence at inference time and want context from both sides",
      "You want fewer parameters",
      "You're doing causal language modeling",
    ],
    answer: 1,
    explain: "Bi-RNN concatenates a forward and a backward pass; only valid when future tokens are available.",
  },
  {
    q: "Truncated BPTT (backpropagation through time) does what?",
    options: [
      "Trains only the last layer",
      "Backpropagates through a fixed window of timesteps to bound memory and time",
      "Replaces the recurrent weight with identity",
      "Disables gradient updates",
    ],
    answer: 1,
    explain: "TBPTT keeps memory finite for very long sequences while still learning.",
  },
];
