import type { Question } from "@/lib/quiz-data";

export type LSTMHyperparams = {
  vocab: number;
  embed: number;
  hidden: number;
  layers: number;
  bidirectional: boolean;
  dropout: number;
  recurrentDropout: number;
  seqLen: number;
  variant: "lstm" | "gru" | "peephole";
};

export const LSTM_PRESET_TINY: LSTMHyperparams = {
  vocab: 5000, embed: 64, hidden: 64, layers: 1, bidirectional: false,
  dropout: 0, recurrentDropout: 0, seqLen: 32, variant: "lstm",
};
export const LSTM_PRESET_BASE: LSTMHyperparams = {
  vocab: 10000, embed: 128, hidden: 256, layers: 2, bidirectional: false,
  dropout: 0.2, recurrentDropout: 0.1, seqLen: 64, variant: "lstm",
};
export const LSTM_PRESET_BIG: LSTMHyperparams = {
  vocab: 30000, embed: 256, hidden: 1024, layers: 3, bidirectional: true,
  dropout: 0.3, recurrentDropout: 0.2, seqLen: 256, variant: "lstm",
};

export function lstmParamCount(hp: LSTMHyperparams): number {
  // LSTM: 4 gates per layer; GRU: 3; peephole: 4 + 3 small
  const gates = hp.variant === "gru" ? 3 : 4;
  const dirs = hp.bidirectional ? 2 : 1;
  const embed = hp.vocab * hp.embed;
  let rec = 0;
  for (let i = 0; i < hp.layers; i++) {
    const inSize = i === 0 ? hp.embed : hp.hidden * dirs;
    rec += dirs * gates * (inSize * hp.hidden + hp.hidden * hp.hidden + hp.hidden);
  }
  if (hp.variant === "peephole") rec += hp.layers * dirs * 3 * hp.hidden;
  const out = hp.hidden * dirs * hp.vocab;
  return embed + rec + out;
}

export function lstmRelativeSpeed(hp: LSTMHyperparams): number {
  const baseFlops = lstmParamCount(LSTM_PRESET_BASE) * LSTM_PRESET_BASE.seqLen;
  const flops = lstmParamCount(hp) * hp.seqLen;
  return baseFlops / flops;
}

export function lstmQualityScore(hp: LSTMHyperparams): number {
  let s = 35;
  s += Math.min(20, Math.log2(hp.hidden / 32) * 5);
  s += Math.min(15, hp.layers * 4);
  if (hp.bidirectional) s += 8;
  if (hp.dropout >= 0.1 && hp.dropout <= 0.4) s += 6;
  if (hp.recurrentDropout > 0 && hp.recurrentDropout <= 0.3) s += 4;
  if (hp.variant === "lstm") s += 5;
  if (hp.variant === "gru") s += 4;
  if (hp.variant === "peephole") s += 2;
  if (hp.seqLen >= 64) s += 3;
  return Math.max(0, Math.min(100, Math.round(s)));
}

export function lstmValidate(hp: LSTMHyperparams): string[] {
  const w: string[] = [];
  if (hp.dropout > 0.5) w.push("Dropout > 0.5 will severely under-train.");
  if (hp.bidirectional && hp.layers >= 4 && !hp.dropout) {
    w.push("Deep bi-LSTM with no dropout often overfits.");
  }
  if (hp.variant === "gru" && hp.hidden < 64) {
    w.push("GRU with very small hidden size loses the advantage of having one fewer gate to spare.");
  }
  if (hp.recurrentDropout > 0.4) {
    w.push("Recurrent dropout this high tends to break the cell-state highway.");
  }
  return w;
}

export const LSTM_QUIZZES: Record<string, Question[]> = {
  intro: [
    {
      q: "What was the original motivation for the LSTM?",
      options: [
        "Reducing parameter count",
        "Solving the vanishing-gradient problem of vanilla RNNs",
        "Image recognition",
        "Replacing convolutions",
      ],
      answer: 1,
      explain: "Hochreiter & Schmidhuber (1997) introduced LSTM specifically to enable long-range credit assignment.",
    },
    {
      q: "How many gates does a standard LSTM cell have?",
      options: ["1", "2", "3", "4"],
      answer: 3,
      explain: "Input (i), forget (f), output (o), and the candidate (g, sometimes called the 'cell input').",
    },
  ],
  cell: [
    {
      q: "What does the forget gate f_t control?",
      options: [
        "Which inputs to ignore",
        "How much of the previous cell state c_{t-1} to keep",
        "The output magnitude",
        "Which layer the signal goes to",
      ],
      answer: 1,
      explain: "c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t. f_t near 1 keeps the past; near 0 forgets it.",
    },
    {
      q: "Why is the cell state c_t called a 'highway'?",
      options: [
        "It runs the network at high speed",
        "Its update is mostly additive, letting gradients flow back unchanged when gates allow",
        "It has more dimensions than h_t",
        "It is a convolutional layer",
      ],
      answer: 1,
      explain: "The additive c_t = f_t ⊙ c_{t-1} + … sidesteps the multiplicative chain that hurts vanilla RNNs.",
    },
  ],
  compare: [
    {
      q: "Compared to LSTM, GRU has…",
      options: [
        "More gates and more parameters",
        "Fewer gates, fewer parameters, often comparable performance",
        "No gates",
        "Convolutional inputs",
      ],
      answer: 1,
      explain: "GRU merges input + forget into one update gate, drops the explicit cell state. Cheaper, often as good.",
    },
    {
      q: "When is the GRU usually preferred?",
      options: [
        "Very long sequences with subtle dependencies",
        "Smaller datasets / models where parameter efficiency matters",
        "Image classification",
        "Pure regression tasks",
      ],
      answer: 1,
      explain: "GRU's smaller footprint helps on small data; LSTM tends to edge out on large data with very long deps.",
    },
  ],
};

export const LSTM_FINAL: Question[] = [
  ...LSTM_QUIZZES.intro,
  ...LSTM_QUIZZES.cell,
  ...LSTM_QUIZZES.compare,
  {
    q: "Common best practice: initialize the forget gate bias b_f to…",
    options: ["0", "1", "−1", "Random small values"],
    answer: 1,
    explain: "Setting b_f = 1 makes the cell remember by default; the network learns when to forget. Improves training a lot.",
  },
  {
    q: "Why does an LSTM typically outperform a vanilla RNN on language modeling?",
    options: [
      "Attention",
      "Convolutions in the cell",
      "The gated additive cell-state pathway preserves long-range information",
      "It uses ReLU",
    ],
    answer: 2,
    explain: "Gates + additive update = stable gradient flow over many timesteps.",
  },
];
