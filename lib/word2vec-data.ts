import type { Question } from "@/lib/quiz-data";

export type W2VHyperparams = {
  vocabSize: number;
  embedDim: number;
  windowSize: number;
  negativeSamples: number;
  algorithm: "skipgram" | "cbow";
  subsample: number;
  minCount: number;
};

export const W2V_PRESET_GOOGLE: W2VHyperparams = {
  vocabSize: 3_000_000, embedDim: 300, windowSize: 5, negativeSamples: 5,
  algorithm: "skipgram", subsample: 1e-5, minCount: 5,
};
export const W2V_PRESET_FAST: W2VHyperparams = {
  vocabSize: 100_000, embedDim: 100, windowSize: 5, negativeSamples: 5,
  algorithm: "cbow", subsample: 1e-3, minCount: 5,
};
export const W2V_PRESET_HUGE: W2VHyperparams = {
  vocabSize: 1_000_000, embedDim: 1024, windowSize: 10, negativeSamples: 15,
  algorithm: "skipgram", subsample: 1e-5, minCount: 5,
};

export function w2vParams(hp: W2VHyperparams): number {
  // Two embedding tables: input and output (negative sampling)
  return 2 * hp.vocabSize * hp.embedDim;
}
export function w2vQualityScore(hp: W2VHyperparams): number {
  let s = 30;
  if (hp.embedDim >= 100 && hp.embedDim <= 600) s += 15;
  if (hp.embedDim < 50) s -= 10;
  if (hp.windowSize >= 3 && hp.windowSize <= 10) s += 10;
  if (hp.negativeSamples >= 3 && hp.negativeSamples <= 20) s += 10;
  if (hp.algorithm === "skipgram") s += 8;
  if (hp.subsample > 0 && hp.subsample <= 1e-3) s += 8;
  if (hp.minCount >= 5) s += 5;
  return Math.max(0, Math.min(100, Math.round(s)));
}
export function w2vValidate(hp: W2VHyperparams): string[] {
  const w: string[] = [];
  if (hp.embedDim < 30) w.push("Embedding dim under 30 loses too much semantic detail.");
  if (hp.windowSize === 1) w.push("Window of 1 captures only adjacent words; broaden it for richer context.");
  if (hp.negativeSamples === 0) w.push("0 negative samples means full softmax — slow for large vocabs. Use 5–20.");
  if (hp.subsample > 1e-2) w.push("Aggressive subsampling drops too many real words.");
  return w;
}

// ---------------- A toy embedding space for the demo ----------------
// 9 latent semantic axes. Each word gets a hand-picked coordinate so that
// classic arithmetic identities (king - man + woman ≈ queen, paris - france + italy ≈ rome) hold.
// Axes: [royal, female, male, country, capital, big, small, animal, leader]
const AXES = ["royal", "female", "male", "country", "capital", "big", "small", "animal", "leader"];

function v(...x: number[]): number[] {
  while (x.length < AXES.length) x.push(0);
  return x;
}

// [royal, female, male, country, capital, big, small, animal, leader]
const RAW: Record<string, number[]> = {
  // Royalty
  king:    v( 1.0, 0.0, 1.0, 0, 0, 0.3, 0,   0,   0.9),
  queen:   v( 1.0, 1.0, 0.0, 0, 0, 0.3, 0,   0,   0.9),
  prince:  v( 0.7, 0.0, 1.0, 0, 0, 0.1, 0.2, 0,   0.5),
  princess:v( 0.7, 1.0, 0.0, 0, 0, 0.1, 0.2, 0,   0.5),
  // People
  man:     v( 0.0, 0.0, 1.0, 0, 0, 0.2, 0,   0,   0.0),
  woman:   v( 0.0, 1.0, 0.0, 0, 0, 0.2, 0,   0,   0.0),
  boy:     v( 0.0, 0.0, 0.9, 0, 0, 0.0, 0.6, 0,   0.0),
  girl:    v( 0.0, 0.9, 0.0, 0, 0, 0.0, 0.6, 0,   0.0),
  president: v( 0.0, 0.0, 0.5, 0, 0, 0.5, 0,   0,   1.0),
  // Geography
  france:  v(0, 0, 0, 1.0, 0,   0.6, 0, 0, 0),
  italy:   v(0, 0, 0, 1.0, 0,   0.5, 0, 0, 0),
  germany: v(0, 0, 0, 1.0, 0,   0.7, 0, 0, 0),
  japan:   v(0, 0, 0, 1.0, 0,   0.6, 0, 0, 0),
  paris:   v(0, 0, 0, 0,   1.0, 0.4, 0, 0, 0),
  rome:    v(0, 0, 0, 0,   1.0, 0.3, 0, 0, 0),
  berlin:  v(0, 0, 0, 0,   1.0, 0.5, 0, 0, 0),
  tokyo:   v(0, 0, 0, 0,   1.0, 0.6, 0, 0, 0),
  // Animals
  dog:     v(0, 0, 0, 0, 0, 0.2, 0.3, 1.0, 0),
  puppy:   v(0, 0, 0, 0, 0, 0.0, 0.9, 1.0, 0),
  cat:     v(0, 0, 0, 0, 0, 0.1, 0.4, 1.0, 0),
  kitten:  v(0, 0, 0, 0, 0, 0.0, 0.95, 1.0, 0),
  lion:    v(0, 0, 0, 0, 0, 0.7, 0.0, 1.0, 0.4),
  cub:     v(0, 0, 0, 0, 0, 0.1, 0.85, 1.0, 0.0),
  // Sizes
  big:     v(0, 0, 0, 0, 0, 1.0, 0,   0, 0),
  small:   v(0, 0, 0, 0, 0, 0,   1.0, 0, 0),
};

export const W2V_VOCAB = Object.keys(RAW);

// Country-capital pairs for hints
export const COUNTRY_CAPITALS: [string, string][] = [
  ["france", "paris"],
  ["italy", "rome"],
  ["germany", "berlin"],
  ["japan", "tokyo"],
];

// Add a small consistent perturbation per word so vectors aren't perfectly axis-aligned
function tinyNoise(seed: number, n: number): number[] {
  const out: number[] = [];
  let s = seed;
  for (let i = 0; i < n; i++) {
    s = (s * 1664525 + 1013904223) >>> 0;
    out.push(((s / 2 ** 32) - 0.5) * 0.05);
  }
  return out;
}

export const W2V_VECS: Record<string, number[]> = {};
for (let i = 0; i < W2V_VOCAB.length; i++) {
  const w = W2V_VOCAB[i];
  const noise = tinyNoise(i + 17, AXES.length);
  W2V_VECS[w] = RAW[w].map((x, j) => x + noise[j]);
}

export function dot(a: number[], b: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}
export function norm(a: number[]): number { return Math.sqrt(dot(a, a)); }
export function cosine(a: number[], b: number[]): number {
  return dot(a, b) / Math.max(1e-9, norm(a) * norm(b));
}
export function add(a: number[], b: number[]): number[] { return a.map((v, i) => v + b[i]); }
export function sub(a: number[], b: number[]): number[] { return a.map((v, i) => v - b[i]); }

export function nearestNeighbors(
  q: number[],
  topK: number,
  excludeWords: Set<string> = new Set()
): { word: string; sim: number }[] {
  const arr = Object.keys(W2V_VECS)
    .filter((w) => !excludeWords.has(w))
    .map((w) => ({ word: w, sim: cosine(q, W2V_VECS[w]) }));
  arr.sort((a, b) => b.sim - a.sim);
  return arr.slice(0, topK);
}

// ---------------- Quiz ----------------
export const W2V_QUIZZES: Record<string, Question[]> = {
  intro: [
    {
      q: "What does Word2Vec produce?",
      options: [
        "A 1-hot encoding",
        "A dense vector for every word, where similar words are nearby in vector space",
        "A grammar tree",
        "A list of word counts",
      ],
      answer: 1,
      explain: "Mikolov et al. (2013). Words become points in ℝ^d (typically 100–600).",
    },
    {
      q: "The distributional hypothesis says…",
      options: [
        "Words are random",
        "Words appearing in similar contexts tend to have similar meanings",
        "Words have hidden grammar",
        "All words are equal",
      ],
      answer: 1,
      explain: "Harris (1954). The whole basis of distributional semantics — and modern embeddings.",
    },
  ],
  algos: [
    {
      q: "Skip-gram trains the model to…",
      options: [
        "Predict the next sentence",
        "Predict each surrounding context word given the center word",
        "Classify documents",
        "Reconstruct the input",
      ],
      answer: 1,
      explain: "Center → context. CBOW does the reverse: context → center.",
    },
    {
      q: "Why use negative sampling?",
      options: [
        "Add randomness",
        "Avoid the O(V) softmax over the whole vocabulary by training on a few negative pairs per positive pair",
        "Improve generalization",
        "Reduce dimensions",
      ],
      answer: 1,
      explain: "Replace softmax with binary logistic on (positive, k random negatives) — drops cost from O(V) to O(k).",
    },
  ],
  arith: [
    {
      q: "Why does king − man + woman ≈ queen work?",
      options: [
        "Coincidence",
        "Word2Vec embeddings encode semantic dimensions roughly linearly — gender is one such direction, so subtracting and adding shifts along it",
        "It's hard-coded",
        "It's a hash",
      ],
      answer: 1,
      explain: "Linear analogies emerge surprisingly cleanly from local context-prediction objectives.",
    },
    {
      q: "Which is NOT a typical limitation of Word2Vec?",
      options: [
        "One static vector per word — no sense disambiguation",
        "No subword info — out-of-vocabulary words are unknown (fastText fixed this)",
        "Trained per-task and can't transfer (false — embeddings transfer well)",
        "Doesn't model syntax structurally",
      ],
      answer: 2,
      explain: "Word2Vec embeddings transfer remarkably well — they're the original 'foundation model' for NLP.",
    },
  ],
};

export const W2V_FINAL: Question[] = [
  ...W2V_QUIZZES.intro,
  ...W2V_QUIZZES.algos,
  ...W2V_QUIZZES.arith,
  {
    q: "GloVe (Pennington et al., 2014) differs from Word2Vec by…",
    options: [
      "Using Transformers",
      "Factorizing a global word-word co-occurrence matrix instead of training on local context windows",
      "Using RNNs",
      "Being a classifier",
    ],
    answer: 1,
    explain: "GloVe uses global counts (matrix factorization view); Word2Vec uses local windows. Both produce comparable embeddings.",
  },
  {
    q: "Modern contextual embeddings (BERT, GPT) replace Word2Vec by…",
    options: [
      "Doing the same thing faster",
      "Producing a different vector per occurrence — embeddings depend on the surrounding context, solving polysemy",
      "Being smaller",
      "Removing embeddings entirely",
    ],
    answer: 1,
    explain: "Word2Vec gives ONE vector for 'bank' regardless of meaning. BERT gives 'river bank' vs 'savings bank' different vectors.",
  },
];
