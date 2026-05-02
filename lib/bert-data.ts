import type { Question } from "@/lib/quiz-data";

export type BERTHyperparams = {
  layers: number;
  hidden: number;
  heads: number;
  intermediate: number;
  vocab: number;
  maxSeq: number;
  pretrainTokens: number; // billions
  dropout: number;
};

export const BERT_PRESET_TINY: BERTHyperparams = {
  layers: 4, hidden: 256, heads: 4, intermediate: 1024, vocab: 30522, maxSeq: 128,
  pretrainTokens: 3.3, dropout: 0.1,
};
export const BERT_PRESET_BASE: BERTHyperparams = {
  layers: 12, hidden: 768, heads: 12, intermediate: 3072, vocab: 30522, maxSeq: 512,
  pretrainTokens: 3.3, dropout: 0.1,
};
export const BERT_PRESET_LARGE: BERTHyperparams = {
  layers: 24, hidden: 1024, heads: 16, intermediate: 4096, vocab: 30522, maxSeq: 512,
  pretrainTokens: 3.3, dropout: 0.1,
};

export function bertParamCount(hp: BERTHyperparams): number {
  // Embeddings: token + position + segment
  const emb = hp.vocab * hp.hidden + hp.maxSeq * hp.hidden + 2 * hp.hidden;
  // Per-layer: attention 4·d², FFN 2·d·dff, layernorms ~4·d
  const perLayer = 4 * hp.hidden * hp.hidden + 2 * hp.hidden * hp.intermediate + 4 * hp.hidden;
  return emb + hp.layers * perLayer;
}

export function bertFLOPs(hp: BERTHyperparams): number {
  // Forward FLOPs per token: 2 · params (rough estimate for a Transformer encoder)
  return 2 * bertParamCount(hp);
}

export function bertQualityScore(hp: BERTHyperparams): number {
  let s = 30;
  s += Math.min(20, hp.layers * 1.2);
  s += Math.min(20, Math.log2(hp.hidden / 128) * 6);
  s += Math.min(10, Math.log2(hp.pretrainTokens / 0.5) * 4);
  if (hp.heads > 0 && hp.hidden % hp.heads === 0) s += 5;
  if (hp.intermediate >= 4 * hp.hidden) s += 5;
  if (hp.dropout >= 0.05 && hp.dropout <= 0.2) s += 5;
  return Math.max(0, Math.min(100, Math.round(s)));
}

export function bertValidate(hp: BERTHyperparams): string[] {
  const w: string[] = [];
  if (hp.hidden % hp.heads !== 0) w.push(`hidden (${hp.hidden}) must be divisible by heads (${hp.heads}).`);
  if (hp.intermediate < 2 * hp.hidden) w.push("FFN intermediate < 2× hidden is unusually small.");
  if (hp.maxSeq < 64) w.push("maxSeq < 64 cripples long-document tasks.");
  if (hp.pretrainTokens < 1) w.push("Less than 1B pre-training tokens usually under-trains BERT.");
  return w;
}

export const BERT_QUIZZES: Record<string, Question[]> = {
  intro: [
    {
      q: "BERT stands for…",
      options: [
        "Big Embedding Recurrent Transformer",
        "Bidirectional Encoder Representations from Transformers",
        "Batch-trained Embedded Recurrent Topology",
        "Beam-search Encoder for Reliable Tokens",
      ],
      answer: 1,
      explain: "BERT (Devlin et al., 2018) is a Transformer encoder pre-trained on unlabeled text.",
    },
    {
      q: "What part of the original Transformer does BERT use?",
      options: ["Decoder only", "Encoder only", "Both", "Neither — it's an LSTM"],
      answer: 1,
      explain: "BERT keeps the encoder, drops the decoder, and reads left and right context simultaneously.",
    },
  ],
  pretrain: [
    {
      q: "What is Masked Language Modeling (MLM)?",
      options: [
        "Predicting the next token autoregressively",
        "Hide ~15% of input tokens with [MASK] and train to predict them from context",
        "Translating mask tokens",
        "Predicting embeddings without labels",
      ],
      answer: 1,
      explain: "MLM lets the encoder use bidirectional context, unlike causal LM.",
    },
    {
      q: "What is the Next Sentence Prediction (NSP) objective?",
      options: [
        "Predict next character",
        "Given pair (A, B), predict whether B actually follows A in the corpus",
        "Predict the language",
        "Predict missing punctuation",
      ],
      answer: 1,
      explain: "NSP trains a binary classifier on the [CLS] token. Later studies (RoBERTa) found NSP largely unnecessary.",
    },
  ],
  finetune: [
    {
      q: "How does BERT do classification?",
      options: [
        "Use the average of all token embeddings",
        "Add a small head on the [CLS] token's final-layer hidden state",
        "Train a separate model",
        "Sum the loss across tokens",
      ],
      answer: 1,
      explain: "[CLS] is prepended to every input; its final hidden state is the input to a tiny task-specific MLP.",
    },
    {
      q: "BERT-base has roughly how many parameters?",
      options: ["1M", "10M", "110M", "1B"],
      answer: 2,
      explain: "12 layers × ~7M each + embeddings ≈ 110M. BERT-large ~340M.",
    },
  ],
};

export const BERT_FINAL: Question[] = [
  ...BERT_QUIZZES.intro,
  ...BERT_QUIZZES.pretrain,
  ...BERT_QUIZZES.finetune,
  {
    q: "Why does BERT use WordPiece tokenization?",
    options: [
      "It's faster than characters",
      "Subword units handle morphology and rare words gracefully without an open vocabulary",
      "Random",
      "To save GPU memory",
    ],
    answer: 1,
    explain: "WordPiece (and BPE) split rare words into reusable pieces; common words stay whole.",
  },
  {
    q: "RoBERTa improved on BERT primarily by…",
    options: [
      "Adding NSP",
      "Removing NSP, training longer, on more data, with bigger batches and dynamic masking",
      "Using LSTMs",
      "Switching to encoder-decoder",
    ],
    answer: 1,
    explain: "RoBERTa (Liu et al., 2019) is mostly better hyperparameters and more compute.",
  },
];
