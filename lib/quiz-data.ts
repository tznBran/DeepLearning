export type Question = {
  q: string;
  options: string[];
  answer: number;
  explain: string;
};

export const QUIZZES: Record<string, Question[]> = {
  intro: [
    {
      q: "What does the Transformer replace in older sequence models?",
      options: ["Embeddings", "Recurrence and convolutions", "The softmax", "GPUs"],
      answer: 1,
      explain: "The paper's core idea: rely entirely on attention, dispensing with recurrence and convolutions.",
    },
    {
      q: "Why are RNNs hard to parallelize across time?",
      options: [
        "They only run on CPUs",
        "Each hidden state depends on the previous one",
        "They use too much memory",
        "They require dropout",
      ],
      answer: 1,
      explain: "Sequential dependence h_t = f(h_{t-1}, x_t) blocks parallelization within one example.",
    },
  ],
  architecture: [
    {
      q: "How many identical layers do the encoder and decoder stacks have in the base Transformer?",
      options: ["4", "6", "8", "12"],
      answer: 1,
      explain: "The paper uses N = 6 layers in both encoder and decoder.",
    },
    {
      q: "Which sub-layer does the decoder have that the encoder doesn't?",
      options: [
        "Position-wise FFN",
        "Self-attention",
        "Encoder-decoder (cross) attention",
        "LayerNorm",
      ],
      answer: 2,
      explain: "Decoder layers insert a cross-attention sub-layer that attends over the encoder output.",
    },
    {
      q: "What surrounds every sub-layer?",
      options: [
        "A dropout-only wrapper",
        "A residual connection followed by LayerNorm",
        "A softmax",
        "A convolution",
      ],
      answer: 1,
      explain: "Output of each sub-layer = LayerNorm(x + Sublayer(x)).",
    },
  ],
  attention: [
    {
      q: "In Scaled Dot-Product Attention, why divide by √d_k?",
      options: [
        "To make it differentiable",
        "Dot products grow with d_k, pushing softmax into tiny-gradient regions",
        "To speed up training",
        "To add regularization",
      ],
      answer: 1,
      explain: "Large dot products saturate the softmax; scaling keeps gradients healthy.",
    },
    {
      q: "What do Q, K, V stand for?",
      options: [
        "Quick, Key, Vector",
        "Query, Key, Value",
        "Quantile, Kernel, Variance",
        "Quadratic, Kilobyte, Voltage",
      ],
      answer: 1,
      explain: "Query looks up Keys; matching pairs weight the Values.",
    },
    {
      q: "Why is the causal mask needed in the decoder's self-attention?",
      options: [
        "To save memory",
        "To prevent positions from attending to future tokens",
        "To balance the heads",
        "To speed up softmax",
      ],
      answer: 1,
      explain: "Auto-regressive generation must not peek at later positions.",
    },
  ],
  multihead: [
    {
      q: "How many heads does the base Transformer use?",
      options: ["1", "4", "8", "16"],
      answer: 2,
      explain: "h = 8 with d_k = d_v = d_model / h = 64.",
    },
    {
      q: "Why use multiple attention heads instead of one big one?",
      options: [
        "Heads attend to different subspaces and positions",
        "It's cheaper",
        "It avoids overfitting by design",
        "Because GPUs require it",
      ],
      answer: 0,
      explain: "Different heads specialize—syntax, coreference, long-range, etc.",
    },
  ],
  posenc: [
    {
      q: "Why do Transformers need positional encodings?",
      options: [
        "Attention is order-invariant, so position must be injected",
        "To make training faster",
        "To reduce parameters",
        "To enable dropout",
      ],
      answer: 0,
      explain: "Without positions, attention treats the sequence as a set.",
    },
    {
      q: "What property of sinusoidal PE did the authors hope to exploit?",
      options: [
        "Orthogonality",
        "Relative positions are linear functions of absolute positions",
        "Sparsity",
        "Binary coding",
      ],
      answer: 1,
      explain: "For any fixed offset k, PE_{pos+k} is a linear function of PE_{pos}.",
    },
  ],
  training: [
    {
      q: "Which learning-rate schedule did the paper use?",
      options: [
        "Constant LR",
        "Cosine decay from the start",
        "Linear warmup then inverse-sqrt decay",
        "Exponential decay",
      ],
      answer: 2,
      explain: "Warmup for 4000 steps, then decrease ∝ 1/√step.",
    },
    {
      q: "Where is dropout applied?",
      options: [
        "Only in the FFN",
        "Sub-layer outputs (before add+norm) and on embedding+PE sums",
        "Only on attention weights",
        "Nowhere",
      ],
      answer: 1,
      explain: "Residual dropout on sub-layer outputs, plus on embedding+PE sums.",
    },
    {
      q: "Label smoothing with ε_ls = 0.1…",
      options: [
        "Improves perplexity",
        "Hurts perplexity but improves accuracy/BLEU",
        "Has no effect",
        "Replaces dropout",
      ],
      answer: 1,
      explain: "Model learns to be less confident; PPL worsens, BLEU improves.",
    },
  ],
};

export const FINAL_TEST: Question[] = [
  ...QUIZZES.intro,
  ...QUIZZES.architecture,
  ...QUIZZES.attention,
  ...QUIZZES.multihead,
  ...QUIZZES.posenc,
  ...QUIZZES.training,
  {
    q: "Per Table 1, the maximum path length of self-attention vs a recurrent layer is:",
    options: ["O(n) vs O(1)", "O(1) vs O(n)", "O(log n) vs O(n)", "O(n²) vs O(n)"],
    answer: 1,
    explain: "Self-attention connects all positions in O(1) sequential steps; recurrent needs O(n).",
  },
  {
    q: "Which is TRUE about the Transformer's embedding weights?",
    options: [
      "Input and output embeddings are always separate",
      "The embedding matrix is shared with the pre-softmax linear layer, and scaled by √d_model",
      "They are frozen",
      "They use one-hot encoding only",
    ],
    answer: 1,
    explain: "Shared weights and a √d_model scaling of the embedding.",
  },
];
