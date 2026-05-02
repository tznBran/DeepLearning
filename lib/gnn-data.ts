import type { Question } from "@/lib/quiz-data";

export type GNNHyperparams = {
  variant: "gcn" | "gat" | "graphsage" | "gin";
  nodeFeatDim: number;
  hidden: number;
  layers: number;
  heads: number; // GAT only
  dropout: number;
  aggregation: "mean" | "sum" | "max";
  numNodes: number;
  numEdges: number;
};

export const GNN_PRESET_SMALL: GNNHyperparams = {
  variant: "gcn", nodeFeatDim: 128, hidden: 64, layers: 2, heads: 1, dropout: 0.3,
  aggregation: "mean", numNodes: 2700, numEdges: 5400,
};
export const GNN_PRESET_MEDIUM: GNNHyperparams = {
  variant: "gat", nodeFeatDim: 128, hidden: 128, layers: 3, heads: 8, dropout: 0.4,
  aggregation: "sum", numNodes: 20000, numEdges: 80000,
};
export const GNN_PRESET_LARGE: GNNHyperparams = {
  variant: "graphsage", nodeFeatDim: 256, hidden: 256, layers: 3, heads: 1, dropout: 0.3,
  aggregation: "mean", numNodes: 2e6, numEdges: 20e6,
};

export function gnnParamCount(hp: GNNHyperparams): number {
  // Per layer: roughly (in * hidden + hidden) weights; GAT adds attention params per head
  let total = 0;
  let inDim = hp.nodeFeatDim;
  for (let l = 0; l < hp.layers; l++) {
    const outDim = l === hp.layers - 1 ? hp.hidden : hp.hidden;
    total += inDim * outDim + outDim;
    if (hp.variant === "gat") total += 2 * outDim * hp.heads + hp.heads;
    if (hp.variant === "gin") total += outDim * outDim + outDim; // extra MLP
    inDim = outDim;
  }
  return total;
}
export function gnnMessagesPerStep(hp: GNNHyperparams): number {
  return hp.numEdges * 2; // undirected
}
export function gnnReceptiveField(hp: GNNHyperparams): number {
  // In a k-layer GNN, each node sees its k-hop neighborhood
  return hp.layers;
}
export function gnnQualityScore(hp: GNNHyperparams): number {
  let s = 30;
  s += Math.min(20, hp.layers * 5);
  s += Math.min(20, Math.log2(hp.hidden / 32) * 5);
  if (hp.layers >= 2 && hp.layers <= 4) s += 8;
  if (hp.layers >= 6) s -= 10; // over-smoothing
  if (hp.dropout >= 0.2 && hp.dropout <= 0.5) s += 5;
  if (hp.variant === "gat" && hp.heads >= 4) s += 5;
  if (hp.variant === "gin") s += 3;
  return Math.max(0, Math.min(100, Math.round(s)));
}
export function gnnValidate(hp: GNNHyperparams): string[] {
  const w: string[] = [];
  if (hp.layers >= 6) w.push("Stacking ≥ 6 GNN layers causes over-smoothing — all node embeddings converge to similar values.");
  if (hp.variant === "gat" && hp.hidden % hp.heads !== 0) w.push("GAT: per-head dim = hidden / heads must be an integer.");
  if (hp.numEdges > 100 * hp.numNodes) w.push("Very dense graph — consider sampling (GraphSAGE) to keep mini-batches tractable.");
  return w;
}

export const GNN_QUIZZES: Record<string, Question[]> = {
  intro: [
    {
      q: "What kind of data are GNNs built for?",
      options: [
        "Images and video",
        "Graph-structured data: nodes with features and arbitrary connections (edges)",
        "Audio waveforms only",
        "Text sequences",
      ],
      answer: 1,
      explain: "Molecules, social networks, 3D meshes, code ASTs, transportation networks — all graphs.",
    },
    {
      q: "The core operation in a GNN is…",
      options: [
        "Convolution over pixels",
        "Message passing: each node aggregates features from its neighbors, then updates",
        "Sequential RNN steps",
        "Self-attention over the whole graph",
      ],
      answer: 1,
      explain: "Message passing is the umbrella framework: aggregate from neighbors, transform, update.",
    },
  ],
  passing: [
    {
      q: "After k layers, a node in a GNN has information from…",
      options: [
        "Only itself",
        "Its direct neighbors",
        "Its k-hop neighborhood",
        "The entire graph regardless of k",
      ],
      answer: 2,
      explain: "Each layer extends the receptive field by one hop. Layer 3 → 3-hop neighborhood.",
    },
    {
      q: "GCN (Kipf & Welling, 2016) uses what aggregation?",
      options: [
        "Max over neighbor features",
        "Symmetric normalization: D^(−1/2) A D^(−1/2)",
        "Concatenation",
        "Learned attention",
      ],
      answer: 1,
      explain: "GCN averages neighbor features with a symmetric normalization to prevent exploding features on high-degree nodes.",
    },
  ],
  variants: [
    {
      q: "GAT's key idea is…",
      options: [
        "Use graph Laplacian eigenvectors",
        "Compute a learned attention weight between each pair of neighbors instead of fixed uniform weights",
        "Remove self-loops",
        "Use max pooling",
      ],
      answer: 1,
      explain: "GAT (Velickovic et al., 2017) learns to weigh neighbors by relevance, like attention in Transformers.",
    },
    {
      q: "Over-smoothing in deep GNNs means…",
      options: [
        "Loss goes to zero",
        "Node embeddings become nearly indistinguishable after many message-passing rounds",
        "Gradients vanish",
        "The graph becomes disconnected",
      ],
      answer: 1,
      explain: "Repeatedly averaging neighbors converges node features to the same value. It's why most GNNs are shallow (2–4 layers).",
    },
  ],
};

export const GNN_FINAL: Question[] = [
  ...GNN_QUIZZES.intro,
  ...GNN_QUIZZES.passing,
  ...GNN_QUIZZES.variants,
  {
    q: "Which task is node-level vs. graph-level?",
    options: [
      "Predicting a molecule's toxicity — graph-level",
      "Predicting a user's category in a social network — node-level",
      "Both of the above",
      "Neither",
    ],
    answer: 2,
    explain: "Node-level tasks have per-node labels; graph-level tasks pool all node features into one prediction.",
  },
  {
    q: "GraphSAGE (Hamilton et al., 2017) scales to huge graphs by…",
    options: [
      "Using attention",
      "Sampling a fixed number of neighbors per node per layer, enabling mini-batching",
      "Using all neighbors always",
      "Removing message passing",
    ],
    answer: 1,
    explain: "Neighbor sampling turns full-graph training into mini-batch SGD that scales to billions of nodes.",
  },
];
