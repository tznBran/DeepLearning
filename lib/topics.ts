export type TopicCategory =
  | "foundations"
  | "sequence"
  | "vision"
  | "graphs"
  | "transformers"
  | "generative"
  | "adaptation";

export type TopicStatus = "available" | "soon";

export type Topic = {
  slug: string;
  title: string;
  shortTitle: string;
  tagline: string;
  category: TopicCategory;
  difficulty: 1 | 2 | 3;
  readMinutes: number;
  prerequisites: string[];
  status: TopicStatus;
  accent: string; // tailwind color class fragment, e.g. "accent" or "accent2"
  emoji: string;
  year: number;
};

export const CATEGORIES: Record<TopicCategory, { label: string; description: string; color: string }> = {
  foundations: { label: "Foundations", description: "Building blocks every model uses.", color: "from-sky-400/30 to-sky-400/5" },
  sequence: { label: "Sequence models", description: "Architectures for ordered data.", color: "from-violet-400/30 to-violet-400/5" },
  vision: { label: "Vision", description: "Models that see images.", color: "from-emerald-400/30 to-emerald-400/5" },
  graphs: { label: "Graphs", description: "Models for relational data.", color: "from-amber-400/30 to-amber-400/5" },
  transformers: { label: "Transformers", description: "Attention-based architectures.", color: "from-pink-400/30 to-pink-400/5" },
  generative: { label: "Generative", description: "Models that synthesize data.", color: "from-rose-400/30 to-rose-400/5" },
  adaptation: { label: "Adaptation & training", description: "Make big models do new things.", color: "from-cyan-400/30 to-cyan-400/5" },
};

export const TOPICS: Topic[] = [
  // ---------------- Foundations ----------------
  {
    slug: "mlp",
    title: "MLP & Backpropagation",
    shortTitle: "MLP",
    tagline: "Neurons, layers, gradients. The foundation under everything else.",
    category: "foundations",
    difficulty: 1,
    readMinutes: 25,
    prerequisites: [],
    status: "available",
    accent: "sky",
    emoji: "🧠",
    year: 1986,
  },
  {
    slug: "word2vec",
    title: "Word2Vec & Embeddings",
    shortTitle: "Word2Vec",
    tagline: "Words as vectors that capture meaning by who they hang out with.",
    category: "foundations",
    difficulty: 1,
    readMinutes: 20,
    prerequisites: ["mlp"],
    status: "available",
    accent: "sky",
    emoji: "📐",
    year: 2013,
  },
  {
    slug: "autoencoder",
    title: "Autoencoder",
    shortTitle: "Autoencoder",
    tagline: "Compress to a bottleneck, reconstruct the input. The first generative idea.",
    category: "foundations",
    difficulty: 1,
    readMinutes: 25,
    prerequisites: ["mlp"],
    status: "available",
    accent: "sky",
    emoji: "🪞",
    year: 1991,
  },

  // ---------------- Sequence ----------------
  {
    slug: "rnn",
    title: "Recurrent Neural Networks",
    shortTitle: "RNN",
    tagline: "Process sequences one step at a time, with memory in the hidden state.",
    category: "sequence",
    difficulty: 2,
    readMinutes: 30,
    prerequisites: ["mlp"],
    status: "available",
    accent: "violet",
    emoji: "🔁",
    year: 1986,
  },
  {
    slug: "lstm",
    title: "LSTM & GRU",
    shortTitle: "LSTM",
    tagline: "Gated recurrence: a memory cell that learns what to keep and what to forget.",
    category: "sequence",
    difficulty: 2,
    readMinutes: 35,
    prerequisites: ["rnn"],
    status: "available",
    accent: "violet",
    emoji: "🚪",
    year: 1997,
  },

  // ---------------- Vision ----------------
  {
    slug: "cnn",
    title: "Convolutional Neural Networks",
    shortTitle: "CNN",
    tagline: "Sliding filters that learn to detect edges, textures, and objects.",
    category: "vision",
    difficulty: 2,
    readMinutes: 35,
    prerequisites: ["mlp"],
    status: "available",
    accent: "emerald",
    emoji: "🖼️",
    year: 1989,
  },
  {
    slug: "resnet",
    title: "ResNet",
    shortTitle: "ResNet",
    tagline: "Skip connections that let you train networks 100+ layers deep.",
    category: "vision",
    difficulty: 2,
    readMinutes: 30,
    prerequisites: ["cnn"],
    status: "available",
    accent: "emerald",
    emoji: "🪜",
    year: 2015,
  },
  {
    slug: "vit",
    title: "Vision Transformer",
    shortTitle: "ViT",
    tagline: "What if you cut an image into patches and treated them like words?",
    category: "vision",
    difficulty: 2,
    readMinutes: 30,
    prerequisites: ["cnn", "transformer"],
    status: "available",
    accent: "emerald",
    emoji: "🧩",
    year: 2020,
  },
  {
    slug: "swin",
    title: "Swin Transformer",
    shortTitle: "Swin",
    tagline: "Hierarchical attention with shifted local windows for dense vision tasks.",
    category: "vision",
    difficulty: 3,
    readMinutes: 30,
    prerequisites: ["vit"],
    status: "available",
    accent: "emerald",
    emoji: "🪟",
    year: 2021,
  },

  // ---------------- Graphs ----------------
  {
    slug: "gnn",
    title: "Graph Neural Networks",
    shortTitle: "GNN",
    tagline: "Message passing across nodes and edges — the model for molecules, social nets, and code.",
    category: "graphs",
    difficulty: 3,
    readMinutes: 35,
    prerequisites: ["mlp"],
    status: "available",
    accent: "amber",
    emoji: "🕸️",
    year: 2009,
  },

  // ---------------- Transformers family ----------------
  {
    slug: "transformer",
    title: "Transformer",
    shortTitle: "Transformer",
    tagline: "Attention is all you need. The architecture that changed AI.",
    category: "transformers",
    difficulty: 2,
    readMinutes: 50,
    prerequisites: ["mlp"],
    status: "available",
    accent: "pink",
    emoji: "✨",
    year: 2017,
  },
  {
    slug: "bert",
    title: "BERT",
    shortTitle: "BERT",
    tagline: "Encoder-only Transformer pre-trained with masked language modeling.",
    category: "transformers",
    difficulty: 2,
    readMinutes: 30,
    prerequisites: ["transformer"],
    status: "available",
    accent: "pink",
    emoji: "📚",
    year: 2018,
  },
  {
    slug: "gpt",
    title: "GPT",
    shortTitle: "GPT",
    tagline: "Decoder-only Transformer trained to predict the next token. The recipe behind ChatGPT.",
    category: "transformers",
    difficulty: 2,
    readMinutes: 30,
    prerequisites: ["transformer"],
    status: "available",
    accent: "pink",
    emoji: "💬",
    year: 2018,
  },
  {
    slug: "moe",
    title: "Mixture of Experts",
    shortTitle: "MoE",
    tagline: "Sparse Transformers: route each token to just a few of many specialist FFNs.",
    category: "transformers",
    difficulty: 3,
    readMinutes: 25,
    prerequisites: ["transformer"],
    status: "available",
    accent: "pink",
    emoji: "🧙",
    year: 2017,
  },
  {
    slug: "attention-variants",
    title: "Attention Variants",
    shortTitle: "Flash & Sparse",
    tagline: "FlashAttention, Sparse, Linear, Multi-query — making attention cheaper.",
    category: "transformers",
    difficulty: 3,
    readMinutes: 25,
    prerequisites: ["transformer"],
    status: "available",
    accent: "pink",
    emoji: "⚡",
    year: 2022,
  },

  // ---------------- Generative ----------------
  {
    slug: "gan",
    title: "Generative Adversarial Networks",
    shortTitle: "GAN",
    tagline: "A generator and a discriminator playing a minimax game.",
    category: "generative",
    difficulty: 2,
    readMinutes: 30,
    prerequisites: ["cnn"],
    status: "available",
    accent: "rose",
    emoji: "🎭",
    year: 2014,
  },
  {
    slug: "vae",
    title: "Variational Autoencoder",
    shortTitle: "VAE",
    tagline: "Probabilistic autoencoder with a smooth, sampleable latent space.",
    category: "generative",
    difficulty: 3,
    readMinutes: 30,
    prerequisites: ["autoencoder"],
    status: "available",
    accent: "rose",
    emoji: "🌫️",
    year: 2013,
  },
  {
    slug: "diffusion",
    title: "Diffusion Models",
    shortTitle: "Diffusion",
    tagline: "Add noise, then learn to remove it. The engine behind Stable Diffusion.",
    category: "generative",
    difficulty: 3,
    readMinutes: 35,
    prerequisites: ["cnn"],
    status: "available",
    accent: "rose",
    emoji: "🌪️",
    year: 2020,
  },

  // ---------------- Adaptation ----------------
  {
    slug: "lora",
    title: "LoRA & QLoRA",
    shortTitle: "LoRA",
    tagline: "Fine-tune giant models by training tiny low-rank adapters — and quantize to fit on a laptop.",
    category: "adaptation",
    difficulty: 2,
    readMinutes: 25,
    prerequisites: ["transformer"],
    status: "available",
    accent: "cyan",
    emoji: "🪡",
    year: 2021,
  },
  {
    slug: "rlhf",
    title: "RLHF & DPO",
    shortTitle: "RLHF",
    tagline: "Aligning LLMs with human preferences via reward models and policy optimization.",
    category: "adaptation",
    difficulty: 3,
    readMinutes: 30,
    prerequisites: ["transformer"],
    status: "available",
    accent: "cyan",
    emoji: "🎯",
    year: 2022,
  },
];

export function topicBySlug(slug: string): Topic | undefined {
  return TOPICS.find((t) => t.slug === slug);
}

export const LEARNING_PATHS: { id: string; title: string; description: string; topics: string[] }[] = [
  {
    id: "nlp",
    title: "NLP foundations → modern LLMs",
    description: "From word embeddings up to ChatGPT-style models.",
    topics: ["word2vec", "rnn", "lstm", "transformer", "bert", "gpt", "lora", "rlhf"],
  },
  {
    id: "vision",
    title: "Computer vision",
    description: "From hand-coded filters to vision transformers.",
    topics: ["mlp", "cnn", "resnet", "vit", "swin"],
  },
  {
    id: "generative",
    title: "Generative modeling",
    description: "How models create images, audio, and text.",
    topics: ["autoencoder", "vae", "gan", "diffusion"],
  },
  {
    id: "scaling",
    title: "Scaling Transformers",
    description: "Tricks to make big models bigger, faster, cheaper.",
    topics: ["transformer", "attention-variants", "moe", "lora", "rlhf"],
  },
];
