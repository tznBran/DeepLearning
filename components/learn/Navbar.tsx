"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { DepthToggle } from "./DepthToggle";
import { Sparkles, ArrowLeft } from "lucide-react";
import { topicBySlug } from "@/lib/topics";

// Per-topic in-page section anchors. Topics not listed get no in-page nav.
const TOPIC_SECTIONS: Record<string, [string, string][]> = {
  transformer: [
    ["intro", "Intro"],
    ["architecture", "Architecture"],
    ["attention", "Attention"],
    ["assemble", "Assemble"],
    ["sandbox", "Sandbox"],
    ["live-demo", "Live demo"],
    ["final", "Final Test"],
    ["challenge", "Challenge"],
  ],
  rnn: [
    ["intro", "Intro"],
    ["unroll", "Unroll"],
    ["math", "Math"],
    ["vanishing", "Gradients"],
    ["sandbox", "Sandbox"],
    ["assemble", "Assemble"],
    ["final", "Final Test"],
  ],
  lstm: [
    ["intro", "Intro"],
    ["cell", "Gates"],
    ["compare", "vs RNN"],
    ["gru", "GRU"],
    ["sandbox", "Sandbox"],
    ["final", "Final Test"],
  ],
  cnn: [
    ["intro", "Intro"],
    ["convolution", "Convolution"],
    ["stride", "Stride/Pad"],
    ["pooling", "Pooling"],
    ["assemble", "Assemble"],
    ["sandbox", "Sandbox"],
    ["final", "Final Test"],
  ],
  bert: [
    ["intro", "Intro"],
    ["pretrain", "Pre-train"],
    ["mlm-demo", "MLM"],
    ["finetune", "Fine-tune"],
    ["sandbox", "Sandbox"],
    ["final", "Final Test"],
  ],
  resnet: [
    ["intro", "Intro"],
    ["vanishing", "Vanishing"],
    ["residual", "Residual block"],
    ["assemble", "Assemble"],
    ["live-demo", "Live demo"],
    ["sandbox", "Sandbox"],
    ["final", "Final Test"],
  ],
  gpt: [
    ["intro", "Intro"],
    ["causal", "Causal mask"],
    ["live-demo", "Live demo"],
    ["sampling", "Sampling"],
    ["scaling", "Scaling"],
    ["sandbox", "Sandbox"],
    ["final", "Final Test"],
  ],
  vit: [
    ["intro", "Intro"],
    ["patches", "Patches"],
    ["architecture", "Architecture"],
    ["live-demo", "Live demo"],
    ["assemble", "Assemble"],
    ["sandbox", "Sandbox"],
    ["final", "Final Test"],
  ],
  gnn: [
    ["intro", "Intro"],
    ["message", "Message passing"],
    ["math", "Math"],
    ["tasks", "Tasks"],
    ["sandbox", "Sandbox"],
    ["final", "Final Test"],
  ],
  swin: [
    ["intro", "Intro"],
    ["windows", "Windows"],
    ["hierarchy", "Hierarchy"],
    ["compare", "vs ViT"],
    ["sandbox", "Sandbox"],
    ["final", "Final Test"],
  ],
  lora: [
    ["intro", "Intro"],
    ["decomp", "Decomposition"],
    ["qlora", "QLoRA"],
    ["assemble", "Assemble"],
    ["merge", "Merging"],
    ["sandbox", "Sandbox"],
    ["final", "Final Test"],
  ],
  gan: [
    ["intro", "Intro"],
    ["setup", "Setup"],
    ["training", "Training"],
    ["stability", "Stability"],
    ["variants", "Variants"],
    ["sandbox", "Sandbox"],
    ["final", "Final Test"],
  ],
  vae: [
    ["intro", "Intro"],
    ["compare", "vs AE"],
    ["reparam", "Reparameterize"],
    ["elbo", "ELBO"],
    ["assemble", "Assemble"],
    ["variants", "Variants"],
    ["sandbox", "Sandbox"],
    ["final", "Final Test"],
  ],
  diffusion: [
    ["intro", "Intro"],
    ["process", "Noising"],
    ["training", "Training"],
    ["sampling", "Sampling"],
    ["architecture", "U-Net"],
    ["assemble", "Assemble"],
    ["sandbox", "Sandbox"],
    ["final", "Final Test"],
  ],
  moe: [
    ["intro", "Intro"],
    ["setup", "Setup"],
    ["routing", "Routing"],
    ["losses", "Aux loss"],
    ["variants", "Variants"],
    ["assemble", "Assemble"],
    ["sandbox", "Sandbox"],
    ["final", "Final Test"],
  ],
  "attention-variants": [
    ["intro", "Intro"],
    ["why", "Why"],
    ["patterns", "Patterns"],
    ["kvshare", "GQA / MQA"],
    ["flash", "Flash"],
    ["linear", "Linear"],
    ["sandbox", "Sandbox"],
    ["final", "Final Test"],
  ],
  mlp: [
    ["intro", "Intro"],
    ["neuron", "Neuron"],
    ["layers", "Layers"],
    ["backprop", "Backprop"],
    ["training", "Training"],
    ["assemble", "Assemble"],
    ["sandbox", "Sandbox"],
    ["final", "Final Test"],
  ],
  word2vec: [
    ["intro", "Intro"],
    ["distributional", "Distributional"],
    ["algos", "Skip-gram / CBOW"],
    ["analogy", "Analogy"],
    ["family", "Family"],
    ["sandbox", "Sandbox"],
    ["final", "Final Test"],
  ],
  autoencoder: [
    ["intro", "Intro"],
    ["setup", "Setup"],
    ["bottleneck", "Bottleneck"],
    ["variants", "Variants"],
    ["uses", "Uses"],
    ["assemble", "Assemble"],
    ["sandbox", "Sandbox"],
    ["final", "Final Test"],
  ],
  rlhf: [
    ["intro", "Intro"],
    ["why", "Why"],
    ["pipeline", "Pipeline"],
    ["reward", "Reward model"],
    ["ppo", "PPO"],
    ["dpo", "DPO"],
    ["beyond", "Beyond"],
    ["assemble", "Assemble"],
    ["sandbox", "Sandbox"],
    ["final", "Final Test"],
  ],
};

export function Navbar() {
  const pathname = usePathname() ?? "/";
  const isLanding = pathname === "/";
  const slugMatch = pathname.match(/^\/learn\/([^/]+)/);
  const slug = slugMatch?.[1];
  const topic = slug ? topicBySlug(slug) : undefined;
  const sections = slug ? TOPIC_SECTIONS[slug] ?? [] : [];

  return (
    <header className="fixed top-0 inset-x-0 z-50 backdrop-blur bg-bg/70 border-b border-white/5">
      <div className="mx-auto max-w-[1200px] px-4 md:px-6 h-16 flex items-center gap-4">
        {!isLanding ? (
          <Link href="/" className="flex items-center gap-2 font-semibold text-sm text-muted hover:text-ink">
            <ArrowLeft className="h-4 w-4" />
            <span className="hidden sm:inline">All topics</span>
          </Link>
        ) : (
          <Link href="/" className="flex items-center gap-2 font-semibold">
            <span className="inline-flex h-8 w-8 items-center justify-center rounded-lg bg-accent/20 border border-accent/40">
              <Sparkles className="h-4 w-4 text-accent" />
            </span>
            <span className="hidden sm:inline">Deep Learning, Explained</span>
          </Link>
        )}
        {topic && (
          <span className="hidden md:inline text-sm font-medium truncate">{topic.title}</span>
        )}
        <nav className="ml-auto hidden md:flex items-center gap-1 text-sm text-muted">
          {sections.map(([id, label]) => (
            <a key={id} href={`#${id}`} className="px-2 py-1 rounded hover:text-ink hover:bg-white/5">
              {label}
            </a>
          ))}
        </nav>
        <DepthToggle />
      </div>
    </header>
  );
}
