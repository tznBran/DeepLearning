"use client";
import { useState } from "react";
import { cn } from "@/lib/cn";

type Block = { id: string; label: string; side: "enc" | "dec"; desc: string };

const BLOCKS: Block[] = [
  { id: "inp-emb", label: "Input Embedding", side: "enc", desc: "Tokens → learned vectors of size d_model (512). These scaled by √d_model, then added to the positional encoding." },
  { id: "inp-pe", label: "Positional Encoding", side: "enc", desc: "Sine/cosine signals at many frequencies injected into the embedding so the model knows token order." },
  { id: "enc-attn", label: "Multi-Head Self-Attention", side: "enc", desc: "Each token attends to every other token in the input using h parallel attention heads." },
  { id: "enc-addnorm1", label: "Add & LayerNorm", side: "enc", desc: "Residual connection + LayerNorm around the attention sub-layer." },
  { id: "enc-ffn", label: "Position-wise FFN", side: "enc", desc: "Two linear layers with ReLU. Applied identically to every position. Inner dim d_ff = 2048." },
  { id: "enc-addnorm2", label: "Add & LayerNorm", side: "enc", desc: "Residual + LayerNorm around FFN. Repeat this block N=6 times." },

  { id: "out-emb", label: "Output Embedding (shifted right)", side: "dec", desc: "Previously generated tokens shifted by one; embedding weights shared with input and pre-softmax." },
  { id: "out-pe", label: "Positional Encoding", side: "dec", desc: "Same PE as encoder." },
  { id: "dec-mhsa", label: "Masked Multi-Head Self-Attention", side: "dec", desc: "Causal mask prevents each position from attending to future positions (auto-regressive)." },
  { id: "dec-addnorm1", label: "Add & LayerNorm", side: "dec", desc: "Residual + LayerNorm." },
  { id: "dec-cross", label: "Encoder–Decoder Attention", side: "dec", desc: "Queries from decoder, Keys/Values from final encoder output. This is how the decoder conditions on the source sentence." },
  { id: "dec-addnorm2", label: "Add & LayerNorm", side: "dec", desc: "Residual + LayerNorm." },
  { id: "dec-ffn", label: "Position-wise FFN", side: "dec", desc: "Same as encoder FFN. Repeat this decoder block N=6 times." },
  { id: "dec-addnorm3", label: "Add & LayerNorm", side: "dec", desc: "Residual + LayerNorm." },
  { id: "linear", label: "Linear → Softmax", side: "dec", desc: "Projects decoder output to vocabulary logits (weights shared with embedding) and softmax gives next-token probabilities." },
];

export function ArchitectureDiagram() {
  const [sel, setSel] = useState<Block>(BLOCKS[2]);
  const enc = BLOCKS.filter((b) => b.side === "enc");
  const dec = BLOCKS.filter((b) => b.side === "dec");
  return (
    <div className="grid md:grid-cols-[1fr_1fr_1fr] gap-4">
      <Column title="Encoder × N" blocks={enc} selected={sel} onSelect={setSel} accent="accent" />
      <Column title="Decoder × N" blocks={dec} selected={sel} onSelect={setSel} accent="accent2" />
      <div className="card min-h-[300px]">
        <div className="text-xs uppercase tracking-widest text-accent2/80 mb-1">Block details</div>
        <div className="text-lg font-medium mb-2">{sel.label}</div>
        <div className="text-sm text-muted leading-relaxed">{sel.desc}</div>
      </div>
    </div>
  );
}

function Column({
  title,
  blocks,
  selected,
  onSelect,
  accent,
}: {
  title: string;
  blocks: Block[];
  selected: Block;
  onSelect: (b: Block) => void;
  accent: "accent" | "accent2";
}) {
  return (
    <div className="card">
      <div className="text-xs uppercase tracking-widest text-muted mb-3">{title}</div>
      <div className="flex flex-col gap-2">
        {blocks.map((b) => (
          <button
            key={b.id}
            onClick={() => onSelect(b)}
            className={cn(
              "text-left px-3 py-2 rounded-lg border transition text-sm",
              selected.id === b.id
                ? accent === "accent"
                  ? "border-accent/60 bg-accent/10 shadow-glow"
                  : "border-accent2/60 bg-accent2/10 shadow-glow"
                : "border-white/10 hover:bg-white/5"
            )}
          >
            {b.label}
          </button>
        ))}
      </div>
    </div>
  );
}
