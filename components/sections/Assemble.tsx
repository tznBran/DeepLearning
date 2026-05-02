"use client";
import { useState } from "react";
import { Section, Callout } from "@/components/learn/Section";
import { cn } from "@/lib/cn";
import { Check, X, RotateCcw, GripVertical } from "lucide-react";

type Block = {
  id: string;
  label: string;
  hint: string;
  // which side(s) it belongs in
  belongs: ("enc" | "dec")[];
};

const BLOCKS: Block[] = [
  { id: "in-emb", label: "Input Embedding", hint: "Token ids → vectors", belongs: ["enc"] },
  { id: "out-emb", label: "Output Embedding (shifted right)", hint: "Previous target tokens → vectors", belongs: ["dec"] },
  { id: "pe-enc", label: "Positional Encoding (enc)", hint: "Add sinusoids", belongs: ["enc"] },
  { id: "pe-dec", label: "Positional Encoding (dec)", hint: "Add sinusoids", belongs: ["dec"] },
  { id: "mhsa-enc", label: "Multi-Head Self-Attention", hint: "Every token looks at every other token", belongs: ["enc"] },
  { id: "mhsa-dec-masked", label: "Masked Multi-Head Self-Attention", hint: "Causal: only past tokens", belongs: ["dec"] },
  { id: "cross", label: "Encoder–Decoder Attention", hint: "Q from decoder, K/V from encoder", belongs: ["dec"] },
  { id: "addnorm-1", label: "Add & LayerNorm (after attn)", hint: "Residual + normalization", belongs: ["enc", "dec"] },
  { id: "addnorm-2", label: "Add & LayerNorm (after cross)", hint: "Residual + normalization", belongs: ["dec"] },
  { id: "ffn-enc", label: "Position-wise FFN (enc)", hint: "Per-token 2-layer MLP", belongs: ["enc"] },
  { id: "ffn-dec", label: "Position-wise FFN (dec)", hint: "Per-token 2-layer MLP", belongs: ["dec"] },
  { id: "addnorm-3", label: "Add & LayerNorm (after FFN)", hint: "Residual + normalization", belongs: ["enc", "dec"] },
  { id: "linear-softmax", label: "Linear → Softmax", hint: "Vocab logits → probabilities", belongs: ["dec"] },
];

// Canonical correct orders (one valid per side). The 3 Add&Norm blocks are ordered by appearance.
const CORRECT_ENC = ["in-emb", "pe-enc", "mhsa-enc", "addnorm-1", "ffn-enc", "addnorm-3"];
const CORRECT_DEC = [
  "out-emb", "pe-dec", "mhsa-dec-masked", "addnorm-1",
  "cross", "addnorm-2", "ffn-dec", "addnorm-3", "linear-softmax",
];

type Zone = "pool" | "enc" | "dec";

export function Assemble() {
  const [placement, setPlacement] = useState<Record<string, Zone>>(() =>
    Object.fromEntries(BLOCKS.map((b) => [b.id, "pool"]))
  );
  const [order, setOrder] = useState<{ enc: string[]; dec: string[] }>({ enc: [], dec: [] });
  const [dragging, setDragging] = useState<string | null>(null);
  const [result, setResult] = useState<{
    encScore: number; decScore: number; encMsgs: string[]; decMsgs: string[];
  } | null>(null);

  function move(blockId: string, to: Zone, insertAt?: number) {
    setResult(null);
    const from = placement[blockId];
    if (from === to && insertAt === undefined) return;

    // Remove from old side's order
    setOrder((prev) => {
      const next = { enc: [...prev.enc], dec: [...prev.dec] };
      if (from === "enc") next.enc = next.enc.filter((id) => id !== blockId);
      if (from === "dec") next.dec = next.dec.filter((id) => id !== blockId);
      if (to === "enc") {
        const arr = next.enc.filter((id) => id !== blockId);
        if (insertAt === undefined) arr.push(blockId);
        else arr.splice(insertAt, 0, blockId);
        next.enc = arr;
      }
      if (to === "dec") {
        const arr = next.dec.filter((id) => id !== blockId);
        if (insertAt === undefined) arr.push(blockId);
        else arr.splice(insertAt, 0, blockId);
        next.dec = arr;
      }
      return next;
    });
    setPlacement((p) => ({ ...p, [blockId]: to }));
  }

  function check() {
    const encMsgs: string[] = [];
    const decMsgs: string[] = [];
    let encScore = 0;
    let decScore = 0;

    order.enc.forEach((id, i) => {
      const correctId = CORRECT_ENC[i];
      if (id === correctId) { encScore++; encMsgs.push(`✓ Position ${i + 1}: ${labelOf(id)}`); }
      else encMsgs.push(`✗ Position ${i + 1}: expected ${labelOf(correctId) ?? "(nothing)"}, got ${labelOf(id)}`);
    });
    if (order.enc.length < CORRECT_ENC.length) {
      for (let i = order.enc.length; i < CORRECT_ENC.length; i++) {
        encMsgs.push(`✗ Missing position ${i + 1}: ${labelOf(CORRECT_ENC[i])}`);
      }
    }

    order.dec.forEach((id, i) => {
      const correctId = CORRECT_DEC[i];
      if (id === correctId) { decScore++; decMsgs.push(`✓ Position ${i + 1}: ${labelOf(id)}`); }
      else decMsgs.push(`✗ Position ${i + 1}: expected ${labelOf(correctId) ?? "(nothing)"}, got ${labelOf(id)}`);
    });
    if (order.dec.length < CORRECT_DEC.length) {
      for (let i = order.dec.length; i < CORRECT_DEC.length; i++) {
        decMsgs.push(`✗ Missing position ${i + 1}: ${labelOf(CORRECT_DEC[i])}`);
      }
    }

    setResult({ encScore, decScore, encMsgs, decMsgs });
  }

  function reset() {
    setPlacement(Object.fromEntries(BLOCKS.map((b) => [b.id, "pool"])));
    setOrder({ enc: [], dec: [] });
    setResult(null);
  }

  const poolBlocks = BLOCKS.filter((b) => placement[b.id] === "pool");
  const encLen = CORRECT_ENC.length;
  const decLen = CORRECT_DEC.length;

  return (
    <Section
      id="assemble"
      eyebrow="Hands-on"
      title="Assemble the Transformer (drag & drop)"
      subtitle="Drag each block from the pool into the Encoder or Decoder column, in the order it appears during a forward pass. Click 'Check' to grade."
      subtitleTechnical="Encoder path: Input Embedding → PE → [MHSA → Add&Norm → FFN → Add&Norm]×N. Decoder path: Output Embedding (shifted) → PE → [Masked MHSA → Add&Norm → Cross-Attn → Add&Norm → FFN → Add&Norm]×N → Linear → Softmax."
    >
      <div className="grid md:grid-cols-[1.1fr_1fr_1fr] gap-4">
        {/* Pool */}
        <div
          className={cn(
            "card min-h-[300px] transition",
            dragging && "ring-2 ring-accent/40"
          )}
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            const id = e.dataTransfer.getData("text/plain");
            if (id) move(id, "pool");
          }}
        >
          <div className="text-xs uppercase tracking-widest text-muted mb-3">Block pool</div>
          <div className="flex flex-col gap-2">
            {poolBlocks.length === 0 && (
              <div className="text-sm text-muted italic">Empty — drag blocks back here to reset a side.</div>
            )}
            {poolBlocks.map((b) => (
              <BlockCard key={b.id} block={b} draggable onDragStart={() => setDragging(b.id)} onDragEnd={() => setDragging(null)} />
            ))}
          </div>
        </div>

        {/* Encoder */}
        <DropColumn
          title={`Encoder (${order.enc.length}/${encLen})`}
          accent="accent"
          ids={order.enc}
          onDropInto={(insertAt) => {
            const id = dragging;
            if (id) move(id, "enc", insertAt);
          }}
          onDragOver={() => {}}
        />

        {/* Decoder */}
        <DropColumn
          title={`Decoder (${order.dec.length}/${decLen})`}
          accent="accent2"
          ids={order.dec}
          onDropInto={(insertAt) => {
            const id = dragging;
            if (id) move(id, "dec", insertAt);
          }}
          onDragOver={() => {}}
        />
      </div>

      <div className="mt-4 flex gap-2">
        <button className="btn-primary" onClick={check}>Check my answer</button>
        <button className="btn" onClick={reset}><RotateCcw className="h-4 w-4" /> Reset</button>
        <div className="ml-auto text-xs text-muted self-center">
          Tip: you can re-order within a column by dragging a block onto another block in that column.
        </div>
      </div>

      {result && (
        <div className="grid md:grid-cols-2 gap-4 mt-4">
          <ResultCard
            title="Encoder"
            score={result.encScore}
            total={encLen}
            messages={result.encMsgs}
            accent="accent"
          />
          <ResultCard
            title="Decoder"
            score={result.decScore}
            total={decLen}
            messages={result.decMsgs}
            accent="accent2"
          />
        </div>
      )}

      <div className="mt-4">
        <Callout kind="info" title="What counts as correct?">
          This puzzle checks the order of a <em>single</em> encoder layer (repeated N times) and a single decoder
          layer (repeated N times), plus the embedding + PE that precede them and the final Linear → Softmax. The
          two "Add & LayerNorm" instances after attention and FFN are treated as distinct positions.
        </Callout>
      </div>
    </Section>
  );
}

function labelOf(id?: string) {
  if (!id) return "";
  return BLOCKS.find((b) => b.id === id)?.label ?? id;
}

function BlockCard({
  block, draggable, onDragStart, onDragEnd, onDropOnto,
}: {
  block: Block;
  draggable?: boolean;
  onDragStart?: () => void;
  onDragEnd?: () => void;
  onDropOnto?: () => void;
}) {
  return (
    <div
      draggable={draggable}
      onDragStart={(e) => {
        e.dataTransfer.setData("text/plain", block.id);
        e.dataTransfer.effectAllowed = "move";
        onDragStart?.();
      }}
      onDragEnd={() => onDragEnd?.()}
      onDragOver={onDropOnto ? (e) => e.preventDefault() : undefined}
      onDrop={onDropOnto ? (e) => { e.preventDefault(); onDropOnto(); } : undefined}
      className={cn(
        "flex items-center gap-2 px-3 py-2 rounded-lg border text-sm transition select-none",
        "border-white/10 bg-panel2/60 hover:bg-panel2 cursor-grab active:cursor-grabbing"
      )}
    >
      <GripVertical className="h-4 w-4 text-muted shrink-0" />
      <div className="flex-1">
        <div className="font-medium">{block.label}</div>
        <div className="text-xs text-muted">{block.hint}</div>
      </div>
    </div>
  );
}

function DropColumn({
  title, accent, ids, onDropInto,
}: {
  title: string;
  accent: "accent" | "accent2";
  ids: string[];
  onDropInto: (insertAt?: number) => void;
  onDragOver: () => void;
}) {
  return (
    <div
      className={cn(
        "card min-h-[300px] transition border-dashed",
        accent === "accent" ? "hover:border-accent/40" : "hover:border-accent2/40"
      )}
      onDragOver={(e) => e.preventDefault()}
      onDrop={(e) => {
        e.preventDefault();
        onDropInto();
      }}
    >
      <div className={cn(
        "text-xs uppercase tracking-widest mb-3",
        accent === "accent" ? "text-accent/80" : "text-accent2/80"
      )}>
        {title}
      </div>
      <div className="flex flex-col gap-2">
        {ids.length === 0 && (
          <div className="text-sm text-muted italic border border-dashed border-white/10 rounded-lg p-4 text-center">
            Drop blocks here, in the right order.
          </div>
        )}
        {ids.map((id, i) => {
          const block = BLOCKS.find((b) => b.id === id)!;
          return (
            <div
              key={id}
              className="flex items-center gap-2"
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                onDropInto(i); // insert before this item
              }}
            >
              <div className="w-6 text-xs font-mono text-muted text-right shrink-0">{i + 1}.</div>
              <div className="flex-1">
                <BlockCard block={block} draggable />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function ResultCard({
  title, score, total, messages, accent,
}: {
  title: string;
  score: number;
  total: number;
  messages: string[];
  accent: "accent" | "accent2";
}) {
  const pct = Math.round((score / total) * 100);
  return (
    <div className="card">
      <div className="flex items-center justify-between mb-2">
        <div className={cn(
          "text-xs uppercase tracking-widest",
          accent === "accent" ? "text-accent/80" : "text-accent2/80"
        )}>
          {title}
        </div>
        <div className="text-sm font-mono">{score} / {total} · {pct}%</div>
      </div>
      <div className="h-2 rounded bg-white/10 overflow-hidden mb-3">
        <div
          className={cn("h-full", accent === "accent" ? "bg-accent" : "bg-accent2")}
          style={{ width: `${pct}%` }}
        />
      </div>
      <ul className="space-y-1 text-sm">
        {messages.map((m, i) => {
          const good = m.startsWith("✓");
          return (
            <li key={i} className={cn("flex items-start gap-2", good ? "text-good" : "text-bad/90")}>
              {good ? <Check className="h-4 w-4 mt-0.5 shrink-0" /> : <X className="h-4 w-4 mt-0.5 shrink-0" />}
              <span className="text-muted">{m.slice(2)}</span>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
