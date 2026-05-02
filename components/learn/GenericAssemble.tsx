"use client";
import { useState } from "react";
import { cn } from "@/lib/cn";
import { Check, X, RotateCcw, GripVertical } from "lucide-react";

export type AssembleBlock = { id: string; label: string; hint: string };
export type AssembleZone = { id: string; title: string; correct: string[] };

export function GenericAssemble({
  blocks,
  zones,
  intro,
}: {
  blocks: AssembleBlock[];
  zones: AssembleZone[]; // 1 or 2 zones
  intro?: React.ReactNode;
}) {
  const [placement, setPlacement] = useState<Record<string, string>>(() =>
    Object.fromEntries(blocks.map((b) => [b.id, "pool"]))
  );
  const [order, setOrder] = useState<Record<string, string[]>>(() =>
    Object.fromEntries(zones.map((z) => [z.id, []]))
  );
  const [dragging, setDragging] = useState<string | null>(null);
  const [results, setResults] = useState<Record<string, { score: number; total: number; msgs: string[] }> | null>(null);

  function move(blockId: string, to: string, insertAt?: number) {
    setResults(null);
    const from = placement[blockId];
    setOrder((prev) => {
      const next: Record<string, string[]> = {};
      for (const z of zones) next[z.id] = [...(prev[z.id] ?? [])];
      // remove from any zone
      for (const z of zones) next[z.id] = next[z.id].filter((id) => id !== blockId);
      // add to target zone
      if (to !== "pool") {
        const arr = next[to] ?? [];
        if (insertAt === undefined) arr.push(blockId);
        else arr.splice(insertAt, 0, blockId);
        next[to] = arr;
      }
      return next;
    });
    setPlacement((p) => ({ ...p, [blockId]: to }));
  }

  function check() {
    const r: Record<string, { score: number; total: number; msgs: string[] }> = {};
    for (const z of zones) {
      const got = order[z.id] ?? [];
      const msgs: string[] = [];
      let score = 0;
      const total = z.correct.length;
      got.forEach((id, i) => {
        const expect = z.correct[i];
        if (id === expect) {
          score++;
          msgs.push(`✓ Pos ${i + 1}: ${labelOf(blocks, id)}`);
        } else {
          msgs.push(`✗ Pos ${i + 1}: expected ${labelOf(blocks, expect) ?? "(nothing)"}, got ${labelOf(blocks, id)}`);
        }
      });
      for (let i = got.length; i < total; i++) {
        msgs.push(`✗ Missing pos ${i + 1}: ${labelOf(blocks, z.correct[i])}`);
      }
      r[z.id] = { score, total, msgs };
    }
    setResults(r);
  }

  function reset() {
    setPlacement(Object.fromEntries(blocks.map((b) => [b.id, "pool"])));
    setOrder(Object.fromEntries(zones.map((z) => [z.id, []])));
    setResults(null);
  }

  const poolBlocks = blocks.filter((b) => placement[b.id] === "pool");
  const cols = zones.length === 1 ? "md:grid-cols-[1.1fr_1.5fr]" : "md:grid-cols-[1.1fr_1fr_1fr]";

  return (
    <>
      {intro}
      <div className={cn("grid gap-4", cols)}>
        <div
          className={cn("card min-h-[280px] transition", dragging && "ring-2 ring-accent/40")}
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            const id = e.dataTransfer.getData("text/plain");
            if (id) move(id, "pool");
          }}
        >
          <div className="text-xs uppercase tracking-widest text-muted mb-3">Block pool</div>
          <div className="flex flex-col gap-2">
            {poolBlocks.length === 0 && <div className="text-sm text-muted italic">Empty.</div>}
            {poolBlocks.map((b) => (
              <BlockCard
                key={b.id}
                block={b}
                onDragStart={() => setDragging(b.id)}
                onDragEnd={() => setDragging(null)}
              />
            ))}
          </div>
        </div>
        {zones.map((z) => (
          <DropColumn
            key={z.id}
            zone={z}
            ids={order[z.id] ?? []}
            blocks={blocks}
            onDropInto={(insertAt) => {
              if (dragging) move(dragging, z.id, insertAt);
            }}
          />
        ))}
      </div>

      <div className="mt-4 flex gap-2">
        <button className="btn-primary" onClick={check}>Check</button>
        <button className="btn" onClick={reset}>
          <RotateCcw className="h-4 w-4" /> Reset
        </button>
        <div className="ml-auto text-xs text-muted self-center">
          Drop onto a block to insert before it. Drop in empty space to append.
        </div>
      </div>

      {results && (
        <div className={cn("grid gap-4 mt-4", zones.length === 1 ? "md:grid-cols-1" : "md:grid-cols-2")}>
          {zones.map((z) => (
            <ResultCard key={z.id} title={z.title} {...results[z.id]} />
          ))}
        </div>
      )}
    </>
  );
}

function labelOf(blocks: AssembleBlock[], id?: string) {
  if (!id) return "";
  return blocks.find((b) => b.id === id)?.label ?? id;
}

function BlockCard({
  block,
  onDragStart,
  onDragEnd,
  onDropOnto,
}: {
  block: AssembleBlock;
  onDragStart?: () => void;
  onDragEnd?: () => void;
  onDropOnto?: () => void;
}) {
  return (
    <div
      draggable
      onDragStart={(e) => {
        e.dataTransfer.setData("text/plain", block.id);
        e.dataTransfer.effectAllowed = "move";
        onDragStart?.();
      }}
      onDragEnd={() => onDragEnd?.()}
      onDragOver={onDropOnto ? (e) => e.preventDefault() : undefined}
      onDrop={onDropOnto ? (e) => { e.preventDefault(); onDropOnto(); } : undefined}
      className="flex items-center gap-2 px-3 py-2 rounded-lg border text-sm transition select-none border-white/10 bg-panel2/60 hover:bg-panel2 cursor-grab active:cursor-grabbing"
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
  zone,
  ids,
  blocks,
  onDropInto,
}: {
  zone: AssembleZone;
  ids: string[];
  blocks: AssembleBlock[];
  onDropInto: (insertAt?: number) => void;
}) {
  return (
    <div
      className="card min-h-[280px] border-dashed hover:border-accent/40 transition"
      onDragOver={(e) => e.preventDefault()}
      onDrop={(e) => { e.preventDefault(); onDropInto(); }}
    >
      <div className="text-xs uppercase tracking-widest text-accent2/80 mb-3">
        {zone.title} ({ids.length}/{zone.correct.length})
      </div>
      <div className="flex flex-col gap-2">
        {ids.length === 0 && (
          <div className="text-sm text-muted italic border border-dashed border-white/10 rounded-lg p-4 text-center">
            Drop blocks here in order.
          </div>
        )}
        {ids.map((id, i) => {
          const block = blocks.find((b) => b.id === id);
          if (!block) return null;
          return (
            <div
              key={id}
              className="flex items-center gap-2"
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => { e.preventDefault(); onDropInto(i); }}
            >
              <div className="w-6 text-xs font-mono text-muted text-right shrink-0">{i + 1}.</div>
              <div className="flex-1">
                <BlockCard block={block} />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function ResultCard({
  title, score, total, msgs,
}: { title: string; score: number; total: number; msgs: string[] }) {
  const pct = total === 0 ? 0 : Math.round((score / total) * 100);
  return (
    <div className="card">
      <div className="flex items-center justify-between mb-2">
        <div className="text-xs uppercase tracking-widest text-accent/80">{title}</div>
        <div className="text-sm font-mono">{score} / {total} · {pct}%</div>
      </div>
      <div className="h-2 rounded bg-white/10 overflow-hidden mb-3">
        <div className="h-full bg-accent" style={{ width: `${pct}%` }} />
      </div>
      <ul className="space-y-1 text-sm">
        {msgs.map((m, i) => {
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
