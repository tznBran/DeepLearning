"use client";
import { InlineMath, BlockMath } from "react-katex";
import { useProgress } from "@/lib/progress-store";
import { useState } from "react";

export function Eq({ tex, block = false }: { tex: string; block?: boolean }) {
  const depth = useProgress((s) => s.depth);
  const [open, setOpen] = useState(false);
  if (depth === "simple" && !open) {
    return (
      <button
        onClick={() => setOpen(true)}
        className="chip hover:bg-white/10 hover:text-ink"
        title="Show the math"
      >
        Show math
      </button>
    );
  }
  return block ? <BlockMath math={tex} /> : <InlineMath math={tex} />;
}
