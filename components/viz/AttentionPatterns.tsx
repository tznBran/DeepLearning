"use client";
import { useState } from "react";

type Pattern = "full" | "causal" | "sliding" | "dilated" | "global+local" | "block-sparse";

const PATTERNS: { key: Pattern; label: string; blurb: string }[] = [
  { key: "full", label: "Full (encoder)", blurb: "Every token attends to every other. O(n²)." },
  { key: "causal", label: "Causal (decoder)", blurb: "Each token attends to itself and earlier tokens only." },
  { key: "sliding", label: "Sliding window", blurb: "Each token attends to ±w neighbors. O(n·w). Mistral, Longformer." },
  { key: "dilated", label: "Dilated", blurb: "Strided neighbors — every k-th position. Coverage with low cost." },
  { key: "global+local", label: "Global + local", blurb: "A few 'global' tokens see everyone; rest is sliding." },
  { key: "block-sparse", label: "Block-sparse", blurb: "BigBird-style: random blocks + locality + global." },
];

const N = 32;

function isAllowed(p: Pattern, i: number, j: number, w: number): boolean {
  if (p === "full") return true;
  if (p === "causal") return j <= i;
  if (p === "sliding") return Math.abs(i - j) <= w;
  if (p === "dilated") return Math.abs(i - j) <= w && (i - j) % 2 === 0;
  if (p === "global+local") {
    if (i < 2 || j < 2) return true; // first 2 tokens are global
    return Math.abs(i - j) <= w;
  }
  if (p === "block-sparse") {
    if (Math.abs(i - j) <= w) return true;
    const blockI = Math.floor(i / 4);
    const blockJ = Math.floor(j / 4);
    if (blockI === blockJ) return true;
    // pseudo-random sparse blocks
    return ((blockI * 7 + blockJ * 13) % 11) < 2;
  }
  return false;
}

export function AttentionPatterns() {
  const [pattern, setPattern] = useState<Pattern>("sliding");
  const [w, setW] = useState(3);

  // Count nonzero
  let count = 0;
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) if (isAllowed(pattern, i, j, w)) count++;
  const sparsity = 1 - count / (N * N);

  const cell = 12;

  return (
    <div className="grid md:grid-cols-[auto_1fr] gap-4">
      <div className="card">
        <div className="text-sm font-medium mb-2">Attention pattern · n = {N}</div>
        <svg width={N * cell + 4} height={N * cell + 4} className="border border-white/10 rounded">
          {Array.from({ length: N }).flatMap((_, i) =>
            Array.from({ length: N }).map((__, j) => {
              const allowed = isAllowed(pattern, i, j, w);
              return (
                <rect
                  key={`${i}-${j}`}
                  x={2 + j * cell}
                  y={2 + i * cell}
                  width={cell - 1}
                  height={cell - 1}
                  fill={allowed ? "#7c5cff" : "rgba(255,255,255,0.05)"}
                  fillOpacity={allowed ? 0.85 : 1}
                />
              );
            })
          )}
        </svg>
        <div className="mt-2 text-xs text-muted">
          Row i = "what token i can attend to". Sparsity:{" "}
          <span className="font-mono text-ink">{(sparsity * 100).toFixed(1)}%</span>
        </div>
      </div>

      <div className="space-y-3">
        <div className="card">
          <div className="text-sm font-medium mb-2">Patterns</div>
          <div className="flex flex-wrap gap-2">
            {PATTERNS.map((p) => (
              <button
                key={p.key}
                onClick={() => setPattern(p.key)}
                className={`btn ${pattern === p.key ? "border-accent/60 bg-accent/10" : ""}`}
              >
                {p.label}
              </button>
            ))}
          </div>
          <div className="text-xs text-muted mt-3">
            {PATTERNS.find((p) => p.key === pattern)?.blurb}
          </div>
        </div>
        {(pattern !== "full" && pattern !== "causal") && (
          <div className="card">
            <label className="block">
              <div className="text-xs text-muted mb-1 flex justify-between">
                <span>Window radius w</span>
                <span className="font-mono text-ink">{w}</span>
              </div>
              <input
                type="range" min={1} max={10} value={w}
                onChange={(e) => setW(Number(e.target.value))} className="w-full"
              />
            </label>
          </div>
        )}
        <div className="text-xs text-muted leading-relaxed">
          The number of purple cells = the work done by attention. Modern long-context models (Mistral 32k,
          Claude 200k, Gemini 1M) use sparse patterns plus FlashAttention plus GQA to make this tractable.
        </div>
      </div>
    </div>
  );
}
