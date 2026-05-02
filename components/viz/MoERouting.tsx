"use client";
import { useState, useMemo, useEffect } from "react";
import { RotateCcw } from "lucide-react";

type Router = "balanced" | "collapsed" | "expert-choice";

const TOKENS = [
  "the", "cat", "sat", "on", "a", "mat", "near", "warm", "fire",
  "while", "rain", "fell", "softly", "outside", "the", "window",
];

function seedRand(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 2 ** 32;
  };
}

function routeTokens(
  numExperts: number,
  topK: number,
  router: Router,
  seed: number
): { tokenIdx: number; expert: number; weight: number }[] {
  const r = seedRand(seed);
  const assigns: { tokenIdx: number; expert: number; weight: number }[] = [];
  for (let i = 0; i < TOKENS.length; i++) {
    // logits per token
    const logits: number[] = [];
    for (let e = 0; e < numExperts; e++) {
      let l = (r() - 0.5) * 2;
      if (router === "collapsed") {
        // bias toward expert 0/1
        l += e === 0 ? 3 : e === 1 ? 1.5 : 0;
      }
      logits.push(l);
    }
    // softmax
    const m = Math.max(...logits);
    const ex = logits.map((x) => Math.exp(x - m));
    const sum = ex.reduce((a, b) => a + b, 0);
    const probs = ex.map((x) => x / sum);
    // top-k
    const sorted = probs.map((p, e) => ({ p, e })).sort((a, b) => b.p - a.p);
    for (let k = 0; k < topK; k++) {
      assigns.push({ tokenIdx: i, expert: sorted[k].e, weight: sorted[k].p });
    }
  }
  // expert-choice: rebalance — each expert picks its top-(T·k/E) tokens
  if (router === "expert-choice") {
    const cap = Math.ceil((TOKENS.length * topK) / numExperts);
    const newAssigns: typeof assigns = [];
    for (let e = 0; e < numExperts; e++) {
      const picks = assigns
        .filter((a) => a.expert === e)
        .sort((a, b) => b.weight - a.weight)
        .slice(0, cap);
      newAssigns.push(...picks);
    }
    return newAssigns;
  }
  return assigns;
}

export function MoERouting() {
  const [numExperts, setNumExperts] = useState(8);
  const [topK, setTopK] = useState(2);
  const [router, setRouter] = useState<Router>("balanced");
  const [seed, setSeed] = useState(7);
  const [hoverToken, setHoverToken] = useState<number | null>(null);

  const safeTopK = Math.min(topK, numExperts);
  const assigns = useMemo(
    () => routeTokens(numExperts, safeTopK, router, seed),
    [numExperts, safeTopK, router, seed]
  );

  // Per-expert token counts
  const counts = useMemo(() => {
    const c = new Array(numExperts).fill(0);
    for (const a of assigns) c[a.expert]++;
    return c;
  }, [assigns, numExperts]);

  const maxCount = Math.max(1, ...counts);
  const idealLoad = (TOKENS.length * safeTopK) / numExperts;

  // Imbalance metric (coefficient of variation)
  const cv = useMemo(() => {
    const mean = counts.reduce((a, b) => a + b, 0) / numExperts;
    const variance = counts.reduce((a, b) => a + (b - mean) ** 2, 0) / numExperts;
    return mean > 0 ? Math.sqrt(variance) / mean : 0;
  }, [counts, numExperts]);

  // Reset seed when reset clicked
  function resample() {
    setSeed((s) => s + 1);
  }

  // SVG geometry
  const W = 720, H = 360;
  const tokenY = 40;
  const expertY = H - 60;
  const tokenSpacing = (W - 80) / (TOKENS.length - 1);
  const expertSpacing = (W - 80) / Math.max(1, numExperts - 1);

  return (
    <div className="space-y-3">
      <div className="card overflow-x-auto">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto" style={{ minWidth: 600 }}>
          {/* Connection lines */}
          {assigns.map((a, i) => {
            const tx = 40 + a.tokenIdx * tokenSpacing;
            const ex = 40 + a.expert * expertSpacing;
            const isHover = hoverToken === a.tokenIdx;
            return (
              <line
                key={i}
                x1={tx} y1={tokenY + 16}
                x2={ex} y2={expertY - 16}
                stroke={isHover ? "#22d3ee" : "#7c5cff"}
                strokeWidth={isHover ? 2 : 0.6 + a.weight * 1.5}
                strokeOpacity={isHover ? 0.95 : 0.35 + a.weight * 0.4}
              />
            );
          })}
          {/* Tokens */}
          {TOKENS.map((tk, i) => {
            const x = 40 + i * tokenSpacing;
            return (
              <g key={i}
                onMouseEnter={() => setHoverToken(i)}
                onMouseLeave={() => setHoverToken(null)}
                style={{ cursor: "pointer" }}
              >
                <rect x={x - 22} y={tokenY - 12} width={44} height={26} rx={6}
                  fill={hoverToken === i ? "rgba(34,211,238,0.25)" : "rgba(124,92,255,0.18)"}
                  stroke={hoverToken === i ? "#22d3ee" : "rgba(255,255,255,0.15)"}
                />
                <text x={x} y={tokenY + 6} textAnchor="middle" fontSize="11" fill="#e5e9f5" fontFamily="monospace">
                  {tk}
                </text>
              </g>
            );
          })}
          {/* Experts */}
          {Array.from({ length: numExperts }).map((_, e) => {
            const x = 40 + e * expertSpacing;
            const load = counts[e];
            const heat = load / maxCount;
            const overloaded = load > idealLoad * 1.5;
            const underloaded = load < idealLoad * 0.5;
            return (
              <g key={e}>
                <rect x={x - 18} y={expertY - 16} width={36} height={32} rx={6}
                  fill={`rgba(124,92,255,${0.15 + heat * 0.55})`}
                  stroke={overloaded ? "#f43f5e" : underloaded ? "rgba(255,255,255,0.1)" : "rgba(255,255,255,0.25)"}
                  strokeWidth={overloaded || underloaded ? 1.5 : 1}
                />
                <text x={x} y={expertY + 4} textAnchor="middle" fontSize="10" fill="#e5e9f5" fontFamily="monospace">
                  E{e}
                </text>
                <text x={x} y={expertY + 30} textAnchor="middle" fontSize="9" fill="rgba(255,255,255,0.55)" fontFamily="monospace">
                  {load}
                </text>
              </g>
            );
          })}
          {/* Labels */}
          <text x={20} y={tokenY + 6} fontSize="10" fill="rgba(255,255,255,0.45)" textAnchor="end">tokens</text>
          <text x={20} y={expertY + 4} fontSize="10" fill="rgba(255,255,255,0.45)" textAnchor="end">experts</text>
        </svg>
      </div>

      <div className="grid md:grid-cols-2 gap-4">
        <div className="card space-y-3">
          <div>
            <div className="text-xs text-muted mb-1 flex justify-between">
              <span>Number of experts E</span>
              <span className="font-mono text-ink">{numExperts}</span>
            </div>
            <input type="range" min={2} max={16} value={numExperts}
              onChange={(e) => setNumExperts(Number(e.target.value))} className="w-full" />
          </div>
          <div>
            <div className="text-xs text-muted mb-1 flex justify-between">
              <span>Top-k</span>
              <span className="font-mono text-ink">{safeTopK}</span>
            </div>
            <input type="range" min={1} max={Math.min(4, numExperts)} value={safeTopK}
              onChange={(e) => setTopK(Number(e.target.value))} className="w-full" />
          </div>
          <div className="flex flex-wrap gap-2 pt-2 border-t border-white/5">
            {([
              ["balanced", "Balanced"],
              ["collapsed", "Collapsed"],
              ["expert-choice", "Expert-choice"],
            ] as const).map(([k, lbl]) => (
              <button key={k}
                onClick={() => setRouter(k)}
                className={`btn ${router === k ? "border-accent/60 bg-accent/10" : ""}`}
              >
                {lbl}
              </button>
            ))}
            <button className="btn" onClick={resample}>
              <RotateCcw className="h-4 w-4" /> Resample
            </button>
          </div>
        </div>

        <div className="card text-sm space-y-2">
          <div className="flex justify-between">
            <span className="text-muted">Tokens × top-k</span>
            <span className="font-mono">{TOKENS.length} × {safeTopK} = {TOKENS.length * safeTopK}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-muted">Ideal per expert</span>
            <span className="font-mono">{idealLoad.toFixed(2)}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-muted">Load imbalance (CV)</span>
            <span className={`font-mono ${cv > 0.6 ? "text-bad" : cv > 0.3 ? "text-warn" : "text-good"}`}>
              {cv.toFixed(2)}
            </span>
          </div>
          <div className="text-xs text-muted leading-relaxed pt-2 border-t border-white/5">
            Hover a token to highlight where it routes. <span className="text-bad">Red borders</span> = overloaded
            experts (capacity overflow). <span className="text-muted">Faded</span> = under-utilized. Try{" "}
            <span className="kbd">Collapsed</span> to see what happens without load-balancing loss.
          </div>
        </div>
      </div>
    </div>
  );
}
