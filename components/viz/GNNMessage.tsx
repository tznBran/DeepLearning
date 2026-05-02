"use client";
import { useState, useMemo, useEffect } from "react";
import { Play, RotateCcw, Pause } from "lucide-react";

type Node = { id: number; x: number; y: number };
type Edge = [number, number];

// Hand-designed small graph (Zachary's Karate Club subgraph stylized)
const NODES: Node[] = [
  { id: 0, x: 90, y: 200 },
  { id: 1, x: 160, y: 120 },
  { id: 2, x: 170, y: 270 },
  { id: 3, x: 250, y: 70 },
  { id: 4, x: 260, y: 200 },
  { id: 5, x: 250, y: 310 },
  { id: 6, x: 350, y: 130 },
  { id: 7, x: 370, y: 280 },
  { id: 8, x: 450, y: 180 },
];
const EDGES: Edge[] = [
  [0, 1], [0, 2], [1, 2], [1, 3], [1, 4], [2, 4], [2, 5], [3, 4], [3, 6],
  [4, 5], [4, 6], [4, 7], [5, 7], [6, 7], [6, 8], [7, 8],
];

function neighborsOf(n: number): number[] {
  const s = new Set<number>();
  for (const [a, b] of EDGES) {
    if (a === n) s.add(b);
    if (b === n) s.add(a);
  }
  return [...s];
}

export function GNNMessage() {
  const [seed, setSeed] = useState(3);
  const [step, setStep] = useState(0); // 0 initial; k = after k rounds
  const [playing, setPlaying] = useState(false);
  const [aggregation, setAggregation] = useState<"mean" | "sum" | "max">("mean");

  // Node feature is a scalar (visualized as color intensity).
  // At step 0: the seed has value 1, others 0. Message passing propagates via average.
  const featuresByStep = useMemo(() => {
    const all: number[][] = [];
    const init = NODES.map((n) => (n.id === seed ? 1 : 0));
    all.push(init);
    for (let k = 1; k <= 6; k++) {
      const prev = all[k - 1];
      const next = NODES.map((n) => {
        const neigh = neighborsOf(n.id);
        const vals = [prev[n.id], ...neigh.map((i) => prev[i])];
        if (aggregation === "max") return Math.max(...vals);
        if (aggregation === "sum") return Math.min(1.5, vals.reduce((a, b) => a + b, 0) * 0.5); // cap for display
        // mean
        return vals.reduce((a, b) => a + b, 0) / vals.length;
      });
      all.push(next);
    }
    return all;
  }, [seed, aggregation]);

  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => {
      setStep((s) => (s >= 6 ? (setPlaying(false), 6) : s + 1));
    }, 700);
    return () => clearInterval(id);
  }, [playing]);

  const f = featuresByStep[step];
  const maxF = Math.max(...f, 1e-6);

  return (
    <div className="grid md:grid-cols-[2fr_1fr] gap-4">
      <div className="card">
        <svg viewBox="0 0 560 400" className="w-full h-auto">
          <defs>
            <radialGradient id="activeGlow">
              <stop offset="0%" stopColor="rgba(124, 92, 255, 0.6)" />
              <stop offset="100%" stopColor="rgba(124, 92, 255, 0)" />
            </radialGradient>
          </defs>
          {/* edges */}
          {EDGES.map(([a, b], i) => (
            <line
              key={i}
              x1={NODES[a].x} y1={NODES[a].y}
              x2={NODES[b].x} y2={NODES[b].y}
              stroke="rgba(255,255,255,0.18)" strokeWidth={1.5}
            />
          ))}
          {/* nodes */}
          {NODES.map((n) => {
            const v = f[n.id];
            const t = v / maxF;
            const r = n.id === seed ? 16 : 12;
            return (
              <g key={n.id} onClick={() => { setSeed(n.id); setStep(0); }} className="cursor-pointer">
                {t > 0.05 && (
                  <circle cx={n.x} cy={n.y} r={r + 12} fill="url(#activeGlow)" opacity={t} />
                )}
                <circle
                  cx={n.x} cy={n.y} r={r}
                  fill={`rgba(124, 92, 255, ${0.15 + 0.85 * t})`}
                  stroke={n.id === seed ? "#22d3ee" : "rgba(255,255,255,0.25)"}
                  strokeWidth={n.id === seed ? 2.5 : 1}
                />
                <text x={n.x} y={n.y + 3} textAnchor="middle" fontSize={10} fill="white" fontFamily="monospace">
                  {v.toFixed(2)}
                </text>
              </g>
            );
          })}
          {/* legend */}
          <g>
            <text x={12} y={24} fontSize={11} fill="rgba(255,255,255,0.6)">
              Round {step} of message passing
            </text>
            <text x={12} y={42} fontSize={10} fill="rgba(255,255,255,0.4)">
              Click any node to set as the initial "hot" node
            </text>
          </g>
        </svg>
      </div>

      <div className="space-y-3">
        <div className="card">
          <div className="text-sm font-medium mb-2">Controls</div>
          <div className="flex gap-2 flex-wrap">
            <button className="btn" onClick={() => setPlaying((p) => !p)}>
              {playing ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
              {playing ? "Pause" : "Play"}
            </button>
            <button className="btn" onClick={() => { setStep(0); setPlaying(false); }}>
              <RotateCcw className="h-4 w-4" /> Reset
            </button>
            <button className="btn" onClick={() => setStep((s) => Math.min(6, s + 1))}>
              Step →
            </button>
          </div>
          <label className="block mt-3">
            <div className="text-xs text-muted mb-1">Aggregation</div>
            <select
              value={aggregation}
              onChange={(e) => { setAggregation(e.target.value as any); setStep(0); }}
              className="w-full bg-panel2 border border-white/10 rounded px-2 py-1.5 text-sm"
            >
              <option value="mean">Mean (GCN-style)</option>
              <option value="sum">Sum (GIN-style)</option>
              <option value="max">Max (GraphSAGE-max)</option>
            </select>
          </label>
          <label className="block mt-3">
            <div className="text-xs text-muted mb-1 flex justify-between">
              <span>Round k</span>
              <span className="font-mono text-ink">{step}</span>
            </div>
            <input
              type="range" min={0} max={6} value={step}
              onChange={(e) => setStep(Number(e.target.value))}
              className="w-full"
            />
          </label>
        </div>

        <div className="text-xs text-muted leading-relaxed">
          Start: one node "hot" with value 1, rest 0. Each round, every node aggregates features from its
          neighbors (and itself). After k rounds every node has info from its k-hop neighborhood. Notice how
          <strong> after ~4 rounds</strong> most nodes become similar — that's <em>over-smoothing</em>, the
          classic reason GNNs stay shallow.
        </div>
      </div>
    </div>
  );
}
