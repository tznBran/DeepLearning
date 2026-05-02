"use client";
import { useMemo, useState } from "react";

// Toy RNN: vocab → 4-dim one-hot embedding → tanh recurrence → hidden vector.
const VOCAB = ["the", "cat", "sat", "on", "the", "mat"];
const HSIZE = 6;
const ESIZE = 4;

function oneHotEmbed(token: string): number[] {
  // Map words to a small set of fixed embeddings (illustrative).
  const map: Record<string, number[]> = {
    the: [1, 0, 0, 0],
    cat: [0.7, 0.7, 0, 0],
    sat: [0, 0.8, 0.6, 0],
    on: [0, 0, 1, 0],
    mat: [0.5, 0.5, 0, 0.7],
  };
  return map[token] ?? [0.2, 0.2, 0.2, 0.2];
}

// Default weight matrices (small, hand-chosen so they actually move the hidden state).
function makeDefaultWxh(): number[][] {
  // [HSIZE x ESIZE]
  return [
    [0.6, -0.2, 0.1, 0.0],
    [-0.1, 0.5, 0.0, 0.2],
    [0.2, 0.1, 0.7, 0.0],
    [0.0, 0.0, -0.3, 0.5],
    [0.4, -0.4, 0.0, 0.1],
    [0.0, 0.3, 0.0, -0.5],
  ];
}
function makeDefaultWhh(scale: number): number[][] {
  // [HSIZE x HSIZE], slight rotation around scaled identity
  const W: number[][] = [];
  for (let i = 0; i < HSIZE; i++) {
    const row: number[] = [];
    for (let j = 0; j < HSIZE; j++) {
      if (i === j) row.push(scale);
      else if (j === i + 1) row.push(0.15);
      else if (i === j + 1) row.push(-0.1);
      else row.push(0);
    }
    W.push(row);
  }
  return W;
}

function tanh(x: number) { return Math.tanh(x); }
function relu(x: number) { return x > 0 ? x : 0; }

function step(prevH: number[], emb: number[], Wxh: number[][], Whh: number[][], act: "tanh" | "relu") {
  const h = new Array(HSIZE).fill(0);
  for (let i = 0; i < HSIZE; i++) {
    let s = 0;
    for (let j = 0; j < ESIZE; j++) s += Wxh[i][j] * emb[j];
    for (let j = 0; j < HSIZE; j++) s += Whh[i][j] * prevH[j];
    h[i] = act === "tanh" ? tanh(s) : relu(s);
  }
  return h;
}

export function RNNUnroll() {
  const [scale, setScale] = useState(0.7);
  const [act, setAct] = useState<"tanh" | "relu">("tanh");
  const [tokens, setTokens] = useState<string[]>(VOCAB);
  const [text, setText] = useState(VOCAB.join(" "));
  const Wxh = useMemo(() => makeDefaultWxh(), []);
  const Whh = useMemo(() => makeDefaultWhh(scale), [scale]);

  const states = useMemo(() => {
    const out: number[][] = [];
    let h = new Array(HSIZE).fill(0);
    for (const tok of tokens) {
      const e = oneHotEmbed(tok);
      h = step(h, e, Wxh, Whh, act);
      out.push(h.slice());
    }
    return out;
  }, [tokens, Wxh, Whh, act]);

  // Approximate vanishing/exploding ratio: ‖h_T‖ / max ‖h_t‖
  const norms = states.map((h) => Math.sqrt(h.reduce((a, b) => a + b * b, 0)));
  const maxN = Math.max(...norms, 1e-6);

  function applyText() {
    const t = text.toLowerCase().split(/\s+/).filter(Boolean).slice(0, 16);
    if (t.length > 0) setTokens(t);
  }

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap gap-3 items-center">
        <input
          value={text}
          onChange={(e) => setText(e.target.value)}
          onBlur={applyText}
          onKeyDown={(e) => e.key === "Enter" && applyText()}
          className="flex-1 min-w-[240px] px-3 py-1.5 rounded-lg bg-panel2 border border-white/10 text-sm font-mono focus:outline-none focus:border-accent/50"
          placeholder="type a sentence and press Enter"
        />
        <label className="text-xs text-muted flex items-center gap-2">
          W_hh scale: <span className="font-mono text-ink">{scale.toFixed(2)}</span>
          <input
            type="range" min={0.1} max={1.5} step={0.05}
            value={scale} onChange={(e) => setScale(Number(e.target.value))}
          />
        </label>
        <label className="text-xs text-muted flex items-center gap-1">
          Activation:
          <select
            value={act}
            onChange={(e) => setAct(e.target.value as "tanh" | "relu")}
            className="bg-panel2 border border-white/10 rounded px-2 py-1 text-xs"
          >
            <option value="tanh">tanh</option>
            <option value="relu">ReLU</option>
          </select>
        </label>
      </div>

      <div className="overflow-x-auto">
        <div className="inline-block">
          <div className="flex gap-1 mb-2">
            <div className="w-16" />
            {tokens.map((t, i) => (
              <div key={i} className="w-12 text-center text-xs font-mono text-muted truncate">{t}</div>
            ))}
          </div>
          {Array.from({ length: HSIZE }).map((_, dim) => (
            <div key={dim} className="flex items-center gap-1 mb-1">
              <div className="w-16 text-right pr-1 text-[10px] font-mono text-muted">h[{dim}]</div>
              {states.map((h, t) => {
                const v = h[dim];
                const mag = Math.min(1, Math.abs(v));
                const pos = v >= 0;
                const color = pos
                  ? `rgba(124, 92, 255, ${0.15 + 0.85 * mag})`
                  : `rgba(34, 211, 238, ${0.15 + 0.85 * mag})`;
                return (
                  <div
                    key={t}
                    style={{ background: color }}
                    className="w-12 h-7 rounded text-[10px] font-mono flex items-center justify-center text-ink/90"
                    title={`t=${t}, h[${dim}] = ${v.toFixed(3)}`}
                  >
                    {v.toFixed(2)}
                  </div>
                );
              })}
            </div>
          ))}
          {/* Norm bar */}
          <div className="flex items-center gap-1 mt-3">
            <div className="w-16 text-right pr-1 text-[10px] font-mono text-muted">‖h_t‖</div>
            {norms.map((n, t) => {
              const w = (n / maxN) * 100;
              return (
                <div key={t} className="w-12 h-3 bg-white/5 rounded overflow-hidden">
                  <div className="h-full bg-gradient-to-r from-accent to-accent2" style={{ width: `${w}%` }} />
                </div>
              );
            })}
          </div>
        </div>
      </div>

      <div className="text-xs text-muted">
        Each column is one timestep. Rows are dimensions of the hidden state. Drop W_hh's diagonal scale below ~0.5 with a long sentence to watch the state collapse to zero (vanishing). Push it above 1.0 with ReLU to see it explode.
      </div>
    </div>
  );
}
