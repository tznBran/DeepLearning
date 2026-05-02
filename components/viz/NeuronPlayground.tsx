"use client";
import { useState, useMemo } from "react";

type Activation = "relu" | "sigmoid" | "tanh" | "gelu";

function act(name: Activation, z: number): number {
  if (name === "relu") return Math.max(0, z);
  if (name === "sigmoid") return 1 / (1 + Math.exp(-z));
  if (name === "tanh") return Math.tanh(z);
  if (name === "gelu") return 0.5 * z * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (z + 0.044715 * z ** 3)));
  return z;
}

export function NeuronPlayground() {
  const [w1, setW1] = useState(0.7);
  const [w2, setW2] = useState(-0.4);
  const [b, setB] = useState(0.1);
  const [x1, setX1] = useState(0.6);
  const [x2, setX2] = useState(0.8);
  const [activation, setActivation] = useState<Activation>("relu");

  const z = w1 * x1 + w2 * x2 + b;
  const y = act(activation, z);

  // Activation curve
  const curvePts = useMemo(() => {
    const pts: [number, number][] = [];
    for (let zv = -3; zv <= 3; zv += 0.05) pts.push([zv, act(activation, zv)]);
    return pts;
  }, [activation]);

  const W = 360, H = 220;
  function curveX(zv: number) { return 20 + ((zv + 3) / 6) * (W - 40); }
  function curveY(yv: number) { return H - 20 - ((yv + 1.5) / 4) * (H - 40); }
  const curvePath = curvePts
    .map(([zv, yv], i) => `${i === 0 ? "M" : "L"} ${curveX(zv)} ${curveY(yv)}`)
    .join(" ");

  return (
    <div className="grid md:grid-cols-2 gap-4">
      <div className="card">
        <div className="text-sm font-medium mb-2">A single neuron</div>
        <svg viewBox="0 0 360 200" className="w-full h-auto">
          {/* Inputs */}
          <text x={20} y={70} fontSize={11} fill="#e5e9f5">x₁ = {x1.toFixed(2)}</text>
          <text x={20} y={140} fontSize={11} fill="#e5e9f5">x₂ = {x2.toFixed(2)}</text>
          {/* Weights on edges */}
          <line x1={70} y1={66} x2={180} y2={100} stroke="#7c5cff" strokeWidth={1 + Math.abs(w1) * 3} opacity={0.8} />
          <line x1={70} y1={136} x2={180} y2={100} stroke="#7c5cff" strokeWidth={1 + Math.abs(w2) * 3} opacity={0.8} />
          <text x={120} y={75} fontSize={10} fill="rgba(255,255,255,0.7)">w₁={w1.toFixed(2)}</text>
          <text x={120} y={135} fontSize={10} fill="rgba(255,255,255,0.7)">w₂={w2.toFixed(2)}</text>
          {/* Neuron */}
          <circle cx={200} cy={100} r={28} fill="rgba(34,211,238,0.2)" stroke="#22d3ee" strokeWidth={2} />
          <text x={200} y={96} textAnchor="middle" fontSize={11} fill="#e5e9f5" fontFamily="monospace">Σ + b</text>
          <text x={200} y={112} textAnchor="middle" fontSize={11} fill="#e5e9f5" fontFamily="monospace">{activation}</text>
          {/* Bias */}
          <text x={186} y={150} fontSize={10} fill="rgba(255,255,255,0.6)">b = {b.toFixed(2)}</text>
          {/* Output */}
          <line x1={228} y1={100} x2={300} y2={100} stroke="#22d3ee" strokeWidth={2} />
          <text x={310} y={104} fontSize={11} fill="#e5e9f5" fontFamily="monospace">y</text>
        </svg>
        <div className="grid grid-cols-2 gap-2 mt-2 text-[11px] font-mono">
          <div className="rounded bg-panel2/40 border border-white/10 px-2 py-1">
            z = w₁x₁ + w₂x₂ + b = <span className="text-accent">{z.toFixed(3)}</span>
          </div>
          <div className="rounded bg-panel2/40 border border-white/10 px-2 py-1">
            y = {activation}(z) = <span className="text-accent2">{y.toFixed(3)}</span>
          </div>
        </div>
      </div>

      <div className="space-y-3">
        <div className="card">
          <div className="text-sm font-medium mb-2">Activation function</div>
          <div className="flex gap-2 flex-wrap mb-3">
            {(["relu", "gelu", "tanh", "sigmoid"] as const).map((a) => (
              <button key={a} onClick={() => setActivation(a)}
                className={`btn ${activation === a ? "border-accent/60 bg-accent/10" : ""}`}>
                {a}
              </button>
            ))}
          </div>
          <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
            {/* Axes */}
            <line x1={20} y1={H - 20} x2={W - 20} y2={H - 20} stroke="rgba(255,255,255,0.15)" />
            <line x1={W / 2} y1={20} x2={W / 2} y2={H - 20} stroke="rgba(255,255,255,0.15)" />
            <path d={curvePath} stroke="#7c5cff" strokeWidth={2} fill="none" />
            {/* Marker at z */}
            <circle cx={curveX(z)} cy={curveY(y)} r={5} fill="#22d3ee" />
            <line x1={curveX(z)} y1={curveY(y)} x2={curveX(z)} y2={H - 20}
              stroke="rgba(34,211,238,0.3)" strokeDasharray="3 3" />
          </svg>
        </div>

        <div className="card">
          <div className="grid grid-cols-2 gap-2 text-xs">
            <Slider label="x₁" v={x1} setV={setX1} min={-1} max={1} step={0.05} />
            <Slider label="x₂" v={x2} setV={setX2} min={-1} max={1} step={0.05} />
            <Slider label="w₁" v={w1} setV={setW1} min={-2} max={2} step={0.05} />
            <Slider label="w₂" v={w2} setV={setW2} min={-2} max={2} step={0.05} />
            <Slider label="b" v={b} setV={setB} min={-2} max={2} step={0.05} />
          </div>
        </div>
      </div>
    </div>
  );
}

function Slider({
  label, v, setV, min, max, step,
}: { label: string; v: number; setV: (n: number) => void; min: number; max: number; step: number }) {
  return (
    <label className="block">
      <div className="text-[11px] text-muted mb-1 flex justify-between">
        <span>{label}</span>
        <span className="font-mono text-ink">{v.toFixed(2)}</span>
      </div>
      <input type="range" min={min} max={max} step={step} value={v}
        onChange={(e) => setV(Number(e.target.value))} className="w-full" />
    </label>
  );
}
