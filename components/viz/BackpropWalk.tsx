"use client";
import { useState, useMemo } from "react";

// Tiny computation graph for f(x, y, z) = (x + y) * z, with target = 1, MSE loss.
// Walk through forward + reverse step by step.

type Step = {
  label: string;
  forwardHL?: string[];   // node ids highlighted in forward
  backwardHL?: string[];  // node ids highlighted in backward
  text: string;
};

const NODES = [
  { id: "x", label: "x", x: 60,  y: 60,  kind: "leaf" as const },
  { id: "y", label: "y", x: 60,  y: 140, kind: "leaf" as const },
  { id: "z", label: "z", x: 60,  y: 220, kind: "leaf" as const },
  { id: "q", label: "q = x + y", x: 220, y: 100, kind: "op" as const },
  { id: "f", label: "f = q · z",  x: 380, y: 160, kind: "op" as const },
  { id: "L", label: "L = ½(f − 1)²", x: 540, y: 160, kind: "loss" as const },
];

const EDGES = [
  ["x", "q"], ["y", "q"], ["q", "f"], ["z", "f"], ["f", "L"],
] as const;

export function BackpropWalk() {
  const [step, setStep] = useState(0);
  const [x, setX] = useState(2);
  const [y, setY] = useState(3);
  const [z, setZ] = useState(-4);

  const q = x + y;
  const f = q * z;
  const L = 0.5 * (f - 1) * (f - 1);
  // Gradients
  const dL_df = f - 1;
  const dL_dq = dL_df * z;
  const dL_dz = dL_df * q;
  const dL_dx = dL_dq * 1;
  const dL_dy = dL_dq * 1;

  const steps: Step[] = useMemo(() => [
    {
      label: "Inputs",
      forwardHL: ["x", "y", "z"],
      text: `Set x=${x}, y=${y}, z=${z}.`,
    },
    {
      label: "Forward: q = x + y",
      forwardHL: ["x", "y", "q"],
      text: `q = x + y = ${x} + ${y} = ${q}.`,
    },
    {
      label: "Forward: f = q · z",
      forwardHL: ["q", "z", "f"],
      text: `f = q · z = ${q} · ${z} = ${f}.`,
    },
    {
      label: "Forward: loss",
      forwardHL: ["f", "L"],
      text: `L = ½(f − 1)² = ${L.toFixed(3)}. We want L small.`,
    },
    {
      label: "Backward: dL/df",
      backwardHL: ["L", "f"],
      text: `∂L/∂f = (f − 1) = ${dL_df}. This kicks off backward pass.`,
    },
    {
      label: "Backward: dL/dq, dL/dz (multiply node)",
      backwardHL: ["f", "q", "z"],
      text: `f = q·z. ∂f/∂q = z = ${z}. ∂f/∂z = q = ${q}. Chain: ∂L/∂q = ∂L/∂f · z = ${dL_dq}, ∂L/∂z = ∂L/∂f · q = ${dL_dz}.`,
    },
    {
      label: "Backward: dL/dx, dL/dy (add node)",
      backwardHL: ["q", "x", "y"],
      text: `q = x + y. ∂q/∂x = ∂q/∂y = 1 ⇒ gradients flow through unchanged: ∂L/∂x = ∂L/∂q = ${dL_dx}, ∂L/∂y = ${dL_dy}.`,
    },
    {
      label: "Update",
      text: `Take a small step opposite each gradient: x ← x − η·∂L/∂x. That's gradient descent.`,
    },
  ], [x, y, z, q, f, L, dL_df, dL_dq, dL_dz, dL_dx, dL_dy]);

  const cur = steps[step];
  const fHL = new Set(cur.forwardHL ?? []);
  const bHL = new Set(cur.backwardHL ?? []);
  const valueOf: Record<string, number> = { x, y, z, q, f, L };
  const gradOf: Record<string, number> = {
    x: dL_dx, y: dL_dy, z: dL_dz, q: dL_dq, f: dL_df, L: 1,
  };

  return (
    <div className="grid md:grid-cols-[1.2fr_1fr] gap-4">
      <div className="card">
        <svg viewBox="0 0 620 280" className="w-full h-auto">
          {EDGES.map(([a, b], i) => {
            const A = NODES.find((n) => n.id === a)!;
            const B = NODES.find((n) => n.id === b)!;
            const isF = fHL.has(a) && fHL.has(b);
            const isB = bHL.has(a) && bHL.has(b);
            return (
              <line key={i}
                x1={A.x + 30} y1={A.y}
                x2={B.x - 70} y2={B.y}
                stroke={isB ? "#f43f5e" : isF ? "#22d3ee" : "rgba(255,255,255,0.2)"}
                strokeWidth={isB || isF ? 2.5 : 1.2}
                markerEnd={isB ? "url(#arrowB)" : isF ? "url(#arrowF)" : "url(#arrow)"}
              />
            );
          })}
          <defs>
            <marker id="arrow" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="6" markerHeight="6" orient="auto">
              <path d="M0 0 L10 5 L0 10 z" fill="rgba(255,255,255,0.3)" />
            </marker>
            <marker id="arrowF" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="6" markerHeight="6" orient="auto">
              <path d="M0 0 L10 5 L0 10 z" fill="#22d3ee" />
            </marker>
            <marker id="arrowB" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="6" markerHeight="6" orient="auto">
              <path d="M0 0 L10 5 L0 10 z" fill="#f43f5e" />
            </marker>
          </defs>
          {NODES.map((n) => {
            const hot = fHL.has(n.id) || bHL.has(n.id);
            const fill = bHL.has(n.id) ? "rgba(244,63,94,0.2)"
              : fHL.has(n.id) ? "rgba(34,211,238,0.2)"
              : "rgba(255,255,255,0.05)";
            const stroke = bHL.has(n.id) ? "#f43f5e" : fHL.has(n.id) ? "#22d3ee" : "rgba(255,255,255,0.25)";
            return (
              <g key={n.id}>
                <rect x={n.x - 70} y={n.y - 22} width={140} height={44} rx={8}
                  fill={fill} stroke={stroke} strokeWidth={hot ? 2 : 1} />
                <text x={n.x} y={n.y - 4} textAnchor="middle" fontSize={11} fill="#e5e9f5" fontFamily="monospace">
                  {n.label}
                </text>
                <text x={n.x} y={n.y + 14} textAnchor="middle" fontSize={10} fill="rgba(255,255,255,0.55)" fontFamily="monospace">
                  val={valueOf[n.id].toFixed(2)} ∂L/∂{n.id}={gradOf[n.id].toFixed(2)}
                </text>
              </g>
            );
          })}
          <text x={140} y={270} fontSize={10} fill="rgba(34,211,238,0.6)">cyan = forward this step</text>
          <text x={400} y={270} fontSize={10} fill="rgba(244,63,94,0.6)">red = backward this step</text>
        </svg>
      </div>

      <div className="space-y-3">
        <div className="card">
          <div className="text-sm font-medium mb-1">Step {step + 1} / {steps.length}: {cur.label}</div>
          <div className="text-sm text-muted leading-relaxed">{cur.text}</div>
          <div className="flex gap-2 mt-3">
            <button className="btn" disabled={step === 0} onClick={() => setStep(step - 1)}>← Back</button>
            <button className="btn"
              disabled={step === steps.length - 1}
              onClick={() => setStep(step + 1)}>Next →</button>
            <button className="btn" onClick={() => setStep(0)}>Restart</button>
          </div>
        </div>
        <div className="card">
          <div className="text-xs text-muted mb-2">Try different inputs:</div>
          <div className="grid grid-cols-3 gap-2 text-xs">
            <Slider label="x" v={x} setV={setX} min={-5} max={5} step={0.1} />
            <Slider label="y" v={y} setV={setY} min={-5} max={5} step={0.1} />
            <Slider label="z" v={z} setV={setZ} min={-5} max={5} step={0.1} />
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
        <span className="font-mono text-ink">{v.toFixed(1)}</span>
      </div>
      <input type="range" min={min} max={max} step={step} value={v}
        onChange={(e) => setV(Number(e.target.value))} className="w-full" />
    </label>
  );
}
