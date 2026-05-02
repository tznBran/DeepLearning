"use client";
import { useState, useMemo } from "react";

// Synthesize illustrative training-error vs depth curves modeled after Fig. 4 of the ResNet paper.
// Plain net error climbs past 30 layers; ResNet keeps falling.
function plainErr(depth: number): number {
  // A bumpy curve that gets WORSE past 30 layers
  const base = 12 + Math.max(0, (depth - 20) * 0.45) + Math.max(0, (depth - 50) * 0.7);
  return Math.min(40, base);
}
function resnetErr(depth: number): number {
  // Decreasing log-ish curve
  return Math.max(3.5, 14 - Math.log2(depth) * 1.6);
}

// Forward gradient norm at the input layer, after L layers, simplified illustration:
function gradNorm(depth: number, useSkip: boolean): number {
  if (useSkip) {
    // Identity term keeps grads alive — slow decay
    return Math.exp(-depth / 200);
  } else {
    // Repeated multiplication by ~0.95
    return Math.pow(0.95, depth);
  }
}

export function ResNetGradient() {
  const [depth, setDepth] = useState(50);
  const [skip, setSkip] = useState(true);

  const xs = useMemo(() => Array.from({ length: 16 }, (_, i) => 6 + i * 10), []); // 6, 16, 26, …, 156
  const series = useMemo(() => xs.map((d) => ({
    d,
    plain: plainErr(d),
    res: resnetErr(d),
  })), [xs]);

  const W = 480, H = 200;
  const xMin = 0, xMax = 160, yMin = 0, yMax = 40;
  const xToPx = (x: number) => 30 + ((x - xMin) / (xMax - xMin)) * (W - 50);
  const yToPx = (y: number) => H - 25 - ((y - yMin) / (yMax - yMin)) * (H - 40);

  const plainPath = series.map((s, i) => `${i === 0 ? "M" : "L"} ${xToPx(s.d).toFixed(1)} ${yToPx(s.plain).toFixed(1)}`).join(" ");
  const resPath = series.map((s, i) => `${i === 0 ? "M" : "L"} ${xToPx(s.d).toFixed(1)} ${yToPx(s.res).toFixed(1)}`).join(" ");

  const gnPlain = gradNorm(depth, false);
  const gnRes = gradNorm(depth, true);

  return (
    <div className="grid md:grid-cols-2 gap-4">
      {/* Curves */}
      <div className="card">
        <div className="text-sm font-medium mb-2">Training error vs depth (illustrative)</div>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
          {/* axes */}
          <line x1={30} y1={H - 25} x2={W - 20} y2={H - 25} stroke="rgba(255,255,255,0.2)" />
          <line x1={30} y1={15} x2={30} y2={H - 25} stroke="rgba(255,255,255,0.2)" />
          {/* gridlines */}
          {[10, 20, 30, 40].map((y) => (
            <g key={y}>
              <line x1={30} x2={W - 20} y1={yToPx(y)} y2={yToPx(y)} stroke="rgba(255,255,255,0.05)" />
              <text x={5} y={yToPx(y) + 3} fontSize={9} fill="rgba(255,255,255,0.4)">{y}%</text>
            </g>
          ))}
          {[20, 60, 100, 140].map((x) => (
            <text key={x} x={xToPx(x) - 6} y={H - 10} fontSize={9} fill="rgba(255,255,255,0.4)">{x}</text>
          ))}
          {/* lines */}
          <path d={plainPath} fill="none" stroke="#f87171" strokeWidth={2} />
          <path d={resPath} fill="none" stroke="#7c5cff" strokeWidth={2} />
          {/* depth marker */}
          <line x1={xToPx(depth)} x2={xToPx(depth)} y1={15} y2={H - 25} stroke="rgba(34,211,238,0.6)" strokeDasharray="3 3" />
          <circle cx={xToPx(depth)} cy={yToPx(plainErr(depth))} r={4} fill="#f87171" />
          <circle cx={xToPx(depth)} cy={yToPx(resnetErr(depth))} r={4} fill="#7c5cff" />
          {/* legend */}
          <g>
            <rect x={W - 130} y={20} width={10} height={10} fill="#f87171" />
            <text x={W - 115} y={29} fontSize={10} fill="rgba(255,255,255,0.7)">Plain net</text>
            <rect x={W - 130} y={36} width={10} height={10} fill="#7c5cff" />
            <text x={W - 115} y={45} fontSize={10} fill="rgba(255,255,255,0.7)">ResNet</text>
          </g>
        </svg>
        <div className="text-xs text-muted mt-2">
          Plain CNNs degrade past ~30 layers — deeper means <em>worse</em>. ResNets don't.
        </div>
      </div>

      {/* Gradient flow */}
      <div className="card">
        <div className="text-sm font-medium mb-2">Gradient flow at depth {depth}</div>
        <div className="flex gap-3 mb-2">
          <label className="flex items-center gap-2 text-sm">
            <input type="checkbox" checked={skip} onChange={(e) => setSkip(e.target.checked)} />
            Skip connections on
          </label>
          <label className="text-xs text-muted flex items-center gap-2 ml-auto">
            depth: <span className="font-mono text-ink">{depth}</span>
            <input type="range" min={6} max={156} step={2} value={depth} onChange={(e) => setDepth(Number(e.target.value))} />
          </label>
        </div>
        <div className="space-y-2 text-xs">
          <div>
            <div className="flex justify-between font-mono">
              <span>Plain  ‖∂L/∂x_0‖</span>
              <span className="text-bad">{gnPlain.toExponential(2)}</span>
            </div>
            <div className="h-2 rounded bg-white/10 overflow-hidden mt-1">
              <div className="h-full bg-bad" style={{ width: `${Math.max(2, gnPlain * 100)}%` }} />
            </div>
          </div>
          <div>
            <div className="flex justify-between font-mono">
              <span>ResNet ‖∂L/∂x_0‖</span>
              <span className="text-good">{gnRes.toExponential(2)}</span>
            </div>
            <div className="h-2 rounded bg-white/10 overflow-hidden mt-1">
              <div className="h-full bg-good" style={{ width: `${Math.max(2, gnRes * 100)}%` }} />
            </div>
          </div>
        </div>
        <div className="text-xs text-muted mt-3">
          Repeated multiplication by ~0.95 across {depth} layers ≈ {gnPlain.toExponential(2)} for the plain net.
          The identity skip in a ResNet keeps the gradient near 1.
        </div>
      </div>
    </div>
  );
}
