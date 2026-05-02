"use client";
import { useState } from "react";

export function SwinWindows() {
  const [layer, setLayer] = useState<0 | 1>(0); // 0 = W-MSA, 1 = SW-MSA
  const GRID = 8; // 8x8 patches
  const W = 4;    // window size
  const shift = W / 2;

  const cellSize = 44;
  const totalSize = GRID * cellSize;

  // Compute window id for each cell, given layer
  function windowId(r: number, c: number): string {
    if (layer === 0) {
      const wr = Math.floor(r / W);
      const wc = Math.floor(c / W);
      return `${wr}-${wc}`;
    } else {
      // Shifted: subtract shift, then floor (with wrap to model virtual windows)
      const rr = (r - shift + GRID) % GRID;
      const cc = (c - shift + GRID) % GRID;
      const wr = Math.floor(rr / W);
      const wc = Math.floor(cc / W);
      return `s-${wr}-${wc}`;
    }
  }

  // map window id → color
  function colorForWindow(id: string): string {
    const palette = [
      "rgba(124, 92, 255, 0.35)", // accent purple
      "rgba(34, 211, 238, 0.35)", // accent cyan
      "rgba(244, 114, 182, 0.35)", // pink
      "rgba(250, 204, 21, 0.30)",  // amber
    ];
    let h = 0;
    for (const ch of id) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
    return palette[h % palette.length];
  }

  return (
    <div className="grid md:grid-cols-[1.2fr_1fr] gap-4">
      <div className="card">
        <div className="flex items-center gap-2 mb-3">
          <div className="text-sm font-medium">
            {layer === 0 ? "Layer ℓ: regular windows (W-MSA)" : "Layer ℓ+1: shifted windows (SW-MSA)"}
          </div>
          <div className="ml-auto flex gap-1">
            <button
              className={`btn ${layer === 0 ? "border-accent/60 bg-accent/10" : ""}`}
              onClick={() => setLayer(0)}
            >
              W-MSA
            </button>
            <button
              className={`btn ${layer === 1 ? "border-accent/60 bg-accent/10" : ""}`}
              onClick={() => setLayer(1)}
            >
              SW-MSA
            </button>
          </div>
        </div>

        <div className="inline-block relative mx-auto">
          <svg width={totalSize} height={totalSize} className="block">
            {/* cells */}
            {Array.from({ length: GRID }).map((_, r) =>
              Array.from({ length: GRID }).map((__, c) => {
                const id = windowId(r, c);
                return (
                  <g key={`${r}-${c}`}>
                    <rect
                      x={c * cellSize} y={r * cellSize}
                      width={cellSize - 1} height={cellSize - 1}
                      fill={colorForWindow(id)}
                      stroke="rgba(255,255,255,0.08)"
                    />
                    <text
                      x={c * cellSize + cellSize / 2}
                      y={r * cellSize + cellSize / 2 + 4}
                      textAnchor="middle"
                      fontSize={10}
                      fill="rgba(255,255,255,0.4)"
                      fontFamily="monospace"
                    >
                      {r * GRID + c}
                    </text>
                  </g>
                );
              })
            )}

            {/* Regular window boundaries */}
            {layer === 0 && Array.from({ length: GRID / W + 1 }).map((_, i) => (
              <g key={i}>
                <line x1={0} x2={totalSize} y1={i * W * cellSize} y2={i * W * cellSize}
                  stroke="white" strokeWidth={2} />
                <line y1={0} y2={totalSize} x1={i * W * cellSize} x2={i * W * cellSize}
                  stroke="white" strokeWidth={2} />
              </g>
            ))}

            {/* Shifted window boundaries (dashed, shifted by shift*cellSize) */}
            {layer === 1 && Array.from({ length: GRID / W + 2 }).map((_, i) => {
              const x = (i * W - shift) * cellSize;
              if (x < 0 || x > totalSize) return null;
              return (
                <g key={i}>
                  <line x1={0} x2={totalSize} y1={x} y2={x}
                    stroke="#22d3ee" strokeWidth={2} strokeDasharray="4 3" />
                  <line y1={0} y2={totalSize} x1={x} x2={x}
                    stroke="#22d3ee" strokeWidth={2} strokeDasharray="4 3" />
                </g>
              );
            })}
          </svg>
        </div>

        <div className="text-xs text-muted mt-3">
          Same 8×8 patch grid. Toggle layers: windows in layer ℓ are the solid white rectangles; windows in layer
          ℓ+1 shift by half a window so tokens across old boundaries now chat inside new windows.
        </div>
      </div>

      <div className="space-y-3">
        <div className="card">
          <div className="text-sm font-medium mb-2">Why shift?</div>
          <div className="text-sm text-muted leading-relaxed">
            Window attention is cheap — attention is O(W² · W²) per window — but without shifting, two windows
            <em> never </em> talk to each other. Shifting by W/2 every other layer creates new windows that span
            old boundaries, so information diffuses across the image after a few layers.
          </div>
        </div>
        <div className="card">
          <div className="text-sm font-medium mb-2">Complexity comparison</div>
          <table className="text-xs w-full font-mono">
            <tbody>
              <tr><td className="text-muted">Full self-attn</td><td className="text-right text-bad">O((hw)²·d)</td></tr>
              <tr><td className="text-muted">Window attn</td><td className="text-right text-good">O(W² · hw · d)</td></tr>
            </tbody>
          </table>
          <div className="text-xs text-muted mt-2">
            Linear in image area once W is fixed. That's why Swin can handle 1024×1024 images.
          </div>
        </div>
      </div>
    </div>
  );
}
