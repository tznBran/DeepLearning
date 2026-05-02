"use client";
import { useState, useMemo, useRef, useEffect } from "react";

// Two linked visualizations in one component:
//  1) Reparameterization: pick μ, σ, see z = μ + σε sampled as cloud.
//  2) Latent walk: hover a 2D latent grid to decode a synthetic "digit"-like glyph via a procedural decoder.

function procDecode(z0: number, z1: number, size = 32): number[][] {
  // Synthesize a grayscale 32×32 "digit-like" glyph whose shape depends on (z0, z1).
  const img: number[][] = [];
  for (let r = 0; r < size; r++) {
    const row: number[] = [];
    for (let c = 0; c < size; c++) {
      const x = (c - size / 2) / (size / 2);
      const y = (r - size / 2) / (size / 2);

      // Two warped sine modes; z0 bends horizontally, z1 vertically
      const bend = Math.sin((x + 0.4 * z0) * 3 + z1) * Math.cos((y - 0.4 * z1) * 3 + z0);
      // Ring component centered near origin, radius varies with |z|
      const radius = 0.55 + 0.12 * z1;
      const d = Math.sqrt(x * x + y * y);
      const ring = Math.exp(-40 * Math.pow(d - radius, 2));
      // Stroke slashes
      const slash = Math.exp(-10 * Math.pow(y - 0.3 * z0 * x, 2)) * 0.6;
      const v = Math.max(0, 0.45 * ring + 0.55 * slash + 0.25 * bend + 0.1);
      row.push(Math.min(1, v));
    }
    img.push(row);
  }
  return img;
}

function seedRand(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 2 ** 32;
  };
}
function randn(r: () => number): number {
  const u = Math.max(1e-9, r());
  const v = r();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

export function VAELatent() {
  // Reparam trick panel
  const [mu0, setMu0] = useState(0.3);
  const [mu1, setMu1] = useState(-0.2);
  const [sig0, setSig0] = useState(0.3);
  const [sig1, setSig1] = useState(0.3);

  // Latent walk panel
  const [hover, setHover] = useState<[number, number] | null>(null);

  const SAMPLES = 120;
  const samples = useMemo(() => {
    const r = seedRand(17);
    const pts: [number, number][] = [];
    for (let i = 0; i < SAMPLES; i++) {
      const e0 = randn(r);
      const e1 = randn(r);
      pts.push([mu0 + sig0 * e0, mu1 + sig1 * e1]);
    }
    return pts;
  }, [mu0, mu1, sig0, sig1]);

  const reparamCanvasRef = useRef<HTMLCanvasElement>(null);
  const CANVAS = 260;

  useEffect(() => {
    const c = reparamCanvasRef.current;
    if (!c) return;
    const ctx = c.getContext("2d"); if (!ctx) return;
    ctx.fillStyle = "#0b0d14"; ctx.fillRect(0, 0, CANVAS, CANVAS);
    // axes
    ctx.strokeStyle = "rgba(255,255,255,0.08)";
    ctx.beginPath(); ctx.moveTo(CANVAS / 2, 0); ctx.lineTo(CANVAS / 2, CANVAS);
    ctx.moveTo(0, CANVAS / 2); ctx.lineTo(CANVAS, CANVAS / 2); ctx.stroke();
    // Prior circle (N(0,I) ~ 2σ contour)
    ctx.strokeStyle = "rgba(34, 211, 238, 0.35)";
    ctx.beginPath();
    ctx.arc(CANVAS / 2, CANVAS / 2, (2 / 3) * (CANVAS / 2), 0, 2 * Math.PI);
    ctx.setLineDash([3, 3]);
    ctx.stroke();
    ctx.setLineDash([]);
    // Samples
    ctx.fillStyle = "rgba(124, 92, 255, 0.6)";
    for (const [x, y] of samples) {
      const px = CANVAS / 2 + x * (CANVAS / 3);
      const py = CANVAS / 2 - y * (CANVAS / 3);
      ctx.beginPath(); ctx.arc(px, py, 3, 0, 2 * Math.PI); ctx.fill();
    }
    // μ marker
    ctx.fillStyle = "#22d3ee";
    const mpx = CANVAS / 2 + mu0 * (CANVAS / 3);
    const mpy = CANVAS / 2 - mu1 * (CANVAS / 3);
    ctx.beginPath(); ctx.arc(mpx, mpy, 5, 0, 2 * Math.PI); ctx.fill();
  }, [samples, mu0, mu1]);

  // Latent walk grid
  const GRID = 9;
  const STEP = 2.0 / (GRID - 1);

  return (
    <div className="grid md:grid-cols-2 gap-4">
      {/* Reparameterization */}
      <div className="card">
        <div className="text-sm font-medium mb-2">Reparameterization trick</div>
        <canvas
          ref={reparamCanvasRef}
          width={CANVAS}
          height={CANVAS}
          className="rounded-lg border border-white/10 mx-auto block"
        />
        <div className="grid grid-cols-2 gap-2 mt-3 text-xs">
          <Slider label="μ₀" v={mu0} setV={setMu0} min={-1} max={1} step={0.05} />
          <Slider label="μ₁" v={mu1} setV={setMu1} min={-1} max={1} step={0.05} />
          <Slider label="σ₀" v={sig0} setV={setSig0} min={0.05} max={0.8} step={0.05} />
          <Slider label="σ₁" v={sig1} setV={setSig1} min={0.05} max={0.8} step={0.05} />
        </div>
        <div className="text-xs text-muted mt-3 leading-relaxed">
          <span className="text-accent2">Cyan dashed ring:</span> the prior N(0, I).{" "}
          <span className="text-accent">Purple dots:</span> samples z = μ + σ⊙ε, ε∼N(0,I). Gradients flow
          through μ, σ — not ε.
        </div>
      </div>

      {/* Latent walk */}
      <div className="card">
        <div className="text-sm font-medium mb-2">2D latent walk · procedural decoder</div>
        <div className="inline-block mx-auto">
          <div className="inline-grid" style={{ gridTemplateColumns: `repeat(${GRID}, 1fr)` }}>
            {Array.from({ length: GRID }).flatMap((_, r) =>
              Array.from({ length: GRID }).map((__, c) => {
                const z0 = -1 + c * STEP;
                const z1 = 1 - r * STEP;
                const img = procDecode(z0, z1, 24);
                return (
                  <Thumbnail
                    key={`${r}-${c}`}
                    img={img}
                    onEnter={() => setHover([z0, z1])}
                  />
                );
              })
            )}
          </div>
        </div>
        <div className="text-xs text-muted mt-2">
          Hover a cell: z₀ = {hover ? hover[0].toFixed(2) : "—"}, z₁ = {hover ? hover[1].toFixed(2) : "—"}.
          Smooth walks across the grid show the decoder morphs smoothly — that's the whole point of the KL
          regularizer.
        </div>
      </div>
    </div>
  );
}

function Thumbnail({ img, onEnter }: { img: number[][]; onEnter: () => void }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    const s = img.length;
    c.width = s; c.height = s;
    const data = ctx.createImageData(s, s);
    for (let r = 0; r < s; r++) {
      for (let col = 0; col < s; col++) {
        const g = Math.round(img[r][col] * 255);
        const idx = (r * s + col) * 4;
        data.data[idx] = g; data.data[idx + 1] = g; data.data[idx + 2] = g; data.data[idx + 3] = 255;
      }
    }
    ctx.putImageData(data, 0, 0);
  }, [img]);
  return (
    <canvas
      ref={ref}
      onMouseEnter={onEnter}
      style={{ width: 40, height: 40, imageRendering: "pixelated" }}
      className="border border-white/5 hover:border-accent/60 transition"
    />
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
      <input
        type="range" min={min} max={max} step={step} value={v}
        onChange={(e) => setV(Number(e.target.value))}
        className="w-full"
      />
    </label>
  );
}
