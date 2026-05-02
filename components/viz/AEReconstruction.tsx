"use client";
import { useState, useMemo, useRef, useEffect } from "react";
import { RotateCcw } from "lucide-react";

const SIZE = 28;
const N = SIZE * SIZE;

// Build a small fixed dictionary of "MNIST-like" patterns and project the input image
// onto the top-k components — a stand-in for what an autoencoder learns. With k = bottleneck
// dimension, this gives a faithful "reconstruction quality vs. bottleneck" demonstration.

type Img = number[]; // length N, values 0..1

function makeDigit(seed: number): Img {
  // Procedural strokes that look digit-ish, parameterized by seed.
  const r = seedRand(seed);
  const img = new Array(N).fill(0);
  // Base curve: a Bezier-like stroke with thickness
  const cx0 = 6 + r() * 4, cy0 = 6 + r() * 4;
  const cx1 = SIZE - 6 - r() * 4, cy1 = SIZE - 6 - r() * 4;
  const mx = SIZE / 2 + (r() - 0.5) * 8, my = SIZE / 2 + (r() - 0.5) * 8;
  for (let t = 0; t <= 1; t += 0.005) {
    const px = (1 - t) * (1 - t) * cx0 + 2 * (1 - t) * t * mx + t * t * cx1;
    const py = (1 - t) * (1 - t) * cy0 + 2 * (1 - t) * t * my + t * t * cy1;
    splat(img, px, py, 1.6);
  }
  // Maybe add a second stroke
  if (r() > 0.4) {
    const a = 6 + r() * 4, b = 6 + r() * 4;
    const c = SIZE - 6 - r() * 4, d = SIZE - 6 - r() * 4;
    for (let t = 0; t <= 1; t += 0.01) {
      splat(img, a + t * (c - a), b + t * (d - b), 1.4);
    }
  }
  // Normalize
  const max = Math.max(...img);
  for (let i = 0; i < N; i++) img[i] = Math.min(1, img[i] / Math.max(0.4, max));
  return img;
}
function splat(img: Img, x: number, y: number, radius: number) {
  const x0 = Math.max(0, Math.floor(x - radius));
  const x1 = Math.min(SIZE - 1, Math.ceil(x + radius));
  const y0 = Math.max(0, Math.floor(y - radius));
  const y1 = Math.min(SIZE - 1, Math.ceil(y + radius));
  for (let yy = y0; yy <= y1; yy++) {
    for (let xx = x0; xx <= x1; xx++) {
      const d = Math.sqrt((xx - x) ** 2 + (yy - y) ** 2);
      const v = Math.max(0, 1 - d / radius);
      img[yy * SIZE + xx] = Math.min(1, img[yy * SIZE + xx] + v * 0.6);
    }
  }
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

// Build a small "PCA basis" from many synthetic digits.
function buildBasis(numComponents: number): Img[] {
  // Start from a set of training images and run a Gram-Schmidt-on-residuals greedy SVD-ish thing.
  // For viz it's enough; we don't need true SVD.
  const train: Img[] = [];
  for (let i = 0; i < 64; i++) train.push(makeDigit(100 + i));
  // Center
  const mean = new Array(N).fill(0);
  for (const t of train) for (let i = 0; i < N; i++) mean[i] += t[i] / train.length;
  const centered = train.map((t) => t.map((v, i) => v - mean[i]));
  // Greedy power iteration for top-k components
  const basis: Img[] = [];
  const data = centered.map((r) => r.slice());
  for (let k = 0; k < numComponents; k++) {
    // Pick the residual with largest norm as init
    let bestIdx = 0, bestNorm = 0;
    for (let i = 0; i < data.length; i++) {
      let s = 0;
      for (let j = 0; j < N; j++) s += data[i][j] * data[i][j];
      if (s > bestNorm) { bestNorm = s; bestIdx = i; }
    }
    if (bestNorm < 1e-9) break;
    let v = data[bestIdx].slice();
    // Power iteration: 5 steps of v ← Σ_x (x·v) x then normalize
    for (let it = 0; it < 5; it++) {
      const newV = new Array(N).fill(0);
      for (const x of data) {
        let dot = 0;
        for (let j = 0; j < N; j++) dot += x[j] * v[j];
        for (let j = 0; j < N; j++) newV[j] += dot * x[j];
      }
      let nrm = 0;
      for (let j = 0; j < N; j++) nrm += newV[j] * newV[j];
      nrm = Math.sqrt(nrm) || 1;
      for (let j = 0; j < N; j++) newV[j] /= nrm;
      v = newV;
    }
    basis.push(v);
    // Deflate
    for (const x of data) {
      let dot = 0;
      for (let j = 0; j < N; j++) dot += x[j] * v[j];
      for (let j = 0; j < N; j++) x[j] -= dot * v[j];
    }
  }
  // Stash mean as the first "vector" but we keep it separate
  (basis as any).mean = mean;
  return basis;
}

// Encode/decode using a basis with k components
function encodeDecode(img: Img, basis: Img[], k: number): Img {
  const mean = (basis as any).mean as Img;
  const centered = img.map((v, i) => v - mean[i]);
  const out = mean.slice();
  for (let c = 0; c < Math.min(k, basis.length); c++) {
    const b = basis[c];
    let dot = 0;
    for (let j = 0; j < N; j++) dot += centered[j] * b[j];
    for (let j = 0; j < N; j++) out[j] += dot * b[j];
  }
  return out.map((v) => Math.max(0, Math.min(1, v)));
}

export function AEReconstruction() {
  const [bottleneck, setBottleneck] = useState(16);
  const [noise, setNoise] = useState(0);
  const [seed, setSeed] = useState(7);

  // Build basis once for max k = 64
  const basis = useMemo(() => buildBasis(64), []);

  const clean = useMemo(() => makeDigit(seed), [seed]);
  const noisy = useMemo(() => {
    if (noise === 0) return clean;
    const r = seedRand(seed * 31 + 1);
    return clean.map((v) => Math.max(0, Math.min(1, v + noise * randn(r))));
  }, [clean, noise, seed]);
  const recon = useMemo(() => encodeDecode(noisy, basis, bottleneck), [noisy, basis, bottleneck]);

  // MSE between clean and reconstruction (denoising view)
  const mse = useMemo(() => {
    let s = 0;
    for (let i = 0; i < N; i++) s += (clean[i] - recon[i]) ** 2;
    return s / N;
  }, [clean, recon]);

  return (
    <div className="grid md:grid-cols-[1fr_1fr] gap-4">
      <div className="card">
        <div className="grid grid-cols-3 gap-3">
          <Tile img={clean} label="Original" />
          <Tile img={noisy} label={noise > 0 ? "Noisy input" : "Input"} />
          <Tile img={recon} label="Reconstruction" />
        </div>
        <div className="mt-3 text-xs grid grid-cols-3 gap-2">
          <Stat label="Bottleneck" value={`${bottleneck}-d`} color="text-accent" />
          <Stat label="Compression" value={`${(N / bottleneck).toFixed(0)}×`} color="text-accent2" />
          <Stat label="MSE vs clean" value={mse.toFixed(4)} color={mse < 0.01 ? "text-good" : mse < 0.05 ? "text-warn" : "text-bad"} />
        </div>
      </div>

      <div className="card space-y-3">
        <label className="block">
          <div className="text-xs text-muted mb-1 flex justify-between">
            <span>Bottleneck dim</span>
            <span className="font-mono text-ink">{bottleneck}</span>
          </div>
          <input type="range" min={1} max={64} value={bottleneck}
            onChange={(e) => setBottleneck(Number(e.target.value))} className="w-full" />
        </label>
        <label className="block">
          <div className="text-xs text-muted mb-1 flex justify-between">
            <span>Input noise (denoising AE)</span>
            <span className="font-mono text-ink">{noise.toFixed(2)}</span>
          </div>
          <input type="range" min={0} max={0.5} step={0.02} value={noise}
            onChange={(e) => setNoise(Number(e.target.value))} className="w-full" />
        </label>
        <button className="btn" onClick={() => setSeed((s) => s + 1)}>
          <RotateCcw className="h-4 w-4" /> New input
        </button>
        <div className="text-xs text-muted leading-relaxed pt-2 border-t border-white/5">
          The reconstruction uses the top-{bottleneck} learned components — exactly what a linear autoencoder
          discovers. Drop the bottleneck to 2 and watch detail collapse; raise it to 64 and reconstruction
          becomes near-perfect. Add noise to see the AE clean it up.
        </div>
      </div>
    </div>
  );
}

function Tile({ img, label }: { img: number[]; label: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current; if (!c) return;
    const ctx = c.getContext("2d"); if (!ctx) return;
    const data = ctx.createImageData(SIZE, SIZE);
    for (let i = 0; i < N; i++) {
      const g = Math.round(img[i] * 255);
      const idx = i * 4;
      data.data[idx] = g; data.data[idx + 1] = g; data.data[idx + 2] = g; data.data[idx + 3] = 255;
    }
    ctx.putImageData(data, 0, 0);
  }, [img]);
  return (
    <div className="text-center">
      <canvas ref={ref} width={SIZE} height={SIZE}
        style={{ width: "100%", aspectRatio: "1", imageRendering: "pixelated" }}
        className="border border-white/10 rounded" />
      <div className="text-[10px] text-muted mt-1">{label}</div>
    </div>
  );
}
function Stat({ label, value, color }: { label: string; value: string; color: string }) {
  return (
    <div className="rounded-lg border border-white/10 bg-panel2/40 p-2">
      <div className="text-[10px] uppercase tracking-widest text-muted">{label}</div>
      <div className={`font-mono text-sm ${color}`}>{value}</div>
    </div>
  );
}
