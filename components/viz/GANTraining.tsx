"use client";
import { useState, useEffect, useMemo, useRef } from "react";
import { Play, Pause, RotateCcw } from "lucide-react";

type Dist = "ring" | "moons" | "grid";

const N_REAL = 300;
const N_FAKE = 300;
const CANVAS = 360;

function seedRand(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 2 ** 32;
  };
}
function randn(r: () => number): number {
  // Box-Muller
  const u = Math.max(1e-9, r());
  const v = r();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function sampleReal(dist: Dist, seed: number): [number, number][] {
  const r = seedRand(seed);
  const pts: [number, number][] = [];
  for (let i = 0; i < N_REAL; i++) {
    if (dist === "ring") {
      const theta = r() * 2 * Math.PI;
      const radius = 0.6 + 0.03 * randn(r);
      pts.push([radius * Math.cos(theta), radius * Math.sin(theta)]);
    } else if (dist === "moons") {
      const top = r() > 0.5;
      const t = r() * Math.PI;
      const cx = top ? -0.15 : 0.15;
      const cy = top ? 0.1 : -0.1;
      const x = 0.5 * Math.cos(t) * (top ? 1 : -1) + cx + 0.03 * randn(r);
      const y = 0.5 * Math.sin(t) * (top ? 1 : -1) + cy + 0.03 * randn(r);
      pts.push([x, y]);
    } else {
      const gx = Math.floor(r() * 3) - 1;
      const gy = Math.floor(r() * 3) - 1;
      pts.push([0.5 * gx + 0.05 * randn(r), 0.5 * gy + 0.05 * randn(r)]);
    }
  }
  return pts;
}

// Simulate G(z, step): start from standard normal noise, gradually transform
// toward the real distribution with controllable "mode collapse" behavior.
function sampleFake(
  dist: Dist,
  step: number,    // 0..1 training progress
  collapse: number, // 0..1 extent of mode collapse
  seed: number
): [number, number][] {
  const r = seedRand(seed);
  const pts: [number, number][] = [];
  const progress = Math.min(1, step);
  for (let i = 0; i < N_FAKE; i++) {
    const z0 = randn(r) * 1.0;
    const z1 = randn(r) * 1.0;
    // Target for this z (in real distribution)
    let tx: number, ty: number;
    if (dist === "ring") {
      const theta = Math.atan2(z1, z0) + 0.2 * randn(r);
      const radius = 0.6 + 0.02 * randn(r);
      tx = radius * Math.cos(theta);
      ty = radius * Math.sin(theta);
    } else if (dist === "moons") {
      const top = z0 > 0;
      const t = (Math.atan2(z1, Math.abs(z0)) + Math.PI / 2) % Math.PI;
      const cx = top ? -0.15 : 0.15;
      const cy = top ? 0.1 : -0.1;
      tx = 0.5 * Math.cos(t) * (top ? 1 : -1) + cx + 0.03 * randn(r);
      ty = 0.5 * Math.sin(t) * (top ? 1 : -1) + cy + 0.03 * randn(r);
    } else {
      const gx = Math.sign(z0) * (Math.abs(z0) > 0.6 ? 1 : 0);
      const gy = Math.sign(z1) * (Math.abs(z1) > 0.6 ? 1 : 0);
      tx = 0.5 * gx + 0.04 * randn(r);
      ty = 0.5 * gy + 0.04 * randn(r);
    }
    // Mode-collapse override: squeeze toward a single mode
    if (collapse > 0) {
      let cx = 0, cy = 0;
      if (dist === "ring") { cx = 0.6; cy = 0; }
      if (dist === "moons") { cx = -0.5; cy = 0.1; }
      if (dist === "grid") { cx = 0.5; cy = 0.5; }
      tx = tx * (1 - collapse) + cx * collapse;
      ty = ty * (1 - collapse) + cy * collapse;
    }
    // Interpolate from Gaussian (step=0) to target (step=1)
    const noise = 0.15 * randn(r) * (1 - progress);
    pts.push([
      z0 * 0.4 * (1 - progress) + tx * progress + noise,
      z1 * 0.4 * (1 - progress) + ty * progress + noise,
    ]);
  }
  return pts;
}

function worldToPx(x: number, y: number): [number, number] {
  // World [-1.2, 1.2] → canvas 0..CANVAS
  const cx = ((x + 1.2) / 2.4) * CANVAS;
  const cy = ((-y + 1.2) / 2.4) * CANVAS;
  return [cx, cy];
}

export function GANTraining() {
  const [dist, setDist] = useState<Dist>("ring");
  const [collapse, setCollapse] = useState(0);
  const [step, setStep] = useState(0); // 0..100
  const [playing, setPlaying] = useState(false);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const realPts = useMemo(() => sampleReal(dist, 42), [dist]);
  const fakePts = useMemo(() => sampleFake(dist, step / 100, collapse, 7), [dist, step, collapse]);

  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => {
      setStep((s) => {
        if (s >= 100) { setPlaying(false); return 100; }
        return s + 2;
      });
    }, 60);
    return () => clearInterval(id);
  }, [playing]);

  useEffect(() => {
    const c = canvasRef.current;
    if (!c) return;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    ctx.fillStyle = "#0b0d14";
    ctx.fillRect(0, 0, CANVAS, CANVAS);
    // axes
    ctx.strokeStyle = "rgba(255,255,255,0.05)";
    ctx.beginPath();
    ctx.moveTo(CANVAS / 2, 0); ctx.lineTo(CANVAS / 2, CANVAS);
    ctx.moveTo(0, CANVAS / 2); ctx.lineTo(CANVAS, CANVAS / 2);
    ctx.stroke();
    // real (cyan)
    ctx.fillStyle = "rgba(34, 211, 238, 0.6)";
    for (const [x, y] of realPts) {
      const [px, py] = worldToPx(x, y);
      ctx.beginPath(); ctx.arc(px, py, 3, 0, 2 * Math.PI); ctx.fill();
    }
    // fake (purple)
    ctx.fillStyle = "rgba(124, 92, 255, 0.65)";
    for (const [x, y] of fakePts) {
      const [px, py] = worldToPx(x, y);
      ctx.beginPath(); ctx.arc(px, py, 3, 0, 2 * Math.PI); ctx.fill();
    }
  }, [realPts, fakePts]);

  function reset() {
    setStep(0);
    setPlaying(false);
  }

  return (
    <div className="grid md:grid-cols-[auto_1fr] gap-4">
      <div className="card">
        <canvas ref={canvasRef} width={CANVAS} height={CANVAS} className="rounded-lg border border-white/10" />
        <div className="flex items-center gap-3 mt-2 text-xs">
          <span className="inline-flex items-center gap-1">
            <span className="inline-block w-2.5 h-2.5 rounded-full bg-accent2" /> Real data
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="inline-block w-2.5 h-2.5 rounded-full bg-accent" /> G(z)
          </span>
        </div>
      </div>

      <div className="space-y-3">
        <div className="card">
          <div className="text-sm font-medium mb-2">Target distribution</div>
          <div className="flex gap-2 flex-wrap">
            {(["ring", "moons", "grid"] as const).map((d) => (
              <button
                key={d}
                onClick={() => { setDist(d); setStep(0); }}
                className={`btn ${dist === d ? "border-accent/60 bg-accent/10" : ""}`}
              >
                {d}
              </button>
            ))}
          </div>
        </div>

        <div className="card">
          <div className="flex gap-2 flex-wrap mb-3">
            <button className="btn" onClick={() => setPlaying((p) => !p)}>
              {playing ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
              {playing ? "Pause" : "Train"}
            </button>
            <button className="btn" onClick={reset}>
              <RotateCcw className="h-4 w-4" /> Reset
            </button>
          </div>
          <label className="block mb-3">
            <div className="text-xs text-muted mb-1 flex justify-between">
              <span>Training progress</span>
              <span className="font-mono text-ink">{step}%</span>
            </div>
            <input
              type="range" min={0} max={100} value={step}
              onChange={(e) => { setPlaying(false); setStep(Number(e.target.value)); }}
              className="w-full"
            />
          </label>
          <label className="block">
            <div className="text-xs text-muted mb-1 flex justify-between">
              <span>Mode collapse (inject)</span>
              <span className="font-mono text-ink">{(collapse * 100).toFixed(0)}%</span>
            </div>
            <input
              type="range" min={0} max={1} step={0.05} value={collapse}
              onChange={(e) => setCollapse(Number(e.target.value))}
              className="w-full"
            />
          </label>
        </div>

        <div className="text-xs text-muted leading-relaxed">
          Scrub or hit Train. At <span className="font-mono">0%</span> the generator outputs pure noise; by{" "}
          <span className="font-mono">100%</span> its samples match the target. Push the collapse slider right to
          see G stop covering modes and pile all outputs on one spot — the infamous <em>mode collapse</em>.
        </div>
      </div>
    </div>
  );
}
