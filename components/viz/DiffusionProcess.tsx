"use client";
import { useState, useMemo, useEffect, useRef } from "react";
import { Play, Pause, RotateCcw, Zap } from "lucide-react";

const SIZE = 64;

type Schedule = "linear" | "cosine";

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

// Build a fixed "clean" image — a stylized scene
function makeCleanImage(seed: number): number[][][] {
  const img: number[][][] = [];
  for (let r = 0; r < SIZE; r++) {
    const row: number[][] = [];
    for (let c = 0; c < SIZE; c++) {
      const x = (c - SIZE / 2) / (SIZE / 2);
      const y = (r - SIZE / 2) / (SIZE / 2);
      // Sky gradient (top)
      let R = 0.4 + 0.1 * y, G = 0.6 + 0.05 * y, B = 0.9 + 0.05 * y;
      // Sun
      const sunD = Math.sqrt((x - 0.5) ** 2 + (y + 0.5) ** 2);
      if (sunD < 0.18) {
        const t = (0.18 - sunD) / 0.18;
        R = R * (1 - t) + 1.0 * t;
        G = G * (1 - t) + 0.9 * t;
        B = B * (1 - t) + 0.3 * t;
      }
      // Hills (bottom)
      const hillTop = -0.1 + 0.25 * Math.sin(x * 3 + 1) + 0.1 * Math.cos(x * 5);
      if (y > hillTop) {
        const depth = Math.min(1, (y - hillTop) / 1.1);
        R = 0.1 + 0.1 * depth;
        G = 0.35 + 0.25 * depth;
        B = 0.15 + 0.05 * depth;
      }
      // tiny grain
      const r2 = seedRand(seed + r * 1000 + c);
      const grain = (r2() - 0.5) * 0.03;
      row.push([
        Math.max(0, Math.min(1, R + grain)),
        Math.max(0, Math.min(1, G + grain)),
        Math.max(0, Math.min(1, B + grain)),
      ]);
    }
    img.push(row);
  }
  return img;
}

// Pre-generate a fixed noise field ε ~ N(0, I)
function makeNoise(seed: number): number[][][] {
  const r = seedRand(seed);
  const arr: number[][][] = [];
  for (let i = 0; i < SIZE; i++) {
    const row: number[][] = [];
    for (let j = 0; j < SIZE; j++) {
      row.push([randn(r), randn(r), randn(r)]);
    }
    arr.push(row);
  }
  return arr;
}

// Given schedule + t/T in [0, 1], compute ᾱ_t
function alphaBar(frac: number, schedule: Schedule): number {
  if (schedule === "linear") {
    // Integrate linear β: β_t = 1e-4..0.02
    // Approximate ᾱ(frac) via closed-form exponential decay
    const bMin = 1e-4, bMax = 0.02;
    const meanB = (bMin + bMax) / 2;
    // Reasonable approximation: ᾱ ~ exp(-T * meanB * frac) with T=1000
    return Math.exp(-1000 * meanB * frac);
  } else {
    // Cosine: ᾱ(t) = cos^2( (t/T + s) / (1 + s) * π/2 ), s = 0.008
    const s = 0.008;
    const f = (frac + s) / (1 + s);
    return Math.pow(Math.cos((f * Math.PI) / 2), 2);
  }
}

export function DiffusionProcess() {
  const [t, setT] = useState(0); // 0..100 (% of T)
  const [schedule, setSchedule] = useState<Schedule>("cosine");
  const [playing, setPlaying] = useState(false);
  const [direction, setDirection] = useState<"forward" | "reverse">("forward");
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const clean = useMemo(() => makeCleanImage(1), []);
  const noise = useMemo(() => makeNoise(9), []);

  // ᾱ at current t
  const aBar = useMemo(() => alphaBar(t / 100, schedule), [t, schedule]);
  const signal = Math.sqrt(aBar);
  const sigma = Math.sqrt(1 - aBar);

  useEffect(() => {
    const c = canvasRef.current;
    if (!c) return;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    const imageData = ctx.createImageData(SIZE, SIZE);
    for (let r = 0; r < SIZE; r++) {
      for (let ci = 0; ci < SIZE; ci++) {
        const [R, G, B] = clean[r][ci];
        const [nR, nG, nB] = noise[r][ci];
        const pr = signal * R + sigma * (0.5 + 0.2 * nR);
        const pg = signal * G + sigma * (0.5 + 0.2 * nG);
        const pb = signal * B + sigma * (0.5 + 0.2 * nB);
        const idx = (r * SIZE + ci) * 4;
        imageData.data[idx] = Math.round(Math.max(0, Math.min(1, pr)) * 255);
        imageData.data[idx + 1] = Math.round(Math.max(0, Math.min(1, pg)) * 255);
        imageData.data[idx + 2] = Math.round(Math.max(0, Math.min(1, pb)) * 255);
        imageData.data[idx + 3] = 255;
      }
    }
    ctx.putImageData(imageData, 0, 0);
  }, [clean, noise, signal, sigma]);

  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => {
      setT((v) => {
        if (direction === "forward") {
          if (v >= 100) { setPlaying(false); return 100; }
          return v + 2;
        } else {
          if (v <= 0) { setPlaying(false); return 0; }
          return v - 2;
        }
      });
    }, 60);
    return () => clearInterval(id);
  }, [playing, direction]);

  // Draw noise schedule curve as mini SVG
  const W = 260, H = 120;
  const pts: [number, number][] = [];
  for (let i = 0; i <= 100; i += 2) {
    const a = alphaBar(i / 100, schedule);
    pts.push([i / 100, a]);
  }
  const path = pts.map(([x, y], i) => `${i === 0 ? "M" : "L"} ${10 + x * (W - 20)} ${H - 10 - y * (H - 30)}`).join(" ");
  const marker = [10 + (t / 100) * (W - 20), H - 10 - aBar * (H - 30)];

  return (
    <div className="grid md:grid-cols-[1fr_1.3fr] gap-4">
      <div className="card flex flex-col items-center">
        <canvas
          ref={canvasRef}
          width={SIZE} height={SIZE}
          className="rounded-lg border border-white/10"
          style={{ width: 280, height: 280, imageRendering: "pixelated" }}
        />
        <div className="text-xs text-muted mt-2 font-mono">
          t / T = {(t / 100).toFixed(2)} &nbsp;·&nbsp; ᾱ = {aBar.toFixed(3)} &nbsp;·&nbsp; σ = {sigma.toFixed(3)}
        </div>
      </div>

      <div className="space-y-3">
        <div className="card">
          <div className="text-sm font-medium mb-2">Schedule</div>
          <div className="flex gap-2 mb-3">
            <button className={`btn ${schedule === "linear" ? "border-accent/60 bg-accent/10" : ""}`} onClick={() => setSchedule("linear")}>Linear</button>
            <button className={`btn ${schedule === "cosine" ? "border-accent/60 bg-accent/10" : ""}`} onClick={() => setSchedule("cosine")}>Cosine</button>
          </div>
          <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
            <line x1={10} y1={H - 10} x2={W - 10} y2={H - 10} stroke="rgba(255,255,255,0.15)" />
            <line x1={10} y1={20} x2={10} y2={H - 10} stroke="rgba(255,255,255,0.15)" />
            <text x={W - 30} y={H - 13} fontSize={9} fill="rgba(255,255,255,0.4)">t</text>
            <text x={14} y={22} fontSize={9} fill="rgba(255,255,255,0.4)">ᾱ = 1</text>
            <path d={path} stroke="#7c5cff" strokeWidth={2} fill="none" />
            <circle cx={marker[0]} cy={marker[1]} r={4} fill="#22d3ee" />
          </svg>
        </div>

        <div className="card">
          <div className="flex gap-2 flex-wrap mb-3">
            <button className="btn" onClick={() => { setDirection("forward"); setT(0); setPlaying(true); }}>
              <Play className="h-4 w-4" /> Forward (noise)
            </button>
            <button className="btn" onClick={() => { setDirection("reverse"); setT(100); setPlaying(true); }}>
              <Zap className="h-4 w-4" /> Reverse (denoise)
            </button>
            <button className="btn" onClick={() => setPlaying(false)}>
              <Pause className="h-4 w-4" /> Pause
            </button>
            <button className="btn" onClick={() => { setPlaying(false); setT(0); }}>
              <RotateCcw className="h-4 w-4" /> Reset
            </button>
          </div>
          <label className="block">
            <div className="text-xs text-muted mb-1 flex justify-between">
              <span>Timestep t/T</span>
              <span className="font-mono text-ink">{t}%</span>
            </div>
            <input
              type="range" min={0} max={100} value={t}
              onChange={(e) => { setPlaying(false); setT(Number(e.target.value)); }}
              className="w-full"
            />
          </label>
        </div>

        <div className="text-xs text-muted leading-relaxed">
          Forward: x_t = √ᾱ·x₀ + √(1−ᾱ)·ε. At t=0, it's the clean image; at t=T, pure noise. Training objective:
          predict ε given x_t and t. Sampling = the reverse loop.
        </div>
      </div>
    </div>
  );
}
