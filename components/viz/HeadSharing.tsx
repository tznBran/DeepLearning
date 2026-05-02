"use client";
import { useState } from "react";

type Mode = "mha" | "gqa" | "mqa";

export function HeadSharing() {
  const [mode, setMode] = useState<Mode>("gqa");
  const [hQ, setHQ] = useState(8);
  const [hKV, setHKV] = useState(2);

  // Force valid pairings per mode
  const effectiveQ = hQ;
  const effectiveKV = mode === "mha" ? effectiveQ : mode === "mqa" ? 1 : Math.min(hKV, effectiveQ);
  const groupSize = effectiveQ / Math.max(1, effectiveKV);

  // Layout
  const W = 480, H = 200;
  const qBoxW = (W - 80) / effectiveQ;
  const kvBoxW = (W - 80) / effectiveKV;

  return (
    <div className="space-y-3">
      <div className="card">
        <div className="flex flex-wrap gap-2 mb-3">
          {([
            ["mha", "MHA — full per-head"],
            ["gqa", "GQA — grouped"],
            ["mqa", "MQA — single shared"],
          ] as const).map(([k, lbl]) => (
            <button
              key={k}
              onClick={() => setMode(k)}
              className={`btn ${mode === k ? "border-accent/60 bg-accent/10" : ""}`}
            >
              {lbl}
            </button>
          ))}
        </div>

        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
          {/* Q heads */}
          <text x={20} y={32} fontSize={11} fill="rgba(255,255,255,0.5)">Q heads</text>
          {Array.from({ length: effectiveQ }).map((_, i) => {
            const x = 40 + i * qBoxW;
            return (
              <g key={`q-${i}`}>
                <rect x={x + 2} y={20} width={qBoxW - 4} height={28} rx={4}
                  fill="rgba(124,92,255,0.35)" stroke="rgba(124,92,255,0.6)" />
                <text x={x + qBoxW / 2} y={38} textAnchor="middle" fontSize={10} fill="#e5e9f5" fontFamily="monospace">
                  Q{i}
                </text>
              </g>
            );
          })}

          {/* KV heads */}
          <text x={20} y={H - 16} fontSize={11} fill="rgba(255,255,255,0.5)">KV heads</text>
          {Array.from({ length: effectiveKV }).map((_, i) => {
            const x = 40 + i * kvBoxW;
            return (
              <g key={`kv-${i}`}>
                <rect x={x + 2} y={H - 50} width={kvBoxW - 4} height={28} rx={4}
                  fill="rgba(34,211,238,0.35)" stroke="rgba(34,211,238,0.6)" />
                <text x={x + kvBoxW / 2} y={H - 32} textAnchor="middle" fontSize={10} fill="#e5e9f5" fontFamily="monospace">
                  KV{i}
                </text>
              </g>
            );
          })}

          {/* Sharing lines */}
          {Array.from({ length: effectiveQ }).map((_, qi) => {
            const kvi = mode === "mha" ? qi : mode === "mqa" ? 0 : Math.floor(qi / groupSize);
            const x1 = 40 + qi * qBoxW + qBoxW / 2;
            const x2 = 40 + kvi * kvBoxW + kvBoxW / 2;
            return (
              <line key={`l-${qi}`}
                x1={x1} y1={48} x2={x2} y2={H - 50}
                stroke="rgba(124,92,255,0.3)" strokeWidth={1.2} />
            );
          })}
        </svg>

        <div className="mt-3 grid grid-cols-3 gap-2 text-xs">
          <Stat label="Q heads" value={`${effectiveQ}`} color="text-accent" />
          <Stat label="KV heads" value={`${effectiveKV}`} color="text-accent2" />
          <Stat label="KV cache vs MHA" value={`${(effectiveKV / effectiveQ * 100).toFixed(0)}%`} color="text-good" />
        </div>
      </div>

      {mode === "gqa" && (
        <div className="card">
          <div className="grid grid-cols-2 gap-3 text-xs">
            <Slider label="Q heads (h)" v={hQ} setV={setHQ} min={2} max={32} step={1} />
            <Slider label="KV heads (h_kv)" v={Math.min(hKV, hQ)} setV={setHKV} min={1} max={Math.min(hQ, 16)} step={1} />
          </div>
        </div>
      )}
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
        <span className="font-mono text-ink">{v}</span>
      </div>
      <input type="range" min={min} max={max} step={step} value={v}
        onChange={(e) => setV(Number(e.target.value))} className="w-full" />
    </label>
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
