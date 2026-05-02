"use client";
import { useState } from "react";

export function LoRADecomp() {
  const [d, setD] = useState(64);
  const [r, setR] = useState(8);

  const fullParams = d * d;
  const loraParams = 2 * d * r;
  const ratio = loraParams / fullParams;

  // Visual scale: compress 64 into a box of ~240px.
  const SCALE = 240;
  const scaledD = SCALE;
  const scaledR = Math.max(8, (r / d) * SCALE);

  return (
    <div className="grid md:grid-cols-[1.2fr_1fr] gap-4">
      <div className="card">
        <div className="text-sm font-medium mb-3">Matrices at scale (d = {d}, r = {r})</div>
        <div className="flex items-center justify-center gap-3 flex-wrap">
          <MatrixBox w={scaledD} h={scaledD} label={`W + BA`} subtitle={`${d}×${d}`} hue="rose" muted />
          <span className="text-xl text-muted">=</span>
          <MatrixBox w={scaledD} h={scaledD} label="W (frozen)" subtitle={`${d}×${d}`} hue="muted" frozen />
          <span className="text-xl text-accent">+</span>
          <div className="flex items-center gap-1">
            <MatrixBox w={scaledR} h={scaledD} label="B" subtitle={`${d}×${r}`} hue="accent" />
            <MatrixBox w={scaledD} h={scaledR} label="A" subtitle={`${r}×${d}`} hue="accent2" />
          </div>
        </div>
        <div className="mt-4 grid grid-cols-3 gap-2 text-xs">
          <Stat label="Full fine-tune params" value={fullParams.toLocaleString()} color="text-bad" />
          <Stat label="LoRA trainable params" value={loraParams.toLocaleString()} color="text-good" />
          <Stat label="Fraction" value={`${(ratio * 100).toFixed(2)}%`} color="text-accent" />
        </div>
      </div>

      <div className="space-y-3">
        <div className="card">
          <div className="text-sm font-medium mb-3">Play with sizes</div>
          <Slider label="Hidden size d" v={d} set={setD} min={32} max={256} step={32} />
          <Slider label="Rank r" v={r} set={setR} min={1} max={64} step={1} />
          <div className="mt-3 p-3 rounded-lg bg-panel2/40 border border-white/10 text-xs">
            <div className="text-muted mb-1">Savings on a single linear layer:</div>
            <div className="font-mono text-lg text-good">
              {((1 - ratio) * 100).toFixed(1)}% fewer trainable params
            </div>
          </div>
        </div>
        <div className="text-xs text-muted leading-relaxed">
          In a real LLM, the same principle applies to every attention and FFN linear. LLaMA-7B has ≈ 6.7 B base
          params; a rank-8 LoRA targeting Q and V has only ~4 M trainable params — 0.06% of the model.
        </div>
      </div>
    </div>
  );
}

function MatrixBox({
  w, h, label, subtitle, hue, frozen, muted,
}: {
  w: number; h: number; label: string; subtitle: string;
  hue: "rose" | "accent" | "accent2" | "muted"; frozen?: boolean; muted?: boolean;
}) {
  const palette: Record<string, string> = {
    rose: "rgba(244, 63, 94, 0.25)",
    accent: "rgba(124, 92, 255, 0.35)",
    accent2: "rgba(34, 211, 238, 0.35)",
    muted: "rgba(255, 255, 255, 0.08)",
  };
  return (
    <div className="text-center">
      <div
        style={{ width: w, height: h, background: palette[hue] }}
        className={[
          "rounded relative overflow-hidden border",
          frozen ? "border-white/20" : "border-white/20",
          muted ? "opacity-70" : "",
        ].join(" ")}
      >
        {frozen && (
          <div className="absolute inset-0 flex items-center justify-center text-[9px] uppercase tracking-wider text-muted">
            frozen
          </div>
        )}
        <div className="absolute bottom-1 right-1 text-[9px] font-mono text-ink/70">{subtitle}</div>
      </div>
      <div className="text-xs font-mono mt-1">{label}</div>
    </div>
  );
}

function Slider({ label, v, set, min, max, step }: {
  label: string; v: number; set: (n: number) => void; min: number; max: number; step: number;
}) {
  return (
    <label className="block mb-3">
      <div className="text-xs text-muted mb-1 flex justify-between">
        <span>{label}</span>
        <span className="font-mono text-ink">{v}</span>
      </div>
      <input type="range" min={min} max={max} step={step} value={v}
        onChange={(e) => set(Number(e.target.value))} className="w-full" />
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
