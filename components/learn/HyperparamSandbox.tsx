"use client";
import { useState } from "react";
import {
  type Hyperparams,
  PRESET_BASE, PRESET_BIG, PRESET_TINY,
  paramCount, flopsPerStep, relativeSpeed, memoryGB, validate, qualityScore,
} from "@/lib/hyperparams";
import { cn } from "@/lib/cn";
import { AlertTriangle } from "lucide-react";

export function useHyperparams() {
  const [hp, setHp] = useState<Hyperparams>(PRESET_BASE);
  return { hp, setHp };
}

export function HyperparamSandbox({
  hp,
  setHp,
  compact = false,
}: {
  hp: Hyperparams;
  setHp: (h: Hyperparams) => void;
  compact?: boolean;
}) {
  const warnings = validate(hp);
  const params = paramCount(hp);
  const speed = relativeSpeed(hp);
  const mem = memoryGB(hp);
  const quality = qualityScore(hp);

  function set<K extends keyof Hyperparams>(k: K, v: Hyperparams[K]) {
    setHp({ ...hp, [k]: v });
  }

  return (
    <div className={cn("grid gap-4", compact ? "md:grid-cols-1" : "md:grid-cols-[1.1fr_1fr]")}>
      <div className="card">
        <div className="flex items-center gap-2 mb-4 flex-wrap">
          <span className="text-xs text-muted mr-1">Presets:</span>
          <button className="btn" onClick={() => setHp(PRESET_TINY)}>Tiny</button>
          <button className="btn" onClick={() => setHp(PRESET_BASE)}>Base</button>
          <button className="btn" onClick={() => setHp(PRESET_BIG)}>Big</button>
        </div>

        <div className="grid sm:grid-cols-2 gap-3">
          <Num label="N (layers)" value={hp.N} min={1} max={48} onChange={(v) => set("N", v)} />
          <Num label="d_model" value={hp.dModel} min={32} max={4096} step={32} onChange={(v) => set("dModel", v)} />
          <Num label="d_ff" value={hp.dFF} min={64} max={16384} step={64} onChange={(v) => set("dFF", v)} />
          <Num label="h (heads)" value={hp.h} min={1} max={64} onChange={(v) => set("h", v)} />
          <Num label="d_k" value={hp.dK} min={8} max={512} step={8} onChange={(v) => set("dK", v)} />
          <Num label="d_v" value={hp.dV} min={8} max={512} step={8} onChange={(v) => set("dV", v)} />
          <Num label="P_drop" value={hp.pDrop} min={0} max={0.6} step={0.05} onChange={(v) => set("pDrop", v)} />
          <Num label="warmup steps" value={hp.warmup} min={0} max={20000} step={100} onChange={(v) => set("warmup", v)} />
          <Num label="seq_len" value={hp.seqLen} min={16} max={4096} step={16} onChange={(v) => set("seqLen", v)} />
          <Num label="vocab" value={hp.vocab} min={1000} max={100000} step={1000} onChange={(v) => set("vocab", v)} />
        </div>
      </div>

      <div className="space-y-3">
        <div className="card">
          <div className="text-xs uppercase tracking-widest text-muted mb-3">Live estimates</div>
          <div className="grid grid-cols-2 gap-3">
            <Stat label="Parameters" value={fmtM(params)} sub="≈ count of learnable weights" />
            <Stat label="Memory (rough)" value={`${mem.toFixed(2)} GB`} sub="fp32 params + activations" />
            <Stat label="Speed vs base" value={`${speed.toFixed(2)}×`} sub={speed >= 1 ? "faster" : "slower"} />
            <Stat label="Quality score" value={`${quality}/100`} sub="heuristic, not actual BLEU" />
          </div>

          <div className="mt-3">
            <div className="text-xs text-muted mb-1">Quality heuristic</div>
            <div className="h-2 rounded bg-white/10 overflow-hidden">
              <div className="h-full bg-gradient-to-r from-accent to-accent2" style={{ width: `${quality}%` }} />
            </div>
          </div>
        </div>

        {warnings.length > 0 && (
          <div className="card border-warn/30 bg-warn/5">
            <div className="flex items-center gap-2 text-warn mb-2">
              <AlertTriangle className="h-4 w-4" />
              <span className="text-sm font-medium">Config warnings</span>
            </div>
            <ul className="text-sm text-muted list-disc pl-5 space-y-1">
              {warnings.map((w, i) => <li key={i}>{w}</li>)}
            </ul>
          </div>
        )}
      </div>
    </div>
  );
}

function Num({
  label, value, min, max, step = 1, onChange,
}: { label: string; value: number; min: number; max: number; step?: number; onChange: (n: number) => void }) {
  return (
    <label className="block">
      <div className="text-xs text-muted mb-1 flex justify-between">
        <span>{label}</span>
        <span className="font-mono text-ink">{value}</span>
      </div>
      <input
        type="range"
        value={value}
        min={min}
        max={max}
        step={step}
        onChange={(e) => onChange(Number(e.target.value))}
        className="w-full"
      />
    </label>
  );
}

function Stat({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="rounded-lg border border-white/10 p-3 bg-panel2/40">
      <div className="text-xs text-muted">{label}</div>
      <div className="text-xl font-semibold font-mono">{value}</div>
      {sub && <div className="text-[11px] text-muted mt-0.5">{sub}</div>}
    </div>
  );
}

function fmtM(n: number) {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return `${n}`;
}
