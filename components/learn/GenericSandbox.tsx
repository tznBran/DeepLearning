"use client";
import { cn } from "@/lib/cn";
import { AlertTriangle } from "lucide-react";

export type Knob = {
  key: string;
  label: string;
  min: number;
  max: number;
  step?: number;
  type?: "number" | "boolean" | "select";
  options?: { value: string; label: string }[];
};

export type SandboxStat = { label: string; value: string; sub?: string };

export function GenericSandbox<T extends Record<string, any>>({
  hp,
  setHp,
  presets,
  knobs,
  stats,
  warnings,
  qualityScore,
}: {
  hp: T;
  setHp: (h: T) => void;
  presets: { label: string; value: T }[];
  knobs: Knob[];
  stats: SandboxStat[];
  warnings: string[];
  qualityScore?: number;
}) {
  function set<K extends keyof T>(k: K, v: T[K]) {
    setHp({ ...hp, [k]: v });
  }
  return (
    <div className="grid md:grid-cols-[1.1fr_1fr] gap-4">
      <div className="card">
        <div className="flex items-center gap-2 mb-4 flex-wrap">
          <span className="text-xs text-muted mr-1">Presets:</span>
          {presets.map((p) => (
            <button key={p.label} className="btn" onClick={() => setHp(p.value)}>
              {p.label}
            </button>
          ))}
        </div>
        <div className="grid sm:grid-cols-2 gap-3">
          {knobs.map((k) => {
            const v = (hp as any)[k.key];
            if (k.type === "boolean") {
              return (
                <label key={k.key} className="flex items-center gap-2 text-sm">
                  <input
                    type="checkbox"
                    checked={!!v}
                    onChange={(e) => set(k.key as any, e.target.checked as any)}
                  />
                  {k.label}
                </label>
              );
            }
            if (k.type === "select" && k.options) {
              return (
                <label key={k.key} className="block">
                  <div className="text-xs text-muted mb-1">{k.label}</div>
                  <select
                    value={v}
                    onChange={(e) => set(k.key as any, e.target.value as any)}
                    className="w-full bg-panel2 border border-white/10 rounded px-2 py-1.5 text-sm"
                  >
                    {k.options.map((o) => (
                      <option key={o.value} value={o.value}>
                        {o.label}
                      </option>
                    ))}
                  </select>
                </label>
              );
            }
            return (
              <label key={k.key} className="block">
                <div className="text-xs text-muted mb-1 flex justify-between">
                  <span>{k.label}</span>
                  <span className="font-mono text-ink">
                    {typeof v === "number" ? (k.step && k.step < 1 ? v.toFixed(2) : v) : String(v)}
                  </span>
                </div>
                <input
                  type="range"
                  value={v}
                  min={k.min}
                  max={k.max}
                  step={k.step ?? 1}
                  onChange={(e) => set(k.key as any, Number(e.target.value) as any)}
                  className="w-full"
                />
              </label>
            );
          })}
        </div>
      </div>

      <div className="space-y-3">
        <div className="card">
          <div className="text-xs uppercase tracking-widest text-muted mb-3">Live estimates</div>
          <div className="grid grid-cols-2 gap-3">
            {stats.map((s) => (
              <div key={s.label} className="rounded-lg border border-white/10 p-3 bg-panel2/40">
                <div className="text-xs text-muted">{s.label}</div>
                <div className="text-xl font-semibold font-mono">{s.value}</div>
                {s.sub && <div className="text-[11px] text-muted mt-0.5">{s.sub}</div>}
              </div>
            ))}
          </div>
          {qualityScore !== undefined && (
            <div className="mt-3">
              <div className="text-xs text-muted mb-1">Quality heuristic</div>
              <div className="h-2 rounded bg-white/10 overflow-hidden">
                <div
                  className="h-full bg-gradient-to-r from-accent to-accent2"
                  style={{ width: `${qualityScore}%` }}
                />
              </div>
            </div>
          )}
        </div>
        {warnings.length > 0 && (
          <div className="card border-warn/30 bg-warn/5">
            <div className="flex items-center gap-2 text-warn mb-2">
              <AlertTriangle className="h-4 w-4" />
              <span className="text-sm font-medium">Config warnings</span>
            </div>
            <ul className="text-sm text-muted list-disc pl-5 space-y-1">
              {warnings.map((w, i) => (
                <li key={i}>{w}</li>
              ))}
            </ul>
          </div>
        )}
      </div>
    </div>
  );
}

export function fmtBig(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return `${n}`;
}
