"use client";
import type { Matrix } from "@/lib/transformer-math";

export function MatrixEditor({
  value,
  onChange,
  rowLabels,
  colLabel,
  title,
}: {
  value: Matrix;
  onChange: (m: Matrix) => void;
  rowLabels?: string[];
  colLabel?: string;
  title?: string;
}) {
  const rows = value.length;
  const cols = value[0]?.length ?? 0;

  function update(i: number, j: number, v: number) {
    const next = value.map((r) => r.slice());
    next[i][j] = v;
    onChange(next);
  }

  return (
    <div>
      {title && <div className="text-sm text-muted mb-2">{title}</div>}
      <div className="inline-block">
        {colLabel && <div className="text-[10px] text-muted mb-1 pl-10">{colLabel} (dims 0..{cols - 1})</div>}
        {value.map((row, i) => (
          <div key={i} className="flex items-center gap-1 mb-1">
            {rowLabels && <div className="w-10 text-xs text-muted text-right pr-1 truncate">{rowLabels[i]}</div>}
            {row.map((v, j) => (
              <input
                key={j}
                type="number"
                step="0.1"
                value={v}
                onChange={(e) => update(i, j, Number(e.target.value))}
                className="w-14 h-8 text-center text-xs font-mono bg-panel2 border border-white/10 rounded focus:outline-none focus:border-accent/50"
              />
            ))}
          </div>
        ))}
      </div>
    </div>
  );
}
