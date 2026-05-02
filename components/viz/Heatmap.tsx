"use client";
import type { Matrix } from "@/lib/transformer-math";
import { round } from "@/lib/transformer-math";

function colorFor(v: number, min: number, max: number) {
  if (!isFinite(v)) return "#1a2147";
  const t = (v - min) / Math.max(1e-9, max - min);
  // purple → cyan gradient
  const r = Math.round(124 * (1 - t) + 34 * t);
  const g = Math.round(92 * (1 - t) + 211 * t);
  const b = Math.round(255 * (1 - t) + 238 * t);
  return `rgb(${r},${g},${b})`;
}

export function Heatmap({
  data,
  rowLabels,
  colLabels,
  showValues = true,
  cell = 44,
  title,
}: {
  data: Matrix;
  rowLabels?: string[];
  colLabels?: string[];
  showValues?: boolean;
  cell?: number;
  title?: string;
}) {
  const flat = data.flat().filter((v) => isFinite(v));
  const min = Math.min(...flat);
  const max = Math.max(...flat);
  const rows = data.length;
  const cols = data[0]?.length ?? 0;
  return (
    <div className="overflow-x-auto">
      {title && <div className="text-sm text-muted mb-2">{title}</div>}
      <div className="inline-block">
        {colLabels && (
          <div className="flex pl-10">
            {colLabels.map((c, j) => (
              <div key={j} style={{ width: cell }} className="text-xs text-muted text-center truncate">{c}</div>
            ))}
          </div>
        )}
        {data.map((row, i) => (
          <div key={i} className="flex items-center">
            {rowLabels && (
              <div style={{ width: 40 }} className="text-xs text-muted pr-2 text-right truncate">
                {rowLabels[i]}
              </div>
            )}
            {row.map((v, j) => (
              <div
                key={j}
                style={{
                  width: cell,
                  height: cell,
                  background: colorFor(v, min, max),
                }}
                className="flex items-center justify-center text-[10px] font-mono text-white/90 border border-bg/40"
                title={`${v}`}
              >
                {showValues && isFinite(v) ? round(v, 2) : "-∞"}
              </div>
            ))}
          </div>
        ))}
      </div>
    </div>
  );
}
