"use client";
import { useState } from "react";

const TOKENS = ["The", "cat", "sat", "on", "the", "mat"];

export function CausalMask() {
  const [current, setCurrent] = useState(3);
  const N = TOKENS.length;

  return (
    <div className="grid md:grid-cols-[1fr_1fr] gap-4">
      <div className="card">
        <div className="text-sm font-medium mb-3">Attention score matrix (causal mask)</div>
        <div className="inline-block">
          {/* header */}
          <div className="flex">
            <div className="w-16" />
            {TOKENS.map((t, i) => (
              <div key={i} className="w-14 text-center text-[11px] font-mono text-muted truncate">{t}</div>
            ))}
          </div>
          {TOKENS.map((row, i) => (
            <div key={i} className="flex items-center">
              <div className="w-16 text-right pr-1 text-[11px] font-mono text-muted">{row}</div>
              {TOKENS.map((_, j) => {
                const masked = j > i;
                const active = i === current;
                const visible = i === current && j <= current;
                return (
                  <div
                    key={j}
                    className={[
                      "w-14 h-10 rounded m-0.5 flex items-center justify-center text-[10px] font-mono border",
                      masked ? "bg-bad/10 text-bad/40 border-bad/20" : "bg-accent/15 text-ink border-accent/30",
                      visible ? "ring-2 ring-accent" : "",
                      active ? "border-accent/70" : "",
                    ].join(" ")}
                  >
                    {masked ? "−∞" : "qk"}
                  </div>
                );
              })}
            </div>
          ))}
        </div>
        <div className="mt-3 flex items-center gap-2 text-xs">
          <span className="text-muted">Query at position</span>
          <input
            type="range" min={0} max={N - 1} value={current}
            onChange={(e) => setCurrent(Number(e.target.value))}
            className="flex-1"
          />
          <span className="font-mono">{current} ({TOKENS[current]})</span>
        </div>
      </div>

      <div className="card">
        <div className="text-sm font-medium mb-2">What each query can see</div>
        <div className="space-y-2">
          {TOKENS.map((t, i) => {
            const visibleCount = i + 1;
            return (
              <div
                key={i}
                onClick={() => setCurrent(i)}
                className={[
                  "cursor-pointer rounded-lg border p-2 transition",
                  i === current ? "border-accent/70 bg-accent/10" : "border-white/10 hover:bg-white/5",
                ].join(" ")}
              >
                <div className="text-xs text-muted mb-1">
                  Query <span className="font-mono text-ink">{t}</span> attends to:
                </div>
                <div className="flex flex-wrap gap-1">
                  {TOKENS.slice(0, visibleCount).map((w, j) => (
                    <span key={j} className="text-[11px] font-mono px-1.5 py-0.5 rounded bg-accent/15 text-accent">
                      {w}
                    </span>
                  ))}
                  {TOKENS.slice(visibleCount).map((w, j) => (
                    <span key={j} className="text-[11px] font-mono px-1.5 py-0.5 rounded bg-white/5 text-muted/50 line-through">
                      {w}
                    </span>
                  ))}
                </div>
              </div>
            );
          })}
        </div>
        <div className="text-xs text-muted mt-3">
          This is how GPT is trained in parallel across a whole sequence: every position is simultaneously asked
          to predict the next token, but with a mask so it can only see prior tokens.
        </div>
      </div>
    </div>
  );
}
