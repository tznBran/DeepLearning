"use client";
import { useState, useMemo } from "react";

const D = 8; // cell-state dimension for the demo

function sigmoid(x: number) { return 1 / (1 + Math.exp(-x)); }
function tanh(x: number) { return Math.tanh(x); }

// Pre-built dramatic c_{t-1}: alternating positive/negative meaningful values
const C_PREV = [0.7, -0.5, 0.9, -0.2, 0.4, -0.8, 0.6, 0.1];

export function LSTMCell() {
  const [fGate, setFGate] = useState(0.9);   // forget gate value (uniform across dims for the demo)
  const [iGate, setIGate] = useState(0.6);   // input gate
  const [oGate, setOGate] = useState(0.7);   // output gate
  const [gVal, setGVal] = useState(0.4);     // candidate

  const c = useMemo(() => C_PREV.map((cp) => fGate * cp + iGate * gVal), [fGate, iGate, gVal]);
  const h = useMemo(() => c.map((ci) => oGate * tanh(ci)), [c, oGate]);

  return (
    <div className="grid md:grid-cols-[1fr_2fr] gap-4">
      <div className="card">
        <div className="text-sm font-medium mb-3">Gate sliders</div>
        <Slider label="f (forget)" v={fGate} onChange={setFGate} accent="bad" />
        <Slider label="i (input)" v={iGate} onChange={setIGate} accent="accent2" />
        <Slider label="o (output)" v={oGate} onChange={setOGate} accent="good" />
        <Slider label="g (candidate, ∈[-1,1])" v={gVal} onChange={setGVal} accent="accent" min={-1} signed />
        <div className="text-xs text-muted mt-3 leading-relaxed">
          In a real LSTM each gate is a vector computed from x_t and h_{"{t-1}"}; here we set them as scalars
          across all dimensions so you can see the effect cleanly.
        </div>
      </div>

      <div className="card">
        <Row label="c_{t-1}  (previous cell state)" data={C_PREV} accent="muted" />
        <div className="my-2 text-xs text-muted font-mono">c_t = f ⊙ c_{`{t-1}`} + i ⊙ g</div>
        <Row label="c_t  (new cell state)" data={c} accent="accent" />
        <div className="my-2 text-xs text-muted font-mono">h_t = o ⊙ tanh(c_t)</div>
        <Row label="h_t  (output / hidden state)" data={h} accent="accent2" />

        <div className="mt-4 grid sm:grid-cols-3 gap-2 text-xs">
          <Recipe title="Pure remember" body={`f = 1, i = 0 → c_t = c_{t-1}`} />
          <Recipe title="Pure overwrite" body={`f = 0, i = 1 → c_t = g`} />
          <Recipe title="Mute output" body={`o = 0 → h_t = 0 (hides cell from outside)`} />
        </div>
      </div>
    </div>
  );
}

function Slider({
  label, v, onChange, min = 0, accent, signed = false,
}: {
  label: string; v: number; onChange: (n: number) => void; min?: number; accent: string; signed?: boolean;
}) {
  return (
    <label className="block mb-3">
      <div className="text-xs text-muted mb-1 flex justify-between">
        <span>{label}</span>
        <span className="font-mono text-ink">{v.toFixed(2)}</span>
      </div>
      <input
        type="range" min={min} max={1} step={0.01}
        value={v} onChange={(e) => onChange(Number(e.target.value))}
        className="w-full"
      />
    </label>
  );
}

function Row({ label, data, accent }: { label: string; data: number[]; accent: string }) {
  const max = Math.max(1, ...data.map((x) => Math.abs(x)));
  return (
    <div className="mb-2">
      <div className="text-[11px] text-muted mb-1 font-mono">{label}</div>
      <div className="flex gap-1">
        {data.map((v, i) => {
          const t = Math.min(1, Math.abs(v) / max);
          const pos = v >= 0;
          const color = pos
            ? `rgba(124, 92, 255, ${0.18 + 0.82 * t})`
            : `rgba(34, 211, 238, ${0.18 + 0.82 * t})`;
          return (
            <div
              key={i}
              style={{ background: color }}
              className="w-12 h-9 rounded text-[10px] font-mono flex items-center justify-center text-ink/90"
              title={`dim ${i}: ${v.toFixed(3)}`}
            >
              {v.toFixed(2)}
            </div>
          );
        })}
      </div>
    </div>
  );
}

function Recipe({ title, body }: { title: string; body: string }) {
  return (
    <div className="rounded-lg border border-white/10 bg-panel2/40 p-2">
      <div className="font-medium">{title}</div>
      <div className="text-muted font-mono text-[10px] mt-0.5">{body}</div>
    </div>
  );
}
