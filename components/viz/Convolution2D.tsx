"use client";
import { useState, useMemo } from "react";

// Pre-built 12x12 grayscale image: a stylized "T" letter on noise
function makeImage(): number[][] {
  const N = 12;
  const img: number[][] = [];
  for (let r = 0; r < N; r++) {
    const row: number[] = [];
    for (let c = 0; c < N; c++) {
      // background gradient
      let v = 0.1 + 0.05 * (r + c) / (2 * N);
      // T shape
      if (r >= 2 && r <= 3 && c >= 2 && c <= 9) v = 0.95;
      if (c >= 5 && c <= 6 && r >= 2 && r <= 9) v = 0.95;
      // a tiny dot of noise
      if ((r + c) % 7 === 0 && v < 0.2) v += 0.1;
      row.push(Math.min(1, v));
    }
    img.push(row);
  }
  return img;
}

const KERNELS: Record<string, number[][]> = {
  identity: [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
  blur: [[1 / 9, 1 / 9, 1 / 9], [1 / 9, 1 / 9, 1 / 9], [1 / 9, 1 / 9, 1 / 9]],
  sharpen: [[0, -1, 0], [-1, 5, -1], [0, -1, 0]],
  edge: [[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]],
  sobelX: [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
  sobelY: [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
};

function convolve(img: number[][], k: number[][], stride: number, padding: number): number[][] {
  const N = img.length;
  const K = k.length;
  // pad
  const P = padding;
  const padded: number[][] = [];
  for (let r = 0; r < N + 2 * P; r++) {
    const row: number[] = [];
    for (let c = 0; c < N + 2 * P; c++) {
      if (r < P || r >= N + P || c < P || c >= N + P) row.push(0);
      else row.push(img[r - P][c - P]);
    }
    padded.push(row);
  }
  const outSize = Math.floor((N + 2 * P - K) / stride) + 1;
  const out: number[][] = [];
  for (let r = 0; r < outSize; r++) {
    const row: number[] = [];
    for (let c = 0; c < outSize; c++) {
      let s = 0;
      for (let i = 0; i < K; i++)
        for (let j = 0; j < K; j++)
          s += padded[r * stride + i][c * stride + j] * k[i][j];
      row.push(s);
    }
    out.push(row);
  }
  return out;
}

export function Convolution2D() {
  const [kernelName, setKernelName] = useState<keyof typeof KERNELS>("edge");
  const [kernel, setKernel] = useState<number[][]>(() => KERNELS.edge.map((r) => r.slice()));
  const [stride, setStride] = useState(1);
  const [padding, setPadding] = useState(1);
  const img = useMemo(makeImage, []);

  const output = useMemo(() => convolve(img, kernel, stride, padding), [img, kernel, stride, padding]);

  function applyPreset(name: keyof typeof KERNELS) {
    setKernelName(name);
    setKernel(KERNELS[name].map((r) => r.slice()));
  }

  function setCell(r: number, c: number, v: number) {
    setKernelName("custom" as any);
    setKernel((K) => K.map((row, i) => row.map((x, j) => (i === r && j === c ? v : x))));
  }

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap gap-2 items-center">
        <span className="text-xs text-muted">Preset kernels:</span>
        {Object.keys(KERNELS).map((k) => (
          <button
            key={k}
            onClick={() => applyPreset(k as keyof typeof KERNELS)}
            className={`btn ${kernelName === k ? "border-accent/60 bg-accent/10" : ""}`}
          >
            {k}
          </button>
        ))}
        <span className="ml-auto" />
        <label className="text-xs text-muted flex items-center gap-2">
          stride <span className="font-mono text-ink">{stride}</span>
          <input type="range" min={1} max={3} value={stride} onChange={(e) => setStride(Number(e.target.value))} />
        </label>
        <label className="text-xs text-muted flex items-center gap-2">
          padding <span className="font-mono text-ink">{padding}</span>
          <input type="range" min={0} max={3} value={padding} onChange={(e) => setPadding(Number(e.target.value))} />
        </label>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <Panel title="Input image (12 × 12)">
          <Grid data={img} cellSize={18} accent="gray" />
        </Panel>
        <Panel title="3 × 3 kernel (editable)">
          <div className="inline-block">
            {kernel.map((row, i) => (
              <div key={i} className="flex">
                {row.map((v, j) => (
                  <input
                    key={j}
                    type="number"
                    step="0.5"
                    value={v}
                    onChange={(e) => setCell(i, j, Number(e.target.value))}
                    className="w-14 h-12 text-center font-mono text-sm bg-panel2 border border-white/10 rounded m-0.5 focus:outline-none focus:border-accent/50"
                  />
                ))}
              </div>
            ))}
          </div>
          <div className="text-xs text-muted mt-2">
            Click any cell and edit. The output recomputes instantly.
          </div>
        </Panel>
        <Panel title={`Feature map (${output.length} × ${output[0]?.length ?? 0})`}>
          <Grid data={output} cellSize={Math.max(8, Math.min(22, 220 / Math.max(1, output.length)))} accent="purple" centerZero />
        </Panel>
      </div>
    </div>
  );
}

function Panel({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div>
      <div className="text-xs uppercase tracking-widest text-muted mb-2">{title}</div>
      {children}
    </div>
  );
}

function Grid({
  data, cellSize, accent, centerZero,
}: { data: number[][]; cellSize: number; accent: "gray" | "purple"; centerZero?: boolean }) {
  const flat = data.flat();
  const max = Math.max(...flat.map((x) => Math.abs(x)), 1e-6);
  return (
    <div className="inline-block">
      {data.map((row, r) => (
        <div key={r} className="flex">
          {row.map((v, c) => {
            let bg: string;
            if (accent === "gray") {
              const t = Math.max(0, Math.min(1, v));
              const g = Math.round(t * 255);
              bg = `rgb(${g}, ${g}, ${g})`;
            } else {
              const t = Math.min(1, Math.abs(v) / max);
              const pos = centerZero ? v >= 0 : true;
              bg = pos
                ? `rgba(124, 92, 255, ${0.1 + 0.9 * t})`
                : `rgba(34, 211, 238, ${0.1 + 0.9 * t})`;
            }
            return (
              <div
                key={c}
                style={{ width: cellSize, height: cellSize, background: bg }}
                title={v.toFixed(2)}
                className="border border-bg/30"
              />
            );
          })}
        </div>
      ))}
    </div>
  );
}
