"use client";
import { useState, useMemo } from "react";
import { W2V_VOCAB, W2V_VECS, sub, add, nearestNeighbors } from "@/lib/word2vec-data";

// 2D projection: pick two interpretable axes from the 9-d vectors.
// X axis = country - capital direction; Y axis = male - female direction.
// Falls back to first two coords when those would collapse.

function project(vec: number[]): [number, number] {
  // royal=0, female=1, male=2, country=3, capital=4, big=5, small=6, animal=7, leader=8
  const x = (vec[3] - vec[4]) + 0.5 * (vec[7]) + 0.3 * (vec[5] - vec[6]); // country/animal/size
  const y = (vec[2] - vec[1]) + 0.4 * (vec[0]); // gender + royal
  return [x, y];
}

export function W2VAnalogy() {
  const [a, setA] = useState("king");
  const [b, setB] = useState("man");
  const [c, setC] = useState("woman");
  const [topK, setTopK] = useState(5);

  const result = useMemo(() => {
    const va = W2V_VECS[a];
    const vb = W2V_VECS[b];
    const vc = W2V_VECS[c];
    if (!va || !vb || !vc) return null;
    const q = add(sub(va, vb), vc);
    return nearestNeighbors(q, topK, new Set([a, b, c]));
  }, [a, b, c, topK]);

  // 2D scatter
  const points = W2V_VOCAB.map((w) => ({ word: w, p: project(W2V_VECS[w]) }));
  const minX = Math.min(...points.map((p) => p.p[0])) - 0.2;
  const maxX = Math.max(...points.map((p) => p.p[0])) + 0.2;
  const minY = Math.min(...points.map((p) => p.p[1])) - 0.2;
  const maxY = Math.max(...points.map((p) => p.p[1])) + 0.2;

  const W = 540, H = 360;
  function tx(x: number) { return 30 + ((x - minX) / (maxX - minX)) * (W - 60); }
  function ty(y: number) { return H - 30 - ((y - minY) / (maxY - minY)) * (H - 60); }

  const focused = new Set([a, b, c, ...(result?.map((r) => r.word) ?? [])]);

  // Arithmetic arrows
  const va = W2V_VECS[a];
  const vb = W2V_VECS[b];
  const vc = W2V_VECS[c];
  const ab = va && vb ? sub(va, vb) : null; // a - b
  const target = va && vb && vc ? add(sub(va, vb), vc) : null;
  const targetProj = target ? project(target) : null;

  return (
    <div className="space-y-3">
      <div className="card overflow-x-auto">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto" style={{ minWidth: 480 }}>
          {/* Axes */}
          <line x1={30} y1={ty(0)} x2={W - 30} y2={ty(0)} stroke="rgba(255,255,255,0.08)" />
          <line x1={tx(0)} y1={30} x2={tx(0)} y2={H - 30} stroke="rgba(255,255,255,0.08)" />

          {/* Arithmetic vector arrows */}
          {ab && va && vc && targetProj && (
            <>
              {/* a - b arrow at b */}
              <line x1={tx(project(vb)[0])} y1={ty(project(vb)[1])}
                x2={tx(project(va)[0])} y2={ty(project(va)[1])}
                stroke="#22d3ee" strokeWidth={1.5} strokeDasharray="4 3" markerEnd="url(#arrowAB)" opacity={0.7} />
              {/* same delta added at c */}
              <line x1={tx(project(vc)[0])} y1={ty(project(vc)[1])}
                x2={tx(targetProj[0])} y2={ty(targetProj[1])}
                stroke="#7c5cff" strokeWidth={2} strokeDasharray="4 3" markerEnd="url(#arrowT)" />
              <defs>
                <marker id="arrowAB" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto">
                  <path d="M0 0 L10 5 L0 10 z" fill="#22d3ee" />
                </marker>
                <marker id="arrowT" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto">
                  <path d="M0 0 L10 5 L0 10 z" fill="#7c5cff" />
                </marker>
              </defs>
              {/* target marker (×) */}
              <circle cx={tx(targetProj[0])} cy={ty(targetProj[1])} r={5} fill="none" stroke="#7c5cff" strokeWidth={2} />
              <line x1={tx(targetProj[0]) - 4} y1={ty(targetProj[1]) - 4} x2={tx(targetProj[0]) + 4} y2={ty(targetProj[1]) + 4} stroke="#7c5cff" strokeWidth={2} />
              <line x1={tx(targetProj[0]) - 4} y1={ty(targetProj[1]) + 4} x2={tx(targetProj[0]) + 4} y2={ty(targetProj[1]) - 4} stroke="#7c5cff" strokeWidth={2} />
            </>
          )}

          {/* Word points */}
          {points.map(({ word, p }) => {
            const focus = focused.has(word);
            const isQuery = word === a || word === b || word === c;
            const isResult = result?.[0]?.word === word;
            return (
              <g key={word}>
                <circle cx={tx(p[0])} cy={ty(p[1])} r={focus ? 5 : 3}
                  fill={isResult ? "#22d3ee" : isQuery ? "#7c5cff" : "rgba(255,255,255,0.5)"}
                  fillOpacity={focus ? 1 : 0.5}
                />
                <text x={tx(p[0]) + 7} y={ty(p[1]) + 4} fontSize={focus ? 11 : 9}
                  fill={focus ? "#e5e9f5" : "rgba(255,255,255,0.55)"} fontFamily="monospace">
                  {word}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      <div className="grid md:grid-cols-2 gap-3">
        <div className="card">
          <div className="text-sm font-medium mb-2">Vector arithmetic</div>
          <div className="flex flex-wrap items-center gap-2 text-sm">
            <WordSelect value={a} onChange={setA} />
            <span className="text-muted">−</span>
            <WordSelect value={b} onChange={setB} />
            <span className="text-muted">+</span>
            <WordSelect value={c} onChange={setC} />
            <span className="text-muted">≈</span>
            <span className="font-mono text-accent2 px-2 py-1 rounded bg-panel2/40 border border-white/10">
              {result?.[0]?.word ?? "?"}
            </span>
          </div>
          <div className="text-xs text-muted mt-3">
            Quick try: <button className="underline decoration-dotted" onClick={() => { setA("king"); setB("man"); setC("woman"); }}>king−man+woman</button>{" · "}
            <button className="underline decoration-dotted" onClick={() => { setA("paris"); setB("france"); setC("italy"); }}>paris−france+italy</button>{" · "}
            <button className="underline decoration-dotted" onClick={() => { setA("dog"); setB("big"); setC("small"); }}>dog−big+small</button>
          </div>
        </div>

        <div className="card">
          <div className="text-sm font-medium mb-2">Top-{topK} nearest neighbors</div>
          <ol className="text-sm space-y-1">
            {result?.map((r, i) => (
              <li key={r.word} className="flex justify-between font-mono text-xs">
                <span className={i === 0 ? "text-accent2" : "text-ink"}>
                  {i + 1}. {r.word}
                </span>
                <span className="text-muted">cos = {r.sim.toFixed(3)}</span>
              </li>
            )) ?? null}
          </ol>
          <label className="block mt-3">
            <div className="text-xs text-muted mb-1 flex justify-between">
              <span>k</span>
              <span className="font-mono text-ink">{topK}</span>
            </div>
            <input type="range" min={1} max={8} value={topK}
              onChange={(e) => setTopK(Number(e.target.value))} className="w-full" />
          </label>
        </div>
      </div>
    </div>
  );
}

function WordSelect({ value, onChange }: { value: string; onChange: (v: string) => void }) {
  return (
    <select value={value} onChange={(e) => onChange(e.target.value)}
      className="bg-panel2/60 border border-white/10 rounded px-2 py-1 text-xs font-mono">
      {W2V_VOCAB.map((w) => <option key={w} value={w}>{w}</option>)}
    </select>
  );
}
