"use client";
import { useState, useMemo } from "react";

const SAMPLES = [
  { url: "https://images.unsplash.com/photo-1574158622682-e40e69881006?w=224&h=224&fit=crop", caption: "Cat" },
  { url: "https://images.unsplash.com/photo-1552053831-71594a27632d?w=224&h=224&fit=crop", caption: "Dog" },
  { url: "https://images.unsplash.com/photo-1490750967868-88aa4486c946?w=224&h=224&fit=crop", caption: "Flower" },
  { url: "https://images.unsplash.com/photo-1494976388531-d1058494cdd8?w=224&h=224&fit=crop", caption: "Car" },
];

const IMAGE_SIZE = 224;

export function ViTPatches() {
  const [patchSize, setPatchSize] = useState(32);
  const [imgUrl, setImgUrl] = useState(SAMPLES[0].url);
  const gridSize = Math.max(1, Math.floor(IMAGE_SIZE / patchSize));
  const numPatches = gridSize * gridSize;

  const pxPerPatch = IMAGE_SIZE / gridSize;

  const patches = useMemo(() => {
    const arr: { r: number; c: number; x: number; y: number }[] = [];
    for (let r = 0; r < gridSize; r++) {
      for (let c = 0; c < gridSize; c++) {
        arr.push({ r, c, x: c * pxPerPatch, y: r * pxPerPatch });
      }
    }
    return arr;
  }, [gridSize, pxPerPatch]);

  return (
    <div className="grid md:grid-cols-[1.2fr_1fr] gap-4">
      <div className="card">
        <div className="text-sm font-medium mb-2">
          Image split into <span className="font-mono">{gridSize}×{gridSize}</span> patches → <span className="font-mono">{numPatches}</span> tokens
        </div>
        <div
          className="relative mx-auto overflow-hidden rounded-lg"
          style={{ width: IMAGE_SIZE, height: IMAGE_SIZE }}
        >
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            src={imgUrl}
            alt="input"
            crossOrigin="anonymous"
            width={IMAGE_SIZE}
            height={IMAGE_SIZE}
            className="absolute inset-0 object-cover select-none pointer-events-none"
          />
          {patches.map((p, i) => (
            <div
              key={i}
              style={{
                left: p.x, top: p.y, width: pxPerPatch, height: pxPerPatch,
              }}
              className="absolute border border-white/60 mix-blend-difference"
            />
          ))}
          {/* [CLS] indicator */}
          <div className="absolute top-1 left-1 text-[10px] font-mono px-1.5 py-0.5 rounded bg-black/70 text-accent">
            + [CLS]
          </div>
        </div>
        <div className="grid grid-cols-4 gap-1 mt-2">
          {SAMPLES.map((s) => (
            <button
              key={s.url}
              onClick={() => setImgUrl(s.url)}
              className="rounded border border-white/10 hover:border-accent/50 overflow-hidden"
              title={s.caption}
            >
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={s.url} alt={s.caption} className="h-12 w-full object-cover" crossOrigin="anonymous" />
            </button>
          ))}
        </div>
      </div>

      <div className="space-y-3">
        <div className="card">
          <div className="text-sm font-medium mb-3">Patch size knob</div>
          <label className="block">
            <div className="text-xs text-muted mb-1 flex justify-between">
              <span>Patch side</span>
              <span className="font-mono text-ink">{patchSize}px</span>
            </div>
            <input
              type="range" min={8} max={112} step={4} value={patchSize}
              onChange={(e) => {
                const v = Number(e.target.value);
                // snap to divisors of 224 so no partial patches
                const divisors = [7, 8, 14, 16, 28, 32, 56, 112];
                const snapped = divisors.reduce((b, d) => Math.abs(d - v) < Math.abs(b - v) ? d : b, divisors[0]);
                setPatchSize(snapped);
              }}
              className="w-full"
            />
          </label>

          <div className="grid grid-cols-2 gap-2 text-xs mt-3">
            <Stat label="Patches" value={`${numPatches}`} />
            <Stat label="Sequence length" value={`${numPatches + 1}`} sub="+ [CLS]" />
            <Stat label="Attention cost" value={`O(${numPatches + 1}²)`} />
            <Stat label="Each patch" value={`${patchSize}×${patchSize}×3`} sub="flattened → d" />
          </div>
        </div>
        <div className="text-xs text-muted leading-relaxed">
          Smaller patches ⇒ more tokens ⇒ better spatial resolution but quadratically more attention compute.
          ViT-B/16 uses 16×16 patches on 224×224 images → 196 tokens.
        </div>
      </div>
    </div>
  );
}

function Stat({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="rounded-lg border border-white/10 p-2 bg-panel2/40">
      <div className="text-[10px] uppercase tracking-widest text-muted">{label}</div>
      <div className="font-mono text-sm">{value}</div>
      {sub && <div className="text-[10px] text-muted">{sub}</div>}
    </div>
  );
}
