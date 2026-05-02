"use client";
import { useState, useEffect } from "react";
import { Section, Callout } from "@/components/learn/Section";
import { Play, Pause, RotateCcw } from "lucide-react";

const STEPS = [
  { label: "Tokenize source", desc: "Source 'je suis étudiant' → tokens + embeddings + PE." },
  { label: "Encoder self-attention", desc: "Every source token attends to every other source token (no mask)." },
  { label: "Encoder FFN + repeat ×N", desc: "Add & LayerNorm → FFN → Add & LayerNorm. Stack N=6 times." },
  { label: "Start decoding", desc: "Decoder begins with <s> (start token)." },
  { label: "Decoder masked self-attention", desc: "Decoder token attends only to earlier decoder tokens." },
  { label: "Encoder–decoder attention", desc: "Decoder queries the encoder's output (K, V) — this is where translation 'grounds' in the source." },
  { label: "Decoder FFN + repeat ×N", desc: "Same wrapper: Add & LayerNorm → FFN → Add & LayerNorm. Stack N=6." },
  { label: "Linear + softmax", desc: "Project to vocab size, softmax → pick 'I'. Feed back in and repeat until <eos>." },
];

export function FullFlow() {
  const [i, setI] = useState(0);
  const [playing, setPlaying] = useState(false);
  useEffect(() => {
    if (!playing) return;
    const t = setInterval(() => setI((k) => (k + 1) % STEPS.length), 1600);
    return () => clearInterval(t);
  }, [playing]);

  return (
    <Section
      id="full-flow"
      eyebrow="Putting it all together"
      title="A full forward pass, step by step"
      subtitle="Watch a tiny translation roll through: 'je suis étudiant' → 'I am a student'."
    >
      <div className="card">
        <div className="flex items-center gap-2 mb-4">
          <button className="btn" onClick={() => setPlaying((p) => !p)}>
            {playing ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />} {playing ? "Pause" : "Play"}
          </button>
          <button className="btn" onClick={() => { setI(0); setPlaying(false); }}>
            <RotateCcw className="h-4 w-4" /> Reset
          </button>
          <div className="ml-auto text-xs text-muted">Step {i + 1} / {STEPS.length}</div>
        </div>

        <div className="grid grid-cols-4 md:grid-cols-8 gap-2 mb-4">
          {STEPS.map((s, k) => (
            <button
              key={k}
              onClick={() => setI(k)}
              className={`h-2 rounded transition ${k <= i ? "bg-accent" : "bg-white/10"}`}
              title={s.label}
            />
          ))}
        </div>

        <div className="rounded-xl border border-white/10 p-4 bg-gradient-to-br from-accent/5 to-accent2/5 min-h-[140px]">
          <div className="text-xs uppercase tracking-widest text-accent2/80 mb-1">Step {i + 1}</div>
          <div className="text-lg font-medium">{STEPS[i].label}</div>
          <div className="text-sm text-muted mt-2 leading-relaxed">{STEPS[i].desc}</div>
        </div>

        <div className="mt-4 grid grid-cols-2 gap-3 text-xs">
          <div className="rounded-lg border border-white/10 p-3 bg-panel2/40">
            <div className="text-muted mb-1">Source (encoder)</div>
            <div className="font-mono">je · suis · étudiant</div>
          </div>
          <div className="rounded-lg border border-white/10 p-3 bg-panel2/40">
            <div className="text-muted mb-1">Target so far (decoder)</div>
            <div className="font-mono">
              {["<s>", "I", "am", "a", "student"].slice(0, Math.min(5, Math.max(1, i - 2))).join(" · ")}
            </div>
          </div>
        </div>
      </div>

      <div className="mt-4">
        <Callout kind="tip" title="Key insight">
          The whole encoder computes in parallel (all source tokens at once). During <em>training</em> the decoder
          also runs in parallel thanks to the mask. Only at <em>inference</em> does the decoder generate one
          token at a time.
        </Callout>
      </div>
    </Section>
  );
}
