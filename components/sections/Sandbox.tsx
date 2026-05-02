"use client";
import { Section, Callout } from "@/components/learn/Section";
import { HyperparamSandbox, useHyperparams } from "@/components/learn/HyperparamSandbox";

export function Sandbox() {
  const { hp, setHp } = useHyperparams();
  return (
    <Section
      id="sandbox"
      eyebrow="How to tweak the Transformer"
      title="Hyperparameter sandbox"
      subtitle="Move the sliders, watch parameter count, speed, memory, and a quality heuristic update instantly. The base Transformer uses N=6, d_model=512, d_ff=2048, h=8."
    >
      <HyperparamSandbox hp={hp} setHp={setHp} />

      <div className="grid md:grid-cols-3 gap-4 mt-6">
        <Callout kind="info" title="What usually helps">
          Bigger d_model and d_ff, more layers, more heads, and dropout ~0.1–0.3. These follow Table 3 of the paper.
        </Callout>
        <Callout kind="warn" title="What usually hurts">
          d_k too small (e.g., 16 or 32) hurts quality. So does h=1 (no specialization). d_model not divisible by h
          is a hard error in real code.
        </Callout>
        <Callout kind="tip" title="Golden rule">
          If compute is fixed, widen before you deepen. Quality scales well with d_model × d_ff × N, but training
          cost scales linearly in N and roughly linearly in d_model × d_ff.
        </Callout>
      </div>

      <div className="mt-6 card">
        <div className="text-sm font-medium mb-2">Cheat-sheet: what each knob does</div>
        <ul className="text-sm text-muted space-y-1 list-disc pl-5">
          <li><span className="text-ink font-mono">N</span> — number of encoder/decoder layers. Depth = richer abstractions, linear cost.</li>
          <li><span className="text-ink font-mono">d_model</span> — the residual stream width. Biggest lever for capacity.</li>
          <li><span className="text-ink font-mono">d_ff</span> — FFN inner size; usually 4×d_model. Most of the parameters live here.</li>
          <li><span className="text-ink font-mono">h</span> — number of attention heads. More heads = more specializations, but each is smaller.</li>
          <li><span className="text-ink font-mono">d_k, d_v</span> — per-head key/value size. Usually d_model/h.</li>
          <li><span className="text-ink font-mono">P_drop</span> — residual/attention dropout. Raise for big models to regularize.</li>
          <li><span className="text-ink font-mono">warmup</span> — linear LR warmup steps. Critical for stability.</li>
        </ul>
      </div>
    </Section>
  );
}
