"use client";
import { useState } from "react";
import { Section, Callout, Analogy } from "@/components/learn/Section";
import { Eq } from "@/components/learn/Math";

export function MultiHead() {
  const [h, setH] = useState(8);
  const dModel = 512;
  const dk = Math.floor(dModel / h);
  const ok = dModel % h === 0;
  return (
    <Section
      id="multihead"
      eyebrow="Step 5"
      title="Multi-head attention"
      subtitle="Instead of one big attention, the Transformer runs h smaller attentions in parallel on learned projections of Q, K, V — then concatenates them. Heads specialize."
    >
      <div className="grid md:grid-cols-[1.2fr_1fr] gap-4">
        <div className="card">
          <div className="flex items-center gap-4 mb-4">
            <label className="text-sm text-muted">
              Number of heads h: <span className="text-ink font-mono">{h}</span>
            </label>
            <input type="range" min={1} max={32} value={h} onChange={(e) => setH(Number(e.target.value))} />
            <span className="text-xs text-muted">
              d_k = d_model / h = <span className={ok ? "text-good" : "text-bad"}>{dk}</span>
              {!ok && " (not divisible — would break the model!)"}
            </span>
          </div>

          <div className="flex flex-wrap gap-2">
            {Array.from({ length: h }).map((_, i) => (
              <div
                key={i}
                className="w-12 h-20 rounded-lg border border-white/10 bg-gradient-to-b from-accent/20 to-accent2/10 flex flex-col items-center justify-center text-[10px] text-muted"
              >
                <div className="text-xs text-ink">h{i + 1}</div>
                <div>d_k={dk}</div>
              </div>
            ))}
          </div>

          <div className="mt-4 text-sm text-muted">
            Each head runs the same scaled dot-product attention, but on its own projected copy of Q, K, V. Outputs
            are concatenated (total {dk}·{h} = {dk * h}) and projected back to d_model via W^O.
          </div>
        </div>

        <div className="space-y-4">
          <div className="card">
            <div className="text-sm text-muted mb-2">Equations</div>
            <Eq
              block
              tex={String.raw`\text{MultiHead}(Q,K,V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h) W^O`}
            />
            <Eq
              block
              tex={String.raw`\text{head}_i = \text{Attention}(Q W^Q_i,\, K W^K_i,\, V W^V_i)`}
            />
          </div>
          <Analogy>
            Like a <strong>panel of judges</strong> looking at the same evidence from different angles. One head
            tracks grammar; another tracks coreference; another tracks long-range topic — then you combine.
          </Analogy>
          <Callout kind="tip" title="The trick">
            Because each head is small (d_k = d_model/h), multi-head has roughly the same cost as a single-head
            attention with full d_model. You get specialization for free.
          </Callout>
        </div>
      </div>
    </Section>
  );
}
