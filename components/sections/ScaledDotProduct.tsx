"use client";
import { useMemo, useState } from "react";
import { Section, Callout } from "@/components/learn/Section";
import { TechnicalOnly } from "@/components/learn/DepthToggle";
import { MatrixEditor } from "@/components/viz/MatrixEditor";
import { Heatmap } from "@/components/viz/Heatmap";
import { Eq } from "@/components/learn/Math";
import { scaledDotProductAttention, type Matrix, round } from "@/lib/transformer-math";

const TOKENS = ["the", "cat", "sat", "on"];

const INIT_Q: Matrix = [
  [1, 0, 0, 0],
  [0, 1, 0, 0],
  [0, 0, 1, 0],
  [0, 0, 0, 1],
];
const INIT_K: Matrix = [
  [1, 0, 0, 0],
  [0, 1, 0, 0],
  [0, 0, 1, 0],
  [0, 0, 0, 1],
];
const INIT_V: Matrix = [
  [0.2, 0.1, 0.0, 0.5],
  [0.9, 0.2, 0.1, 0.0],
  [0.1, 0.8, 0.0, 0.2],
  [0.0, 0.3, 0.9, 0.1],
];

export function ScaledDotProduct() {
  const [Q, setQ] = useState<Matrix>(INIT_Q);
  const [K, setK] = useState<Matrix>(INIT_K);
  const [V, setV] = useState<Matrix>(INIT_V);
  const [causal, setCausal] = useState(false);

  const { scores, masked, weights, output } = useMemo(
    () => scaledDotProductAttention(Q, K, V, { causal }),
    [Q, K, V, causal]
  );

  return (
    <Section
      id="scaled-dot-product"
      eyebrow="Step 4"
      title="Scaled dot-product attention (live)"
      subtitle="Edit any number to see the computation flow through in real time. The full formula is below."
      subtitleTechnical="Scaled dot-product attention: softmax(QKᵀ/√d_k) V. Here Q, K, V are [n × d_k] matrices; the output is [n × d_v]. The 1/√d_k factor keeps pre-softmax logits at unit variance when Q and K have unit-variance entries."
    >
      <div className="card mb-4">
        <div className="text-sm text-muted mb-2">Formula</div>
        <Eq
          block
          tex={String.raw`\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right) V`}
        />
        <div className="flex gap-4 mt-3 text-sm">
          <label className="flex items-center gap-2">
            <input type="checkbox" checked={causal} onChange={(e) => setCausal(e.target.checked)} />
            Apply causal mask (decoder-style)
          </label>
        </div>
      </div>

      <div className="grid md:grid-cols-3 gap-4">
        <div className="card">
          <MatrixEditor title="Q (queries)" value={Q} onChange={setQ} rowLabels={TOKENS} />
        </div>
        <div className="card">
          <MatrixEditor title="K (keys)" value={K} onChange={setK} rowLabels={TOKENS} />
        </div>
        <div className="card">
          <MatrixEditor title="V (values)" value={V} onChange={setV} rowLabels={TOKENS} />
        </div>
      </div>

      <div className="grid md:grid-cols-3 gap-4 mt-4">
        <div className="card">
          <Heatmap
            data={scores}
            rowLabels={TOKENS}
            colLabels={TOKENS}
            title={`QKᵀ / √d_k   (d_k = ${K[0].length}, √d_k ≈ ${round(Math.sqrt(K[0].length), 3)})`}
          />
        </div>
        <div className="card">
          <Heatmap
            data={weights}
            rowLabels={TOKENS}
            colLabels={TOKENS}
            title={causal ? "softmax(masked scores) — row sums = 1" : "softmax(scores) — row sums = 1"}
          />
        </div>
        <div className="card">
          <Heatmap
            data={output}
            rowLabels={TOKENS}
            title="Output = weights × V"
          />
        </div>
      </div>

      <TechnicalOnly>
        <div className="card mt-4">
          <div className="text-sm font-medium mb-2">Why 1/√d_k, derived</div>
          <div className="text-sm text-muted leading-relaxed">
            Assume each component of q, k ∼ N(0, 1) and independent.
            Then <span className="font-mono">q·k = Σ q_i k_i</span> has mean 0 and variance <span className="font-mono">d_k</span>.
            So the raw dot-product's std-dev grows like <span className="font-mono">√d_k</span>; without scaling,
            for d_k = 64 the pre-softmax logits already range over ≈ ±16, which pushes softmax into saturating
            regions and its gradient toward 0. Dividing by <span className="font-mono">√d_k</span> restores
            unit variance and healthy gradients.
          </div>
        </div>
      </TechnicalOnly>

      <div className="mt-4">
        <Callout kind="tip" title="Try this">
          Change one value in row 1 of <span className="kbd">Q</span> so it matches row 2 of <span className="kbd">K</span>.
          Watch the weight for "cat" light up in row 1 of the middle heatmap, and the first row of the output
          pull toward "cat"'s value vector. That's attention.
        </Callout>
      </div>
    </Section>
  );
}
