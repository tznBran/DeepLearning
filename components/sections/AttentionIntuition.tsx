"use client";
import { Section, Analogy, Callout } from "@/components/learn/Section";
import { SimpleOnly, TechnicalOnly } from "@/components/learn/DepthToggle";

export function AttentionIntuition() {
  return (
    <Section
      id="attention"
      eyebrow="Step 3"
      title="Attention, intuitively"
      subtitle="Every token has three roles. It asks a Query (what am I looking for?), offers a Key (how should others find me?), and carries a Value (what should they get if they pick me?)."
      subtitleTechnical="From a single embedding x ∈ ℝ^d_model, three learned linear projections produce q = xW_Q, k = xW_K, v = xW_V. Attention scores come from ⟨q_i, k_j⟩, weighting value vectors v_j by soft matches."
    >
      <div className="grid md:grid-cols-3 gap-4">
        <Role color="from-accent/30 to-accent/5" title="Query (Q)" emoji="🔎">
          "I'm the word <em>it</em>. I'm looking for whatever I refer to."
        </Role>
        <Role color="from-accent2/30 to-accent2/5" title="Key (K)" emoji="🔑">
          "I'm the word <em>cat</em>. Here's a signature you can match."
        </Role>
        <Role color="from-good/30 to-good/5" title="Value (V)" emoji="📦">
          "If you pick me, I'll hand you my meaning vector."
        </Role>
      </div>

      <TechnicalOnly>
        <div className="card mt-4">
          <div className="text-sm font-medium mb-2">Three projections per layer, per head</div>
          <div className="text-sm text-muted leading-relaxed">
            For head i: <span className="font-mono">W^Q_i, W^K_i ∈ ℝ^(d_model × d_k)</span> and{" "}
            <span className="font-mono">W^V_i ∈ ℝ^(d_model × d_v)</span>. A single multi-head block therefore
            has <span className="font-mono">h·(2·d_model·d_k + d_model·d_v) + d_model·(h·d_v)</span>
            ≈ <span className="font-mono">4·d_model²</span> parameters when{" "}
            <span className="font-mono">d_k = d_v = d_model/h</span> — same cost as one big attention, with the
            bonus of specialization.
          </div>
        </div>
      </TechnicalOnly>

      <div className="grid md:grid-cols-2 gap-4 mt-4">
        <SimpleOnly>
          <Analogy>
            Imagine a <strong>library</strong>: your question is the Query, each book has a Key (its catalog
            card) and a Value (its contents). Attention measures how well your Query matches each Key, then
            returns a blended summary of the Values weighted by those matches.
          </Analogy>
        </SimpleOnly>
        <Callout kind="info" title="Self-attention vs cross-attention">
          In <strong>self-attention</strong>, Q, K, V all come from the same sentence. In
          <strong> encoder–decoder (cross) attention</strong>, Q comes from the decoder while K and V come from
          the encoder — this is how the translator "looks back" at the source sentence.
        </Callout>
      </div>
    </Section>
  );
}

function Role({ color, title, emoji, children }: { color: string; title: string; emoji: string; children: React.ReactNode }) {
  return (
    <div className={`rounded-2xl border border-white/10 p-5 bg-gradient-to-br ${color}`}>
      <div className="text-3xl">{emoji}</div>
      <div className="mt-2 font-medium">{title}</div>
      <div className="text-sm text-muted mt-1 leading-relaxed">{children}</div>
    </div>
  );
}
