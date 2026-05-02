"use client";
import { useState } from "react";
import { TopicHeader } from "@/components/learn/TopicHeader";
import { Section, Callout, Analogy } from "@/components/learn/Section";
import { SimpleOnly, TechnicalOnly } from "@/components/learn/DepthToggle";
import { Eq } from "@/components/learn/Math";
import { QuizCard } from "@/components/learn/QuizCard";
import { GenericSandbox, fmtBig } from "@/components/learn/GenericSandbox";
import { GenericAssemble } from "@/components/learn/GenericAssemble";
import { MoERouting } from "@/components/viz/MoERouting";
import { motion } from "framer-motion";
import { ArrowRight, Network, Brain } from "lucide-react";
import {
  MOE_PRESET_SWITCH, MOE_PRESET_MIXTRAL, MOE_PRESET_GLAM,
  moeTotalParams, moeActiveParams, moeFlopsPerToken,
  moeQualityScore, moeValidate,
  MOE_QUIZZES, MOE_FINAL,
  type MoEHyperparams,
} from "@/lib/moe-data";

export default function Page() {
  const [hp, setHp] = useState<MoEHyperparams>(MOE_PRESET_MIXTRAL);
  return (
    <div className="space-y-24">
      <TopicHeader slug="moe" />

      <section id="intro" className="grid-bg rounded-3xl border border-white/5 p-6 md:p-12">
        <div className="max-w-3xl">
          <div className="chip mb-4">Scaling · 2017 (Shazeer) → 2024 (Mixtral)</div>
          <motion.h1 initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5 }}
            className="text-4xl md:text-6xl font-semibold tracking-tight leading-[1.05]">
            Mixture of Experts:
            <br />
            <span className="bg-gradient-to-r from-accent to-accent2 bg-clip-text text-transparent">
              big model, small bill.
            </span>
          </motion.h1>
          <p className="text-muted mt-5 text-lg leading-relaxed">
            What if only a small fraction of your model needs to fire for any given token? Replace the FFN with
            many specialist FFNs and a router that picks the best ones per token. You get the knowledge of a huge
            model at the FLOPs of a small one. Mixtral, GLaM, GPT-4, Gemini — all sparse.
          </p>
          <div className="mt-6 flex flex-wrap gap-3">
            <a href="#routing" className="btn-primary">Watch tokens get routed <ArrowRight className="h-4 w-4" /></a>
            <a href="#sandbox" className="btn"><Network className="h-4 w-4" /> Sandbox</a>
            <a href="#final" className="btn"><Brain className="h-4 w-4" /> Final test</a>
          </div>
        </div>
        <div className="mt-8">
          <Analogy>
            A hospital has 32 specialist doctors. When you walk in with a broken arm, you don't need the cardiologist,
            the dermatologist, and the neurologist all examining you. The triage nurse routes you to the orthopedic
            surgeon. Same hospital — far less doctor-time per patient.
          </Analogy>
        </div>
      </section>

      {/* Setup */}
      <Section
        id="setup"
        eyebrow="Step 1"
        title="Replace one FFN with N experts"
        subtitle="Each MoE layer holds a router and N feed-forward networks. The router scores experts; only the top-k of them run for each token."
        subtitleTechnical="Standard Transformer block: Attn → FFN. MoE block: Attn → MoE-FFN, where MoE-FFN = router(x) selects k of E experts, runs them, mixes outputs by router weights."
      >
        <div className="grid md:grid-cols-2 gap-4">
          <div className="card">
            <div className="font-medium mb-2">The forward pass</div>
            <Eq block tex={String.raw`g = \mathrm{softmax}(W_r x), \quad y = \sum_{i \in \text{top-}k(g)} g_i \cdot \mathrm{FFN}_i(x)`} />
            <div className="text-sm text-muted mt-2">
              <span className="font-mono">W_r ∈ ℝ^{`{E×d}`}</span>: tiny router. Rest of the cost is the k experts that run.
            </div>
          </div>
          <div className="space-y-3">
            <Callout kind="info" title="Total vs active params">
              An MoE layer with 32 experts of size F has 32F FFN parameters total, but only kF run per token.
              Capacity (knowledge) decouples from per-token compute.
            </Callout>
            <Callout kind="tip" title="Why FFN, not attention?">
              FFN is where most parameters and compute live in a Transformer (≈ 2/3 of params). Sparsifying it
              gives the biggest savings. Sparse-attention is a separate thing — see <a className="underline decoration-dotted" href="/learn/attention-variants">Attention Variants</a>.
            </Callout>
          </div>
        </div>
        <div className="mt-4">
          <QuizCard id="moe:intro" questions={MOE_QUIZZES.intro} />
        </div>
      </Section>

      {/* Routing viz */}
      <Section
        id="routing"
        eyebrow="Step 2"
        title="The router decides"
        subtitle="Hover a token to see where it goes. Switch to 'Collapsed' and watch a few experts hog every token — the failure mode that load-balancing losses prevent."
      >
        <MoERouting />
        <div className="grid md:grid-cols-3 gap-4 mt-4">
          <Callout kind="tip" title="Try this">
            Click <span className="kbd">Collapsed</span>, then <span className="kbd">Expert-choice</span>. Notice
            the imbalance metric drop dramatically — expert-choice routing guarantees per-expert capacity.
          </Callout>
          <Callout kind="info" title="Auxiliary loss">
            Standard load-balance loss: encourage uniform expert usage <em>and</em> uniform router probability
            mass per expert. Often combined with a small "z-loss" that keeps router logits bounded.
          </Callout>
          <Callout kind="warn" title="Capacity overflow">
            Each expert has a fixed buffer (capacity_factor × ideal_load). Tokens beyond it get dropped or sent
            to the next-best expert. Why capacity_factor &gt; 1 helps.
          </Callout>
        </div>
        <div className="mt-4">
          <QuizCard id="moe:routing" questions={MOE_QUIZZES.routing} />
        </div>
      </Section>

      {/* Loss math */}
      <Section
        id="losses"
        eyebrow="Step 3"
        title="Auxiliary losses keep the router honest"
      >
        <div className="grid md:grid-cols-2 gap-4">
          <div className="card">
            <div className="font-medium mb-2">Load-balancing loss (Switch)</div>
            <Eq block tex={String.raw`\mathcal{L}_{\text{aux}} = E \cdot \sum_{i=1}^{E} f_i \cdot P_i`} />
            <div className="text-sm text-muted mt-2">
              <span className="font-mono">f_i</span> = fraction of tokens routed to expert i.{" "}
              <span className="font-mono">P_i</span> = average router probability for expert i. Minimized when
              both are uniform — i.e., 1/E.
            </div>
          </div>
          <div className="card">
            <div className="font-medium mb-2">Router z-loss</div>
            <Eq block tex={String.raw`\mathcal{L}_z = \frac{1}{B} \sum_b \big(\log \sum_e e^{x_{b,e}}\big)^2`} />
            <div className="text-sm text-muted mt-2">
              Penalizes very large router logits → improves training stability and FP16 numerical behavior.
              Used in ST-MoE, GLaM.
            </div>
          </div>
        </div>
      </Section>

      {/* Routing variants */}
      <Section
        id="variants"
        eyebrow="The router zoo"
        title="Beyond plain top-k"
      >
        <div className="grid md:grid-cols-2 lg:grid-cols-4 gap-3">
          {[
            ["Switch (top-1)", "Pick exactly one expert per token. Simplest, fastest, most communication-efficient."],
            ["Top-k (k=2)", "Pick best two; mix outputs by router weights. Mixtral, GShard, GLaM."],
            ["Expert-choice", "Each expert picks its top-c tokens. Perfect load balance by construction; some tokens may go nowhere."],
            ["Hash routing", "Deterministic hash of token → expert. No learned router; surprisingly competitive."],
            ["Soft routing", "Use full softmax weights — but mask gradients to top-k. Smoother training, denser compute."],
            ["Stochastic routing", "Add noise to router logits during training. Encourages exploration of experts."],
            ["Hierarchical", "Two-level router: pick a group, then pick an expert within. Scales to thousands of experts."],
            ["DeepSeek-MoE", "Many small experts + 'shared' experts that always run. Improves specialization."],
          ].map(([t, d]) => (
            <div key={t} className="card">
              <div className="font-medium mb-1">{t}</div>
              <div className="text-sm text-muted">{d}</div>
            </div>
          ))}
        </div>
        <div className="mt-4">
          <QuizCard id="moe:scaling" questions={MOE_QUIZZES.scaling} />
        </div>
      </Section>

      {/* Distributed */}
      <Section
        id="systems"
        eyebrow="Systems matter"
        title="The real cost: communication"
        subtitle="When experts live on different GPUs, every token's chosen expert dictates a routing — a global all-to-all."
      >
        <div className="grid md:grid-cols-2 gap-4">
          <Callout kind="info" title="All-to-all bandwidth">
            For B tokens × top-k routes across N GPUs, you transmit O(Bkd / N) per device per direction. At
            scale this dominates. NVLink + SHARP help; tensor-parallel intra-node + expert-parallel inter-node is
            the modern recipe.
          </Callout>
          <Callout kind="warn" title="Memory not FLOPs is the bottleneck for inference">
            At inference time you must load all experts' weights into memory even if only k run per token.
            That's why Mixtral 8×7B needs ~90 GB to serve at fp16 — not 13 GB.
          </Callout>
        </div>
      </Section>

      {/* Assemble */}
      <Section
        id="assemble"
        eyebrow="Hands-on"
        title="Build a MoE block forward pass"
      >
        <GenericAssemble
          blocks={[
            { id: "x", label: "Input x", hint: "Token activation" },
            { id: "router", label: "Router logits g = Wr · x", hint: "E × 1 vector" },
            { id: "softmax", label: "softmax(g)", hint: "Probabilities over experts" },
            { id: "topk", label: "Pick top-k experts", hint: "Sparse selection" },
            { id: "experts", label: "Run only those experts on x", hint: "Sparse compute" },
            { id: "mix", label: "Combine: y = Σ g_i · FFN_i(x)", hint: "Weighted sum over chosen experts" },
            { id: "aux", label: "Add auxiliary load-balance loss", hint: "During training" },
          ]}
          zones={[{
            id: "main", title: "MoE-FFN forward + aux loss",
            correct: ["x", "router", "softmax", "topk", "experts", "mix", "aux"],
          }]}
        />
      </Section>

      {/* Sandbox */}
      <Section id="sandbox" eyebrow="Tweak it" title="MoE sandbox">
        <GenericSandbox<MoEHyperparams>
          hp={hp}
          setHp={setHp}
          presets={[
            { label: "Switch-Base", value: MOE_PRESET_SWITCH },
            { label: "Mixtral-8×7B", value: MOE_PRESET_MIXTRAL },
            { label: "GLaM-style", value: MOE_PRESET_GLAM },
          ]}
          knobs={[
            { key: "hidden", label: "Hidden d", min: 256, max: 16384, step: 128 },
            { key: "ffnHidden", label: "Per-expert FFN dim", min: 512, max: 65536, step: 256 },
            { key: "numExperts", label: "Num experts E", min: 2, max: 256, step: 1 },
            { key: "topK", label: "Top-k", min: 1, max: 8, step: 1 },
            { key: "layers", label: "Layers", min: 6, max: 96, step: 2 },
            { key: "capacityFactor", label: "Capacity factor", min: 0.5, max: 4, step: 0.05 },
            {
              key: "router", label: "Router", type: "select", min: 0, max: 0,
              options: [
                { value: "switch", label: "Switch (top-1)" },
                { value: "top-k", label: "Top-k" },
                { value: "expert-choice", label: "Expert-choice" },
              ],
            },
            {
              key: "routingLoss", label: "Aux loss", type: "select", min: 0, max: 0,
              options: [
                { value: "load_balance", label: "Load balance" },
                { value: "z_loss", label: "Z-loss" },
                { value: "both", label: "Both" },
                { value: "none", label: "None (don't!)" },
              ],
            },
          ]}
          stats={[
            { label: "Total params", value: fmtBig(moeTotalParams(hp)) },
            { label: "Active per token", value: fmtBig(moeActiveParams(hp)) },
            { label: "Total / Active", value: `${(moeTotalParams(hp) / moeActiveParams(hp)).toFixed(1)}×` },
            { label: "FLOPs / token", value: fmtBig(moeFlopsPerToken(hp)) },
          ]}
          warnings={moeValidate(hp)}
          qualityScore={moeQualityScore(hp)}
        />
        <div className="grid md:grid-cols-3 gap-4 mt-4">
          <Callout kind="tip" title="Sweet spot">
            top-k = 2 with E ≈ 8–64 captures most of the quality gains; higher k or E shows diminishing returns.
          </Callout>
          <Callout kind="info" title="Inference vs training">
            For inference, batch up tokens that go to the same experts ('expert grouping') to maximize GPU
            utilization.
          </Callout>
          <Callout kind="warn" title="Don't compare params to dense">
            A 50B-active MoE doesn't beat a 50B dense model on quality. Compare at iso-FLOPs, not iso-params.
          </Callout>
        </div>
      </Section>

      <Section id="final" eyebrow="Test yourself" title="MoE final test">
        <QuizCard id="moe:final" questions={MOE_FINAL} />
      </Section>

      <Section id="glossary" eyebrow="Reference" title="Glossary">
        <div className="card">
          <div className="grid md:grid-cols-2 gap-x-6 gap-y-3 text-sm">
            {[
              ["Expert", "An FFN block. MoE has E of them per layer, only k run per token."],
              ["Router", "Tiny linear layer producing per-expert logits per token."],
              ["Top-k", "Number of experts each token routes to. k=1 (Switch), k=2 (Mixtral), …"],
              ["Capacity factor", "Per-expert buffer size as a multiple of ideal load. Lower = more tokens dropped."],
              ["Load-balance loss", "Auxiliary loss penalizing skewed expert utilization."],
              ["Z-loss", "Penalizes large router logits — improves stability."],
              ["Expert-choice routing", "Experts pick their top-c tokens; perfectly balanced."],
              ["All-to-all", "Distributed primitive used for dispatching tokens to remote experts."],
              ["Active vs total params", "k experts × FFN size + shared (active) vs E × FFN + shared (total)."],
              ["Sparse / dense MoE", "Sparse: only top-k experts run. Dense: weighted mixture of all (rare in modern systems)."],
            ].map(([t, d]) => (
              <div key={t}>
                <div className="font-medium">{t}</div>
                <div className="text-muted">{d}</div>
              </div>
            ))}
          </div>
        </div>
      </Section>
    </div>
  );
}
