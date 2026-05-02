"use client";
import { useState } from "react";
import { TopicHeader } from "@/components/learn/TopicHeader";
import { Section, Callout, Analogy } from "@/components/learn/Section";
import { SimpleOnly, TechnicalOnly } from "@/components/learn/DepthToggle";
import { Eq } from "@/components/learn/Math";
import { QuizCard } from "@/components/learn/QuizCard";
import { GenericSandbox, fmtBig } from "@/components/learn/GenericSandbox";
import { AttentionPatterns } from "@/components/viz/AttentionPatterns";
import { HeadSharing } from "@/components/viz/HeadSharing";
import { motion } from "framer-motion";
import { ArrowRight, Zap, Brain } from "lucide-react";
import {
  ATTN_PRESET_MHA, ATTN_PRESET_GQA, ATTN_PRESET_MQA, ATTN_PRESET_SLIDING,
  attnKVCacheBytes, attnComputeFlops, attnMemoryBytes,
  attnQualityScore, attnValidate,
  ATTN_QUIZZES, ATTN_FINAL,
  type AttnVariantHyperparams,
} from "@/lib/attn-variants-data";

function fmtBytes(b: number): string {
  if (b < 1024) return `${b} B`;
  if (b < 1024 ** 2) return `${(b / 1024).toFixed(1)} KB`;
  if (b < 1024 ** 3) return `${(b / 1024 ** 2).toFixed(1)} MB`;
  return `${(b / 1024 ** 3).toFixed(2)} GB`;
}

export default function Page() {
  const [hp, setHp] = useState<AttnVariantHyperparams>(ATTN_PRESET_GQA);
  return (
    <div className="space-y-24">
      <TopicHeader slug="attention-variants" />

      <section id="intro" className="grid-bg rounded-3xl border border-white/5 p-6 md:p-12">
        <div className="max-w-3xl">
          <div className="chip mb-4">Scaling · 2019–present</div>
          <motion.h1 initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5 }}
            className="text-4xl md:text-6xl font-semibold tracking-tight leading-[1.05]">
            Attention variants:
            <br />
            <span className="bg-gradient-to-r from-accent to-accent2 bg-clip-text text-transparent">
              same idea, faster math.
            </span>
          </motion.h1>
          <p className="text-muted mt-5 text-lg leading-relaxed">
            Vanilla attention is O(n²) — fine for n=512, painful for n=128k. Modern LLMs use a stack of tricks:
            FlashAttention (faster math), GQA / MQA (smaller KV cache), sliding window (sparser pattern), linear
            attention (asymptotic gains). Pick the right combination for your context length and hardware.
          </p>
          <div className="mt-6 flex flex-wrap gap-3">
            <a href="#patterns" className="btn-primary">Compare patterns <ArrowRight className="h-4 w-4" /></a>
            <a href="#sandbox" className="btn"><Zap className="h-4 w-4" /> Sandbox</a>
            <a href="#final" className="btn"><Brain className="h-4 w-4" /> Final test</a>
          </div>
        </div>
        <div className="mt-8">
          <Analogy>
            Think of plain attention as everyone in a 100,000-person conference reading every other person's
            badge before speaking. FlashAttention is a faster way to do the same reading. Sliding-window only
            looks at people sitting nearby. GQA is having one shared list of badges per row, not one per person.
          </Analogy>
        </div>
      </section>

      {/* Why */}
      <Section
        id="why"
        eyebrow="Step 1"
        title="The two costs to attack"
        subtitle="Attention has two costs: compute (FLOPs) and memory (the n×n matrix and the KV cache)."
        subtitleTechnical="Training cost is dominated by computing softmax(QKᵀ/√d)V. Inference cost is dominated by the KV cache size, which grows with sequence length."
      >
        <div className="grid md:grid-cols-2 gap-4">
          <div className="card">
            <div className="font-medium mb-2">Compute (training)</div>
            <Eq block tex={String.raw`\mathcal{O}\!\big(n^2 \cdot d\big) \text{ per layer}`} />
            <div className="text-sm text-muted mt-2">
              n=512, d=1024 → 0.5 GFLOPs/layer. n=32k, d=4096 → ~17 TFLOPs/layer. Quadratic gets ugly fast.
            </div>
          </div>
          <div className="card">
            <div className="font-medium mb-2">Memory (inference KV cache)</div>
            <Eq block tex={String.raw`\text{KV cache} = 2 \cdot L \cdot n \cdot h_{kv} \cdot d_h \cdot \text{bytes}`} />
            <div className="text-sm text-muted mt-2">
              For LLaMA-2-70B at 32k context: ~10 GB just for KV at fp16. Often the dominant memory cost during
              generation — and exactly what GQA/MQA shrink.
            </div>
          </div>
        </div>
        <div className="mt-4">
          <QuizCard id="attn:intro" questions={ATTN_QUIZZES.intro} />
        </div>
      </Section>

      {/* Patterns */}
      <Section
        id="patterns"
        eyebrow="Step 2"
        title="Sparse-pattern attention"
        subtitle="If you don't need every-to-every connectivity, save the work. Most modern long-context models combine sliding-window with FlashAttention."
      >
        <AttentionPatterns />
        <div className="grid md:grid-cols-3 gap-4 mt-4">
          <Callout kind="tip" title="Sliding window">
            Mistral-7B uses a 4096 sliding window with 32k effective context (info propagates across windows
            through stacked layers). Rolling KV cache halves memory.
          </Callout>
          <Callout kind="info" title="Global tokens">
            Add a few "always-attend" tokens (e.g., [CLS] in Longformer; first 128 tokens in some recipes) so
            information can hop globally in O(n) cost.
          </Callout>
          <Callout kind="warn" title="Quality cost">
            Sparse patterns lose information. Models trained from scratch with sparse attention generally need
            either bigger models or smart hybrid patterns to match dense quality.
          </Callout>
        </div>
        <div className="mt-4">
          <QuizCard id="attn:long" questions={ATTN_QUIZZES.long} />
        </div>
      </Section>

      {/* MHA / GQA / MQA */}
      <Section
        id="kvshare"
        eyebrow="Step 3"
        title="Sharing K and V across heads"
        subtitle="Q remains per-head, but you can share K and V across groups of heads. KV cache shrinks linearly with the sharing."
      >
        <HeadSharing />
        <div className="grid md:grid-cols-3 gap-4 mt-4">
          <div className="card">
            <div className="font-medium mb-1">MHA</div>
            <div className="text-sm text-muted">
              Original (Vaswani 2017): h Q heads + h K heads + h V heads. Most expressive, biggest KV cache.
            </div>
          </div>
          <div className="card">
            <div className="font-medium mb-1">GQA</div>
            <div className="text-sm text-muted">
              h Q heads grouped to h_kv K/V heads. Sweet spot — quality close to MHA, KV cache much smaller. LLaMA-2-70B
              uses 64 Q / 8 KV.
            </div>
          </div>
          <div className="card">
            <div className="font-medium mb-1">MQA</div>
            <div className="text-sm text-muted">
              All Q heads share one K head and one V head. Smallest KV cache, fastest decoding, slight quality
              hit. PaLM, Falcon-7B.
            </div>
          </div>
        </div>
        <div className="mt-4">
          <QuizCard id="attn:kvshare" questions={ATTN_QUIZZES.kvshare} />
        </div>
      </Section>

      {/* FlashAttention */}
      <Section
        id="flash"
        eyebrow="The free lunch"
        title="FlashAttention: same math, IO-aware"
        subtitle="Compute attention in tiles that fit in fast SRAM, never materialize the full n×n matrix in slow HBM. Mathematically identical — just dramatically faster and lower-memory."
      >
        <div className="grid md:grid-cols-2 gap-4">
          <div className="card">
            <div className="font-medium mb-2">The bottleneck FlashAttention removes</div>
            <ul className="text-sm text-muted list-disc pl-5 space-y-1">
              <li>Naïve attention: load Q, K, V from HBM, compute QKᵀ (n×n) into HBM, softmax, multiply by V.</li>
              <li>That n×n matrix is the killer — for n=8k, it's 256 MB per head per layer.</li>
              <li>FlashAttention: tile Q, K, V; do online softmax in SRAM; never write the n×n matrix to HBM.</li>
              <li>Result: 2–4× faster training and inference, drastically less memory. Standard since 2022.</li>
            </ul>
          </div>
          <div className="space-y-3">
            <SimpleOnly>
              <Callout kind="info" title="Why this matters">
                FlashAttention is exact. There's literally no quality cost — it's purely a smarter way to do the
                same math on real GPUs.
              </Callout>
            </SimpleOnly>
            <TechnicalOnly>
              <Callout kind="info" title="The online softmax trick">
                Compute running m_i = max(prev_m_i, current_block_max) and rescale running outputs by
                exp(prev_m_i − m_i). Lets you fuse softmax × matmul into one streaming pass. FA-2 added warp-level
                parallelism; FA-3 uses Hopper's TMA + WGMMA + FP8.
              </Callout>
            </TechnicalOnly>
            <Callout kind="tip" title="Get it">
              In PyTorch ≥ 2.0, `torch.nn.functional.scaled_dot_product_attention` will auto-pick FlashAttention
              when available. Most LLM serving stacks use it by default.
            </Callout>
          </div>
        </div>
      </Section>

      {/* Linear */}
      <Section
        id="linear"
        eyebrow="Other side of the trade"
        title="Linear & low-rank approximations"
        subtitle="If you're willing to give up exactness, attention can be made linear in n."
      >
        <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-3">
          {[
            ["Linear / Performer", "Replace softmax with kernel ϕ(Q)ϕ(K)ᵀ — compute order swaps to O(n·d²)."],
            ["Linformer", "Project K and V down to a fixed sequence length k via learned linear maps. O(n·k·d)."],
            ["Reformer / LSH", "Approximate softmax by hashing similar queries to the same buckets."],
            ["Nyströmformer", "Subsample landmark tokens; reconstruct attention from kernel approximation."],
            ["Mamba / SSM", "Skip attention entirely — use selective state-space models with O(n) cost."],
            ["RWKV", "Recurrent formulation with linear scan; bridges RNN and Transformer."],
          ].map(([t, d]) => (
            <div key={t} className="card">
              <div className="font-medium mb-1">{t}</div>
              <div className="text-sm text-muted">{d}</div>
            </div>
          ))}
        </div>
        <Callout kind="warn" title="Reality check">
          For most real workloads, FlashAttention + GQA + sliding window beats fancy linear attention. Linear
          attention shines for very long ({">"}100k) sequences in research, but rarely in production frontier
          models — yet.
        </Callout>
      </Section>

      {/* Sandbox */}
      <Section id="sandbox" eyebrow="Tweak it" title="Cost calculator">
        <GenericSandbox<AttnVariantHyperparams>
          hp={hp}
          setHp={setHp}
          presets={[
            { label: "MHA · 4k ctx", value: ATTN_PRESET_MHA },
            { label: "GQA · 4k ctx", value: ATTN_PRESET_GQA },
            { label: "MQA · 4k ctx", value: ATTN_PRESET_MQA },
            { label: "Sliding · 32k", value: ATTN_PRESET_SLIDING },
          ]}
          knobs={[
            { key: "hidden", label: "Hidden d", min: 512, max: 16384, step: 128 },
            { key: "numHeads", label: "Q heads", min: 2, max: 64, step: 1 },
            { key: "numKVHeads", label: "KV heads", min: 1, max: 64, step: 1 },
            { key: "seqLen", label: "Sequence length", min: 256, max: 131072, step: 256 },
            { key: "windowSize", label: "Sliding window (0=full)", min: 0, max: 32768, step: 128 },
            {
              key: "variant", label: "Attention variant", type: "select", min: 0, max: 0,
              options: [
                { value: "mha", label: "MHA" },
                { value: "gqa", label: "GQA" },
                { value: "mqa", label: "MQA" },
                { value: "sliding", label: "Sliding window" },
                { value: "linear", label: "Linear" },
                { value: "flash", label: "FlashAttention (exact)" },
              ],
            },
            {
              key: "precision", label: "Precision", type: "select", min: 0, max: 0,
              options: [
                { value: "fp16", label: "fp16" },
                { value: "bf16", label: "bf16" },
                { value: "fp8", label: "fp8" },
              ],
            },
          ]}
          stats={[
            { label: "KV cache / layer", value: fmtBytes(attnKVCacheBytes(hp)) },
            { label: "Compute FLOPs / layer", value: fmtBig(attnComputeFlops(hp)) },
            { label: "Attn matrix mem / layer", value: fmtBytes(attnMemoryBytes(hp)), sub: hp.variant === "flash" || hp.variant === "linear" ? "skipped by kernel" : "" },
            { label: "KV vs full MHA", value: `${(hp.numKVHeads / hp.numHeads * 100).toFixed(0)}%` },
          ]}
          warnings={attnValidate(hp)}
          qualityScore={attnQualityScore(hp)}
        />
      </Section>

      <Section id="final" eyebrow="Test yourself" title="Attention variants final test">
        <QuizCard id="attn:final" questions={ATTN_FINAL} />
      </Section>

      <Section id="glossary" eyebrow="Reference" title="Glossary">
        <div className="card">
          <div className="grid md:grid-cols-2 gap-x-6 gap-y-3 text-sm">
            {[
              ["MHA", "Multi-head attention. Original Transformer; per-head Q, K, V."],
              ["MQA", "Multi-query — all heads share one K, V. Smallest KV cache."],
              ["GQA", "Grouped-query — h Q heads grouped to h_kv K/V heads. Sweet spot."],
              ["KV cache", "Stored K and V from past tokens during autoregressive decoding."],
              ["FlashAttention", "Tile-based exact attention kernel. Standard since 2022."],
              ["Sliding window", "Each query sees ±w neighbors. O(n·w)."],
              ["Global tokens", "A few tokens that attend to everything (and are attended by everything)."],
              ["Linear attention", "Approximation that achieves O(n·d²)."],
              ["RoPE", "Rotary position embedding — encodes positions by rotating Q,K. Plays well with sliding-window."],
              ["Mamba / SSM", "Sub-quadratic alternative: selective state-space models."],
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
