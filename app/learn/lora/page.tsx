"use client";
import { useState } from "react";
import { TopicHeader } from "@/components/learn/TopicHeader";
import { Section, Callout, Analogy } from "@/components/learn/Section";
import { SimpleOnly, TechnicalOnly } from "@/components/learn/DepthToggle";
import { Eq } from "@/components/learn/Math";
import { QuizCard } from "@/components/learn/QuizCard";
import { GenericSandbox, fmtBig } from "@/components/learn/GenericSandbox";
import { GenericAssemble } from "@/components/learn/GenericAssemble";
import { LoRADecomp } from "@/components/viz/LoRADecomp";
import { motion } from "framer-motion";
import { ArrowRight, Wrench, Brain } from "lucide-react";
import {
  LORA_PRESET_LLAMA7B_LORA, LORA_PRESET_LLAMA7B_QLORA, LORA_PRESET_LLAMA70B_QLORA,
  loraTrainableParams, loraPercentOfBase, loraVRAMFullFinetuneGB, loraVRAMLoRAGB,
  loraQualityScore, loraValidate,
  LORA_QUIZZES, LORA_FINAL,
  type LoRAHyperparams,
} from "@/lib/lora-data";

export default function Page() {
  const [hp, setHp] = useState<LoRAHyperparams>(LORA_PRESET_LLAMA7B_QLORA);
  return (
    <div className="space-y-24">
      <TopicHeader slug="lora" />

      <section id="intro" className="grid-bg rounded-3xl border border-white/5 p-6 md:p-12">
        <div className="max-w-3xl">
          <div className="chip mb-4">Adaptation · 2021–2023</div>
          <motion.h1 initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5 }}
            className="text-4xl md:text-6xl font-semibold tracking-tight leading-[1.05]">
            LoRA & QLoRA:
            <br />
            <span className="bg-gradient-to-r from-accent to-accent2 bg-clip-text text-transparent">
              fine-tune giants on a laptop.
            </span>
          </motion.h1>
          <p className="text-muted mt-5 text-lg leading-relaxed">
            Full fine-tuning a 7B model needs ~120 GB of GPU RAM. LoRA needs ~20 GB. QLoRA needs ~6 GB and
            it works on a single consumer GPU. The trick: freeze the pretrained model and train a tiny low-rank
            update on top.
          </p>
          <div className="mt-6 flex flex-wrap gap-3">
            <a href="#decomp" className="btn-primary">See the decomposition <ArrowRight className="h-4 w-4" /></a>
            <a href="#sandbox" className="btn"><Wrench className="h-4 w-4" /> Sandbox</a>
            <a href="#final" className="btn"><Brain className="h-4 w-4" /> Final test</a>
          </div>
        </div>
        <div className="mt-8">
          <Analogy>
            Think of the pretrained model as a beautifully carved ice sculpture. Full fine-tuning melts it down
            and re-casts it. LoRA glues a small, detailed accessory on the side. QLoRA does the same, but first
            it shrinks the sculpture into a compact block of crushed ice that barely fits in the freezer.
          </Analogy>
        </div>
      </section>

      {/* The decomp */}
      <Section
        id="decomp"
        eyebrow="Step 1"
        title="Low-rank update: ΔW = BA"
        subtitle="Replace a full d×d gradient update with two skinny matrices whose product is a low-rank delta. Freeze the rest."
        subtitleTechnical="For any target linear layer with weight W ∈ ℝ^{d×d}, add a trainable ΔW = BA where B ∈ ℝ^{d×r}, A ∈ ℝ^{r×d}, and r ≪ d. Only A and B are trained; W stays frozen."
      >
        <LoRADecomp />
        <div className="mt-4">
          <div className="card">
            <div className="font-medium mb-2">The math</div>
            <Eq block tex={String.raw`h = W x + \frac{\alpha}{r}\, B A\, x,\quad W \text{ frozen},\; A,B \text{ trained}`} />
            <div className="text-sm text-muted mt-2">
              Initialization: A ∼ 𝒩(0, σ²), B = 0. So BA starts at zero, and the adapted model initially
              behaves exactly like the pretrained one.
            </div>
          </div>
        </div>
        <div className="mt-4">
          <QuizCard id="lora:intro" questions={LORA_QUIZZES.intro} />
        </div>
      </Section>

      {/* Why it works */}
      <Section
        id="why"
        eyebrow="Step 2"
        title="Why is low rank enough?"
        subtitle="Fine-tuning a giant model for a new task doesn't actually need to change it much. The delta between pretrained and fine-tuned weights is empirically low-rank."
      >
        <div className="grid md:grid-cols-2 gap-4">
          <div className="card">
            <div className="font-medium mb-2">The intrinsic-rank hypothesis</div>
            <div className="text-sm text-muted leading-relaxed">
              LoRA's paper (Hu et al., 2021) conjectures that <em>the weight change</em> during adaptation lies
              in a low-dimensional subspace. That's why a rank-8 update captures most of the benefit of full
              fine-tuning on many tasks — you're not losing much.
            </div>
          </div>
          <div className="space-y-3">
            <SimpleOnly>
              <Callout kind="info" title="Intuition">
                The pretrained model already knows a lot. The fine-tuning task just needs to nudge it in a few
                specific directions — low-dimensional nudges, not a full overhaul.
              </Callout>
            </SimpleOnly>
            <TechnicalOnly>
              <Callout kind="info" title="Evidence">
                Singular-value analysis of ΔW in actual fine-tunes shows the spectrum is steep — most energy in
                the top few singular values. LoRA bakes that observation into the architecture.
              </Callout>
            </TechnicalOnly>
          </div>
        </div>

        <div className="mt-4">
          <QuizCard id="lora:rank" questions={LORA_QUIZZES.rank} />
        </div>
      </Section>

      {/* QLoRA */}
      <Section
        id="qlora"
        eyebrow="Step 3"
        title="QLoRA: fit a 65B model on one GPU"
        subtitle="Three tricks stack to push LoRA's memory savings even further."
      >
        <div className="grid md:grid-cols-3 gap-4">
          <div className="card">
            <div className="font-medium mb-1">4-bit NormalFloat</div>
            <div className="text-sm text-muted">
              Quantize the frozen base to 4-bit using quantile-matched levels (NF4). Halves memory again vs int8.
            </div>
          </div>
          <div className="card">
            <div className="font-medium mb-1">Double quantization</div>
            <div className="text-sm text-muted">
              Even the quantization constants themselves are quantized. ~0.5 bits per parameter saved.
            </div>
          </div>
          <div className="card">
            <div className="font-medium mb-1">Paged optimizers</div>
            <div className="text-sm text-muted">
              Use NVIDIA unified memory to swap optimizer state to CPU on demand. Handles occasional memory spikes.
            </div>
          </div>
        </div>
        <div className="mt-4">
          <QuizCard id="lora:qlora" questions={LORA_QUIZZES.qlora} />
        </div>
      </Section>

      {/* Assemble */}
      <Section
        id="assemble"
        eyebrow="Hands-on"
        title="Assemble a LoRA adapter"
        subtitle="Put the LoRA forward-pass pieces in the right order. Remember: the frozen base and the adapter branch both receive x, and their outputs add."
      >
        <GenericAssemble
          blocks={[
            { id: "x", label: "Input x", hint: "Activation entering the layer" },
            { id: "w", label: "Frozen weight W  (→ W·x)", hint: "Pretrained, not trained" },
            { id: "a", label: "LoRA A  (r × d)  (→ A·x)", hint: "Down-project to rank r" },
            { id: "b", label: "LoRA B  (d × r)  (→ B·(A·x))", hint: "Up-project back to d" },
            { id: "scale", label: "Scale by α / r", hint: "Control update magnitude" },
            { id: "sum", label: "Add W·x + (α/r)·B·A·x", hint: "Combine branches" },
            { id: "out", label: "Output h", hint: "" },
          ]}
          zones={[{
            id: "main",
            title: "LoRA forward",
            correct: ["x", "w", "a", "b", "scale", "sum", "out"],
          }]}
        />
      </Section>

      {/* Merging */}
      <Section
        id="merge"
        eyebrow="Deployment"
        title="Zero-overhead inference"
        subtitle="Once trained, fold the adapter into the base weights. No extra latency, no extra memory."
      >
        <div className="grid md:grid-cols-2 gap-4">
          <div className="card">
            <Eq block tex={String.raw`W' = W + \frac{\alpha}{r} BA`} />
            <div className="text-sm text-muted mt-2">
              One-time matrix add. From then on inference is exactly the same shape as the pretrained model — a
              huge practical advantage over prompt tuning or prefix tuning.
            </div>
          </div>
          <Callout kind="tip" title="Adapter hot-swapping">
            Since BA is a tiny, task-specific delta, you can keep many adapters in memory and compose them on the
            fly — "translation adapter + medical adapter + formal-tone adapter" — without retraining. PEFT
            libraries ship utilities for this.
          </Callout>
        </div>
      </Section>

      {/* Sandbox */}
      <Section id="sandbox" eyebrow="Tweak it" title="LoRA / QLoRA sandbox">
        <GenericSandbox<LoRAHyperparams>
          hp={hp}
          setHp={setHp}
          presets={[
            { label: "LoRA · LLaMA-7B", value: LORA_PRESET_LLAMA7B_LORA },
            { label: "QLoRA · LLaMA-7B", value: LORA_PRESET_LLAMA7B_QLORA },
            { label: "QLoRA · LLaMA-70B", value: LORA_PRESET_LLAMA70B_QLORA },
          ]}
          knobs={[
            { key: "baseParams", label: "Base size (B params)", min: 0.3, max: 180, step: 0.1 },
            { key: "hidden", label: "Hidden size d", min: 512, max: 16384, step: 256 },
            { key: "layers", label: "Layers L", min: 12, max: 120 },
            { key: "rank", label: "Rank r", min: 1, max: 256 },
            { key: "alpha", label: "Alpha α", min: 1, max: 512 },
            { key: "dropout", label: "Dropout", min: 0, max: 0.5, step: 0.05 },
            { key: "trainTokens", label: "Train tokens (M)", min: 1, max: 2000, step: 1 },
            {
              key: "targetModules", label: "Target modules", type: "select", min: 0, max: 0,
              options: [
                { value: "qv", label: "Q, V  (original paper)" },
                { value: "qkv", label: "Q, K, V" },
                { value: "qkvo", label: "Q, K, V, O" },
                { value: "all", label: "All linears (attn + FFN)" },
              ],
            },
            {
              key: "quantization", label: "Base quantization", type: "select", min: 0, max: 0,
              options: [
                { value: "none", label: "None (fp16 base)" },
                { value: "int8", label: "int8" },
                { value: "nf4", label: "NF4 (QLoRA)" },
              ],
            },
          ]}
          stats={[
            { label: "Trainable params", value: fmtBig(loraTrainableParams(hp)) },
            { label: "% of base", value: `${loraPercentOfBase(hp).toFixed(2)}%` },
            { label: "Full FT VRAM", value: `${loraVRAMFullFinetuneGB(hp).toFixed(1)} GB`, sub: "weights+grads+Adam" },
            { label: "LoRA VRAM", value: `${loraVRAMLoRAGB(hp).toFixed(1)} GB`, sub: "ex-activations" },
          ]}
          warnings={loraValidate(hp)}
          qualityScore={loraQualityScore(hp)}
        />
        <div className="grid md:grid-cols-3 gap-4 mt-4">
          <Callout kind="tip" title="Rank vs coverage">
            Fixed compute budget? Prefer broader coverage (more target modules) over higher rank.
          </Callout>
          <Callout kind="info" title="α/r is the effective LR multiplier">
            Keep α ≈ 2r for stable training across different ranks. Scaling by α/r makes adapting easy.
          </Callout>
          <Callout kind="warn" title="NF4 limits">
            4-bit is great for fine-tuning, but re-using the quantized model for <em>training from scratch</em>
            won't work.
          </Callout>
        </div>
      </Section>

      <Section id="final" eyebrow="Test yourself" title="LoRA / QLoRA final test">
        <QuizCard id="lora:final" questions={LORA_FINAL} />
      </Section>

      <Section id="glossary" eyebrow="Reference" title="Glossary">
        <div className="card">
          <div className="grid md:grid-cols-2 gap-x-6 gap-y-3 text-sm">
            {[
              ["Rank r", "Bottleneck dimension of the adapter. Sets capacity of ΔW."],
              ["Alpha α", "Scaling constant. Effective update = (α/r)·BA."],
              ["Target modules", "Which linear layers get adapters — Q and V is cheapest, all-linears is strongest."],
              ["Adapter merging", "W ← W + (α/r)·BA — zero-overhead inference."],
              ["NF4", "4-bit NormalFloat — quantization levels placed at Gaussian quantiles."],
              ["Double quantization", "Also quantize the per-block quantization constants."],
              ["Paged optimizer", "NVIDIA unified memory for optimizer state spillover."],
              ["PEFT", "Parameter-efficient fine-tuning — umbrella term (LoRA, prefix, prompt, IA3 …)."],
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
