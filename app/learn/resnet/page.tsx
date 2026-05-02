"use client";
import { useState } from "react";
import { TopicHeader } from "@/components/learn/TopicHeader";
import { Section, Callout, Analogy } from "@/components/learn/Section";
import { SimpleOnly, TechnicalOnly } from "@/components/learn/DepthToggle";
import { Eq } from "@/components/learn/Math";
import { QuizCard } from "@/components/learn/QuizCard";
import { GenericSandbox, fmtBig } from "@/components/learn/GenericSandbox";
import { GenericAssemble } from "@/components/learn/GenericAssemble";
import { ResNetGradient } from "@/components/viz/ResNetGradient";
import { ResNetClassifier } from "@/components/viz/ResNetClassifier";
import { motion } from "framer-motion";
import { ArrowRight, Layers, Brain } from "lucide-react";
import {
  RESNET_PRESET_18, RESNET_PRESET_50, RESNET_PRESET_152,
  resnetParamCount, resnetFlops, resnetTop1, resnetValidate,
  RESNET_QUIZZES, RESNET_FINAL,
  type ResNetHyperparams,
} from "@/lib/resnet-data";

export default function Page() {
  const [hp, setHp] = useState<ResNetHyperparams>(RESNET_PRESET_50);
  return (
    <div className="space-y-24">
      <TopicHeader slug="resnet" />

      <section id="intro" className="grid-bg rounded-3xl border border-white/5 p-6 md:p-12">
        <div className="max-w-3xl">
          <div className="chip mb-4">Vision · 2015 · He et al.</div>
          <motion.h1 initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5 }}
            className="text-4xl md:text-6xl font-semibold tracking-tight leading-[1.05]">
            ResNet:
            <br />
            <span className="bg-gradient-to-r from-accent to-accent2 bg-clip-text text-transparent">
              one tiny addition, 100+ layers deep.
            </span>
          </motion.h1>
          <p className="text-muted mt-5 text-lg leading-relaxed">
            Before ResNet, deeper networks trained <em>worse</em> than shallow ones — even on training data. The
            paper showed why and fixed it with a one-line change: add the input back to the output of every block.
            That tiny tweak unlocked 152-layer networks and beat human-level ImageNet accuracy.
          </p>
          <div className="mt-6 flex flex-wrap gap-3">
            <a href="#vanishing" className="btn-primary">See the gradient flow <ArrowRight className="h-4 w-4" /></a>
            <a href="#live-demo" className="btn"><Layers className="h-4 w-4" /> Live demo</a>
            <a href="#final" className="btn"><Brain className="h-4 w-4" /> Final test</a>
          </div>
        </div>
        <div className="mt-8">
          <Analogy>
            Imagine carrying a backpack up a mountain (each layer is one step). Without skip connections, every
            step <em>must</em> rebuild the whole backpack from scratch. With skips, you can pass the backpack along
            and only add a small adjustment at each step. Much easier to learn.
          </Analogy>
        </div>
      </section>

      {/* Vanishing / motivation */}
      <Section
        id="vanishing"
        eyebrow="Step 1"
        title="The degradation problem"
        subtitle="As CNNs got deeper, training error stopped going down. The fix isn't 'more regularization' — it's making the optimizer's job easier."
        subtitleTechnical="Plain very-deep CNNs degrade because identity mapping is hard to learn through stacks of nonlinear layers. Skip connections re-parameterize the problem so identity is the easy default."
      >
        <ResNetGradient />
        <div className="mt-4">
          <QuizCard id="resnet:vanishing" questions={RESNET_QUIZZES.vanishing} />
        </div>
      </Section>

      {/* Residual block */}
      <Section
        id="residual"
        eyebrow="Step 2"
        title="The residual block"
        subtitle="A few conv layers in series, plus a shortcut that adds the input straight to the output."
        subtitleTechnical="Standard block: y = ReLU(F(x) + x) where F is two 3×3 convs (basic) or 1×1 → 3×3 → 1×1 (bottleneck). When dimensions don't match, the shortcut becomes a 1×1 projection conv W_s."
      >
        <div className="grid md:grid-cols-2 gap-4">
          <div className="card">
            <div className="font-medium mb-2">Basic block (used in ResNet-18, -34)</div>
            <Eq block tex={String.raw`y = \mathrm{ReLU}\!\big(\mathrm{BN}(W_2 \cdot \mathrm{ReLU}(\mathrm{BN}(W_1 x))) + x\big)`} />
            <div className="text-sm text-muted mt-2">
              Two 3×3 convs with BN/ReLU; the input bypasses them via the identity skip.
            </div>
          </div>
          <div className="card">
            <div className="font-medium mb-2">Bottleneck block (used in ResNet-50, -101, -152)</div>
            <div className="text-sm text-muted">
              <span className="font-mono">1×1 (reduce) → 3×3 (process) → 1×1 (expand)</span>. The 1×1s shrink and
              re-expand the channel count so the expensive 3×3 happens at lower width — much cheaper for very
              deep nets.
            </div>
          </div>
        </div>

        <div className="grid md:grid-cols-2 gap-4 mt-4">
          <Callout kind="info" title="Why does y = F(x) + x help?">
            <div className="text-sm">
              ∂y/∂x = I + ∂F/∂x. The identity term keeps gradients flowing back through the network even when
              the residual function's gradient is small. No more multiplicative chain of doom.
            </div>
          </Callout>
          <Callout kind="tip" title="Pre-activation variant">
            ResNet v2 (He et al., 2016) reorders the block as <span className="font-mono">BN → ReLU → Conv</span>,
            making the identity path completely clean. Helps for very deep nets (1000+ layers).
          </Callout>
        </div>

        <div className="mt-4">
          <QuizCard id="resnet:residual" questions={RESNET_QUIZZES.residual} />
        </div>
      </Section>

      {/* Live demo */}
      <Section
        id="live-demo"
        eyebrow="Live demo"
        title="A real ResNet-50, in your browser"
        subtitle="Pick a sample image (or upload your own). The actual ResNet-50 trained on ImageNet runs locally via WebAssembly and tells you what it sees."
        subtitleTechnical="Powered by transformers.js + ONNX Runtime Web. Model fetched from the Hugging Face CDN (≈100 MB) and cached. Output: top-5 over 1000 ImageNet classes."
      >
        <ResNetClassifier />
      </Section>

      {/* Assemble */}
      <Section
        id="assemble"
        eyebrow="Hands-on"
        title="Assemble a residual block"
        subtitle="Put the pieces of a basic ResNet block in the right order. The skip connection runs <em>around</em> the residual branch — don't put it inside."
      >
        <GenericAssemble
          blocks={[
            { id: "in", label: "Input x", hint: "Activation entering the block" },
            { id: "conv1", label: "3×3 Conv", hint: "First conv on the residual branch" },
            { id: "bn1", label: "BatchNorm", hint: "Normalize" },
            { id: "relu1", label: "ReLU", hint: "Nonlinearity inside the branch" },
            { id: "conv2", label: "3×3 Conv", hint: "Second conv on the residual branch" },
            { id: "bn2", label: "BatchNorm", hint: "Normalize" },
            { id: "add", label: "Add (skip + branch)", hint: "y = F(x) + x" },
            { id: "relu2", label: "ReLU", hint: "Final nonlinearity" },
          ]}
          zones={[{
            id: "main",
            title: "Basic residual block",
            correct: ["in", "conv1", "bn1", "relu1", "conv2", "bn2", "add", "relu2"],
          }]}
        />
      </Section>

      {/* Sandbox */}
      <Section id="sandbox" eyebrow="Tweak it" title="ResNet variants & scaling">
        <GenericSandbox<ResNetHyperparams>
          hp={hp}
          setHp={setHp}
          presets={[
            { label: "ResNet-18", value: RESNET_PRESET_18 },
            { label: "ResNet-50", value: RESNET_PRESET_50 },
            { label: "ResNet-152", value: RESNET_PRESET_152 },
          ]}
          knobs={[
            {
              key: "depth", label: "Depth", type: "select", min: 0, max: 0,
              options: [
                { value: "18", label: "18" },
                { value: "34", label: "34" },
                { value: "50", label: "50" },
                { value: "101", label: "101" },
                { value: "152", label: "152" },
              ],
            },
            { key: "baseWidth", label: "Base width", min: 16, max: 256, step: 8 },
            { key: "inputSize", label: "Input size (px)", min: 64, max: 320, step: 8 },
            { key: "bottleneck", label: "Bottleneck blocks", type: "boolean", min: 0, max: 1 },
            { key: "bn", label: "BatchNorm", type: "boolean", min: 0, max: 1 },
            { key: "preActivation", label: "Pre-activation (v2)", type: "boolean", min: 0, max: 1 },
          ]}
          stats={[
            { label: "Parameters", value: fmtBig(resnetParamCount(hp)) },
            { label: "FLOPs (forward)", value: fmtBig(resnetFlops(hp)) },
            { label: "Top-1 (est.)", value: `${resnetTop1(hp).toFixed(1)}%`, sub: "ImageNet (paper-anchored)" },
            { label: "Block type", value: hp.bottleneck ? "Bottleneck" : "Basic" },
          ]}
          warnings={resnetValidate(hp)}
          qualityScore={Math.round(resnetTop1(hp) * 100 / 80)}
        />
      </Section>

      <Section id="quizzes" eyebrow="Practice" title="Quick checks">
        <div className="grid md:grid-cols-2 gap-4">
          <div>
            <div className="text-sm text-muted mb-2">Intro</div>
            <QuizCard id="resnet:intro" questions={RESNET_QUIZZES.intro} />
          </div>
          <div>
            <div className="text-sm text-muted mb-2">Residual block</div>
            <QuizCard id="resnet:residual2" questions={RESNET_QUIZZES.residual} />
          </div>
        </div>
      </Section>

      <Section id="final" eyebrow="Test yourself" title="ResNet final test">
        <QuizCard id="resnet:final" questions={RESNET_FINAL} />
      </Section>

      <Section id="glossary" eyebrow="Reference" title="Glossary">
        <div className="card">
          <div className="grid md:grid-cols-2 gap-x-6 gap-y-3 text-sm">
            {[
              ["Residual block", "Two-or-three-conv branch with an input-to-output identity skip."],
              ["Identity shortcut", "y = x added straight onto the residual branch — no parameters."],
              ["Projection shortcut", "1×1 conv on the skip path to match channels/stride."],
              ["Bottleneck block", "1×1 → 3×3 → 1×1, used at depths ≥ 50."],
              ["BatchNorm", "Normalize each channel across the batch — critical for trainability."],
              ["Pre-activation", "BN → ReLU → Conv, ResNet v2."],
              ["Degradation", "Counter-intuitive observation that deeper plain nets train worse than shallow."],
              ["Stage", "A group of residual blocks at the same spatial resolution."],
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

