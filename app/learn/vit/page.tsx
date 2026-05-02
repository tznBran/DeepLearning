"use client";
import { useState } from "react";
import { TopicHeader } from "@/components/learn/TopicHeader";
import { Section, Callout, Analogy } from "@/components/learn/Section";
import { Eq } from "@/components/learn/Math";
import { QuizCard } from "@/components/learn/QuizCard";
import { GenericSandbox, fmtBig } from "@/components/learn/GenericSandbox";
import { GenericAssemble } from "@/components/learn/GenericAssemble";
import { ViTPatches } from "@/components/viz/ViTPatches";
import { ViTClassifier } from "@/components/viz/ViTClassifier";
import { motion } from "framer-motion";
import { ArrowRight, Grid3x3, Brain } from "lucide-react";
import {
  VIT_PRESET_TINY, VIT_PRESET_BASE, VIT_PRESET_LARGE,
  vitParamCount, vitNumPatches, vitSeqLen, vitAttnCost,
  vitQualityScore, vitValidate,
  VIT_QUIZZES, VIT_FINAL,
  type ViTHyperparams,
} from "@/lib/vit-data";

export default function Page() {
  const [hp, setHp] = useState<ViTHyperparams>(VIT_PRESET_BASE);
  return (
    <div className="space-y-24">
      <TopicHeader slug="vit" />

      <section id="intro" className="grid-bg rounded-3xl border border-white/5 p-6 md:p-12">
        <div className="max-w-3xl">
          <div className="chip mb-4">Vision · 2020 · Dosovitskiy et al.</div>
          <motion.h1 initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5 }}
            className="text-4xl md:text-6xl font-semibold tracking-tight leading-[1.05]">
            Vision Transformer:
            <br />
            <span className="bg-gradient-to-r from-accent to-accent2 bg-clip-text text-transparent">
              images as sequences of patches.
            </span>
          </motion.h1>
          <p className="text-muted mt-5 text-lg leading-relaxed">
            ViT asked a deceptively simple question: what if we drop convolutions entirely, chop the image into
            little square patches, flatten them, and feed the result to a standard Transformer encoder? At huge
            scale, it works — and often beats CNNs.
          </p>
          <div className="mt-6 flex flex-wrap gap-3">
            <a href="#patches" className="btn-primary">Slice an image <ArrowRight className="h-4 w-4" /></a>
            <a href="#live-demo" className="btn"><Grid3x3 className="h-4 w-4" /> Classifier demo</a>
            <a href="#final" className="btn"><Brain className="h-4 w-4" /> Final test</a>
          </div>
        </div>
        <div className="mt-8">
          <Analogy>
            Imagine cutting a photograph into postage stamps, laying them in a row, and describing the scene by
            how the stamps relate to each other. No stamp "knows" where it was originally — you learn that from
            position embeddings.
          </Analogy>
        </div>
      </section>

      {/* Patches */}
      <Section
        id="patches"
        eyebrow="Step 1"
        title="Patchify + embed"
        subtitle="Split the image into non-overlapping patches, flatten each, project to d dimensions with a linear layer."
        subtitleTechnical="Patch embedding: a Conv2d with kernel=patchSize and stride=patchSize is equivalent to flatten+linear. Add a learnable [CLS] token and learned positional embeddings for every position."
      >
        <ViTPatches />
        <div className="grid md:grid-cols-3 gap-4 mt-4">
          <Callout kind="tip" title="Try this">
            Pick an image, then slide patch size from 8 → 32. Notice attention cost (#patches²) grows dramatically
            — that's the single biggest practical tension in ViT.
          </Callout>
          <Callout kind="info" title="Why 16×16?">
            A sweet spot: fine enough to resolve objects, coarse enough to keep sequence length manageable (196 for
            224×224). Smaller patches (8, or even 1×1) yield better accuracy but much more compute.
          </Callout>
          <Callout kind="warn" title="Patch embedding = conv">
            Under the hood, patch embedding is a single convolution with kernel = stride = patch size. So ViT
            literally starts with one conv layer before the attention stack.
          </Callout>
        </div>
        <div className="mt-4">
          <QuizCard id="vit:patches" questions={VIT_QUIZZES.patches} />
        </div>
      </Section>

      {/* Architecture */}
      <Section
        id="architecture"
        eyebrow="Step 2"
        title="Standard Transformer encoder"
        subtitle="Once the image is a sequence of N+1 tokens, the rest is straight-out-of-the-2017-paper Transformer."
      >
        <div className="grid md:grid-cols-2 gap-4">
          <div className="card">
            <div className="font-medium mb-2">Forward pass</div>
            <Eq block tex={String.raw`z_0 = [x_{\text{cls}};\, x_p^1 E;\, \dots;\, x_p^N E] + E_{\text{pos}}`} />
            <Eq block tex={String.raw`z'_\ell = \text{MSA}(\text{LN}(z_{\ell-1})) + z_{\ell-1}`} />
            <Eq block tex={String.raw`z_\ell = \text{MLP}(\text{LN}(z'_\ell)) + z'_\ell`} />
            <Eq block tex={String.raw`y = \text{MLP}_{\text{head}}(\text{LN}(z_L^0))`} />
            <div className="text-sm text-muted mt-2">
              <span className="font-mono">z_L^0</span> is the final [CLS] hidden state — the image representation
              fed to the classification head.
            </div>
          </div>
          <Callout kind="info" title="No inductive bias, so give it data">
            CNNs bake in locality and translation equivariance for free. ViT has to learn them from examples. That's
            why ViT-B/16 trained only on ImageNet-1k underperforms ResNet-50, but trained on JFT-300M (300M
            labeled images) it leaps ahead.
          </Callout>
          <Callout kind="tip" title="DeiT: data-efficient ViT">
            Touvron et al. (2020) showed that with strong augmentation, mixup, cutmix, and knowledge distillation
            from a CNN teacher, you can train ViT to match a ResNet on just 1.3M ImageNet images.
          </Callout>
          <Callout kind="warn" title="Pre-norm, not post-norm">
            ViT applies LayerNorm <em>before</em> MSA and MLP (not after). More stable training for deep stacks.
          </Callout>
        </div>
      </Section>

      {/* Live demo */}
      <Section
        id="live-demo"
        eyebrow="Live demo"
        title="Run ViT-B/16 in your browser"
        subtitle="A real Vision Transformer, 86M parameters, trained on ImageNet-21k and fine-tuned on ImageNet-1k."
      >
        <ViTClassifier />
      </Section>

      {/* Assemble */}
      <Section
        id="assemble"
        eyebrow="Hands-on"
        title="Assemble ViT"
        subtitle="Order the forward pass of a vanilla Vision Transformer classifier."
      >
        <GenericAssemble
          blocks={[
            { id: "img", label: "Input image (3×224×224)", hint: "RGB image" },
            { id: "patch", label: "Patch embedding (16×16 patches → d)", hint: "Conv2d(k=16, s=16)" },
            { id: "cls", label: "Prepend [CLS] token", hint: "Learnable vector" },
            { id: "pos", label: "Add positional embeddings", hint: "Learned, one per position" },
            { id: "enc", label: "L × Transformer encoder blocks", hint: "Pre-norm MSA + MLP" },
            { id: "norm", label: "Final LayerNorm", hint: "On the [CLS] token" },
            { id: "head", label: "MLP head → class logits", hint: "Classification" },
          ]}
          zones={[{
            id: "main",
            title: "ViT forward pass",
            correct: ["img", "patch", "cls", "pos", "enc", "norm", "head"],
          }]}
        />
      </Section>

      {/* Data */}
      <Section
        id="data"
        eyebrow="Why scale matters"
        title="The data-hungry beast"
        subtitle="ViT's biggest surprise wasn't the architecture — it was the scaling behavior."
      >
        <div className="grid md:grid-cols-3 gap-4">
          <Spec name="ImageNet-1k" size="1.3M" result="ResNet-50 beats ViT-B/16" />
          <Spec name="ImageNet-21k" size="14M" result="ViT-B/16 matches ResNet" />
          <Spec name="JFT-300M" size="300M" result="ViT-L/14 beats everything" />
        </div>
        <div className="mt-4">
          <QuizCard id="vit:data" questions={VIT_QUIZZES.data} />
        </div>
      </Section>

      {/* Sandbox */}
      <Section id="sandbox" eyebrow="Tweak it" title="ViT scaling sandbox">
        <GenericSandbox<ViTHyperparams>
          hp={hp}
          setHp={setHp}
          presets={[
            { label: "ViT-Ti/16", value: VIT_PRESET_TINY },
            { label: "ViT-B/16", value: VIT_PRESET_BASE },
            { label: "ViT-L/16", value: VIT_PRESET_LARGE },
          ]}
          knobs={[
            { key: "imageSize", label: "Image size", min: 64, max: 512, step: 16 },
            { key: "patchSize", label: "Patch size", min: 4, max: 32, step: 2 },
            { key: "layers", label: "Layers L", min: 2, max: 48 },
            { key: "hidden", label: "Hidden d", min: 64, max: 2048, step: 64 },
            { key: "heads", label: "Heads h", min: 1, max: 32 },
            { key: "ffnMult", label: "FFN multiplier", min: 2, max: 8 },
            { key: "classes", label: "Classes", min: 10, max: 22000, step: 10 },
          ]}
          stats={[
            { label: "Parameters", value: fmtBig(vitParamCount(hp)) },
            { label: "Num patches", value: `${vitNumPatches(hp)}` },
            { label: "Seq length", value: `${vitSeqLen(hp)}`, sub: "+ [CLS]" },
            { label: "Attention cost", value: fmtBig(vitAttnCost(hp)), sub: "N²·d" },
          ]}
          warnings={vitValidate(hp)}
          qualityScore={vitQualityScore(hp)}
        />
      </Section>

      <Section id="final" eyebrow="Test yourself" title="ViT final test">
        <QuizCard id="vit:final" questions={VIT_FINAL} />
      </Section>

      <Section id="glossary" eyebrow="Reference" title="Glossary">
        <div className="card">
          <div className="grid md:grid-cols-2 gap-x-6 gap-y-3 text-sm">
            {[
              ["Patch", "Non-overlapping square region of the image (e.g. 16×16 pixels)."],
              ["Patch embedding", "Linear projection of flattened patches to d dimensions."],
              ["[CLS] token", "Learnable token whose final hidden state is the image representation."],
              ["MSA", "Multi-head self-attention."],
              ["Pre-norm", "LayerNorm applied before MSA/MLP (not after). More stable deep training."],
              ["Inductive bias", "Architectural priors like convolution's locality. ViT has almost none."],
              ["DeiT", "Data-efficient Image Transformer — trains ViT well on just ImageNet-1k."],
              ["Attention rollout", "Post-hoc visualization: which input patches the [CLS] token 'looked at'."],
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

function Spec({ name, size, result }: { name: string; size: string; result: string }) {
  return (
    <div className="card">
      <div className="text-sm font-medium mb-2">{name}</div>
      <div className="text-xs text-muted">Images</div>
      <div className="text-lg font-mono">{size}</div>
      <div className="text-xs text-muted mt-2">Result</div>
      <div className="text-sm">{result}</div>
    </div>
  );
}
