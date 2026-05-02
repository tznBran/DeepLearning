"use client";
import { useState } from "react";
import { TopicHeader } from "@/components/learn/TopicHeader";
import { Section, Callout, Analogy } from "@/components/learn/Section";
import { Eq } from "@/components/learn/Math";
import { QuizCard } from "@/components/learn/QuizCard";
import { GenericSandbox, fmtBig } from "@/components/learn/GenericSandbox";
import { SwinWindows } from "@/components/viz/SwinWindows";
import { motion } from "framer-motion";
import { ArrowRight, LayoutGrid, Brain } from "lucide-react";
import {
  SWIN_PRESET_TINY, SWIN_PRESET_SMALL, SWIN_PRESET_BASE,
  swinParamCount, swinStageResolutions, swinAttnCost, vitEquivalentCost,
  swinQualityScore, swinValidate,
  SWIN_QUIZZES, SWIN_FINAL,
  type SwinHyperparams,
} from "@/lib/swin-data";

export default function Page() {
  const [hp, setHp] = useState<SwinHyperparams>(SWIN_PRESET_TINY);
  return (
    <div className="space-y-24">
      <TopicHeader slug="swin" />

      <section id="intro" className="grid-bg rounded-3xl border border-white/5 p-6 md:p-12">
        <div className="max-w-3xl">
          <div className="chip mb-4">Vision · 2021 · Liu et al.</div>
          <motion.h1 initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5 }}
            className="text-4xl md:text-6xl font-semibold tracking-tight leading-[1.05]">
            Swin Transformer:
            <br />
            <span className="bg-gradient-to-r from-accent to-accent2 bg-clip-text text-transparent">
              hierarchical attention through shifted windows.
            </span>
          </motion.h1>
          <p className="text-muted mt-5 text-lg leading-relaxed">
            ViT scales badly when you hand it a 1024×1024 image — attention is quadratic in the number of
            patches. Swin fixes this with two tricks: compute attention only inside small windows, and shift
            those windows between layers so information still travels across the image.
          </p>
          <div className="mt-6 flex flex-wrap gap-3">
            <a href="#windows" className="btn-primary">See the windows shift <ArrowRight className="h-4 w-4" /></a>
            <a href="#sandbox" className="btn"><LayoutGrid className="h-4 w-4" /> Sandbox</a>
            <a href="#final" className="btn"><Brain className="h-4 w-4" /> Final test</a>
          </div>
        </div>
        <div className="mt-8">
          <Analogy>
            Imagine a building where on Monday you only chat with people in your own room. Tuesday the rooms get
            shifted, so you're suddenly sharing a room with half your Monday neighbors and half new faces. After a
            week, everyone has talked to everyone — but you never had to fit all 100 people in one room.
          </Analogy>
        </div>
      </section>

      {/* Shifted windows viz */}
      <Section
        id="windows"
        eyebrow="Step 1"
        title="Windowed attention — local, fast"
        subtitle="Attention is computed only among patches inside small M×M windows. Every other layer, the windows shift by M/2 so information diffuses."
        subtitleTechnical="W-MSA followed by SW-MSA. The shifted windows at layer ℓ+1 create new groupings that connect patches which were in different windows at layer ℓ. Cyclic shift + attention masks keep the math efficient."
      >
        <SwinWindows />
        <div className="grid md:grid-cols-3 gap-4 mt-4">
          <Callout kind="tip" title="Try this">
            Toggle W-MSA → SW-MSA. Watch how the solid windows become dashed and shifted by half a window. Tokens
            near old boundaries now share a window with different neighbors.
          </Callout>
          <Callout kind="info" title="Cyclic shift trick">
            To avoid padding, Swin does a cyclic shift + masked attention: tokens that wrap around are masked so
            they don't actually attend to each other. Efficient and equivalent.
          </Callout>
          <Callout kind="warn" title="Complexity payoff">
            ViT attention: O((hw)²·d). Swin attention: O(M²·hw·d). For 1024×1024 and M=7, that's a ~21,000× speedup.
          </Callout>
        </div>
        <div className="mt-4">
          <QuizCard id="swin:windows" questions={SWIN_QUIZZES.windows} />
        </div>
      </Section>

      {/* Hierarchy */}
      <Section
        id="hierarchy"
        eyebrow="Step 2"
        title="A four-stage pyramid"
        subtitle="Like ResNet's stages, Swin builds a multi-scale feature pyramid — so it drops into existing detection and segmentation heads."
      >
        <div className="grid md:grid-cols-2 gap-4">
          <div className="card">
            <div className="font-medium mb-2">Patch merging between stages</div>
            <div className="text-sm text-muted leading-relaxed">
              After each stage, concatenate features from 2×2 neighboring tokens, project from{" "}
              <span className="font-mono">4C → 2C</span> channels. Result: resolution halved, channels doubled.
              Four stages → 4× downsampling each dimension.
            </div>
            <Eq block tex={String.raw`\text{Stage } s:\; (H/2^s,\, W/2^s,\, C \cdot 2^s)`} />
          </div>
          <div className="card">
            <div className="font-medium mb-2">Resolutions in Swin-T / B</div>
            <table className="text-xs w-full font-mono">
              <thead>
                <tr className="text-muted">
                  <th className="text-left py-1">Stage</th>
                  <th className="text-right">Resolution</th>
                  <th className="text-right">Channels</th>
                  <th className="text-right">Blocks</th>
                </tr>
              </thead>
              <tbody>
                {[0, 1, 2, 3].map((s) => (
                  <tr key={s} className="border-t border-white/5">
                    <td className="py-1">{s + 1}</td>
                    <td className="text-right">{swinStageResolutions(hp)[s]}²</td>
                    <td className="text-right">{hp.embedDim * (1 << s)}</td>
                    <td className="text-right">{hp.depths[s]}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
        <div className="mt-4">
          <QuizCard id="swin:hierarchy" questions={SWIN_QUIZZES.hierarchy} />
        </div>
      </Section>

      {/* Math */}
      <Section
        id="math"
        eyebrow="Step 3"
        title="Relative position bias"
        subtitle="Instead of adding absolute positional embeddings, Swin adds a learned bias to attention scores based on the relative positions of the query and key patches inside a window."
      >
        <div className="grid md:grid-cols-2 gap-4">
          <div className="card">
            <Eq block tex={String.raw`\text{Attention}(Q,K,V) = \text{softmax}\!\Big(\frac{QK^\top}{\sqrt{d}} + B\Big) V`} />
            <div className="text-sm text-muted mt-2">
              <span className="font-mono">B ∈ ℝ^(M²×M²)</span> is indexed by relative offsets, looking into a
              learned table of size <span className="font-mono">(2M−1)²</span>.
            </div>
          </div>
          <Callout kind="info" title="Why this works">
            Most meaningful relationships in vision are local (nearby patches). The relative-bias table learns
            patterns like "right neighbors tend to be part of the same object" that generalize across positions.
          </Callout>
        </div>
      </Section>

      {/* ViT vs Swin */}
      <Section
        id="compare"
        eyebrow="vs ViT"
        title="When to pick which"
      >
        <div className="grid md:grid-cols-2 gap-4">
          <div className="card">
            <div className="font-medium mb-2">Pick ViT when…</div>
            <ul className="text-sm text-muted list-disc pl-5 space-y-1">
              <li>You have lots of pre-training data (JFT-scale).</li>
              <li>Task is image-level classification — single prediction per image.</li>
              <li>Simplicity matters (fewer architectural tricks).</li>
              <li>You want to use global attention to capture long-range relations.</li>
            </ul>
          </div>
          <div className="card">
            <div className="font-medium mb-2">Pick Swin when…</div>
            <ul className="text-sm text-muted list-disc pl-5 space-y-1">
              <li>Dense-prediction tasks: detection, segmentation, depth.</li>
              <li>High-resolution inputs (≥ 512).</li>
              <li>You need a multi-scale feature pyramid to plug into FPN / Mask R-CNN.</li>
              <li>You're constrained on compute.</li>
            </ul>
          </div>
        </div>
      </Section>

      {/* Sandbox */}
      <Section id="sandbox" eyebrow="Tweak it" title="Swin sandbox">
        <GenericSandbox<SwinHyperparams>
          hp={hp}
          setHp={setHp}
          presets={[
            { label: "Swin-T", value: SWIN_PRESET_TINY },
            { label: "Swin-S", value: SWIN_PRESET_SMALL },
            { label: "Swin-B", value: SWIN_PRESET_BASE },
          ]}
          knobs={[
            { key: "imageSize", label: "Image size", min: 128, max: 1024, step: 32 },
            { key: "patchSize", label: "Patch size", min: 2, max: 8, step: 1 },
            { key: "windowSize", label: "Window size M", min: 2, max: 16, step: 1 },
            { key: "embedDim", label: "Base embed dim C", min: 32, max: 256, step: 16 },
            { key: "classes", label: "Classes", min: 10, max: 22000, step: 10 },
          ]}
          stats={[
            { label: "Parameters", value: fmtBig(swinParamCount(hp)) },
            { label: "Stage-1 res", value: `${swinStageResolutions(hp)[0]}²` },
            { label: "Swin attn cost", value: fmtBig(swinAttnCost(hp)) },
            { label: "ViT-equiv cost", value: fmtBig(vitEquivalentCost(hp)), sub: "if full attn on stage 1" },
          ]}
          warnings={swinValidate(hp)}
          qualityScore={swinQualityScore(hp)}
        />
        <div className="mt-3 text-xs text-muted">
          Bump image size to 1024 and compare the two cost numbers. Swin stays linear; ViT-equivalent blows up.
        </div>
      </Section>

      <Section id="final" eyebrow="Test yourself" title="Swin final test">
        <QuizCard id="swin:final" questions={SWIN_FINAL} />
      </Section>

      <Section id="glossary" eyebrow="Reference" title="Glossary">
        <div className="card">
          <div className="grid md:grid-cols-2 gap-x-6 gap-y-3 text-sm">
            {[
              ["Window", "Small M×M group of patches within which attention is computed."],
              ["W-MSA", "Window-based multi-head self-attention — regular non-overlapping windows."],
              ["SW-MSA", "Shifted-window MSA — windows shifted by M/2 for cross-window connections."],
              ["Patch merging", "Concatenate 2×2 neighboring tokens and linearly project — halves resolution."],
              ["Hierarchical backbone", "Multi-scale feature maps, like a CNN pyramid."],
              ["Relative position bias", "Learned bias added to attention scores based on relative token offsets."],
              ["Swin V2", "Scaled cosine attention + log-spaced position bias for very large models/resolutions."],
              ["FPN", "Feature pyramid network — uses Swin's multi-scale output for detection."],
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
