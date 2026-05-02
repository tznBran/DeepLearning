"use client";
import { useState } from "react";
import { TopicHeader } from "@/components/learn/TopicHeader";
import { Section, Callout, Analogy } from "@/components/learn/Section";
import { SimpleOnly, TechnicalOnly } from "@/components/learn/DepthToggle";
import { Eq } from "@/components/learn/Math";
import { QuizCard } from "@/components/learn/QuizCard";
import { GenericSandbox, fmtBig } from "@/components/learn/GenericSandbox";
import { GenericAssemble } from "@/components/learn/GenericAssemble";
import { AEReconstruction } from "@/components/viz/AEReconstruction";
import { motion } from "framer-motion";
import { ArrowRight, Box, Brain } from "lucide-react";
import {
  AE_PRESET_MNIST, AE_PRESET_DENOISING, AE_PRESET_SPARSE,
  aeParams, aeCompressionRatio, aeQualityScore, aeValidate,
  AE_QUIZZES, AE_FINAL,
  type AEHyperparams,
} from "@/lib/autoencoder-data";

export default function Page() {
  const [hp, setHp] = useState<AEHyperparams>(AE_PRESET_MNIST);
  return (
    <div className="space-y-24">
      <TopicHeader slug="autoencoder" />

      <section id="intro" className="grid-bg rounded-3xl border border-white/5 p-6 md:p-12">
        <div className="max-w-3xl">
          <div className="chip mb-4">Foundation · 1986 → 2023</div>
          <motion.h1 initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5 }}
            className="text-4xl md:text-6xl font-semibold tracking-tight leading-[1.05]">
            Autoencoders:
            <br />
            <span className="bg-gradient-to-r from-accent to-accent2 bg-clip-text text-transparent">
              squeeze, then unsqueeze.
            </span>
          </motion.h1>
          <p className="text-muted mt-5 text-lg leading-relaxed">
            Train a network to reconstruct its input through a small bottleneck. The bottleneck forces the model
            to learn a compact representation. From this simple idea: VAEs, denoising, anomaly detection — and
            the sparse autoencoders now used to peer inside language models.
          </p>
          <div className="mt-6 flex flex-wrap gap-3">
            <a href="#bottleneck" className="btn-primary">See the bottleneck <ArrowRight className="h-4 w-4" /></a>
            <a href="#sandbox" className="btn"><Box className="h-4 w-4" /> Sandbox</a>
            <a href="#final" className="btn"><Brain className="h-4 w-4" /> Final test</a>
          </div>
        </div>
        <div className="mt-8">
          <Analogy>
            Imagine writing a Twitter summary of a novel, then handing the summary to a friend who's never read
            the book and asking them to rewrite it. To survive that ordeal, your summary must capture the
            essence — not the details. The bottleneck does that for data.
          </Analogy>
        </div>
      </section>

      {/* Setup */}
      <Section
        id="setup"
        eyebrow="Step 1"
        title="Encoder, bottleneck, decoder"
        subtitle="The encoder maps input to a low-dimensional code z. The decoder maps z back to a reconstruction. Train end-to-end with reconstruction loss."
        subtitleTechnical="x → enc → z ∈ ℝ^d → dec → x̂. Loss = ‖x − x̂‖² (MSE) or BCE for pixels in [0,1]. The bottleneck dim d ≪ input dim is what forces compression."
      >
        <div className="grid md:grid-cols-2 gap-4">
          <div className="card">
            <Eq block tex={String.raw`\mathcal{L} = \| x - \mathrm{dec}(\mathrm{enc}(x)) \|^2`} />
            <div className="text-sm text-muted mt-2">
              Self-supervised: no labels needed. The data is its own target. Often a useful pretraining step.
            </div>
          </div>
          <Callout kind="info" title="Linear AE = PCA">
            With linear encoder/decoder and MSE loss, the optimal bottleneck spans the same subspace as the top
            principal components. Nonlinear AEs generalize this to curved manifolds.
          </Callout>
        </div>
        <div className="mt-4">
          <QuizCard id="ae:intro" questions={AE_QUIZZES.intro} />
        </div>
      </Section>

      {/* Reconstruction viz */}
      <Section
        id="bottleneck"
        eyebrow="Step 2"
        title="Watch the bottleneck"
        subtitle="Drag the bottleneck slider. With 1–2 dims, only the broadest shape survives. With 32+ dims, reconstruction becomes near-perfect."
      >
        <AEReconstruction />
        <div className="grid md:grid-cols-3 gap-4 mt-4">
          <Callout kind="tip" title="Try this">
            Crank up the noise slider. The reconstruction stays clean — the model is denoising. That's the whole
            idea behind denoising AEs.
          </Callout>
          <Callout kind="info" title="Compression vs fidelity">
            Bottleneck of 8 dims for a 784-dim image is 98× compression — possible only because real digits live
            on a tiny low-dimensional manifold inside ℝ^784.
          </Callout>
          <Callout kind="warn" title="The identity trap">
            If the bottleneck is at least as wide as the input, the AE can just learn the identity function and
            tell you nothing. The compression matters.
          </Callout>
        </div>
      </Section>

      {/* Variants */}
      <Section
        id="variants"
        eyebrow="Step 3"
        title="Variants — same skeleton, different twists"
      >
        <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-3">
          {[
            ["Denoising AE", "Corrupt input, reconstruct clean. Forces robust features. Vincent 2008."],
            ["Sparse AE", "Add an L1 / KL penalty on hidden activations. Most units silent on most inputs."],
            ["Contractive AE", "Penalize the Frobenius norm of the encoder Jacobian — encoder is locally insensitive."],
            ["VAE", "Probabilistic: encoder outputs (μ, σ); add KL to N(0, I). Smooth, sampleable latent."],
            ["VQ-VAE", "Discrete latents: snap z to a learned codebook. Powers DALL-E, MaskGIT, Encodec."],
            ["Masked AE (MAE)", "Mask out random patches and reconstruct them. Pretraining for ViT — He et al. 2021."],
          ].map(([t, d]) => (
            <div key={t} className="card">
              <div className="font-medium mb-1">{t}</div>
              <div className="text-sm text-muted">{d}</div>
            </div>
          ))}
        </div>
        <div className="mt-4">
          <QuizCard id="ae:variants" questions={AE_QUIZZES.variants} />
        </div>
      </Section>

      {/* Uses */}
      <Section
        id="uses"
        eyebrow="What they're good for"
        title="Beyond reconstruction"
      >
        <div className="grid md:grid-cols-2 gap-4">
          <div className="card">
            <div className="font-medium mb-2">Representation learning</div>
            <div className="text-sm text-muted">
              Bottleneck features transfer to downstream tasks. Less common today than self-supervised
              contrastive / masked-modeling, but historically huge.
            </div>
          </div>
          <div className="card">
            <div className="font-medium mb-2">Anomaly detection</div>
            <div className="text-sm text-muted">
              Train on "normal" data. New samples that reconstruct poorly are anomalies — fraud, defects,
              outliers. Used in industrial inspection, medical imaging.
            </div>
          </div>
          <div className="card">
            <div className="font-medium mb-2">Denoising</div>
            <div className="text-sm text-muted">
              Image, audio, biomedical signals. The denoising AE objective directly targets this.
            </div>
          </div>
          <div className="card">
            <div className="font-medium mb-2">Mechanistic interpretability</div>
            <div className="text-sm text-muted">
              Anthropic's sparse AEs (2023+) decompose LLM residual stream activations into a wide,
              sparse code revealing monosemantic features.
            </div>
          </div>
        </div>
        <div className="mt-4">
          <QuizCard id="ae:uses" questions={AE_QUIZZES.uses} />
        </div>
      </Section>

      {/* Assemble */}
      <Section
        id="assemble"
        eyebrow="Hands-on"
        title="Assemble an autoencoder"
      >
        <GenericAssemble
          blocks={[
            { id: "x", label: "Input x", hint: "" },
            { id: "enc", label: "Encoder: x → z", hint: "Stack of linear + activation, narrowing" },
            { id: "z", label: "Bottleneck z", hint: "Low-dim code" },
            { id: "dec", label: "Decoder: z → x̂", hint: "Stack of linear + activation, widening" },
            { id: "xhat", label: "Reconstruction x̂", hint: "Same shape as x" },
            { id: "loss", label: "Loss = ‖x − x̂‖²", hint: "MSE" },
          ]}
          zones={[{
            id: "main", title: "AE forward + loss",
            correct: ["x", "enc", "z", "dec", "xhat", "loss"],
          }]}
        />
      </Section>

      {/* Sandbox */}
      <Section id="sandbox" eyebrow="Tweak it" title="Autoencoder sandbox">
        <GenericSandbox<AEHyperparams>
          hp={hp}
          setHp={setHp}
          presets={[
            { label: "MNIST AE", value: AE_PRESET_MNIST },
            { label: "Denoising AE", value: AE_PRESET_DENOISING },
            { label: "Sparse AE", value: AE_PRESET_SPARSE },
          ]}
          knobs={[
            { key: "inputDim", label: "Input dim", min: 64, max: 16384, step: 64 },
            { key: "bottleneck", label: "Bottleneck dim", min: 1, max: 1024, step: 1 },
            { key: "noiseLevel", label: "Noise σ (denoising)", min: 0, max: 0.8, step: 0.02 },
            { key: "sparsityWeight", label: "Sparsity weight", min: 0, max: 1e-1, step: 1e-4 },
            { key: "tied", label: "Tied weights", type: "boolean", min: 0, max: 1 },
            {
              key: "activation", label: "Activation", type: "select", min: 0, max: 0,
              options: [
                { value: "relu", label: "ReLU" },
                { value: "gelu", label: "GELU" },
                { value: "tanh", label: "tanh" },
              ],
            },
            {
              key: "variant", label: "Variant", type: "select", min: 0, max: 0,
              options: [
                { value: "vanilla", label: "Vanilla" },
                { value: "denoising", label: "Denoising" },
                { value: "sparse", label: "Sparse" },
                { value: "contractive", label: "Contractive" },
              ],
            },
          ]}
          stats={[
            { label: "Parameters", value: fmtBig(aeParams(hp)) },
            { label: "Compression", value: `${aeCompressionRatio(hp).toFixed(1)}×` },
            { label: "Variant", value: hp.variant },
            { label: "Quality", value: `${aeQualityScore(hp)}/100`, sub: "heuristic" },
          ]}
          warnings={aeValidate(hp)}
          qualityScore={aeQualityScore(hp)}
        />
      </Section>

      <Section id="final" eyebrow="Test yourself" title="Autoencoder final test">
        <QuizCard id="ae:final" questions={AE_FINAL} />
      </Section>

      <Section id="glossary" eyebrow="Reference" title="Glossary">
        <div className="card">
          <div className="grid md:grid-cols-2 gap-x-6 gap-y-3 text-sm">
            {[
              ["Encoder", "Maps input to bottleneck. Usually narrowing layers."],
              ["Bottleneck (code)", "Compressed latent representation z."],
              ["Decoder", "Reconstructs input from z. Usually mirror of encoder."],
              ["Reconstruction loss", "MSE for continuous, BCE for [0,1] pixels."],
              ["Tied weights", "Decoder uses transpose of encoder weights — fewer params, mild regularizer."],
              ["Denoising AE", "Train on (corrupted x → clean x). Robust features."],
              ["Sparse AE", "L1 / KL penalty makes most hidden units silent per input."],
              ["Manifold", "Low-dimensional surface where real data lives. AEs effectively learn it."],
              ["Anomaly score", "Reconstruction error of a new sample. High = anomalous."],
              ["MAE", "Masked Autoencoder for ViT pretraining (He et al., 2021)."],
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
