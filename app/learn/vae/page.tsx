"use client";
import { useState } from "react";
import { TopicHeader } from "@/components/learn/TopicHeader";
import { Section, Callout, Analogy } from "@/components/learn/Section";
import { SimpleOnly, TechnicalOnly } from "@/components/learn/DepthToggle";
import { Eq } from "@/components/learn/Math";
import { QuizCard } from "@/components/learn/QuizCard";
import { GenericSandbox, fmtBig } from "@/components/learn/GenericSandbox";
import { GenericAssemble } from "@/components/learn/GenericAssemble";
import { VAELatent } from "@/components/viz/VAELatent";
import { motion } from "framer-motion";
import { ArrowRight, Waves, Brain } from "lucide-react";
import {
  VAE_PRESET_MNIST, VAE_PRESET_BETA, VAE_PRESET_CIFAR,
  vaeParamCount, vaeQualityScore, vaeValidate,
  VAE_QUIZZES, VAE_FINAL,
  type VAEHyperparams,
} from "@/lib/vae-data";

export default function Page() {
  const [hp, setHp] = useState<VAEHyperparams>(VAE_PRESET_MNIST);
  return (
    <div className="space-y-24">
      <TopicHeader slug="vae" />

      <section id="intro" className="grid-bg rounded-3xl border border-white/5 p-6 md:p-12">
        <div className="max-w-3xl">
          <div className="chip mb-4">Generative · 2013 · Kingma & Welling</div>
          <motion.h1 initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5 }}
            className="text-4xl md:text-6xl font-semibold tracking-tight leading-[1.05]">
            Variational Autoencoder:
            <br />
            <span className="bg-gradient-to-r from-accent to-accent2 bg-clip-text text-transparent">
              an autoencoder that samples.
            </span>
          </motion.h1>
          <p className="text-muted mt-5 text-lg leading-relaxed">
            A VAE is an autoencoder with two small twists: the encoder outputs a distribution (not a point), and
            a KL term forces that distribution toward a simple prior. The payoff is huge — now you can sample
            from N(0, I), pass through the decoder, and get new data.
          </p>
          <div className="mt-6 flex flex-wrap gap-3">
            <a href="#reparam" className="btn-primary">See reparameterization <ArrowRight className="h-4 w-4" /></a>
            <a href="#sandbox" className="btn"><Waves className="h-4 w-4" /> Sandbox</a>
            <a href="#final" className="btn"><Brain className="h-4 w-4" /> Final test</a>
          </div>
        </div>
        <div className="mt-8">
          <Analogy>
            Imagine compressing every face photo into a soft cloud around a point in a tiny map. Because the
            clouds overlap a little, you can pick <em>any</em> spot on the map — including spots between known
            faces — and decode it into a new, smoothly-varying face.
          </Analogy>
        </div>
      </section>

      {/* Intro: plain autoencoder vs VAE */}
      <Section
        id="compare"
        eyebrow="Why not just an autoencoder?"
        title="Autoencoder → Variational Autoencoder"
        subtitle="A plain autoencoder compresses and reconstructs — but the latent space is full of holes. Sample a random point, the decoder outputs garbage. The VAE fixes that."
      >
        <div className="grid md:grid-cols-2 gap-4">
          <div className="card">
            <div className="font-medium mb-2">Plain autoencoder</div>
            <div className="text-sm text-muted leading-relaxed">
              <span className="font-mono">x → enc → z → dec → x̂</span>. Minimize ‖x − x̂‖². Great at
              reconstruction, awful at generation. The encoder scatters points wherever is convenient — usually
              with big gaps.
            </div>
          </div>
          <div className="card">
            <div className="font-medium mb-2">VAE</div>
            <div className="text-sm text-muted leading-relaxed">
              <span className="font-mono">x → enc → (μ, σ) → z = μ + σε → dec → x̂</span>. Plus a KL term that
              nudges every (μ, σ) toward N(0, I). Samples from the prior now land in "lived-in" parts of latent
              space.
            </div>
          </div>
        </div>
        <div className="mt-4">
          <QuizCard id="vae:intro" questions={VAE_QUIZZES.intro} />
        </div>
      </Section>

      {/* Reparam + latent walk viz */}
      <Section
        id="reparam"
        eyebrow="Step 2"
        title="The reparameterization trick"
        subtitle="The encoder emits μ and σ. We need to sample z ∼ N(μ, σ²·I), but you can't backprop through a random sample. The trick: move the randomness into an external ε."
        subtitleTechnical="Rewrite z = μ + σ ⊙ ε with ε ∼ N(0, I). The operation μ + σε is deterministic in μ and σ, so standard backprop works. Gradients don't need to flow through ε."
      >
        <VAELatent />
        <div className="grid md:grid-cols-3 gap-4 mt-4">
          <Callout kind="tip" title="Try this">
            Drag σ₀ to its max. The purple cloud spans the whole latent space — almost prior-like. Drop it to 0.05
            and the cloud shrinks to a near-point at μ.
          </Callout>
          <Callout kind="info" title="Why a Gaussian prior?">
            Conjugate math: KL between two diagonal Gaussians has a closed-form. You could pick other priors (as
            in Normalizing Flow VAEs) but Gaussians are the standard.
          </Callout>
          <Callout kind="warn" title="Hover the latent grid">
            Notice how adjacent cells look similar. That smoothness is exactly what the KL regularizer buys you —
            interpolation works because latents are packed densely.
          </Callout>
        </div>
        <div className="mt-4">
          <QuizCard id="vae:reparam" questions={VAE_QUIZZES.reparam} />
        </div>
      </Section>

      {/* ELBO */}
      <Section
        id="elbo"
        eyebrow="Step 3"
        title="The ELBO objective"
        subtitle="We can't compute the true marginal log p(x), so we maximize a lower bound on it."
      >
        <div className="grid md:grid-cols-2 gap-4">
          <div className="card">
            <Eq block tex={String.raw`\log p(x) \geq \mathbb{E}_{q(z|x)}[\log p(x|z)] - \mathrm{KL}(q(z|x)\,\|\,p(z))`} />
            <div className="text-sm text-muted mt-2">
              <strong>Left term</strong>: reconstruction log-likelihood. Encourages good decoding.<br />
              <strong>Right term</strong>: KL to prior. Regularizes the encoder.
            </div>
          </div>
          <div className="card">
            <div className="text-sm font-medium mb-2">Analytic KL for diagonal Gaussians</div>
            <Eq block tex={String.raw`\mathrm{KL}\!\big(\mathcal{N}(\mu, \sigma^2 I)\,\|\,\mathcal{N}(0, I)\big) = \tfrac{1}{2}\sum_i (\mu_i^2 + \sigma_i^2 - 1 - \log \sigma_i^2)`} />
            <div className="text-sm text-muted mt-2">No Monte Carlo needed for this term — it's a closed form of the encoder outputs.</div>
          </div>
        </div>
        <div className="mt-4">
          <QuizCard id="vae:latent" questions={VAE_QUIZZES.latent} />
        </div>
      </Section>

      {/* Assemble */}
      <Section
        id="assemble"
        eyebrow="Hands-on"
        title="Assemble a VAE forward pass"
      >
        <GenericAssemble
          blocks={[
            { id: "x", label: "Input x", hint: "Image / data" },
            { id: "enc", label: "Encoder network", hint: "Conv / MLP" },
            { id: "params", label: "Output (μ, log σ²)", hint: "Two heads" },
            { id: "eps", label: "Sample ε ∼ N(0, I)", hint: "Noise" },
            { id: "repar", label: "z = μ + σ ⊙ ε", hint: "Reparameterization" },
            { id: "dec", label: "Decoder network", hint: "From z to reconstruction" },
            { id: "xhat", label: "Reconstruction x̂", hint: "Output" },
            { id: "loss", label: "ELBO = recon − β·KL", hint: "Maximize" },
          ]}
          zones={[{
            id: "main", title: "VAE forward + loss",
            correct: ["x", "enc", "params", "eps", "repar", "dec", "xhat", "loss"],
          }]}
        />
      </Section>

      {/* Variants */}
      <Section
        id="variants"
        eyebrow="The family"
        title="Beyond the vanilla VAE"
      >
        <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-4">
          {[
            ["β-VAE", "Multiply KL by β > 1. Encourages disentangled latent dims (each one controls one factor of variation) at the cost of blurrier reconstructions."],
            ["Conditional VAE", "Concatenate a label c to encoder and decoder. p(x | z, c) lets you sample 'a 7' vs 'a 3'."],
            ["VQ-VAE", "Discrete codebook latents: z snaps to nearest code. Enables autoregressive priors over tokens (DALL-E, MaskGIT, Encodec)."],
            ["NVAE / VDVAE", "Hierarchical VAEs with many latent groups — state-of-the-art likelihood-based image models before diffusion."],
            ["IWAE", "Tighter likelihood bound using importance-weighted samples of z — better density estimation at the cost of compute."],
            ["WAE / InfoVAE", "Swap the KL term for Wasserstein or MMD-based regularizers — different bias-variance tradeoffs."],
          ].map(([t, d]) => (
            <div key={t} className="card">
              <div className="font-medium mb-1">{t}</div>
              <div className="text-sm text-muted">{d}</div>
            </div>
          ))}
        </div>
      </Section>

      {/* Sandbox */}
      <Section id="sandbox" eyebrow="Tweak it" title="VAE sandbox">
        <GenericSandbox<VAEHyperparams>
          hp={hp}
          setHp={setHp}
          presets={[
            { label: "MNIST-VAE", value: VAE_PRESET_MNIST },
            { label: "β-VAE", value: VAE_PRESET_BETA },
            { label: "CIFAR-VAE", value: VAE_PRESET_CIFAR },
          ]}
          knobs={[
            { key: "inputDim", label: "Input dim (flat)", min: 64, max: 8192, step: 64 },
            { key: "hidden", label: "Hidden dim", min: 64, max: 2048, step: 64 },
            { key: "latentDim", label: "Latent dim", min: 2, max: 512, step: 2 },
            { key: "klWeight", label: "β (KL weight)", min: 0.01, max: 20, step: 0.05 },
            {
              key: "recLoss", label: "Reconstruction loss", type: "select", min: 0, max: 0,
              options: [
                { value: "bce", label: "BCE (Bernoulli)" },
                { value: "mse", label: "MSE (Gaussian)" },
              ],
            },
            {
              key: "likelihood", label: "p(x | z) form", type: "select", min: 0, max: 0,
              options: [
                { value: "bernoulli", label: "Bernoulli" },
                { value: "gaussian", label: "Gaussian" },
              ],
            },
          ]}
          stats={[
            { label: "Parameters", value: fmtBig(vaeParamCount(hp)) },
            { label: "Latent dim", value: `${hp.latentDim}` },
            { label: "β", value: hp.klWeight.toFixed(2) },
            { label: "Quality", value: `${vaeQualityScore(hp)}/100`, sub: "heuristic" },
          ]}
          warnings={vaeValidate(hp)}
          qualityScore={vaeQualityScore(hp)}
        />
      </Section>

      <Section id="final" eyebrow="Test yourself" title="VAE final test">
        <QuizCard id="vae:final" questions={VAE_FINAL} />
      </Section>

      <Section id="glossary" eyebrow="Reference" title="Glossary">
        <div className="card">
          <div className="grid md:grid-cols-2 gap-x-6 gap-y-3 text-sm">
            {[
              ["Encoder q(z|x)", "Approximate posterior, typically a Gaussian with parameters μ(x), σ(x)."],
              ["Decoder p(x|z)", "Likelihood of data given latent — Bernoulli for MNIST, Gaussian for natural images."],
              ["ELBO", "Evidence Lower Bound: E_q[log p(x|z)] − KL(q(z|x) ‖ p(z))."],
              ["Reparameterization", "Rewriting z = μ + σε to enable gradient flow."],
              ["Posterior collapse", "q(z|x) ≈ p(z), ignoring x — latent becomes useless."],
              ["β-VAE", "ELBO with KL term scaled by β. β > 1 → disentangled but blurrier."],
              ["VQ-VAE", "Discrete latents via a learned codebook."],
              ["Amortized inference", "Training one encoder network to approximate posterior for all x, vs. optimizing per-sample."],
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
