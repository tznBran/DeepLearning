"use client";
import { useState } from "react";
import { TopicHeader } from "@/components/learn/TopicHeader";
import { Section, Callout, Analogy } from "@/components/learn/Section";
import { SimpleOnly, TechnicalOnly } from "@/components/learn/DepthToggle";
import { Eq } from "@/components/learn/Math";
import { QuizCard } from "@/components/learn/QuizCard";
import { GenericSandbox, fmtBig } from "@/components/learn/GenericSandbox";
import { GenericAssemble } from "@/components/learn/GenericAssemble";
import { DiffusionProcess } from "@/components/viz/DiffusionProcess";
import { motion } from "framer-motion";
import { ArrowRight, Tornado, Brain } from "lucide-react";
import {
  DIFF_PRESET_DDPM, DIFF_PRESET_DDIM, DIFF_PRESET_SD,
  diffParamCount, diffTotalFlopsPerSample, diffQualityScore, diffValidate,
  DIFF_QUIZZES, DIFF_FINAL,
  type DiffusionHyperparams,
} from "@/lib/diffusion-data";

export default function Page() {
  const [hp, setHp] = useState<DiffusionHyperparams>(DIFF_PRESET_DDIM);
  return (
    <div className="space-y-24">
      <TopicHeader slug="diffusion" />

      <section id="intro" className="grid-bg rounded-3xl border border-white/5 p-6 md:p-12">
        <div className="max-w-3xl">
          <div className="chip mb-4">Generative · 2020 · Ho et al. (DDPM)</div>
          <motion.h1 initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5 }}
            className="text-4xl md:text-6xl font-semibold tracking-tight leading-[1.05]">
            Diffusion models:
            <br />
            <span className="bg-gradient-to-r from-accent to-accent2 bg-clip-text text-transparent">
              learn to un-noise.
            </span>
          </motion.h1>
          <p className="text-muted mt-5 text-lg leading-relaxed">
            Take a clean image. Add a tiny bit of Gaussian noise. Repeat 1000 times — now you have static. Now
            train a neural network to <em>reverse</em> a single step. Stack those reverse steps and you can
            generate photorealistic images from pure noise. That's Stable Diffusion, DALL-E, Imagen, Sora.
          </p>
          <div className="mt-6 flex flex-wrap gap-3">
            <a href="#process" className="btn-primary">Scrub the noise <ArrowRight className="h-4 w-4" /></a>
            <a href="#sandbox" className="btn"><Tornado className="h-4 w-4" /> Sandbox</a>
            <a href="#final" className="btn"><Brain className="h-4 w-4" /> Final test</a>
          </div>
        </div>
        <div className="mt-8">
          <Analogy>
            Imagine watching a Polaroid develop — except in reverse, and with a million possible photos that could
            have produced the same blob of chemistry. The diffusion model is the hand that reverses the
            development process, guessing the picture that's forming.
          </Analogy>
        </div>
      </section>

      {/* Process viz */}
      <Section
        id="process"
        eyebrow="Step 1"
        title="Forward and reverse, live"
        subtitle="The forward process is fixed — just Gaussian noise added step by step. The reverse process is what we learn."
        subtitleTechnical="Forward: q(x_t | x_0) = N(√ᾱ_t · x_0, (1 − ᾱ_t) I). Reverse: p_θ(x_{t−1} | x_t) = N(μ_θ(x_t, t), Σ_t), parameterized via a U-Net that predicts ε."
      >
        <DiffusionProcess />
        <div className="grid md:grid-cols-3 gap-4 mt-4">
          <Callout kind="tip" title="Try this">
            Click <span className="kbd">Forward</span> and watch the landscape dissolve to noise. Then click
            <span className="kbd"> Reverse</span> — the trained model is imagined here as perfectly reversing.
            A real U-Net has to learn that.
          </Callout>
          <Callout kind="info" title="Closed-form forward">
            You never need to apply noise step by step. The marginal q(x_t | x_0) is a known Gaussian, so you can
            jump directly to any timestep t during training.
          </Callout>
          <Callout kind="warn" title="Cosine vs linear">
            Linear destroys signal too fast near the end. Cosine retains signal longer and improves FID
            meaningfully (Nichol & Dhariwal, 2021).
          </Callout>
        </div>
        <div className="mt-4">
          <QuizCard id="diff:intro" questions={DIFF_QUIZZES.intro} />
        </div>
      </Section>

      {/* Training */}
      <Section
        id="training"
        eyebrow="Step 2"
        title="Training: predict the noise"
        subtitle="The loss is embarrassingly simple — MSE between true noise ε and the network's prediction."
      >
        <div className="grid md:grid-cols-2 gap-4">
          <div className="card">
            <div className="font-medium mb-2">Training loop</div>
            <ol className="text-sm text-muted list-decimal pl-5 space-y-1">
              <li>Sample x₀ from your dataset.</li>
              <li>Sample a random timestep t ∈ {"{1..T}"}.</li>
              <li>Sample noise ε ∼ N(0, I).</li>
              <li>Form x_t = √ᾱ_t · x₀ + √(1 − ᾱ_t) · ε.</li>
              <li>Minimize ‖ε − ε_θ(x_t, t)‖².</li>
            </ol>
          </div>
          <div className="card">
            <Eq block tex={String.raw`\mathcal{L}_{\text{simple}} = \mathbb{E}_{t, x_0, \epsilon}\Big[\|\epsilon - \epsilon_\theta(x_t, t)\|^2\Big]`} />
            <div className="text-sm text-muted mt-2">
              That's it. One MSE. No minimax, no KL terms. The theory derives this from a variational bound but in
              practice the simple loss wins.
            </div>
          </div>
        </div>
        <div className="mt-4">
          <QuizCard id="diff:schedule" questions={DIFF_QUIZZES.schedule} />
        </div>
      </Section>

      {/* Sampling */}
      <Section
        id="sampling"
        eyebrow="Step 3"
        title="Sampling: many ways to un-noise"
        subtitle="Start from x_T ∼ N(0, I). Iteratively predict-and-remove noise until you arrive at x_0."
      >
        <div className="grid md:grid-cols-2 lg:grid-cols-4 gap-3">
          {[
            ["DDPM", "Original Markovian sampler. Uses full stochasticity. 1000 steps, highest fidelity, slowest."],
            ["DDIM", "Deterministic, non-Markovian. Same trained model, runs in 25–100 steps. Enables latent interpolation."],
            ["DPM-Solver++", "Specialized ODE solver. 15–30 steps often match DDIM at 100."],
            ["Consistency / LCM", "Distill the teacher into a 1–4 step sampler. Real-time inference."],
          ].map(([t, d]) => (
            <div key={t} className="card">
              <div className="font-medium mb-1">{t}</div>
              <div className="text-sm text-muted">{d}</div>
            </div>
          ))}
        </div>

        <div className="grid md:grid-cols-2 gap-4 mt-4">
          <Callout kind="info" title="Classifier-free guidance (CFG)">
            <Eq block tex={String.raw`\hat\epsilon = (1 + w)\,\epsilon_\theta(x_t, t, c) - w\,\epsilon_\theta(x_t, t, \varnothing)`} />
            Push the conditional prediction further in the direction suggested by conditioning. Higher w = more
            prompt fidelity, less diversity, risk of over-saturation.
          </Callout>
          <Callout kind="tip" title="Latent Diffusion">
            Don't denoise pixels — denoise a pretrained VAE's latent (64× smaller in pixels). This is what
            makes Stable Diffusion run on a consumer GPU.
          </Callout>
        </div>
        <div className="mt-4">
          <QuizCard id="diff:sampling" questions={DIFF_QUIZZES.sampling} />
        </div>
      </Section>

      {/* Architecture */}
      <Section
        id="architecture"
        eyebrow="Inside the network"
        title="A conditioned U-Net"
        subtitle="The ε-predictor is usually a U-Net with attention, conditioned on the timestep and (for text2img) the prompt."
      >
        <div className="grid md:grid-cols-2 gap-4">
          <div className="card">
            <div className="font-medium mb-2">Inputs</div>
            <ul className="text-sm text-muted list-disc pl-5 space-y-1">
              <li><span className="font-mono">x_t</span> — noisy image at step t</li>
              <li><span className="font-mono">t</span> — sinusoidal embedding, injected via AdaLN/FiLM</li>
              <li><span className="font-mono">c</span> — conditioning (text, class, image) via cross-attention</li>
            </ul>
          </div>
          <div className="card">
            <div className="font-medium mb-2">Structure</div>
            <ul className="text-sm text-muted list-disc pl-5 space-y-1">
              <li>Encoder: downsample + conv blocks + self-attention at low resolutions</li>
              <li>Bottleneck: attention + FFN</li>
              <li>Decoder: upsample + skip connections from encoder + cross-attention</li>
            </ul>
          </div>
        </div>
      </Section>

      {/* Assemble */}
      <Section
        id="assemble"
        eyebrow="Hands-on"
        title="Assemble one training step"
      >
        <GenericAssemble
          blocks={[
            { id: "sample", label: "Sample x₀ from dataset", hint: "A clean image" },
            { id: "t", label: "Sample t ∼ Uniform{1..T}", hint: "Random timestep" },
            { id: "eps", label: "Sample ε ∼ N(0, I)", hint: "Gaussian noise" },
            { id: "xt", label: "Form x_t = √ᾱ_t · x₀ + √(1−ᾱ_t) · ε", hint: "Closed-form noising" },
            { id: "unet", label: "ε_θ = U-Net(x_t, t, c)", hint: "Predict the noise" },
            { id: "loss", label: "Loss = ‖ε − ε_θ‖²", hint: "Simple MSE" },
            { id: "step", label: "Backprop + optimizer step", hint: "Update θ" },
          ]}
          zones={[{
            id: "main",
            title: "Diffusion training step",
            correct: ["sample", "t", "eps", "xt", "unet", "loss", "step"],
          }]}
        />
      </Section>

      {/* Sandbox */}
      <Section id="sandbox" eyebrow="Tweak it" title="Diffusion sandbox">
        <GenericSandbox<DiffusionHyperparams>
          hp={hp}
          setHp={setHp}
          presets={[
            { label: "DDPM paper", value: DIFF_PRESET_DDPM },
            { label: "DDIM fast", value: DIFF_PRESET_DDIM },
            { label: "Stable Diffusion", value: DIFF_PRESET_SD },
          ]}
          knobs={[
            { key: "imageSize", label: "Image (latent) size", min: 32, max: 1024, step: 32 },
            { key: "baseChannels", label: "U-Net base channels", min: 32, max: 512, step: 32 },
            { key: "attnResolutions", label: "Attn kicks in at ≤ res", min: 4, max: 64, step: 4 },
            { key: "numSteps", label: "Training steps T", min: 100, max: 4000, step: 100 },
            { key: "inferenceSteps", label: "Inference steps", min: 1, max: 1000, step: 1 },
            { key: "guidance", label: "CFG scale", min: 0, max: 30, step: 0.5 },
            {
              key: "sampler", label: "Sampler", type: "select", min: 0, max: 0,
              options: [
                { value: "ddpm", label: "DDPM" },
                { value: "ddim", label: "DDIM" },
                { value: "dpm++", label: "DPM-Solver++" },
                { value: "euler", label: "Euler" },
              ],
            },
            {
              key: "objective", label: "Prediction target", type: "select", min: 0, max: 0,
              options: [
                { value: "epsilon", label: "ε (noise)" },
                { value: "v", label: "v-prediction" },
                { value: "x0", label: "x₀ (clean)" },
              ],
            },
          ]}
          stats={[
            { label: "U-Net params (est.)", value: fmtBig(diffParamCount(hp)) },
            { label: "FLOPs / sample", value: fmtBig(diffTotalFlopsPerSample(hp)), sub: "rough" },
            { label: "CFG", value: `${hp.guidance}×` },
            { label: "Sampler", value: hp.sampler.toUpperCase() },
          ]}
          warnings={diffValidate(hp)}
          qualityScore={diffQualityScore(hp)}
        />
      </Section>

      <Section id="final" eyebrow="Test yourself" title="Diffusion final test">
        <QuizCard id="diff:final" questions={DIFF_FINAL} />
      </Section>

      <Section id="glossary" eyebrow="Reference" title="Glossary">
        <div className="card">
          <div className="grid md:grid-cols-2 gap-x-6 gap-y-3 text-sm">
            {[
              ["Forward process q", "Fixed Markov chain that gradually adds noise to x₀."],
              ["Reverse process p_θ", "Learned denoising chain parameterized by a U-Net."],
              ["x_t, ᾱ_t, β_t", "Noisy sample at step t; cumulative signal retention; per-step noise rate."],
              ["ε-prediction", "Parameterize U-Net to predict the added noise — simplest, most used."],
              ["v-prediction", "Predict √ᾱ·ε − √(1−ᾱ)·x — works better across noise levels."],
              ["DDPM / DDIM / DPM-Solver++", "Samplers with different speed / determinism tradeoffs."],
              ["Classifier-free guidance", "Blend conditional and unconditional ε predictions to amplify conditioning."],
              ["Latent Diffusion", "Diffuse in a compressed VAE latent, decode to pixels at the end (Stable Diffusion)."],
              ["Score", "∇_x log p(x). Diffusion ≈ learning a denoising score at every noise level."],
              ["Flow matching / Rectified flow", "A related, increasingly popular alternative training recipe."],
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
