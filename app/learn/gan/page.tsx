"use client";
import { useState } from "react";
import { TopicHeader } from "@/components/learn/TopicHeader";
import { Section, Callout, Analogy } from "@/components/learn/Section";
import { SimpleOnly, TechnicalOnly } from "@/components/learn/DepthToggle";
import { Eq } from "@/components/learn/Math";
import { QuizCard } from "@/components/learn/QuizCard";
import { GenericSandbox, fmtBig } from "@/components/learn/GenericSandbox";
import { GANTraining } from "@/components/viz/GANTraining";
import { motion } from "framer-motion";
import { ArrowRight, Swords, Brain } from "lucide-react";
import {
  GAN_PRESET_DCGAN, GAN_PRESET_WGAN, GAN_PRESET_STYLEGAN_LITE,
  ganParamCount, ganStabilityScore, ganValidate,
  GAN_QUIZZES, GAN_FINAL,
  type GANHyperparams,
} from "@/lib/gan-data";

export default function Page() {
  const [hp, setHp] = useState<GANHyperparams>(GAN_PRESET_DCGAN);
  return (
    <div className="space-y-24">
      <TopicHeader slug="gan" />

      <section id="intro" className="grid-bg rounded-3xl border border-white/5 p-6 md:p-12">
        <div className="max-w-3xl">
          <div className="chip mb-4">Generative · 2014 · Goodfellow et al.</div>
          <motion.h1 initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5 }}
            className="text-4xl md:text-6xl font-semibold tracking-tight leading-[1.05]">
            GANs:
            <br />
            <span className="bg-gradient-to-r from-accent to-accent2 bg-clip-text text-transparent">
              two networks, one minimax game.
            </span>
          </motion.h1>
          <p className="text-muted mt-5 text-lg leading-relaxed">
            A generator learns to synthesize realistic data. A discriminator learns to tell real from fake.
            Train them against each other and the generator ends up producing photorealistic faces, paintings,
            and whole imagined worlds. It's also notoriously hard to train.
          </p>
          <div className="mt-6 flex flex-wrap gap-3">
            <a href="#training" className="btn-primary">Watch adversarial training <ArrowRight className="h-4 w-4" /></a>
            <a href="#sandbox" className="btn"><Swords className="h-4 w-4" /> Sandbox</a>
            <a href="#final" className="btn"><Brain className="h-4 w-4" /> Final test</a>
          </div>
        </div>
        <div className="mt-8">
          <Analogy>
            Imagine a counterfeiter and a detective. The counterfeiter forges bills; the detective inspects them.
            Each time the detective catches a forgery, the counterfeiter learns a new trick. Each new trick
            forces the detective to sharpen their eye. Eventually the forgeries are indistinguishable from the
            real thing.
          </Analogy>
        </div>
      </section>

      {/* Setup */}
      <Section
        id="setup"
        eyebrow="Step 1"
        title="The cast: G, D, and noise"
        subtitle="The generator G maps a simple noise vector z to a sample G(z). The discriminator D tries to distinguish G(z) from real samples x."
        subtitleTechnical="G: ℝ^{z_dim} → ℝ^{data_dim}, parameterized as a neural net. D: ℝ^{data_dim} → [0,1] (or ℝ for WGAN). Training alternates gradient steps for D and G."
      >
        <div className="grid md:grid-cols-2 gap-4">
          <div className="card">
            <div className="font-medium mb-2">The minimax objective</div>
            <Eq block tex={String.raw`\min_G \max_D\; \mathbb{E}_{x \sim p_{\text{data}}}[\log D(x)] + \mathbb{E}_{z \sim p_z}[\log(1 - D(G(z)))]`} />
            <div className="text-sm text-muted mt-2">
              D wants to maximize the objective (classify real as real, fake as fake). G wants to minimize it
              (fool D into labeling fake as real).
            </div>
          </div>
          <div className="space-y-3">
            <SimpleOnly>
              <Callout kind="info" title="At convergence">
                D can't tell real from fake → D(anything) ≈ 0.5. That means G has matched the data distribution.
                In practice, exactly hitting this equilibrium is extremely hard.
              </Callout>
            </SimpleOnly>
            <TechnicalOnly>
              <Callout kind="info" title="Non-saturating loss">
                In practice G is trained to <em>maximize</em> log D(G(z)) instead of minimizing log(1 − D(G(z))).
                Same optimum, much stronger gradients early in training.
              </Callout>
            </TechnicalOnly>
            <Callout kind="tip" title="Think 'implicit' density">
              Unlike VAEs or flows, GANs don't explicitly compute p_G(x). They just learn to sample from it.
              That's why evaluation uses FID / Inception Score rather than likelihoods.
            </Callout>
          </div>
        </div>
        <div className="mt-4">
          <QuizCard id="gan:intro" questions={GAN_QUIZZES.intro} />
        </div>
      </Section>

      {/* Training viz */}
      <Section
        id="training"
        eyebrow="Step 2"
        title="The adversarial game, live"
        subtitle="Press Train. Watch the generator's purple samples (starting as random noise) morph toward the cyan target distribution. Then inject some 'mode collapse' and watch them pile up on one spot."
      >
        <GANTraining />
        <div className="grid md:grid-cols-3 gap-4 mt-4">
          <Callout kind="tip" title="Try this">
            Pick <span className="kbd">grid</span> as the target. Push the collapse slider to 80% — all of G's
            samples pile on one corner, ignoring the other 8. That's exactly what mode collapse looks like in a
            real run.
          </Callout>
          <Callout kind="info" title="Why is balance hard?">
            If D is too strong, G gets no gradient (it's always fooled). If D is too weak, G doesn't need to
            improve. Stability tricks (spectral norm, WGAN, two-timescale updates) keep them roughly matched.
          </Callout>
          <Callout kind="warn" title="No clean loss curve">
            Unlike supervised learning, lower training loss ≠ better samples in a GAN. You mostly evaluate by
            looking at samples or using FID.
          </Callout>
        </div>
        <div className="mt-4">
          <QuizCard id="gan:objective" questions={GAN_QUIZZES.objective} />
        </div>
      </Section>

      {/* Stability */}
      <Section
        id="stability"
        eyebrow="Step 3"
        title="Stability tricks"
        subtitle="Years of GAN research have distilled to a small set of tricks that actually make training reliable."
      >
        <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-4">
          {[
            ["WGAN / WGAN-GP", "Replace BCE with an earth-mover distance and a gradient penalty. Smoother loss landscape; rarely collapses."],
            ["Spectral normalization", "Divide each D weight by its largest singular value. Enforces 1-Lipschitz D."],
            ["Hinge loss", "max(0, 1 − D(x)) + max(0, 1 + D(G(z))). Popular in BigGAN, SAGAN."],
            ["Two-timescale updates (TTUR)", "Use different learning rates for G and D (e.g., D: 4e-4, G: 1e-4). Stabilizes training."],
            ["Progressive growing", "Start at 4×4, gradually add layers up to 1024×1024. Pro-GAN, StyleGAN's backbone."],
            ["Diversity regularization", "Mini-batch discrimination, unrolled updates, feature-matching — explicit anti-collapse pressure."],
          ].map(([t, d]) => (
            <div className="card" key={t}>
              <div className="font-medium mb-1">{t}</div>
              <div className="text-sm text-muted">{d}</div>
            </div>
          ))}
        </div>
        <div className="mt-4">
          <QuizCard id="gan:stability" questions={GAN_QUIZZES.stability} />
        </div>
      </Section>

      {/* Applications */}
      <Section
        id="variants"
        eyebrow="The GAN zoo"
        title="Where GANs shine"
      >
        <div className="grid md:grid-cols-2 gap-4">
          <div className="card">
            <div className="font-medium mb-2">Unconditional image synthesis</div>
            <div className="text-sm text-muted">
              StyleGAN2/3 produce photorealistic portraits at 1024². Astonishingly hard to tell from real photos.
            </div>
          </div>
          <div className="card">
            <div className="font-medium mb-2">Image-to-image translation</div>
            <div className="text-sm text-muted">
              Pix2Pix (paired) and CycleGAN (unpaired) translate horses ↔ zebras, sketches ↔ photos, day ↔ night.
            </div>
          </div>
          <div className="card">
            <div className="font-medium mb-2">Super-resolution</div>
            <div className="text-sm text-muted">
              SRGAN / ESRGAN upscale images while hallucinating plausible high-frequency detail.
            </div>
          </div>
          <div className="card">
            <div className="font-medium mb-2">Editing & interpolation</div>
            <div className="text-sm text-muted">
              GAN latent spaces are surprisingly semantic — walking a line in z changes smile, pose, or age
              smoothly (Radford et al., 2016; Shen et al., 2020).
            </div>
          </div>
        </div>
      </Section>

      {/* Sandbox */}
      <Section id="sandbox" eyebrow="Tweak it" title="GAN training sandbox">
        <GenericSandbox<GANHyperparams>
          hp={hp}
          setHp={setHp}
          presets={[
            { label: "DCGAN", value: GAN_PRESET_DCGAN },
            { label: "WGAN-GP", value: GAN_PRESET_WGAN },
            { label: "StyleGAN-lite", value: GAN_PRESET_STYLEGAN_LITE },
          ]}
          knobs={[
            { key: "zDim", label: "z dim", min: 16, max: 1024, step: 16 },
            { key: "gChannels", label: "G base channels", min: 16, max: 512, step: 16 },
            { key: "dChannels", label: "D base channels", min: 16, max: 512, step: 16 },
            { key: "imageSize", label: "Image size", min: 32, max: 512, step: 32 },
            { key: "batchSize", label: "Batch size", min: 8, max: 512, step: 8 },
            { key: "lrG", label: "G learning rate", min: 1e-5, max: 1e-3, step: 1e-5 },
            { key: "lrD", label: "D learning rate", min: 1e-5, max: 1e-3, step: 1e-5 },
            {
              key: "loss", label: "Loss", type: "select", min: 0, max: 0,
              options: [
                { value: "vanilla", label: "Vanilla BCE" },
                { value: "lsgan", label: "Least-squares (LSGAN)" },
                { value: "wgan-gp", label: "Wasserstein + GP" },
                { value: "hinge", label: "Hinge" },
              ],
            },
            { key: "spectralNorm", label: "Spectral normalization", type: "boolean", min: 0, max: 1 },
          ]}
          stats={[
            { label: "G + D params", value: fmtBig(ganParamCount(hp)) },
            { label: "Stability score", value: `${ganStabilityScore(hp)}/100`, sub: "heuristic" },
            { label: "Loss", value: hp.loss.toUpperCase() },
            { label: "lr ratio", value: (hp.lrD / hp.lrG).toFixed(2) + "×" },
          ]}
          warnings={ganValidate(hp)}
          qualityScore={ganStabilityScore(hp)}
        />
      </Section>

      <Section id="final" eyebrow="Test yourself" title="GAN final test">
        <QuizCard id="gan:final" questions={GAN_FINAL} />
      </Section>

      <Section id="glossary" eyebrow="Reference" title="Glossary">
        <div className="card">
          <div className="grid md:grid-cols-2 gap-x-6 gap-y-3 text-sm">
            {[
              ["Generator G", "Maps z → sample. Usually a CNN starting at a small spatial size and upsampling."],
              ["Discriminator D", "Maps sample → realness score."],
              ["Latent z", "Noise vector drawn from a simple prior (Gaussian, uniform)."],
              ["Mode collapse", "G settles on producing one (or few) outputs, losing diversity."],
              ["WGAN / WGAN-GP", "Wasserstein distance + gradient penalty — smoother, more stable loss."],
              ["Spectral norm", "Constrains D to be 1-Lipschitz by dividing weights by σ_max."],
              ["FID", "Frechet Inception Distance — compares feature statistics of real vs generated."],
              ["AdaIN", "Adaptive Instance Normalization — StyleGAN's style-injection mechanism."],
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
