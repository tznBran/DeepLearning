"use client";
import { useState } from "react";
import { TopicHeader } from "@/components/learn/TopicHeader";
import { Section, Callout, Analogy } from "@/components/learn/Section";
import { SimpleOnly, TechnicalOnly } from "@/components/learn/DepthToggle";
import { Eq } from "@/components/learn/Math";
import { QuizCard } from "@/components/learn/QuizCard";
import { GenericSandbox, fmtBig } from "@/components/learn/GenericSandbox";
import { GenericAssemble } from "@/components/learn/GenericAssemble";
import { RLHFPipeline } from "@/components/viz/RLHFPipeline";
import { PreferenceLab } from "@/components/viz/PreferenceLab";
import { motion } from "framer-motion";
import { ArrowRight, Heart, Brain } from "lucide-react";
import {
  RLHF_PRESET_INSTRUCTGPT, RLHF_PRESET_DPO, RLHF_PRESET_LLAMA2_CHAT,
  rlhfQualityScore, rlhfValidate,
  RLHF_QUIZZES, RLHF_FINAL,
  type RLHFHyperparams,
} from "@/lib/rlhf-data";

export default function Page() {
  const [hp, setHp] = useState<RLHFHyperparams>(RLHF_PRESET_INSTRUCTGPT);
  return (
    <div className="space-y-24">
      <TopicHeader slug="rlhf" />

      <section id="intro" className="grid-bg rounded-3xl border border-white/5 p-6 md:p-12">
        <div className="max-w-3xl">
          <div className="chip mb-4">Alignment · 2017 → present</div>
          <motion.h1 initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5 }}
            className="text-4xl md:text-6xl font-semibold tracking-tight leading-[1.05]">
            RLHF &amp; DPO:
            <br />
            <span className="bg-gradient-to-r from-accent to-accent2 bg-clip-text text-transparent">
              teaching models what humans want.
            </span>
          </motion.h1>
          <p className="text-muted mt-5 text-lg leading-relaxed">
            Pretraining produces capability — a model that can write essays, code, and poetry. RLHF and its
            successor DPO produce <em>alignment</em>: the model preferring the kind of output humans actually
            want. This is the difference between GPT-3 and ChatGPT.
          </p>
          <div className="mt-6 flex flex-wrap gap-3">
            <a href="#pipeline" className="btn-primary">See the pipeline <ArrowRight className="h-4 w-4" /></a>
            <a href="#sandbox" className="btn"><Heart className="h-4 w-4" /> Sandbox</a>
            <a href="#final" className="btn"><Brain className="h-4 w-4" /> Final test</a>
          </div>
        </div>
        <div className="mt-8">
          <Analogy>
            Pretraining is like a brilliant but unrestrained autodidact who has read the entire library —
            including every nasty corner of it. SFT is private tutoring on what good answers look like. The
            reward model is a panel of editors who don't write themselves but reliably rank manuscripts. RLHF is
            the writer iterating with the editor panel, but staying close enough to their original voice not to
            lose what made them brilliant.
          </Analogy>
        </div>
      </section>

      {/* Why */}
      <Section
        id="why"
        eyebrow="Step 1"
        title="Capable ≠ aligned"
        subtitle="A pretrained LM is a great mimic of internet text — including unhelpful, biased, or unsafe text. To turn it into a useful assistant, you have to add a preference signal."
        subtitleTechnical="The pretraining objective is max-likelihood on a heterogeneous text corpus. There's no notion of 'helpful', 'harmless', or 'honest' baked in. RLHF/DPO inject that signal through human (or AI) preference comparisons."
      >
        <div className="grid md:grid-cols-2 gap-4">
          <div className="card">
            <div className="font-medium mb-2">What pretraining gives you</div>
            <ul className="text-sm text-muted list-disc pl-5 space-y-1">
              <li>World knowledge</li>
              <li>Grammar, code, multiple languages</li>
              <li>Reasoning patterns from training data</li>
              <li>The ability to imitate any style</li>
            </ul>
          </div>
          <div className="card">
            <div className="font-medium mb-2">What it does not give you</div>
            <ul className="text-sm text-muted list-disc pl-5 space-y-1">
              <li>Following instructions reliably</li>
              <li>Refusing harmful requests</li>
              <li>Knowing what to do when uncertain</li>
              <li>A stable persona / "voice"</li>
            </ul>
          </div>
        </div>
        <div className="mt-4">
          <QuizCard id="rlhf:intro" questions={RLHF_QUIZZES.intro} />
        </div>
      </Section>

      {/* Pipeline */}
      <Section
        id="pipeline"
        eyebrow="Step 2"
        title="The classic three-stage pipeline"
        subtitle="Click each stage to inspect it. SFT teaches the model what 'good' looks like. The reward model amortizes human judgement. PPO turns that signal into policy improvement."
      >
        <RLHFPipeline />
        <div className="grid md:grid-cols-3 gap-4 mt-4">
          <Callout kind="info" title="Why three stages?">
            SFT alone is too narrow (only ~10k demos). PPO without SFT exploits weak rewards. The combination
            gives you both behavior priors and preference learning.
          </Callout>
          <Callout kind="tip" title="The KL anchor">
            Stage 3 always includes a KL penalty against the SFT model. Without it, the policy drifts to
            reward-hacked gibberish that scores high on the RM but is incoherent.
          </Callout>
          <Callout kind="warn" title="Reward hacking">
            RMs are imperfect proxies for "good response." Optimization pressure finds and exploits their
            mistakes. KL keeps the policy near where the RM is reliable.
          </Callout>
        </div>
      </Section>

      {/* Reward model */}
      <Section
        id="reward"
        eyebrow="Step 3"
        title="The reward model up close"
        subtitle="Pairwise human preferences → a Bradley-Terry log-likelihood → a scalar reward. Try labeling preferences yourself and watch a tiny RM learn."
      >
        <PreferenceLab />
        <div className="grid md:grid-cols-2 gap-4 mt-4">
          <div className="card">
            <Eq block tex={String.raw`\mathcal{L}_{\text{RM}} = -\,\mathbb{E}_{(x, y_w, y_l)}\,\log \sigma\!\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big)`} />
            <div className="text-sm text-muted mt-2">
              Train so the preferred completion's reward exceeds the dispreferred one's. The absolute scale of r
              is meaningless — only differences matter.
            </div>
          </div>
          <Callout kind="info" title="From the demo">
            Above, four toy "features" play the role of internal RM activations. With just a handful of pairwise
            labels, the RM picks up consistent signal — exactly how the real thing scales to millions of pairs.
          </Callout>
        </div>
        <div className="mt-4">
          <QuizCard id="rlhf:reward" questions={RLHF_QUIZZES.reward} />
        </div>
      </Section>

      {/* PPO */}
      <Section
        id="ppo"
        eyebrow="Step 4"
        title="PPO with KL anchor"
        subtitle="Sample completions, score with RM, update the policy with PPO clip. Penalize divergence from the SFT reference."
      >
        <div className="card">
          <Eq block tex={String.raw`\max_{\pi_\theta}\; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot|x)}\Big[\,r_\phi(x, y) - \beta \cdot \mathrm{KL}\!\big(\pi_\theta(\cdot|x)\,\|\,\pi_{\text{ref}}(\cdot|x)\big)\,\Big]`} />
          <div className="text-sm text-muted mt-3">
            <strong>Term 1:</strong> push toward high-reward outputs.<br/>
            <strong>Term 2:</strong> stay close to π_SFT. Tunes via β.
          </div>
        </div>
        <div className="grid md:grid-cols-3 gap-4 mt-4">
          <div className="card">
            <div className="font-medium mb-1">PPO clip</div>
            <div className="text-sm text-muted">
              For each token: clip the policy ratio π_θ/π_old to [1 − ε, 1 + ε] before multiplying by advantage.
              Prevents destructive updates.
            </div>
          </div>
          <div className="card">
            <div className="font-medium mb-1">Advantage estimation</div>
            <div className="text-sm text-muted">
              Subtract a baseline (often the running mean of rewards or a learned value head) from r to reduce
              variance.
            </div>
          </div>
          <div className="card">
            <div className="font-medium mb-1">Engineering pain</div>
            <div className="text-sm text-muted">
              Need policy + reference + reward + value model in memory; long sequential rollouts; fragile
              hyperparameters. Hence DPO ↓.
            </div>
          </div>
        </div>
        <div className="mt-4">
          <QuizCard id="rlhf:ppo" questions={RLHF_QUIZZES.ppo} />
        </div>
      </Section>

      {/* DPO */}
      <Section
        id="dpo"
        eyebrow="Step 5"
        title="DPO: preferences as supervised learning"
        subtitle="Algebra trick: the optimal RLHF policy implies r(x, y) = β·log π(y|x)/π_ref(y|x) + const. Plug into the Bradley-Terry loss → a closed-form supervised objective on preference pairs. No reward model. No PPO. No rollouts."
        subtitleTechnical="Rafailov et al. (2023). The same global optimum as RL with KL regularization, but trainable as a single weighted-NLL pass."
      >
        <div className="grid md:grid-cols-2 gap-4">
          <div className="card">
            <Eq block tex={String.raw`\mathcal{L}_{\text{DPO}} = -\,\mathbb{E}\Big[ \log \sigma\!\Big(\beta \log \tfrac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \tfrac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)} \Big)\Big]`} />
            <div className="text-sm text-muted mt-2">
              That's the entire training loss. Compute log-likelihoods from the policy and reference for each
              chosen and rejected response; shove through Bradley-Terry; backprop.
            </div>
          </div>
          <div className="space-y-3">
            <Callout kind="tip" title="Why DPO took over">
              Open-source preference fine-tuning was hard with PPO — too many moving pieces. DPO is essentially
              a custom loss function applied to existing SFT pipelines. Hugely lowered the barrier.
            </Callout>
            <Callout kind="info" title="Variants">
              <strong>IPO</strong> (better when the BT model is mis-specified). <strong>KTO</strong> (works on
              single-rated rather than pairwise data — closer to prospect theory). <strong>cDPO/SLiC</strong>{" "}
              (label-noise-robust). Whole zoo.
            </Callout>
          </div>
        </div>
        <div className="mt-4">
          <QuizCard id="rlhf:dpo" questions={RLHF_QUIZZES.dpo} />
        </div>
      </Section>

      {/* Beyond */}
      <Section
        id="beyond"
        eyebrow="Open problems"
        title="Where alignment is going"
      >
        <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-3">
          {[
            ["RLAIF / Constitutional AI", "Use AI labelers (with a written constitution) instead of humans for cheap, scalable preference data."],
            ["Process supervision", "Reward intermediate reasoning steps, not just final answers — can outperform outcome-only RLHF on math/code."],
            ["Self-rewarding LMs", "Model generates and critiques its own outputs; gains alignment without external labelers."],
            ["Scalable oversight", "How do humans supervise models smarter than themselves? Active research: debate, decomposition, weak-to-strong."],
            ["Sycophancy / deception", "RLHF can incentivize agreement and confident-sounding wrong answers. Reward modeling needs to push back on this."],
            ["Mechanistic interpretability", "Open the black box: identify what circuits encode 'helpfulness' or 'harmlessness'. Sparse AEs are a key tool."],
          ].map(([t, d]) => (
            <div key={t} className="card">
              <div className="font-medium mb-1">{t}</div>
              <div className="text-sm text-muted">{d}</div>
            </div>
          ))}
        </div>
      </Section>

      {/* Assemble */}
      <Section
        id="assemble"
        eyebrow="Hands-on"
        title="Assemble an RLHF run"
      >
        <GenericAssemble
          blocks={[
            { id: "pre", label: "Pretrained base LM", hint: "Capable but unaligned" },
            { id: "demos", label: "Collect demonstrations (prompt, ideal-response)", hint: "Human writers" },
            { id: "sft", label: "SFT: fine-tune on demos → π_SFT", hint: "Cross-entropy" },
            { id: "samples", label: "Sample multiple completions per prompt", hint: "From π_SFT" },
            { id: "rank", label: "Humans rank the completions", hint: "Pairwise preferences" },
            { id: "rm", label: "Train reward model r_φ on preference pairs", hint: "Bradley-Terry" },
            { id: "ppo", label: "PPO: maximize r_φ − β·KL(π_θ‖π_SFT)", hint: "Clip + KL anchor" },
            { id: "deploy", label: "Deploy aligned π_θ", hint: "Ship it" },
          ]}
          zones={[{
            id: "main", title: "RLHF pipeline",
            correct: ["pre", "demos", "sft", "samples", "rank", "rm", "ppo", "deploy"],
          }]}
        />
      </Section>

      {/* Sandbox */}
      <Section id="sandbox" eyebrow="Tweak it" title="RLHF / DPO sandbox">
        <GenericSandbox<RLHFHyperparams>
          hp={hp}
          setHp={setHp}
          presets={[
            { label: "InstructGPT", value: RLHF_PRESET_INSTRUCTGPT },
            { label: "Llama-2-Chat", value: RLHF_PRESET_LLAMA2_CHAT },
            { label: "DPO open-source", value: RLHF_PRESET_DPO },
          ]}
          knobs={[
            { key: "baseModelB", label: "Base model size (B)", min: 0.1, max: 540, step: 0.1 },
            { key: "rmModelB", label: "Reward model size (B)", min: 0, max: 100, step: 0.1 },
            { key: "preferenceN", label: "# preference pairs", min: 100, max: 2_000_000, step: 100 },
            { key: "klBeta", label: "KL β", min: 0, max: 1, step: 0.005 },
            { key: "ppoEpochs", label: "PPO epochs / batch", min: 0, max: 10, step: 1 },
            { key: "rolloutBatch", label: "Rollout batch", min: 0, max: 2048, step: 32 },
            { key: "lr", label: "Learning rate", min: 1e-7, max: 1e-4, step: 1e-7 },
            {
              key: "method", label: "Method", type: "select", min: 0, max: 0,
              options: [
                { value: "ppo", label: "PPO + RM (classic RLHF)" },
                { value: "dpo", label: "DPO" },
                { value: "ipo", label: "IPO" },
                { value: "kto", label: "KTO (single-rated)" },
                { value: "rejection", label: "Rejection sampling" },
              ],
            },
          ]}
          stats={[
            { label: "Method", value: hp.method.toUpperCase() },
            { label: "Pref pairs", value: fmtBig(hp.preferenceN) },
            { label: "RM / base", value: hp.rmModelB === 0 ? "—" : `${(hp.rmModelB / hp.baseModelB * 100).toFixed(0)}%` },
            { label: "Quality", value: `${rlhfQualityScore(hp)}/100`, sub: "heuristic" },
          ]}
          warnings={rlhfValidate(hp)}
          qualityScore={rlhfQualityScore(hp)}
        />
      </Section>

      <Section id="final" eyebrow="Test yourself" title="RLHF &amp; DPO final test">
        <QuizCard id="rlhf:final" questions={RLHF_FINAL} />
      </Section>

      <Section id="glossary" eyebrow="Reference" title="Glossary">
        <div className="card">
          <div className="grid md:grid-cols-2 gap-x-6 gap-y-3 text-sm">
            {[
              ["SFT", "Supervised fine-tuning on (prompt, response) demos."],
              ["Reward model (RM)", "Scalar scorer trained on pairwise preferences via Bradley-Terry."],
              ["Bradley-Terry", "P(y_w ≻ y_l) = σ(r_w − r_l). Standard pairwise comparison model."],
              ["PPO", "Proximal Policy Optimization. Clipped policy-gradient method used for RL fine-tuning."],
              ["KL anchor", "Penalty term β · KL(π‖π_ref). Prevents reward hacking."],
              ["Reward hacking", "Policy exploits RM blind spots, scoring high without truly improving."],
              ["DPO", "Direct Preference Optimization — closed-form alternative to PPO+RM."],
              ["IPO / KTO / cDPO", "Variants of DPO with different assumptions."],
              ["RLAIF", "RL from AI feedback — RM is trained on AI-labeled comparisons."],
              ["Constitutional AI", "RLAIF guided by a written set of principles (Anthropic, 2022)."],
              ["Sycophancy", "Failure mode: model agrees with the user even when wrong."],
              ["Scalable oversight", "Open problem: supervising models smarter than us."],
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
