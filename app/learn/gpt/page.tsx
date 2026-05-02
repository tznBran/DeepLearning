"use client";
import { useState } from "react";
import { TopicHeader } from "@/components/learn/TopicHeader";
import { Section, Callout, Analogy } from "@/components/learn/Section";
import { SimpleOnly, TechnicalOnly } from "@/components/learn/DepthToggle";
import { Eq } from "@/components/learn/Math";
import { QuizCard } from "@/components/learn/QuizCard";
import { GenericSandbox, fmtBig } from "@/components/learn/GenericSandbox";
import { CausalMask } from "@/components/viz/CausalMask";
import { GPTGenerator } from "@/components/viz/GPTGenerator";
import { motion } from "framer-motion";
import { ArrowRight, Terminal, Brain } from "lucide-react";
import {
  GPT_PRESET_SMALL, GPT_PRESET_MEDIUM, GPT_PRESET_XL,
  gptParamCount, gptFlopsPerToken, gptComputeDays, gptChinchillaOptimalTokens,
  gptQualityScore, gptValidate,
  GPT_QUIZZES, GPT_FINAL,
  type GPTHyperparams,
} from "@/lib/gpt-data";

export default function Page() {
  const [hp, setHp] = useState<GPTHyperparams>(GPT_PRESET_SMALL);
  return (
    <div className="space-y-24">
      <TopicHeader slug="gpt" />

      <section id="intro" className="grid-bg rounded-3xl border border-white/5 p-6 md:p-12">
        <div className="max-w-3xl">
          <div className="chip mb-4">Transformers · 2018–present · Radford et al.</div>
          <motion.h1 initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5 }}
            className="text-4xl md:text-6xl font-semibold tracking-tight leading-[1.05]">
            GPT:
            <br />
            <span className="bg-gradient-to-r from-accent to-accent2 bg-clip-text text-transparent">
              predict the next token, repeatedly.
            </span>
          </motion.h1>
          <p className="text-muted mt-5 text-lg leading-relaxed">
            GPT is a Transformer decoder trained on one extremely simple objective: predict the next word in a
            sequence. That's it. Scale that up to hundreds of billions of parameters and trillions of tokens, and
            you get ChatGPT.
          </p>
          <div className="mt-6 flex flex-wrap gap-3">
            <a href="#live-demo" className="btn-primary">Run GPT-2 locally <ArrowRight className="h-4 w-4" /></a>
            <a href="#causal" className="btn"><Terminal className="h-4 w-4" /> Causal mask</a>
            <a href="#final" className="btn"><Brain className="h-4 w-4" /> Final test</a>
          </div>
        </div>
        <div className="mt-8">
          <Analogy>
            Imagine a very well-read assistant given the first half of a sentence. They whisper a probability
            distribution over the next word, you sample one, append it, and ask them again. Do that 50 times and
            you have a paragraph. That's literally how GPT generates.
          </Analogy>
        </div>
      </section>

      {/* Next-token objective */}
      <Section
        id="objective"
        eyebrow="The objective"
        title="One equation, all the way down"
        subtitle="GPT models one probability: the next token, given everything that came before."
        subtitleTechnical="Maximum-likelihood training over a corpus: minimize negative log-likelihood of every token conditional on its left context."
      >
        <div className="grid md:grid-cols-2 gap-4">
          <div className="card">
            <div className="font-medium mb-2">Autoregressive factorization</div>
            <Eq block tex={String.raw`P(x_1, \dots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_{<t})`} />
            <Eq block tex={String.raw`\mathcal{L} = -\sum_{t=1}^{T} \log P_\theta(x_t \mid x_{<t})`} />
            <div className="text-sm text-muted mt-2">
              Training is parallel: compute loss at every position simultaneously using a causal mask. Inference
              is sequential: sample token t, append, compute t+1.
            </div>
          </div>
          <div className="space-y-3">
            <SimpleOnly>
              <Callout kind="info" title="Why is this enough?">
                To predict the next word well, the model has to learn grammar, facts, reasoning, style, and code.
                The objective is simple; the consequences are not.
              </Callout>
            </SimpleOnly>
            <TechnicalOnly>
              <Callout kind="info" title="Self-supervised">
                No labels needed — every position in every document is a free (input, target) pair. That's why
                GPT can train on web-scale text: the supervision is in the data itself.
              </Callout>
            </TechnicalOnly>
            <Callout kind="tip" title="Emergent abilities">
              At small scales GPT generates incoherent text. Past ~6B params it starts following instructions,
              doing arithmetic, and writing code. Scale + data is what unlocks these abilities.
            </Callout>
          </div>
        </div>
        <div className="mt-4">
          <QuizCard id="gpt:intro" questions={GPT_QUIZZES.intro} />
        </div>
      </Section>

      {/* Causal mask */}
      <Section
        id="causal"
        eyebrow="Architecture"
        title="Causal (masked) attention"
        subtitle="A triangular mask in the attention matrix forbids each token from seeing the future. This lets GPT train in parallel while behaving autoregressively."
      >
        <CausalMask />
        <div className="mt-4">
          <QuizCard id="gpt:causal" questions={GPT_QUIZZES.causal} />
        </div>
      </Section>

      {/* Live demo */}
      <Section
        id="live-demo"
        eyebrow="Live demo"
        title="Run GPT-2 in your browser"
        subtitle="A real 124M-parameter GPT-2 model loads in your browser via WebAssembly. Tweak temperature / top-k to see how sampling changes the output."
      >
        <GPTGenerator />
        <div className="grid md:grid-cols-2 gap-4 mt-4">
          <Callout kind="tip" title="Try this">
            Crank <span className="kbd">temperature</span> to 0.1 — output becomes repetitive and dry.
            Push it to 1.3 — wild, often incoherent. ~0.7–0.9 is the sweet spot for most creative tasks.
          </Callout>
          <Callout kind="info" title="GPT-2 vs. GPT-4">
            GPT-2 is 124M params, trained on ~8B tokens in 2019. GPT-4 is rumored to be ~1T params on multi-trillion
            tokens with RLHF. Same architecture family, completely different league.
          </Callout>
        </div>
      </Section>

      {/* Sampling */}
      <Section
        id="sampling"
        eyebrow="Decoding"
        title="Sampling strategies"
        subtitle="Given a probability distribution over the vocabulary at each step, how do you pick the next token?"
      >
        <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-4">
          {[
            ["Greedy", "Always pick argmax. Deterministic, often dull or stuck in loops."],
            ["Temperature sampling", "Divide logits by T before softmax. T < 1 sharpens, T > 1 flattens."],
            ["Top-k", "Keep only the k most probable tokens, renormalize, sample from those."],
            ["Top-p (nucleus)", "Keep the smallest set whose cumulative probability ≥ p. Adapts to entropy."],
            ["Beam search", "Explore multiple candidate sequences in parallel. Popular in translation, less so in chat."],
            ["Speculative decoding", "Use a tiny model to draft tokens, then verify with the big model. ~2–3× faster."],
          ].map(([t, d]) => (
            <div className="card" key={t}>
              <div className="font-medium mb-1">{t}</div>
              <div className="text-sm text-muted">{d}</div>
            </div>
          ))}
        </div>
        <div className="mt-4">
          <QuizCard id="gpt:sampling" questions={GPT_QUIZZES.sampling} />
        </div>
      </Section>

      {/* Scaling */}
      <Section
        id="scaling"
        eyebrow="The arms race"
        title="Scaling laws & Chinchilla"
        subtitle="Bigger models help, but not if you starve them of data. The Chinchilla paper rewrote the rules."
      >
        <div className="grid md:grid-cols-3 gap-4">
          <Spec name="GPT-2 (2019)" params="1.5B" data="40B" compute="~A100 · 1 week" />
          <Spec name="GPT-3 (2020)" params="175B" data="300B" compute="~3640 petaflop-days" />
          <Spec name="Chinchilla (2022)" params="70B" data="1.4T" compute="same as Gopher, better model" />
        </div>
        <div className="grid md:grid-cols-2 gap-4 mt-4">
          <Callout kind="info" title="The Chinchilla rule of thumb">
            For a fixed compute budget, train a model with roughly <strong>20 tokens per parameter</strong>. GPT-3
            violated this (~2 tokens/param) and was undertrained; Chinchilla dropped to 70B params, 20× tokens, and
            won.
          </Callout>
          <Callout kind="tip" title="Why does the KV cache matter?">
            Without caching, generating token t costs O(t²). With a KV cache, it's O(t). This is why inference
            memory grows linearly with sequence length, and why long-context serving is hard.
          </Callout>
        </div>
        <div className="mt-4">
          <QuizCard id="gpt:scaling" questions={GPT_QUIZZES.scaling} />
        </div>
      </Section>

      {/* Sandbox */}
      <Section id="sandbox" eyebrow="Tweak it" title="GPT scaling sandbox">
        <GenericSandbox<GPTHyperparams>
          hp={hp}
          setHp={setHp}
          presets={[
            { label: "GPT-2 small", value: GPT_PRESET_SMALL },
            { label: "GPT-2 medium", value: GPT_PRESET_MEDIUM },
            { label: "GPT-2 XL", value: GPT_PRESET_XL },
          ]}
          knobs={[
            { key: "layers", label: "Layers L", min: 2, max: 96 },
            { key: "hidden", label: "Hidden d", min: 128, max: 8192, step: 128 },
            { key: "heads", label: "Heads h", min: 1, max: 64 },
            { key: "ffnMult", label: "FFN multiplier", min: 2, max: 8 },
            { key: "vocab", label: "Vocab", min: 5000, max: 200000, step: 1000 },
            { key: "ctx", label: "Context length", min: 64, max: 8192, step: 64 },
            { key: "trainTokens", label: "Train tokens (B)", min: 0.1, max: 2000, step: 1 },
            { key: "dropout", label: "Dropout", min: 0, max: 0.4, step: 0.05 },
          ]}
          stats={[
            { label: "Parameters", value: fmtBig(gptParamCount(hp)) },
            { label: "FLOPs / train-token", value: fmtBig(gptFlopsPerToken(hp)) },
            { label: "A100 days (train)", value: gptComputeDays(hp).toFixed(1), sub: "1 GPU, 312 TFLOPS" },
            { label: "Chinchilla-optimal data", value: `${(gptChinchillaOptimalTokens(hp) / 1e9).toFixed(0)}B tok` },
          ]}
          warnings={gptValidate(hp)}
          qualityScore={gptQualityScore(hp)}
        />
      </Section>

      <Section id="final" eyebrow="Test yourself" title="GPT final test">
        <QuizCard id="gpt:final" questions={GPT_FINAL} />
      </Section>

      <Section id="glossary" eyebrow="Reference" title="Glossary">
        <div className="card">
          <div className="grid md:grid-cols-2 gap-x-6 gap-y-3 text-sm">
            {[
              ["Autoregressive", "Predict element t from elements <t. Sequentially generate."],
              ["Causal mask", "Lower-triangular matrix that zeroes out future attention."],
              ["KV cache", "Stored keys/values for past tokens, so attention is O(n) per new token at inference."],
              ["Temperature", "Logit scaling factor controlling sampling entropy."],
              ["Top-k / Top-p", "Truncation schemes restricting the sampling candidate set."],
              ["RoPE", "Rotary positional embedding, rotates Q/K by position-dependent angles."],
              ["Chinchilla scaling", "~20 tokens per parameter is compute-optimal."],
              ["RLHF", "Reinforcement learning from human feedback — covered in its own lesson."],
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

function Spec({ name, params, data, compute }: { name: string; params: string; data: string; compute: string }) {
  return (
    <div className="card">
      <div className="text-sm font-medium mb-2">{name}</div>
      <div className="text-xs text-muted grid grid-cols-2 gap-y-1">
        <div>Params</div><div className="font-mono text-ink text-right">{params}</div>
        <div>Train tokens</div><div className="font-mono text-ink text-right">{data}</div>
        <div>Compute</div><div className="font-mono text-ink text-right text-[10px]">{compute}</div>
      </div>
    </div>
  );
}
