"use client";
import { useState } from "react";
import { TopicHeader } from "@/components/learn/TopicHeader";
import { Section, Callout, Analogy } from "@/components/learn/Section";
import { SimpleOnly, TechnicalOnly } from "@/components/learn/DepthToggle";
import { Eq } from "@/components/learn/Math";
import { QuizCard } from "@/components/learn/QuizCard";
import { GenericSandbox, fmtBig } from "@/components/learn/GenericSandbox";
import { GenericAssemble } from "@/components/learn/GenericAssemble";
import { RNNUnroll } from "@/components/viz/RNNUnroll";
import { motion } from "framer-motion";
import { ArrowRight, Repeat, Brain } from "lucide-react";
import {
  RNN_PRESET_BASE, RNN_PRESET_BIG, RNN_PRESET_TINY,
  rnnParamCount, rnnRelativeSpeed, rnnQualityScore, rnnValidate,
  RNN_QUIZZES, RNN_FINAL,
  type RNNHyperparams,
} from "@/lib/rnn-data";

export default function Page() {
  const [hp, setHp] = useState<RNNHyperparams>(RNN_PRESET_BASE);
  return (
    <div className="space-y-24">
      <TopicHeader slug="rnn" />

      {/* Hero */}
      <section id="intro" className="grid-bg rounded-3xl border border-white/5 p-6 md:p-12">
        <div className="max-w-3xl">
          <div className="chip mb-4">Sequence models · 1986</div>
          <motion.h1
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5 }}
            className="text-4xl md:text-6xl font-semibold tracking-tight leading-[1.05]"
          >
            Recurrent Neural Networks,
            <br />
            <span className="bg-gradient-to-r from-accent to-accent2 bg-clip-text text-transparent">
              one timestep at a time.
            </span>
          </motion.h1>
          <p className="text-muted mt-5 text-lg leading-relaxed">
            Before Transformers, RNNs were the way to model language, audio, and any other ordered data. They're
            simple, elegant, and they have one stubborn flaw — but understanding them is the gateway to LSTMs,
            GRUs, and attention itself.
          </p>
          <div className="mt-6 flex flex-wrap gap-3">
            <a href="#unroll" className="btn-primary">Watch the unroll <ArrowRight className="h-4 w-4" /></a>
            <a href="#sandbox" className="btn"><Repeat className="h-4 w-4" /> Sandbox</a>
            <a href="#final" className="btn"><Brain className="h-4 w-4" /> Final test</a>
          </div>
        </div>
        <div className="mt-8">
          <Analogy>
            Imagine reading a story and quietly updating <strong>one running summary</strong> in your head as each
            word goes by. That summary is the RNN's hidden state.
          </Analogy>
        </div>
      </section>

      {/* The recurrence */}
      <Section
        id="math"
        eyebrow="The core idea"
        title="One function, applied repeatedly"
        subtitle="An RNN reads a sequence one element at a time, updating a hidden state with a function that's the same at every step."
        subtitleTechnical="Given inputs x_1…x_T, the RNN computes h_t = f_θ(h_{t-1}, x_t) with shared parameters θ. The output at each step (or only the final) is g(h_t)."
      >
        <div className="grid md:grid-cols-2 gap-4">
          <div className="card">
            <div className="text-sm font-medium mb-2">The vanilla RNN cell</div>
            <Eq block tex={String.raw`h_t = \tanh(W_{xh}\, x_t + W_{hh}\, h_{t-1} + b_h)`} />
            <Eq block tex={String.raw`y_t = W_{hy}\, h_t + b_y`} />
            <div className="text-sm text-muted mt-2">
              W_xh maps each input into the hidden space. W_hh decides how the previous hidden state mixes with
              the new input. The same matrices are reused at every timestep.
            </div>
          </div>
          <div className="space-y-3">
            <SimpleOnly>
              <Callout kind="info" title="Why share parameters?">
                A 5-word sentence and a 50-word sentence use the <em>same</em> W_xh and W_hh. That's how the model
                generalizes to sequences of any length without exploding in parameter count.
              </Callout>
            </SimpleOnly>
            <TechnicalOnly>
              <Callout kind="info" title="Param count">
                A single RNN layer with input size D and hidden size H has{" "}
                <span className="font-mono">D·H + H·H + H</span> parameters total. Stacking L layers stacks
                independent recurrent blocks; bidirectional doubles them.
              </Callout>
            </TechnicalOnly>
            <Callout kind="tip" title="Three flavors of RNN task">
              <strong>Many-to-one</strong>: read a sentence, output a sentiment. <strong>Many-to-many (aligned)</strong>: tag each token. <strong>Many-to-many (encoder-decoder)</strong>: translate.
            </Callout>
          </div>
        </div>

        <div className="mt-4">
          <QuizCard id="rnn:math" questions={RNN_QUIZZES.math} />
        </div>
      </Section>

      {/* Live unroll */}
      <Section
        id="unroll"
        eyebrow="Live demo"
        title="Watch the hidden state evolve"
        subtitle="Type a sentence; the toy RNN reads it left-to-right and we plot the 6-dimensional hidden state at every step. Drag the W_hh scale and switch tanh/ReLU to see what happens."
        subtitleTechnical="Hidden size 6, embedding size 4, fixed pseudo-embeddings, default Wxh, and W_hh = scale·I + small off-diagonals. h_0 = 0. The bottom bar shows ‖h_t‖."
      >
        <div className="card">
          <RNNUnroll />
        </div>

        <div className="grid md:grid-cols-3 gap-4 mt-4">
          <Callout kind="tip" title="Try this 1">
            Set the scale to <strong>0.3</strong> and type a long sentence. Notice how later columns fade — the
            hidden state is forgetting the early input. That's the vanishing gradient problem in disguise.
          </Callout>
          <Callout kind="tip" title="Try this 2">
            Switch to <strong>ReLU</strong> and pump the scale up to <strong>1.3</strong>. Watch values blow up
            past ±1 — exploding activations.
          </Callout>
          <Callout kind="info" title="Why tanh?">
            tanh squashes outputs to (−1, 1), bounding activations. Combined with W_hh's spectral radius near 1,
            it keeps the recurrence in a healthy regime.
          </Callout>
        </div>
      </Section>

      {/* Vanishing gradients */}
      <Section
        id="vanishing"
        eyebrow="The flaw"
        title="Vanishing & exploding gradients"
        subtitle="When you backpropagate through a long sequence, gradients flow through W_hh once per timestep — and small (or large) eigenvalues compound."
        subtitleTechnical="∂L/∂h_0 = ∏_{t=1..T} (W_hh)^⊤ diag(tanh'(s_t)) · ∂L/∂h_T. If the spectral radius < 1, the product → 0 (vanishing). If > 1, it explodes."
      >
        <div className="grid md:grid-cols-2 gap-4">
          <div className="card">
            <div className="font-medium mb-2">The chain you didn't ask for</div>
            <Eq block tex={String.raw`\frac{\partial L}{\partial h_0} = \prod_{t=1}^{T} \frac{\partial h_t}{\partial h_{t-1}} \cdot \frac{\partial L}{\partial h_T}`} />
            <div className="text-sm text-muted mt-2">
              For T = 100 and a Jacobian with norm 0.9, the gradient at the start is ≈ 0.9¹⁰⁰ ≈ 2.6 × 10⁻⁵.
              Effectively zero. The model can't learn long-range dependencies.
            </div>
          </div>
          <div className="space-y-3">
            <Callout kind="warn" title="Common mitigations">
              <ul className="list-disc pl-5 text-sm space-y-1 mt-1">
                <li><strong>Gradient clipping</strong> (cap ‖g‖ at, say, 5). Easy and ubiquitous.</li>
                <li><strong>Better initialization</strong> (orthogonal/identity W_hh).</li>
                <li><strong>Truncated BPTT</strong> — only unroll, say, 35 steps for backprop.</li>
                <li><strong>Switch to LSTM/GRU</strong> — gates create an additive path that lets gradients flow.</li>
              </ul>
            </Callout>
            <Callout kind="info" title="The motivation for LSTM">
              LSTM (1997) introduced a separate cell state c_t with an additive update path, sidestepping the
              repeated multiplication. The next page is all about it.
            </Callout>
          </div>
        </div>
        <div className="mt-4">
          <QuizCard id="rnn:vanishing" questions={RNN_QUIZZES.vanishing} />
        </div>
      </Section>

      {/* Bidirectional */}
      <Section
        id="bidir"
        eyebrow="Variant"
        title="Bidirectional RNNs"
        subtitle="When you have the full sequence at inference time, run two RNNs — one left-to-right, one right-to-left — and concatenate."
      >
        <div className="grid md:grid-cols-2 gap-4">
          <div className="card">
            <div className="text-sm font-medium mb-3">Forward + backward concat</div>
            <div className="flex flex-col gap-2 text-xs font-mono">
              {["The", "cat", "sat", "on", "the", "mat"].map((w, i) => (
                <div key={i} className="grid grid-cols-[60px_1fr_1fr] items-center gap-2">
                  <div className="text-muted text-right pr-1">t={i}</div>
                  <div className="px-2 py-1 rounded bg-accent/15 text-accent">→ {w}</div>
                  <div className="px-2 py-1 rounded bg-accent2/15 text-accent2">← {w}</div>
                </div>
              ))}
            </div>
          </div>
          <Callout kind="info" title="When bidirectional makes sense">
            <ul className="list-disc pl-5 space-y-1 mt-1 text-sm">
              <li>Tagging: NER, POS, SRL — the whole sentence is available.</li>
              <li>Encoder of an encoder-decoder model — also fine.</li>
              <li><strong>Not</strong> for autoregressive generation — you don't have the future yet.</li>
            </ul>
          </Callout>
        </div>
      </Section>

      {/* Assemble */}
      <Section
        id="assemble"
        eyebrow="Hands-on"
        title="Assemble a many-to-many RNN classifier"
        subtitle="Drag each block into the right order for a sequence-tagging RNN."
      >
        <GenericAssemble
          blocks={[
            { id: "tokens", label: "Token ids", hint: "Integer ids from the vocab" },
            { id: "embed", label: "Embedding lookup", hint: "ids → dense vectors" },
            { id: "rnn", label: "RNN cell (per timestep)", hint: "h_t = tanh(W_xh x_t + W_hh h_{t-1})" },
            { id: "out", label: "Output projection W_hy", hint: "h_t → logits over labels" },
            { id: "softmax", label: "Softmax + cross-entropy", hint: "Per-timestep loss" },
            { id: "bptt", label: "Backprop through time", hint: "Optimizer step" },
          ]}
          zones={[
            {
              id: "main",
              title: "Forward pipeline",
              correct: ["tokens", "embed", "rnn", "out", "softmax", "bptt"],
            },
          ]}
        />
      </Section>

      {/* Sandbox */}
      <Section
        id="sandbox"
        eyebrow="Tweak it"
        title="RNN hyperparameter sandbox"
        subtitle="Move sliders, see parameter count, training-speed estimate, and a quality heuristic update live."
      >
        <GenericSandbox<RNNHyperparams>
          hp={hp}
          setHp={setHp}
          presets={[
            { label: "Tiny", value: RNN_PRESET_TINY },
            { label: "Base", value: RNN_PRESET_BASE },
            { label: "Big", value: RNN_PRESET_BIG },
          ]}
          knobs={[
            { key: "vocab", label: "Vocab", min: 1000, max: 50000, step: 500 },
            { key: "embed", label: "Embedding size", min: 16, max: 1024, step: 16 },
            { key: "hidden", label: "Hidden size H", min: 16, max: 1024, step: 16 },
            { key: "layers", label: "Layers L", min: 1, max: 6 },
            { key: "seqLen", label: "Seq length", min: 8, max: 512, step: 4 },
            { key: "dropout", label: "Dropout", min: 0, max: 0.6, step: 0.05 },
            { key: "bidirectional", label: "Bidirectional", type: "boolean", min: 0, max: 1 },
            {
              key: "cellType", label: "Activation", type: "select", min: 0, max: 0,
              options: [
                { value: "tanh", label: "tanh (default)" },
                { value: "relu", label: "ReLU" },
                { value: "vanilla", label: "vanilla (no activation)" },
              ],
            },
          ]}
          stats={[
            { label: "Parameters", value: fmtBig(rnnParamCount(hp)) },
            { label: "Speed vs base", value: `${rnnRelativeSpeed(hp).toFixed(2)}×` },
            { label: "Unroll depth", value: `${hp.seqLen}`, sub: "BPTT steps" },
            { label: "Quality", value: `${rnnQualityScore(hp)}/100`, sub: "heuristic" },
          ]}
          warnings={rnnValidate(hp)}
          qualityScore={rnnQualityScore(hp)}
        />
        <div className="grid md:grid-cols-3 gap-4 mt-4">
          <Callout kind="info" title="Hidden size">Biggest lever for capacity. Doubles linearly = 4× compute (W_hh is H×H).</Callout>
          <Callout kind="tip" title="Dropout">Apply between layers, not on the recurrent connection. Variational dropout uses the same mask across timesteps.</Callout>
          <Callout kind="warn" title="Long sequences">Past ~100–200 timesteps, vanilla RNNs hit a wall regardless of width. Use LSTM or attention.</Callout>
        </div>
      </Section>

      {/* Quizzes + Final */}
      <Section id="quizzes" eyebrow="Practice" title="Quick checks" subtitle="One quiz per concept area.">
        <div className="grid md:grid-cols-2 gap-4">
          <div>
            <div className="text-sm text-muted mb-2">Intro</div>
            <QuizCard id="rnn:intro" questions={RNN_QUIZZES.intro} />
          </div>
          <div>
            <div className="text-sm text-muted mb-2">Math</div>
            <QuizCard id="rnn:math2" questions={RNN_QUIZZES.math} />
          </div>
        </div>
      </Section>

      <Section id="final" eyebrow="Test yourself" title="RNN final test" subtitle="6 questions covering everything above.">
        <QuizCard id="rnn:final" questions={RNN_FINAL} />
      </Section>

      {/* Glossary */}
      <Section id="glossary" eyebrow="Reference" title="Glossary">
        <div className="card">
          <div className="grid md:grid-cols-2 gap-x-6 gap-y-3 text-sm">
            {[
              ["Hidden state h_t", "The recurrent memory vector updated at each step."],
              ["W_xh / W_hh / W_hy", "Input-to-hidden, hidden-to-hidden, hidden-to-output matrices."],
              ["BPTT", "Backpropagation through time: unroll the RNN and apply standard backprop."],
              ["Truncated BPTT", "Only unroll k steps for backprop, keep the hidden state continuous between chunks."],
              ["Spectral radius", "Largest absolute eigenvalue of W_hh. Controls vanishing/exploding."],
              ["Bidirectional", "Run a second RNN backwards, concatenate hidden states."],
              ["Teacher forcing", "Feeding ground-truth previous tokens during training instead of model predictions."],
              ["Gradient clipping", "Rescale gradients if their norm exceeds a threshold."],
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
