"use client";
import { useState } from "react";
import { TopicHeader } from "@/components/learn/TopicHeader";
import { Section, Callout, Analogy } from "@/components/learn/Section";
import { SimpleOnly, TechnicalOnly } from "@/components/learn/DepthToggle";
import { Eq } from "@/components/learn/Math";
import { QuizCard } from "@/components/learn/QuizCard";
import { GenericSandbox, fmtBig } from "@/components/learn/GenericSandbox";
import { LSTMCell } from "@/components/viz/LSTMCell";
import { motion } from "framer-motion";
import { ArrowRight, DoorOpen, Brain } from "lucide-react";
import {
  LSTM_PRESET_BASE, LSTM_PRESET_BIG, LSTM_PRESET_TINY,
  lstmParamCount, lstmRelativeSpeed, lstmQualityScore, lstmValidate,
  LSTM_QUIZZES, LSTM_FINAL,
  type LSTMHyperparams,
} from "@/lib/lstm-data";

export default function Page() {
  const [hp, setHp] = useState<LSTMHyperparams>(LSTM_PRESET_BASE);
  return (
    <div className="space-y-24">
      <TopicHeader slug="lstm" />

      <section id="intro" className="grid-bg rounded-3xl border border-white/5 p-6 md:p-12">
        <div className="max-w-3xl">
          <div className="chip mb-4">Sequence models · 1997</div>
          <motion.h1 initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5 }}
            className="text-4xl md:text-6xl font-semibold tracking-tight leading-[1.05]">
            LSTM:
            <br />
            <span className="bg-gradient-to-r from-accent to-accent2 bg-clip-text text-transparent">
              memory with gates.
            </span>
          </motion.h1>
          <p className="text-muted mt-5 text-lg leading-relaxed">
            The Long Short-Term Memory cell adds a separate cell state and three little gates that decide what
            to remember, what to forget, and what to output. It's the trick that made RNNs actually learn
            long-range structure — and ruled NLP for nearly two decades before Transformers.
          </p>
          <div className="mt-6 flex flex-wrap gap-3">
            <a href="#cell" className="btn-primary">Open the cell <ArrowRight className="h-4 w-4" /></a>
            <a href="#sandbox" className="btn"><DoorOpen className="h-4 w-4" /> Sandbox</a>
            <a href="#final" className="btn"><Brain className="h-4 w-4" /> Final test</a>
          </div>
        </div>
        <div className="mt-8">
          <Analogy>
            Think of an LSTM as a tiny <strong>conveyor belt with three knobs</strong>. The forget knob can wipe
            something off the belt. The input knob can drop new things on. The output knob decides what shows
            outside the cell.
          </Analogy>
        </div>
      </section>

      {/* The cell */}
      <Section
        id="cell"
        eyebrow="The cell"
        title="Three gates and one highway"
        subtitle="The forget, input, and output gates are sigmoids in [0,1]. The candidate g is a tanh in [−1,1]. They combine to update the cell state."
        subtitleTechnical="At each timestep: i,f,o = σ(W·[x_t, h_{t-1}] + b); g = tanh(W_g·[x_t, h_{t-1}] + b_g); c_t = f⊙c_{t-1} + i⊙g; h_t = o⊙tanh(c_t)."
      >
        <div className="card">
          <div className="grid md:grid-cols-2 gap-6">
            <div>
              <Eq block tex={String.raw`i_t = \sigma(W_i [x_t, h_{t-1}] + b_i)`} />
              <Eq block tex={String.raw`f_t = \sigma(W_f [x_t, h_{t-1}] + b_f)`} />
              <Eq block tex={String.raw`o_t = \sigma(W_o [x_t, h_{t-1}] + b_o)`} />
              <Eq block tex={String.raw`g_t = \tanh(W_g [x_t, h_{t-1}] + b_g)`} />
            </div>
            <div>
              <Eq block tex={String.raw`c_t = f_t \odot c_{t-1} + i_t \odot g_t`} />
              <Eq block tex={String.raw`h_t = o_t \odot \tanh(c_t)`} />
              <div className="text-sm text-muted mt-2">
                The cell state c_t flows through the whole sequence with mostly element-wise operations. That's
                why gradients survive the trip — they don't get repeatedly multiplied by a recurrent weight matrix.
              </div>
            </div>
          </div>
        </div>

        <div className="mt-4">
          <LSTMCell />
        </div>

        <div className="grid md:grid-cols-3 gap-4 mt-4">
          <Callout kind="tip" title="Try this">
            Set <span className="kbd">f</span> = 1 and <span className="kbd">i</span> = 0. The cell state passes
            through unchanged — that's the long-range memory in action.
          </Callout>
          <Callout kind="info" title="b_f initialization">
            Initialize the <em>forget gate bias</em> to ~1 so the network starts in "remember" mode. Empirically a
            big win.
          </Callout>
          <Callout kind="warn" title="Gates aren't binary">
            They live in [0,1] and the network learns smooth, partial keep/forget decisions per dimension.
          </Callout>
        </div>

        <div className="mt-4">
          <QuizCard id="lstm:cell" questions={LSTM_QUIZZES.cell} />
        </div>
      </Section>

      {/* vs RNN */}
      <Section
        id="compare"
        eyebrow="vs vanilla RNN"
        title="Why LSTM remembers and RNN forgets"
        subtitle="Vanilla RNNs multiply by W_hh at every step, which is the source of vanishing gradients. LSTM's cell-state update is mostly additive — the gradient highway."
      >
        <div className="grid md:grid-cols-2 gap-4">
          <div className="card">
            <div className="text-sm font-medium mb-2">RNN gradient chain</div>
            <Eq block tex={String.raw`\frac{\partial h_t}{\partial h_{t-1}} = W_{hh}^\top \mathrm{diag}(\tanh'(s_t))`} />
            <div className="text-sm text-muted mt-2">A multiplicative chain of these → vanishing or exploding.</div>
          </div>
          <div className="card">
            <div className="text-sm font-medium mb-2">LSTM gradient highway</div>
            <Eq block tex={String.raw`\frac{\partial c_t}{\partial c_{t-1}} \;\approx\; f_t`} />
            <div className="text-sm text-muted mt-2">
              When forget gates stay near 1, gradients flow back nearly unchanged. The cell state is the highway
              backprop drives on.
            </div>
          </div>
        </div>

        <div className="mt-4">
          <QuizCard id="lstm:compare" questions={LSTM_QUIZZES.compare} />
        </div>
      </Section>

      {/* GRU */}
      <Section
        id="gru"
        eyebrow="The lighter sibling"
        title="GRU: one less gate"
        subtitle="The Gated Recurrent Unit (Cho et al., 2014) collapses input + forget into a single update gate, drops the explicit cell state, and often matches LSTM with fewer params."
        subtitleTechnical="z_t = σ(W_z[x_t, h_{t-1}]); r_t = σ(W_r[x_t, h_{t-1}]); ĥ_t = tanh(W·[x_t, r_t⊙h_{t-1}]); h_t = (1−z_t)⊙h_{t-1} + z_t⊙ĥ_t."
      >
        <div className="grid md:grid-cols-2 gap-4">
          <div className="card">
            <Eq block tex={String.raw`z_t = \sigma(W_z [x_t, h_{t-1}])`} />
            <Eq block tex={String.raw`r_t = \sigma(W_r [x_t, h_{t-1}])`} />
            <Eq block tex={String.raw`\tilde h_t = \tanh(W [x_t,\, r_t \odot h_{t-1}])`} />
            <Eq block tex={String.raw`h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde h_t`} />
          </div>
          <div className="space-y-3">
            <SimpleOnly>
              <Callout kind="info" title="Plain English">
                One gate decides "how much do I update?" Another decides "how much of the past should I let
                through when computing the candidate?" Smaller, faster, often just as good.
              </Callout>
            </SimpleOnly>
            <TechnicalOnly>
              <Callout kind="info" title="Param count vs LSTM">
                GRU has 3 gate-projections vs LSTM's 4. Same hidden size → ~75% the parameters and FLOPs.
              </Callout>
            </TechnicalOnly>
            <Callout kind="tip" title="Which to pick?">
              Start with LSTM if your data is large and dependencies long; start with GRU if you're parameter-
              budget-constrained or doing quick prototypes.
            </Callout>
          </div>
        </div>
      </Section>

      {/* Sandbox */}
      <Section
        id="sandbox"
        eyebrow="Tweak it"
        title="LSTM / GRU hyperparameter sandbox"
      >
        <GenericSandbox<LSTMHyperparams>
          hp={hp}
          setHp={setHp}
          presets={[
            { label: "Tiny", value: LSTM_PRESET_TINY },
            { label: "Base", value: LSTM_PRESET_BASE },
            { label: "Big", value: LSTM_PRESET_BIG },
          ]}
          knobs={[
            { key: "vocab", label: "Vocab", min: 1000, max: 50000, step: 500 },
            { key: "embed", label: "Embedding size", min: 16, max: 1024, step: 16 },
            { key: "hidden", label: "Hidden size H", min: 16, max: 2048, step: 16 },
            { key: "layers", label: "Layers L", min: 1, max: 8 },
            { key: "seqLen", label: "Seq length", min: 8, max: 1024, step: 4 },
            { key: "dropout", label: "Dropout", min: 0, max: 0.6, step: 0.05 },
            { key: "recurrentDropout", label: "Recurrent dropout", min: 0, max: 0.6, step: 0.05 },
            { key: "bidirectional", label: "Bidirectional", type: "boolean", min: 0, max: 1 },
            {
              key: "variant", label: "Variant", type: "select", min: 0, max: 0,
              options: [
                { value: "lstm", label: "LSTM (4 gates)" },
                { value: "gru", label: "GRU (3 gates)" },
                { value: "peephole", label: "Peephole LSTM" },
              ],
            },
          ]}
          stats={[
            { label: "Parameters", value: fmtBig(lstmParamCount(hp)) },
            { label: "Speed vs base", value: `${lstmRelativeSpeed(hp).toFixed(2)}×` },
            { label: "Quality", value: `${lstmQualityScore(hp)}/100`, sub: "heuristic" },
            { label: "Variant", value: hp.variant.toUpperCase() },
          ]}
          warnings={lstmValidate(hp)}
          qualityScore={lstmQualityScore(hp)}
        />
      </Section>

      {/* Quizzes */}
      <Section id="quizzes" eyebrow="Practice" title="Quick checks">
        <div className="grid md:grid-cols-2 gap-4">
          <div>
            <div className="text-sm text-muted mb-2">Intro</div>
            <QuizCard id="lstm:intro" questions={LSTM_QUIZZES.intro} />
          </div>
          <div>
            <div className="text-sm text-muted mb-2">Compare</div>
            <QuizCard id="lstm:compare2" questions={LSTM_QUIZZES.compare} />
          </div>
        </div>
      </Section>

      <Section id="final" eyebrow="Test yourself" title="LSTM / GRU final test">
        <QuizCard id="lstm:final" questions={LSTM_FINAL} />
      </Section>

      <Section id="glossary" eyebrow="Reference" title="Glossary">
        <div className="card">
          <div className="grid md:grid-cols-2 gap-x-6 gap-y-3 text-sm">
            {[
              ["Cell state c_t", "Long-term memory vector with mostly additive updates."],
              ["Hidden state h_t", "Short-term, exposed output of the cell."],
              ["Forget gate f", "σ(...) controlling how much c_{t-1} survives."],
              ["Input gate i", "σ(...) controlling how much candidate g enters c_t."],
              ["Output gate o", "σ(...) controlling how much of tanh(c_t) is exposed as h_t."],
              ["Candidate g", "tanh(...) proposing what to add to the cell state."],
              ["Peephole connections", "Let gates also look directly at c_{t-1}."],
              ["GRU", "Gated Recurrent Unit: merged update gate, no separate cell state."],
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
