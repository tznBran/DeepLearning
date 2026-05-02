"use client";
import { Section, Analogy, Callout } from "@/components/learn/Section";
import { SimpleOnly, TechnicalOnly } from "@/components/learn/DepthToggle";
import { motion } from "framer-motion";

export function Problem() {
  return (
    <Section
      id="problem"
      eyebrow="The problem"
      title="Why we needed something new"
      subtitle="Before Transformers, state-of-the-art sequence models were RNNs (LSTM, GRU). They worked, but they had a stubborn ceiling."
      subtitleTechnical="RNNs compute h_t = f(h_{t-1}, x_t), a recurrence that forces O(n) sequential steps per layer and an O(n) maximum path length between any two tokens. This kills GPU parallelism and makes long-range credit assignment hard."
    >
      <div className="grid md:grid-cols-2 gap-4">
        <div className="card">
          <div className="font-medium mb-2">RNN: process one word at a time</div>
          <div className="flex gap-1 overflow-x-auto py-2">
            {"The cat sat on the mat".split(" ").map((w, i) => (
              <motion.div
                key={i}
                initial={{ opacity: 0, x: -10 }}
                whileInView={{ opacity: 1, x: 0 }}
                transition={{ delay: i * 0.12 }}
                viewport={{ once: true }}
                className="px-3 py-2 rounded-lg border border-white/10 bg-panel2"
              >
                <div className="text-xs text-muted">t={i}</div>
                <div className="font-mono">{w}</div>
              </motion.div>
            ))}
          </div>
          <div className="text-sm text-muted mt-3">
            Each step waits for the previous hidden state. Long sentences mean long chains; distant words are
            hard to connect, and training can't parallelize across time.
          </div>
        </div>

        <div className="card">
          <div className="font-medium mb-2">Transformer: process everything at once</div>
          <div className="grid grid-cols-6 gap-1 py-2">
            {"The cat sat on the mat".split(" ").map((w, i) => (
              <motion.div
                key={i}
                initial={{ opacity: 0, y: 6 }}
                whileInView={{ opacity: 1, y: 0 }}
                transition={{ delay: 0.1 }}
                viewport={{ once: true }}
                className="px-2 py-2 rounded-lg border border-accent/30 bg-accent/10 text-center"
              >
                <div className="text-[10px] text-muted">parallel</div>
                <div className="font-mono">{w}</div>
              </motion.div>
            ))}
          </div>
          <div className="text-sm text-muted mt-3">
            Every token looks at every other token in a single attention operation. No step-by-step unroll —
            a GPU can chew through an entire sentence in parallel.
          </div>
        </div>
      </div>

      <div className="grid md:grid-cols-2 gap-4 mt-4">
        <SimpleOnly>
          <Analogy>
            Imagine <strong>reading a book word-by-word with your eyes closed between pages</strong> (RNN) versus
            laying the whole page flat and <strong>scanning with a highlighter</strong> (Transformer). The second
            is faster and lets you compare any two words at once.
          </Analogy>
        </SimpleOnly>
        <SimpleOnly>
          <Callout kind="info" title="Why this mattered">
            Training time dropped from weeks to days, and models could get much bigger. That scaling is what gave
            us BERT, GPT, and everything that followed.
          </Callout>
        </SimpleOnly>
        <TechnicalOnly>
          <Callout kind="info" title="The complexity win">
            Per-layer complexity: RNN <span className="font-mono">O(n·d²)</span> vs self-attention{" "}
            <span className="font-mono">O(n²·d)</span>. For <span className="font-mono">n &lt; d</span> (most NMT
            sequences), self-attention is actually <em>cheaper</em>. The real win, though, is{" "}
            <span className="font-mono">O(1)</span> sequential operations and path length.
          </Callout>
        </TechnicalOnly>
        <TechnicalOnly>
          <Callout kind="warn" title="Vanishing gradients, revisited">
            RNN backprop through n steps multiplies n Jacobians together. LSTM/GRU help, but not enough.
            Self-attention gives every pair of tokens a gradient path of length 1 through the network — dramatically
            easier optimization for long-range dependencies.
          </Callout>
        </TechnicalOnly>
      </div>
    </Section>
  );
}
