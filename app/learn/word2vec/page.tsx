"use client";
import { useState } from "react";
import { TopicHeader } from "@/components/learn/TopicHeader";
import { Section, Callout, Analogy } from "@/components/learn/Section";
import { SimpleOnly, TechnicalOnly } from "@/components/learn/DepthToggle";
import { Eq } from "@/components/learn/Math";
import { QuizCard } from "@/components/learn/QuizCard";
import { GenericSandbox, fmtBig } from "@/components/learn/GenericSandbox";
import { W2VAnalogy } from "@/components/viz/W2VAnalogy";
import { motion } from "framer-motion";
import { ArrowRight, Compass, Brain } from "lucide-react";
import {
  W2V_PRESET_GOOGLE, W2V_PRESET_FAST, W2V_PRESET_HUGE,
  w2vParams, w2vQualityScore, w2vValidate,
  W2V_QUIZZES, W2V_FINAL,
  type W2VHyperparams,
} from "@/lib/word2vec-data";

export default function Page() {
  const [hp, setHp] = useState<W2VHyperparams>(W2V_PRESET_GOOGLE);
  return (
    <div className="space-y-24">
      <TopicHeader slug="word2vec" />

      <section id="intro" className="grid-bg rounded-3xl border border-white/5 p-6 md:p-12">
        <div className="max-w-3xl">
          <div className="chip mb-4">Foundation · 2013 · Mikolov et al.</div>
          <motion.h1 initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5 }}
            className="text-4xl md:text-6xl font-semibold tracking-tight leading-[1.05]">
            Word2Vec:
            <br />
            <span className="bg-gradient-to-r from-accent to-accent2 bg-clip-text text-transparent">
              meaning is just geometry.
            </span>
          </motion.h1>
          <p className="text-muted mt-5 text-lg leading-relaxed">
            Pin every word to a point in 300-dimensional space. Train so words appearing in similar contexts end
            up close together. The result: <span className="font-mono text-accent">king − man + woman ≈ queen</span>.
            Embeddings became the universal substrate of modern NLP.
          </p>
          <div className="mt-6 flex flex-wrap gap-3">
            <a href="#analogy" className="btn-primary">Try analogy arithmetic <ArrowRight className="h-4 w-4" /></a>
            <a href="#sandbox" className="btn"><Compass className="h-4 w-4" /> Sandbox</a>
            <a href="#final" className="btn"><Brain className="h-4 w-4" /> Final test</a>
          </div>
        </div>
        <div className="mt-8">
          <Analogy>
            Imagine a giant library where every word is a star in the sky. Words that mean similar things cluster
            into constellations. The direction from "man" to "king" matches the direction from "woman" to "queen".
            Geometry — distances and directions — captures meaning.
          </Analogy>
        </div>
      </section>

      {/* Distributional */}
      <Section
        id="distributional"
        eyebrow="Step 1"
        title="The distributional hypothesis"
        subtitle="Words that occur in the same neighborhoods tend to mean similar things. Let the model learn meaning from co-occurrence alone."
        subtitleTechnical="Harris (1954). Operationalized by Word2Vec via local context-prediction objectives over running text."
      >
        <div className="grid md:grid-cols-2 gap-4">
          <div className="card">
            <div className="text-sm font-mono text-ink leading-relaxed">
              The cat <span className="text-accent">drank</span> some milk.<br/>
              The dog <span className="text-accent">drank</span> some water.<br/>
              The infant <span className="text-accent">drank</span> some juice.<br/>
              <span className="text-muted">// "drank" predicts a liquid object — and "cat", "dog", "infant" all act as drinkers.</span>
            </div>
          </div>
          <Callout kind="info" title="The shift">
            Pre-2013: words were either one-hot vectors (sparse, no similarity) or hand-crafted features.
            Word2Vec gave every word a dense vector learned purely from text — and similar words ended up close.
          </Callout>
        </div>
        <div className="mt-4">
          <QuizCard id="w2v:intro" questions={W2V_QUIZZES.intro} />
        </div>
      </Section>

      {/* Algorithms */}
      <Section
        id="algos"
        eyebrow="Step 2"
        title="Two flavors: skip-gram and CBOW"
      >
        <div className="grid md:grid-cols-2 gap-4">
          <div className="card">
            <div className="font-medium mb-2">Skip-gram</div>
            <div className="text-sm text-muted leading-relaxed">
              Given the <em>center</em> word, predict each <em>context</em> word in a window of ±w. Slow per
              update, but learns better representations for rare words.
            </div>
            <Eq block tex={String.raw`\max\; \frac{1}{T}\sum_{t=1}^{T} \sum_{-w \le j \le w,\, j \neq 0}\!\log p(w_{t+j}\,|\,w_t)`} />
          </div>
          <div className="card">
            <div className="font-medium mb-2">CBOW (Continuous Bag of Words)</div>
            <div className="text-sm text-muted leading-relaxed">
              Reverse: given the <em>context</em>, predict the <em>center</em> word. Faster per update because
              each context contributes once. Better for frequent words.
            </div>
            <Eq block tex={String.raw`\max\; \frac{1}{T}\sum_{t=1}^{T} \log p\!\left(w_t \,\Big|\, \tfrac{1}{2w}\!\!\!\!\sum_{-w\le j\le w, j\ne 0}\!\!\!\!w_{t+j}\right)`} />
          </div>
        </div>

        <div className="grid md:grid-cols-2 gap-4 mt-4">
          <Callout kind="info" title="Negative sampling">
            The full softmax over a million-word vocab is too expensive. Replace it with binary classification:
            distinguish the true (center, context) pair from k random "negative" pairs. ⇒ O(k) per update, not
            O(V).
          </Callout>
          <Callout kind="tip" title="Subsampling frequent words">
            Words like "the" appear too often. Drop each occurrence with probability proportional to its
            frequency. Improves training speed and rare-word quality.
          </Callout>
        </div>
        <div className="mt-4">
          <QuizCard id="w2v:algos" questions={W2V_QUIZZES.algos} />
        </div>
      </Section>

      {/* Analogy viz */}
      <Section
        id="analogy"
        eyebrow="Step 3"
        title="Analogies, live"
        subtitle="Subtract one word, add another, find the nearest neighbor. Try the classics."
      >
        <W2VAnalogy />
        <div className="grid md:grid-cols-3 gap-4 mt-4">
          <Callout kind="info" title="What's plotted">
            All of our toy vocabulary, projected to 2D using two interpretable axes (country↔capital +
            animal/size on x, gender + royalty on y). Real Word2Vec uses 300-d; structure here is a faithful
            cartoon of the real geometry.
          </Callout>
          <Callout kind="tip" title="Try this">
            <span className="font-mono">paris − france + italy</span> ≈ rome.
            <span className="font-mono">puppy − dog + cat</span> ≈ kitten.
            Watch the dashed cyan arrow (a−b direction) get translated to start at c.
          </Callout>
          <Callout kind="warn" title="Caveat">
            Linear analogies work cleanly for clean axes (gender, country, size). For fuzzier semantics, results
            are noisier — and embedding bias (gender, race) is a well-documented concern in real W2V.
          </Callout>
        </div>
        <div className="mt-4">
          <QuizCard id="w2v:arith" questions={W2V_QUIZZES.arith} />
        </div>
      </Section>

      {/* Family */}
      <Section
        id="family"
        eyebrow="The embedding family"
        title="Beyond Word2Vec"
      >
        <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-3">
          {[
            ["GloVe (2014)", "Factorize the global word-word co-occurrence matrix. Same flavor, different math."],
            ["fastText (2016)", "Learn embeddings of character n-grams; a word is the sum of its parts. Handles OOV and morphology."],
            ["ELMo (2018)", "Contextual: the vector of 'bank' depends on the surrounding sentence. Bi-LSTM language model."],
            ["BERT (2018)", "Transformer-based contextual embeddings. Different vector per occurrence."],
            ["Sentence-BERT (2019)", "Fine-tune BERT to produce useful sentence-level vectors for retrieval."],
            ["OpenAI / Cohere / Voyage embeddings", "Modern foundation embeddings — often used for vector search and RAG."],
          ].map(([t, d]) => (
            <div key={t} className="card">
              <div className="font-medium mb-1">{t}</div>
              <div className="text-sm text-muted">{d}</div>
            </div>
          ))}
        </div>
      </Section>

      {/* Sandbox */}
      <Section id="sandbox" eyebrow="Tweak it" title="Word2Vec sandbox">
        <GenericSandbox<W2VHyperparams>
          hp={hp}
          setHp={setHp}
          presets={[
            { label: "Google News (2013)", value: W2V_PRESET_GOOGLE },
            { label: "Fast / small", value: W2V_PRESET_FAST },
            { label: "Big / modern", value: W2V_PRESET_HUGE },
          ]}
          knobs={[
            { key: "vocabSize", label: "Vocab size", min: 1000, max: 5_000_000, step: 1000 },
            { key: "embedDim", label: "Embedding dim", min: 16, max: 1024, step: 16 },
            { key: "windowSize", label: "Context window", min: 1, max: 20, step: 1 },
            { key: "negativeSamples", label: "Negative samples", min: 0, max: 30, step: 1 },
            { key: "subsample", label: "Subsample threshold", min: 0, max: 1e-2, step: 1e-6 },
            { key: "minCount", label: "Min word count", min: 1, max: 100, step: 1 },
            {
              key: "algorithm", label: "Algorithm", type: "select", min: 0, max: 0,
              options: [
                { value: "skipgram", label: "Skip-gram" },
                { value: "cbow", label: "CBOW" },
              ],
            },
          ]}
          stats={[
            { label: "Parameters (2 tables)", value: fmtBig(w2vParams(hp)) },
            { label: "Memory (fp32)", value: `${(w2vParams(hp) * 4 / 1024 ** 3).toFixed(2)} GB` },
            { label: "Window", value: `±${hp.windowSize}` },
            { label: "Quality", value: `${w2vQualityScore(hp)}/100`, sub: "heuristic" },
          ]}
          warnings={w2vValidate(hp)}
          qualityScore={w2vQualityScore(hp)}
        />
      </Section>

      <Section id="final" eyebrow="Test yourself" title="Word2Vec final test">
        <QuizCard id="w2v:final" questions={W2V_FINAL} />
      </Section>

      <Section id="glossary" eyebrow="Reference" title="Glossary">
        <div className="card">
          <div className="grid md:grid-cols-2 gap-x-6 gap-y-3 text-sm">
            {[
              ["Embedding", "A learned dense vector for a discrete object (word, item, user…)."],
              ["Distributional hypothesis", "Words in similar contexts have similar meanings."],
              ["Skip-gram", "Predict context from center word."],
              ["CBOW", "Predict center from average context."],
              ["Negative sampling", "Cheap approximation to softmax via binary classification on (positive, k negatives)."],
              ["Subsampling", "Randomly drop frequent tokens during training."],
              ["Cosine similarity", "cos(a, b) = a·b / (‖a‖·‖b‖). Standard similarity metric for embeddings."],
              ["Linear analogy", "a − b + c ≈ d when (b → a) and (c → d) lie along the same direction."],
              ["OOV", "Out-of-vocabulary. fastText's subword approach addresses this."],
              ["Static vs contextual", "W2V/GloVe: 1 vector per word. BERT/GPT: vector depends on context."],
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
