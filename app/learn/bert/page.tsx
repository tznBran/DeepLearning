"use client";
import { useState } from "react";
import { TopicHeader } from "@/components/learn/TopicHeader";
import { Section, Callout, Analogy } from "@/components/learn/Section";
import { SimpleOnly, TechnicalOnly } from "@/components/learn/DepthToggle";
import { Eq } from "@/components/learn/Math";
import { QuizCard } from "@/components/learn/QuizCard";
import { GenericSandbox, fmtBig } from "@/components/learn/GenericSandbox";
import { BERTMLMDemo } from "@/components/viz/BERTMLMDemo";
import { motion } from "framer-motion";
import { ArrowRight, BookOpen, Brain } from "lucide-react";
import {
  BERT_PRESET_BASE, BERT_PRESET_LARGE, BERT_PRESET_TINY,
  bertParamCount, bertFLOPs, bertQualityScore, bertValidate,
  BERT_QUIZZES, BERT_FINAL,
  type BERTHyperparams,
} from "@/lib/bert-data";

export default function Page() {
  const [hp, setHp] = useState<BERTHyperparams>(BERT_PRESET_BASE);
  return (
    <div className="space-y-24">
      <TopicHeader slug="bert" />

      <section id="intro" className="grid-bg rounded-3xl border border-white/5 p-6 md:p-12">
        <div className="max-w-3xl">
          <div className="chip mb-4">Transformers · 2018 · Devlin et al.</div>
          <motion.h1 initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5 }}
            className="text-4xl md:text-6xl font-semibold tracking-tight leading-[1.05]">
            BERT:
            <br />
            <span className="bg-gradient-to-r from-accent to-accent2 bg-clip-text text-transparent">
              read both ways, learn the language.
            </span>
          </motion.h1>
          <p className="text-muted mt-5 text-lg leading-relaxed">
            BERT is a Transformer encoder, pre-trained on a giant text corpus by hiding random words and asking
            the model to fill them in. After pre-training, the same encoder is fine-tuned on dozens of downstream
            tasks: sentiment, NER, QA, classification — and it dominates them all.
          </p>
          <div className="mt-6 flex flex-wrap gap-3">
            <a href="#mlm-demo" className="btn-primary">Try the MLM demo <ArrowRight className="h-4 w-4" /></a>
            <a href="#sandbox" className="btn"><BookOpen className="h-4 w-4" /> Sandbox</a>
            <a href="#final" className="btn"><Brain className="h-4 w-4" /> Final test</a>
          </div>
        </div>
        <div className="mt-8">
          <Analogy>
            Imagine reading a book with random words covered up by sticky notes — and your job is to guess each
            covered word from the surrounding sentence. Do that 3.3 billion times and you'll know a lot about
            language. That's the entirety of BERT's training in one analogy.
          </Analogy>
        </div>
      </section>

      {/* Pre-train */}
      <Section
        id="pretrain"
        eyebrow="Pre-training"
        title="Two self-supervised objectives"
        subtitle="BERT is trained on Wikipedia + BookCorpus with no labels. Two clever objectives let it learn from raw text."
        subtitleTechnical="Two objectives: Masked Language Modeling (predict 15% randomly-replaced tokens given bidirectional context) and Next Sentence Prediction (binary classification on the [CLS] hidden state of paired segments)."
      >
        <div className="grid md:grid-cols-2 gap-4">
          <div className="card">
            <div className="font-medium mb-2">Masked Language Modeling (MLM)</div>
            <div className="text-sm text-muted leading-relaxed">
              Randomly select 15% of tokens. Of those: replace 80% with <span className="font-mono">[MASK]</span>,
              10% with a random token, leave 10% unchanged. Train the encoder to reconstruct the original tokens
              from the surrounding context.
            </div>
            <Eq block tex={String.raw`\mathcal{L}_{\text{MLM}} = -\sum_{i \in \mathcal{M}} \log P(x_i \mid x_{\setminus \mathcal{M}})`} />
          </div>
          <div className="card">
            <div className="font-medium mb-2">Next Sentence Prediction (NSP)</div>
            <div className="text-sm text-muted leading-relaxed">
              Concatenate two segments A and B with a <span className="font-mono">[SEP]</span> separator and a
              <span className="font-mono"> [CLS]</span> at the front. 50% of the time B actually follows A; 50% it's
              random. A binary classifier on the [CLS] hidden state predicts which.
            </div>
            <SimpleOnly>
              <Callout kind="info" title="Did NSP matter?">
                Later work (RoBERTa) showed NSP isn't critical. MLM alone, with more data and longer training, is enough.
              </Callout>
            </SimpleOnly>
            <TechnicalOnly>
              <Callout kind="info" title="Token type embeddings">
                In addition to token + position embeddings, BERT adds a <em>segment</em> embedding (E_A vs E_B) so
                the model can tell which sentence each token belongs to.
              </Callout>
            </TechnicalOnly>
          </div>
        </div>
        <div className="mt-4">
          <QuizCard id="bert:pretrain" questions={BERT_QUIZZES.pretrain} />
        </div>
      </Section>

      {/* MLM live demo */}
      <Section
        id="mlm-demo"
        eyebrow="Live demo"
        title="Run BERT in your browser"
        subtitle="Type a sentence with [MASK]. A real BERT-base model (110M parameters) will predict the top 5 candidates — running entirely on your device via WebAssembly."
        subtitleTechnical="Powered by transformers.js + ONNX Runtime Web. The model is fetched from the Hugging Face CDN (≈110 MB) and cached in browser storage."
      >
        <BERTMLMDemo />
      </Section>

      {/* Architecture */}
      <Section
        id="architecture"
        eyebrow="Architecture"
        title="A stack of Transformer encoders"
        subtitle="BERT-base = 12 encoder layers, hidden size 768, 12 attention heads. BERT-large doubles depth and bumps width."
      >
        <div className="grid md:grid-cols-3 gap-4">
          <Spec name="BERT-base" L={12} H={768} A={12} P="110M" />
          <Spec name="BERT-large" L={24} H={1024} A={16} P="340M" />
          <Spec name="BERT-tiny" L={4} H={256} A={4} P="14M" />
        </div>
        <div className="grid md:grid-cols-2 gap-4 mt-4">
          <Callout kind="info" title="Encoder-only ≠ generator">
            BERT can't generate text token-by-token in the GPT sense. It has bidirectional attention (no causal
            mask), so it can't be auto-regressive without modification. But for understanding tasks, that's a feature.
          </Callout>
          <Callout kind="tip" title="Where the parameters live">
            Roughly 1/3 in embeddings (vocab × hidden), 1/3 in attention W_Q W_K W_V W_O across layers, 1/3 in
            FFN matrices.
          </Callout>
        </div>
      </Section>

      {/* Fine-tune */}
      <Section
        id="finetune"
        eyebrow="Fine-tuning"
        title="One pre-trained model, many downstream tasks"
        subtitle="Pre-train once on huge unlabeled data; fine-tune cheaply on small labeled data for any task."
      >
        <div className="grid md:grid-cols-2 gap-4">
          <div className="card">
            <div className="font-medium mb-2">Sentence classification</div>
            <div className="text-sm text-muted">
              Add a small linear layer on top of the <span className="font-mono">[CLS]</span> hidden state. Fine-tune
              the entire BERT + the head on your labeled dataset. SST-2, MNLI, QNLI all done this way.
            </div>
          </div>
          <div className="card">
            <div className="font-medium mb-2">Token classification (NER, POS)</div>
            <div className="text-sm text-muted">
              Add a per-token linear layer over each token's final hidden state. Predicts a label per word.
            </div>
          </div>
          <div className="card">
            <div className="font-medium mb-2">Question answering (SQuAD)</div>
            <div className="text-sm text-muted">
              Two output heads predict the <em>start</em> and <em>end</em> token positions of the answer span in
              the passage.
            </div>
          </div>
          <div className="card">
            <div className="font-medium mb-2">Sentence pairs (NLI, similarity)</div>
            <div className="text-sm text-muted">
              Pack both sentences into the input with [SEP]; classify on [CLS] — same recipe as pre-training NSP.
            </div>
          </div>
        </div>
        <div className="mt-4">
          <QuizCard id="bert:finetune" questions={BERT_QUIZZES.finetune} />
        </div>
      </Section>

      {/* Sandbox */}
      <Section id="sandbox" eyebrow="Tweak it" title="BERT scaling sandbox">
        <GenericSandbox<BERTHyperparams>
          hp={hp}
          setHp={setHp}
          presets={[
            { label: "Tiny", value: BERT_PRESET_TINY },
            { label: "Base", value: BERT_PRESET_BASE },
            { label: "Large", value: BERT_PRESET_LARGE },
          ]}
          knobs={[
            { key: "layers", label: "Layers L", min: 2, max: 48 },
            { key: "hidden", label: "Hidden d", min: 64, max: 4096, step: 64 },
            { key: "heads", label: "Heads h", min: 1, max: 64 },
            { key: "intermediate", label: "FFN dim", min: 128, max: 16384, step: 128 },
            { key: "vocab", label: "Vocab", min: 5000, max: 100000, step: 1000 },
            { key: "maxSeq", label: "Max seq len", min: 32, max: 4096, step: 32 },
            { key: "pretrainTokens", label: "Pre-train tokens (B)", min: 0.1, max: 100, step: 0.1 },
            { key: "dropout", label: "Dropout", min: 0, max: 0.4, step: 0.05 },
          ]}
          stats={[
            { label: "Parameters", value: fmtBig(bertParamCount(hp)) },
            { label: "FLOPs/token", value: fmtBig(bertFLOPs(hp)) },
            { label: "d_k", value: hp.heads ? `${Math.floor(hp.hidden / hp.heads)}` : "—" },
            { label: "Quality", value: `${bertQualityScore(hp)}/100`, sub: "heuristic" },
          ]}
          warnings={bertValidate(hp)}
          qualityScore={bertQualityScore(hp)}
        />
      </Section>

      <Section id="quizzes" eyebrow="Practice" title="Quick checks">
        <div className="grid md:grid-cols-2 gap-4">
          <div>
            <div className="text-sm text-muted mb-2">Intro</div>
            <QuizCard id="bert:intro" questions={BERT_QUIZZES.intro} />
          </div>
          <div>
            <div className="text-sm text-muted mb-2">Pre-train</div>
            <QuizCard id="bert:pretrain2" questions={BERT_QUIZZES.pretrain} />
          </div>
        </div>
      </Section>

      <Section id="final" eyebrow="Test yourself" title="BERT final test">
        <QuizCard id="bert:final" questions={BERT_FINAL} />
      </Section>

      <Section id="glossary" eyebrow="Reference" title="Glossary">
        <div className="card">
          <div className="grid md:grid-cols-2 gap-x-6 gap-y-3 text-sm">
            {[
              ["[CLS]", "Classification token prepended to every input. Its final hidden state is the input to task heads."],
              ["[SEP]", "Separator between two segments (also at the end of a single segment)."],
              ["[MASK]", "Replacement for hidden tokens during MLM."],
              ["WordPiece", "Subword tokenization scheme used by BERT (close cousin of BPE)."],
              ["MLM", "Masked Language Modeling: predict masked tokens from bidirectional context."],
              ["NSP", "Next Sentence Prediction: binary classification on segment pairs."],
              ["Token type embedding", "Segment id (A/B), added to token + positional embeddings."],
              ["Fine-tuning", "Continue training the whole model on a labeled downstream task with a small head."],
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

function Spec({ name, L, H, A, P }: { name: string; L: number; H: number; A: number; P: string }) {
  return (
    <div className="card">
      <div className="text-sm font-medium mb-2">{name}</div>
      <div className="text-xs text-muted grid grid-cols-2 gap-y-1">
        <div>Layers</div><div className="font-mono text-ink text-right">{L}</div>
        <div>Hidden</div><div className="font-mono text-ink text-right">{H}</div>
        <div>Heads</div><div className="font-mono text-ink text-right">{A}</div>
        <div>Params</div><div className="font-mono text-ink text-right">{P}</div>
      </div>
    </div>
  );
}
