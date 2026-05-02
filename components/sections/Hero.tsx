"use client";
import { motion } from "framer-motion";
import { ArrowRight, Zap, Brain, Gauge } from "lucide-react";
import { Analogy } from "@/components/learn/Section";

export function Hero() {
  return (
    <section id="intro" className="section-anchor grid-bg rounded-3xl border border-white/5 p-6 md:p-12">
      <div className="max-w-3xl">
        <div className="chip mb-4">Interactive guide · Based on "Attention Is All You Need" (2017)</div>
        <motion.h1
          initial={{ opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5 }}
          className="text-4xl md:text-6xl font-semibold tracking-tight leading-[1.05]"
        >
          The Transformer,
          <br />
          <span className="bg-gradient-to-r from-accent to-accent2 bg-clip-text text-transparent">
            explained in layers you can play with.
          </span>
        </motion.h1>
        <p className="text-muted mt-5 text-lg leading-relaxed">
          Transformers are the engine behind modern AI — translation, chatbots, code assistants, even image and audio
          models. This guide builds intuition from zero: editable matrices, interactive attention, a full
          hyperparameter sandbox, and quizzes at every step.
        </p>

        <div className="mt-6 flex flex-wrap gap-3">
          <a href="#architecture" className="btn-primary">
            Start the tour <ArrowRight className="h-4 w-4" />
          </a>
          <a href="#sandbox" className="btn">
            <Gauge className="h-4 w-4" /> Jump to sandbox
          </a>
          <a href="#final" className="btn">
            <Brain className="h-4 w-4" /> Take the final test
          </a>
        </div>
      </div>

      <div className="mt-10 grid md:grid-cols-3 gap-4">
        <Feature icon={<Zap className="h-4 w-4" />} title="Why it matters">
          It replaced recurrence with <span className="text-ink">pure attention</span>, making training massively
          parallel and unlocking today's large language models.
        </Feature>
        <Feature icon={<Brain className="h-4 w-4" />} title="What you'll learn">
          Embeddings, positional encoding, Q/K/V attention, multi-head, masking, residuals, training tricks, and how
          to tune the model.
        </Feature>
        <Feature icon={<Gauge className="h-4 w-4" />} title="How you'll learn">
          Click, drag, and change numbers. Live math, diagrams, mini-quizzes, a hyperparameter sandbox, and a
          scenario challenge.
        </Feature>
      </div>

      <div className="mt-8">
        <Analogy>
          Think of a sentence as a <strong>group chat</strong>: each word can peek at every other word's message and
          decide which ones matter most for its own meaning. The Transformer is a fast, parallel way to do that
          "peeking" — and to stack it many times so meaning gets richer.
        </Analogy>
      </div>
    </section>
  );
}

function Feature({ icon, title, children }: { icon: React.ReactNode; title: string; children: React.ReactNode }) {
  return (
    <div className="card">
      <div className="flex items-center gap-2 text-sm text-muted mb-2">
        <span className="inline-flex h-6 w-6 items-center justify-center rounded-md bg-accent/20 text-accent">
          {icon}
        </span>
        {title}
      </div>
      <div className="text-sm text-muted leading-relaxed">{children}</div>
    </div>
  );
}
