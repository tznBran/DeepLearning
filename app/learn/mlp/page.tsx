"use client";
import { useState } from "react";
import { TopicHeader } from "@/components/learn/TopicHeader";
import { Section, Callout, Analogy } from "@/components/learn/Section";
import { SimpleOnly, TechnicalOnly } from "@/components/learn/DepthToggle";
import { Eq } from "@/components/learn/Math";
import { QuizCard } from "@/components/learn/QuizCard";
import { GenericSandbox, fmtBig } from "@/components/learn/GenericSandbox";
import { GenericAssemble } from "@/components/learn/GenericAssemble";
import { NeuronPlayground } from "@/components/viz/NeuronPlayground";
import { BackpropWalk } from "@/components/viz/BackpropWalk";
import { motion } from "framer-motion";
import { ArrowRight, Cpu, Brain } from "lucide-react";
import {
  MLP_PRESET_TINY, MLP_PRESET_MNIST, MLP_PRESET_DEEP,
  mlpParams, mlpFlopsPerSample, mlpQualityScore, mlpValidate,
  MLP_QUIZZES, MLP_FINAL,
  type MLPHyperparams,
} from "@/lib/mlp-data";

export default function Page() {
  const [hp, setHp] = useState<MLPHyperparams>(MLP_PRESET_MNIST);
  return (
    <div className="space-y-24">
      <TopicHeader slug="mlp" />

      <section id="intro" className="grid-bg rounded-3xl border border-white/5 p-6 md:p-12">
        <div className="max-w-3xl">
          <div className="chip mb-4">Foundation · 1958–1986</div>
          <motion.h1 initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5 }}
            className="text-4xl md:text-6xl font-semibold tracking-tight leading-[1.05]">
            MLP &amp; Backprop:
            <br />
            <span className="bg-gradient-to-r from-accent to-accent2 bg-clip-text text-transparent">
              the foundation under everything else.
            </span>
          </motion.h1>
          <p className="text-muted mt-5 text-lg leading-relaxed">
            Every neural network — Transformers, ResNets, GNNs — is built from the same atom: a neuron that does
            a weighted sum and a nonlinearity. Stack them into layers, train with gradient descent powered by
            backpropagation, and you get the building block of deep learning.
          </p>
          <div className="mt-6 flex flex-wrap gap-3">
            <a href="#neuron" className="btn-primary">Tweak a neuron <ArrowRight className="h-4 w-4" /></a>
            <a href="#sandbox" className="btn"><Cpu className="h-4 w-4" /> Sandbox</a>
            <a href="#final" className="btn"><Brain className="h-4 w-4" /> Final test</a>
          </div>
        </div>
        <div className="mt-8">
          <Analogy>
            Think of one neuron as a knob-and-dial circuit: it adds up several weighted inputs, then a nonlinear
            valve decides whether to "fire". A neural network is millions of these knobs wired in layers. Training
            is a feedback loop that nudges every knob a tiny bit each step, asking: "if I twist this one slightly,
            does the loss go down?"
          </Analogy>
        </div>
      </section>

      {/* The neuron */}
      <Section
        id="neuron"
        eyebrow="Step 1"
        title="One neuron"
        subtitle="A neuron computes a weighted sum, adds a bias, and squeezes the result through an activation function. That's it."
        subtitleTechnical="y = σ(W·x + b). The weights W and bias b are learned. Activation σ is fixed (ReLU, GELU, tanh, sigmoid)."
      >
        <NeuronPlayground />
        <div className="mt-4">
          <div className="card">
            <Eq block tex={String.raw`y = \sigma\!\left(\sum_i w_i x_i + b\right)`} />
            <div className="text-sm text-muted mt-2">
              Drag <span className="font-mono">x₁, x₂</span> and <span className="font-mono">w₁, w₂, b</span>.
              Notice that <span className="font-mono">z</span> changes linearly, but the activation curve makes
              <span className="font-mono"> y</span> behave very differently across regions.
            </div>
          </div>
        </div>
        <div className="mt-4">
          <QuizCard id="mlp:intro" questions={MLP_QUIZZES.intro} />
        </div>
      </Section>

      {/* MLP */}
      <Section
        id="layers"
        eyebrow="Step 2"
        title="Stack neurons into layers"
        subtitle="A 'layer' is a batch of neurons sharing the same input. An MLP is just a stack of fully-connected layers, each followed by an activation."
      >
        <div className="grid md:grid-cols-2 gap-4">
          <div className="card">
            <Eq block tex={String.raw`h^{(\ell)} = \sigma\!\big(W^{(\ell)} h^{(\ell-1)} + b^{(\ell)}\big)`} />
            <div className="text-sm text-muted mt-2">
              Each layer has its own weight matrix W and bias vector b. The matrix multiply mixes information,
              the activation introduces nonlinearity. Without nonlinearity, the whole stack collapses to a single
              matrix multiply.
            </div>
          </div>
          <Callout kind="info" title="Universal approximation">
            With enough hidden units and a non-polynomial activation, a 2-layer MLP can approximate any continuous
            function on a compact domain (Cybenko 1989, Hornik 1991). It's a statement about expressivity — not
            about learnability or efficiency.
          </Callout>
        </div>
      </Section>

      {/* Backprop */}
      <Section
        id="backprop"
        eyebrow="Step 3"
        title="Backprop, walked step by step"
        subtitle="The chain rule of calculus, applied to a computation graph in reverse. Step through a tiny example to feel it."
      >
        <BackpropWalk />
        <div className="grid md:grid-cols-3 gap-4 mt-4">
          <Callout kind="tip" title="Two passes">
            Forward: compute and cache values. Backward: starting from the loss, multiply by local Jacobians as
            you traverse edges in reverse. One forward + one backward = all gradients.
          </Callout>
          <Callout kind="info" title="Local rules">
            Add: gradients flow through unchanged. Multiply: each input's gradient = upstream × the other input.
            That's why pytorch's autograd is just a graph of small functions, each with its own backward rule.
          </Callout>
          <Callout kind="warn" title="Vanishing / exploding">
            Multiplying many small (or large) gradients across deep layers shrinks (or blows up) signals. Why
            careful initialization, residual connections, layer norm, and bounded activations matter.
          </Callout>
        </div>
        <div className="mt-4">
          <QuizCard id="mlp:backprop" questions={MLP_QUIZZES.backprop} />
        </div>
      </Section>

      {/* Optimizers */}
      <Section
        id="training"
        eyebrow="Step 4"
        title="Optimizers, init, and the rest of the recipe"
      >
        <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-3">
          {[
            ["SGD", "θ ← θ − η·∇L. Simple, robust, slow without momentum."],
            ["SGD + momentum", "Accumulate a velocity vector. Faster convergence, smoother trajectory."],
            ["Adam", "Per-parameter learning rates from running mean and variance of gradients. Default for most NN training."],
            ["Kaiming init", "Scale weights by √(2/fan_in) for ReLU/GELU — keeps activation variance ≈ 1 across depth."],
            ["Xavier init", "Scale by √(1/fan_in_avg) for tanh/sigmoid — same idea, different activation."],
            ["Weight decay", "Add λ·‖θ‖² to loss. Keeps weights small; equivalent to L2 regularization."],
            ["Dropout", "Randomly zero out activations during training. Free regularization."],
            ["BatchNorm / LayerNorm", "Normalize activations to mean 0, var 1 — stabilizes deep training."],
            ["Learning rate schedule", "Warm up, then decay (cosine, linear). Crucial at scale."],
          ].map(([t, d]) => (
            <div key={t} className="card">
              <div className="font-medium mb-1">{t}</div>
              <div className="text-sm text-muted">{d}</div>
            </div>
          ))}
        </div>
        <div className="mt-4">
          <QuizCard id="mlp:training" questions={MLP_QUIZZES.training} />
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
            { id: "x", label: "Get a batch (x, y_true)", hint: "Mini-batch from dataset" },
            { id: "fwd", label: "Forward pass: ŷ = MLP(x)", hint: "Compute predictions" },
            { id: "loss", label: "Compute loss L = loss(ŷ, y_true)", hint: "MSE / cross-entropy" },
            { id: "zero", label: "Zero gradients", hint: "optimizer.zero_grad()" },
            { id: "bwd", label: "Backward: compute ∂L/∂θ for all θ", hint: "loss.backward()" },
            { id: "step", label: "Optimizer step: θ ← θ − η·∇L", hint: "optimizer.step()" },
          ]}
          zones={[{
            id: "main", title: "One training iteration",
            correct: ["x", "fwd", "loss", "zero", "bwd", "step"],
          }]}
        />
      </Section>

      {/* Sandbox */}
      <Section id="sandbox" eyebrow="Tweak it" title="MLP sandbox">
        <GenericSandbox<MLPHyperparams>
          hp={hp}
          setHp={setHp}
          presets={[
            { label: "Tiny (toy)", value: MLP_PRESET_TINY },
            { label: "MNIST classifier", value: MLP_PRESET_MNIST },
            { label: "Deep MLP", value: MLP_PRESET_DEEP },
          ]}
          knobs={[
            { key: "inputDim", label: "Input dim", min: 1, max: 4096, step: 1 },
            { key: "outputDim", label: "Output dim", min: 1, max: 4096, step: 1 },
            { key: "lr", label: "Learning rate", min: 1e-5, max: 1e-1, step: 1e-5 },
            {
              key: "activation", label: "Activation", type: "select", min: 0, max: 0,
              options: [
                { value: "relu", label: "ReLU" },
                { value: "gelu", label: "GELU" },
                { value: "tanh", label: "tanh" },
                { value: "sigmoid", label: "sigmoid" },
              ],
            },
            {
              key: "optimizer", label: "Optimizer", type: "select", min: 0, max: 0,
              options: [
                { value: "sgd", label: "SGD" },
                { value: "momentum", label: "SGD + momentum" },
                { value: "adam", label: "Adam" },
              ],
            },
            {
              key: "initScheme", label: "Init", type: "select", min: 0, max: 0,
              options: [
                { value: "kaiming", label: "Kaiming / He" },
                { value: "xavier", label: "Xavier / Glorot" },
                { value: "naive", label: "Naive (don't!)" },
              ],
            },
          ]}
          stats={[
            { label: "Parameters", value: fmtBig(mlpParams(hp)) },
            { label: "FLOPs / sample", value: fmtBig(mlpFlopsPerSample(hp)) },
            { label: "Layers", value: `${hp.hidden.length + 1}` },
            { label: "Quality", value: `${mlpQualityScore(hp)}/100`, sub: "heuristic" },
          ]}
          warnings={mlpValidate(hp)}
          qualityScore={mlpQualityScore(hp)}
        />
        <Callout kind="tip" title="Note">
          The hidden-layer architecture is set by the preset — pick one from the dropdown to switch shapes.
        </Callout>
      </Section>

      <Section id="final" eyebrow="Test yourself" title="MLP &amp; Backprop final test">
        <QuizCard id="mlp:final" questions={MLP_FINAL} />
      </Section>

      <Section id="glossary" eyebrow="Reference" title="Glossary">
        <div className="card">
          <div className="grid md:grid-cols-2 gap-x-6 gap-y-3 text-sm">
            {[
              ["Neuron", "y = σ(w·x + b). The atomic unit."],
              ["Layer", "A batch of neurons sharing the same input."],
              ["Activation", "Nonlinearity (ReLU, GELU, tanh, sigmoid). Without it, depth doesn't help."],
              ["Forward pass", "Compute predictions and cache intermediates."],
              ["Backward pass", "Reverse-mode autodiff: gradients via chain rule."],
              ["Loss", "Scalar measuring prediction quality. Gradients flow back from here."],
              ["Optimizer", "Rule that turns gradients into parameter updates."],
              ["Init scheme", "How weights start. Crucial for deep nets."],
              ["Regularization", "Anything that prevents overfitting (weight decay, dropout, augmentation)."],
              ["Universal approximation", "Theoretical guarantee that MLPs can fit any continuous function."],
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
