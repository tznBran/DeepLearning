"use client";
import { Section, Callout } from "@/components/learn/Section";
import { ArchitectureDiagram } from "@/components/viz/ArchitectureDiagram";
import { QuizCard } from "@/components/learn/QuizCard";
import { QUIZZES } from "@/lib/quiz-data";

export function Architecture() {
  return (
    <Section
      id="architecture"
      eyebrow="Section 3"
      title="The architecture at a glance"
      subtitle="The Transformer is an encoder–decoder. The encoder reads the source; the decoder writes the target, consulting the encoder along the way. Click any block to read what it does."
    >
      <ArchitectureDiagram />

      <div className="grid md:grid-cols-3 gap-4 mt-6">
        <Callout kind="info" title="Encoder">
          A stack of N=6 identical layers, each with two sub-layers: multi-head self-attention and a
          position-wise feed-forward network. Every sub-layer has a residual connection and LayerNorm.
        </Callout>
        <Callout kind="info" title="Decoder">
          Also N=6 layers, but each adds a third sub-layer — encoder–decoder attention — and masks self-attention
          so each position only sees earlier positions.
        </Callout>
        <Callout kind="tip" title="One constant to remember">
          d_model = 512 for the base model. All sub-layer outputs and embeddings use this size, which is what makes
          residual connections possible.
        </Callout>
      </div>

      <div className="mt-6">
        <QuizCard id="architecture" questions={QUIZZES.architecture} />
      </div>
    </Section>
  );
}
