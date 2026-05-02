"use client";
import { Section, Callout } from "@/components/learn/Section";
import { Eq } from "@/components/learn/Math";
import { QuizCard } from "@/components/learn/QuizCard";
import { QUIZZES } from "@/lib/quiz-data";

export function FFNResidual() {
  return (
    <Section
      id="ffn"
      eyebrow="Step 7"
      title="FFN, residuals, and LayerNorm"
      subtitle="Between attention sub-layers, each position is transformed independently by a two-layer MLP. Residual connections + LayerNorm keep training stable."
    >
      <div className="grid md:grid-cols-2 gap-4">
        <div className="card">
          <div className="font-medium mb-2">Position-wise FFN</div>
          <Eq block tex={String.raw`\text{FFN}(x) = \max(0,\, xW_1 + b_1)\,W_2 + b_2`} />
          <div className="text-sm text-muted mt-2">
            Same two matrices are applied to every position (like a 1×1 convolution over the sequence). Inner
            dimension d_ff = 2048 is 4× d_model. This is where a lot of the model's capacity lives — roughly 2/3
            of parameters per layer.
          </div>
        </div>

        <div className="card">
          <div className="font-medium mb-2">Residual + LayerNorm wrapper</div>
          <Eq block tex={String.raw`y = \text{LayerNorm}(x + \text{Sublayer}(x))`} />
          <div className="text-sm text-muted mt-2">
            Every sub-layer is wrapped this way. The <strong>residual</strong> gives gradients a highway straight
            to the input; <strong>LayerNorm</strong> keeps activation scales sane across all positions.
          </div>
        </div>
      </div>

      <div className="grid md:grid-cols-2 gap-4 mt-4">
        <Callout kind="tip" title="Mental model for FFN">
          Attention mixes information <em>across</em> positions. FFN thinks <em>within</em> each position. Stacked
          together, they alternate between "compare tokens" and "refine each token".
        </Callout>
        <Callout kind="info" title="LayerNorm vs BatchNorm">
          LayerNorm normalizes across the feature dimension of a single token. It doesn't depend on the batch, so
          it works perfectly for variable-length sequences and small batches.
        </Callout>
      </div>

      <div className="mt-6">
        <QuizCard id="attention" questions={QUIZZES.attention} />
      </div>
    </Section>
  );
}
