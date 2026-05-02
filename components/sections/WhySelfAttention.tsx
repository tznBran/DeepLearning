"use client";
import { Section, Callout } from "@/components/learn/Section";
import { QuizCard } from "@/components/learn/QuizCard";
import { QUIZZES } from "@/lib/quiz-data";

const ROWS = [
  ["Self-Attention", "O(n²·d)", "O(1)", "O(1)"],
  ["Recurrent", "O(n·d²)", "O(n)", "O(n)"],
  ["Convolutional", "O(k·n·d²)", "O(1)", "O(log_k n)"],
  ["Self-Attention (restricted, window r)", "O(r·n·d)", "O(1)", "O(n/r)"],
];

export function WhySelfAttention() {
  return (
    <Section
      id="why"
      eyebrow="Section 4 + 5"
      title="Why self-attention (and training tricks)"
      subtitle="Compared to recurrence and convolutions, self-attention has constant sequential cost and a maximum path length of 1 — a huge win for learning long-range dependencies."
    >
      <div className="card overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="text-muted border-b border-white/10">
              <th className="text-left py-2 pr-4">Layer type</th>
              <th className="text-left py-2 pr-4">Complexity / layer</th>
              <th className="text-left py-2 pr-4">Sequential ops</th>
              <th className="text-left py-2 pr-4">Max path length</th>
            </tr>
          </thead>
          <tbody>
            {ROWS.map((r, i) => (
              <tr key={i} className="border-b border-white/5">
                {r.map((c, j) => (
                  <td key={j} className={`py-2 pr-4 ${j === 0 ? "font-medium" : "font-mono text-muted"}`}>
                    {c}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="grid md:grid-cols-3 gap-4 mt-6">
        <Callout kind="info" title="Adam + custom LR schedule">
          β₁=0.9, β₂=0.98, ε=1e-9. Learning rate warms up linearly for 4000 steps, then decays as 1/√step. This
          matters a lot — without warmup, large Transformers often diverge.
        </Callout>
        <Callout kind="info" title="Residual dropout">
          Applied to each sub-layer output before add+norm, and to the embedding+PE sum. Base uses P_drop=0.1.
        </Callout>
        <Callout kind="info" title="Label smoothing ε_ls=0.1">
          Replaces one-hot targets with soft targets. Perplexity gets a bit worse, but BLEU and accuracy improve —
          the model learns to be appropriately uncertain.
        </Callout>
      </div>

      <div className="mt-6">
        <QuizCard id="training" questions={QUIZZES.training} />
      </div>
    </Section>
  );
}
