"use client";
import { Section } from "@/components/learn/Section";

const TERMS: [string, string][] = [
  ["Token", "The atomic unit of input. Usually a subword (BPE / WordPiece), not a full word."],
  ["Embedding", "A learned vector per token. The lookup table has shape [vocab × d_model]."],
  ["d_model", "The common width used everywhere in the residual stream. 512 in the base Transformer."],
  ["d_ff", "Inner dimension of the position-wise feed-forward network. 2048 in the base Transformer."],
  ["Positional encoding", "Sine/cosine signals added to embeddings so the model can use word order."],
  ["Q / K / V", "Query / Key / Value vectors. Attention matches queries against keys to weight values."],
  ["d_k", "Dimension of each attention head's keys and queries. d_model / h in the base model."],
  ["Softmax", "Turns a vector of scores into probabilities that sum to 1."],
  ["Attention", "softmax(QKᵀ/√d_k) V — a soft lookup over values."],
  ["Self-attention", "Q, K, V all come from the same sequence."],
  ["Cross-attention", "Q from decoder, K and V from encoder — lets the decoder condition on the source."],
  ["Causal mask", "Upper-triangular -∞ mask that prevents decoder positions from attending to the future."],
  ["Head", "One parallel attention computation. Multi-head uses h of them with different projections."],
  ["Residual connection", "y = x + Sublayer(x). A highway for gradients."],
  ["LayerNorm", "Normalizes a vector across its features to zero mean / unit variance, plus learned scale/shift."],
  ["FFN (position-wise)", "Two linear layers with ReLU applied to each position independently."],
  ["Encoder / Decoder", "Stack of N layers. Encoder reads input; decoder generates output auto-regressively."],
  ["Warmup", "First N steps where the LR increases linearly. Stabilizes Transformer training."],
  ["Label smoothing", "Soft-one-hot targets. Hurts PPL slightly, improves BLEU/accuracy."],
  ["BLEU", "A translation quality metric comparing n-gram overlap with reference translations."],
];

export function Glossary() {
  return (
    <Section
      id="glossary"
      eyebrow="Reference"
      title="Glossary & further reading"
      subtitle="Quick definitions of every term used in this guide. Keep this open while you experiment."
    >
      <div className="card">
        <div className="grid md:grid-cols-2 gap-x-6 gap-y-3">
          {TERMS.map(([t, d]) => (
            <div key={t}>
              <div className="text-sm font-medium">{t}</div>
              <div className="text-sm text-muted">{d}</div>
            </div>
          ))}
        </div>
      </div>

      <div className="grid md:grid-cols-3 gap-4 mt-4">
        <Link title="The paper (arXiv:1706.03762)" href="https://arxiv.org/abs/1706.03762" />
        <Link title="The Annotated Transformer (Harvard NLP)" href="http://nlp.seas.harvard.edu/2018/04/03/attention.html" />
        <Link title="The Illustrated Transformer (Jay Alammar)" href="https://jalammar.github.io/illustrated-transformer/" />
      </div>
    </Section>
  );
}

function Link({ title, href }: { title: string; href: string }) {
  return (
    <a
      href={href}
      target="_blank"
      rel="noreferrer"
      className="card hover:shadow-glow hover:border-accent/40 transition block"
    >
      <div className="text-sm text-muted">Further reading</div>
      <div className="text-lg font-medium mt-1">{title} →</div>
    </a>
  );
}
