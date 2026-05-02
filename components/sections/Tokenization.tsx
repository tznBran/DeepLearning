"use client";
import { useState, useMemo } from "react";
import { Section, Analogy, Callout } from "@/components/learn/Section";
import { SimpleOnly, TechnicalOnly } from "@/components/learn/DepthToggle";

// Tiny deterministic hash → vector (illustrative only).
function hash(s: string) {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}
function pseudoEmbedding(tok: string, dim: number) {
  const h = hash(tok);
  const v: number[] = [];
  let x = h;
  for (let i = 0; i < dim; i++) {
    x = (x * 1664525 + 1013904223) >>> 0;
    v.push(((x % 2000) - 1000) / 1000);
  }
  return v;
}

// Toy BPE-ish: split on spaces + split long words with "##" pieces.
function tokenize(text: string) {
  const out: string[] = [];
  for (const w of text.toLowerCase().split(/\s+/).filter(Boolean)) {
    if (w.length <= 5) out.push(w);
    else {
      out.push(w.slice(0, 4));
      let rest = w.slice(4);
      while (rest.length > 0) {
        out.push("##" + rest.slice(0, 3));
        rest = rest.slice(3);
      }
    }
  }
  return out;
}

export function Tokenization() {
  const [text, setText] = useState("The transformer revolutionized language models");
  const tokens = useMemo(() => tokenize(text), [text]);
  const dim = 8;
  return (
    <Section
      id="tokenization"
      eyebrow="Step 1"
      title="Tokens & embeddings"
      subtitle="Before any math happens, your text becomes a list of tokens, and each token is turned into a vector. Type below and watch it happen."
      subtitleTechnical="Text → subword tokens (BPE / WordPiece) → integer ids → embedding lookup in a [vocab × d_model] matrix. In the base Transformer the English-German vocab is ≈37,000 tokens and d_model = 512."
    >
      <div className="card">
        <label className="text-xs text-muted">Your sentence</label>
        <input
          className="mt-1 w-full px-3 py-2 rounded-lg bg-panel2 border border-white/10 focus:outline-none focus:border-accent/50"
          value={text}
          onChange={(e) => setText(e.target.value)}
        />

        <div className="mt-4">
          <div className="text-xs text-muted mb-2">Tokens ({tokens.length})</div>
          <div className="flex flex-wrap gap-2">
            {tokens.map((t, i) => (
              <span key={i} className="px-2 py-1 rounded-lg border border-white/10 bg-panel2 font-mono text-sm">
                {t}
              </span>
            ))}
          </div>
        </div>

        <div className="mt-4">
          <div className="text-xs text-muted mb-2">Each token → a d_model-dim vector (here d=8, illustrative)</div>
          <div className="space-y-1">
            {tokens.slice(0, 6).map((t, i) => {
              const v = pseudoEmbedding(t, dim);
              return (
                <div key={i} className="flex items-center gap-2">
                  <span className="w-20 font-mono text-xs text-muted truncate">{t}</span>
                  <div className="flex gap-0.5">
                    {v.map((x, j) => {
                      const t = (x + 1) / 2;
                      const r = Math.round(124 * (1 - t) + 34 * t);
                      const g = Math.round(92 * (1 - t) + 211 * t);
                      const b = Math.round(255 * (1 - t) + 238 * t);
                      return (
                        <div
                          key={j}
                          style={{ background: `rgb(${r},${g},${b})` }}
                          className="w-6 h-6 rounded-sm text-[9px] font-mono flex items-center justify-center text-white/90"
                        >
                          {x.toFixed(1)}
                        </div>
                      );
                    })}
                  </div>
                </div>
              );
            })}
            {tokens.length > 6 && <div className="text-xs text-muted">…(+{tokens.length - 6} more)</div>}
          </div>
        </div>
      </div>

      <div className="mt-4 grid md:grid-cols-2 gap-4">
        <SimpleOnly>
          <Analogy>
            Tokens are like LEGO bricks for language. The embedding layer is a lookup table that says "here's the
            shape of this brick" — and those shapes are what the rest of the model plays with.
          </Analogy>
        </SimpleOnly>
        <TechnicalOnly>
          <Callout kind="info" title="Under the hood">
            Byte-Pair Encoding merges the most frequent adjacent character pairs until you hit a target vocab
            size. This keeps common words whole and splits rare words into reusable pieces (e.g.,{" "}
            <span className="font-mono">transformer</span> → <span className="font-mono">transform</span> +{" "}
            <span className="font-mono">##er</span>). The embedding matrix is <span className="font-mono">E ∈
            ℝ^(V×d_model)</span>; lookup is <span className="font-mono">x = E[ids]</span>. The paper ties the
            input embedding, output embedding, and pre-softmax projection to the <em>same</em> matrix, then
            multiplies the embedding output by <span className="font-mono">√d_model</span> to counteract the
            initialization scale.
          </Callout>
        </TechnicalOnly>
        <TechnicalOnly>
          <Callout kind="tip" title="Parameter count">
            Just the shared embedding is <span className="font-mono">V·d_model = 37000·512 ≈ 18.9M parameters</span> —
            a significant chunk of the base Transformer's 65M.
          </Callout>
        </TechnicalOnly>
      </div>
    </Section>
  );
}
