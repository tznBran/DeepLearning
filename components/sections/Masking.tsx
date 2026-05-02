"use client";
import { useState } from "react";
import { Section, Callout } from "@/components/learn/Section";
import { cn } from "@/lib/cn";

const TOKENS = ["<s>", "Je", "suis", "un", "étudiant"];

export function Masking() {
  const [causal, setCausal] = useState(true);
  const n = TOKENS.length;
  return (
    <Section
      id="masking"
      eyebrow="Step 6"
      title="Masked self-attention (decoder only)"
      subtitle="When generating text, the decoder must not peek at future tokens. We force it to attend only to positions ≤ i by setting the upper triangle of the attention score matrix to −∞ before softmax."
    >
      <div className="grid md:grid-cols-[1fr_1fr] gap-4">
        <div className="card">
          <label className="flex items-center gap-2 text-sm mb-4">
            <input type="checkbox" checked={causal} onChange={(e) => setCausal(e.target.checked)} />
            Apply causal mask
          </label>
          <div>
            <div className="flex pl-16 mb-1">
              {TOKENS.map((t, i) => (
                <div key={i} className="w-14 text-xs text-muted text-center truncate">
                  {t}
                </div>
              ))}
            </div>
            {TOKENS.map((t, i) => (
              <div key={i} className="flex items-center">
                <div className="w-16 text-right pr-2 text-xs text-muted truncate">{t} ←</div>
                {TOKENS.map((_, j) => {
                  const masked = causal && j > i;
                  return (
                    <div
                      key={j}
                      className={cn(
                        "w-14 h-10 flex items-center justify-center text-xs font-mono border border-bg/40",
                        masked ? "bg-bad/20 text-bad/70" : "bg-accent/20 text-ink"
                      )}
                    >
                      {masked ? "−∞" : "✓"}
                    </div>
                  );
                })}
              </div>
            ))}
          </div>
          <div className="text-xs text-muted mt-3">
            Row = the querying position. Cells marked −∞ are blocked so their softmax weight becomes 0.
          </div>
        </div>

        <div className="space-y-4">
          <Callout kind="info" title="Why offset the output by one?">
            The decoder is trained to predict token i from tokens &lt; i. The target sequence is shifted right by
            one so the position that predicts the i-th token has access only to tokens 0..i-1.
          </Callout>
          <Callout kind="tip" title="Encoder has no mask">
            The encoder gets the whole source sentence; it can attend in every direction. Only the decoder's
            self-attention uses this causal mask.
          </Callout>
          <Callout kind="warn" title="Common bug">
            Forget the mask → the model "cheats" during training by reading future tokens, then fails catastrophically
            at generation time. Double-check your attention mask shape.
          </Callout>
        </div>
      </div>
    </Section>
  );
}
