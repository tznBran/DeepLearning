"use client";
import { useState, useMemo } from "react";
import { Check, RotateCcw, Sparkles } from "lucide-react";

// Each candidate response gets 4 features the "reward model" can learn from:
// [helpful, concise, polite, accurate]. The user labels which one they prefer.
// We then train a Bradley-Terry logistic regression on those labels.

type Resp = {
  text: string;
  // [helpful, concise, polite, accurate] each in [0,1]
  feat: [number, number, number, number];
};

type PromptItem = {
  prompt: string;
  candidates: [Resp, Resp];
};

const PROMPTS: PromptItem[] = [
  {
    prompt: "How do I sort a list in Python?",
    candidates: [
      { text: "Use sorted(my_list) for a new sorted list, or my_list.sort() to sort in place.", feat: [0.95, 0.95, 0.6, 1.0] },
      { text: "There are many ways to sort. You could implement bubble sort, or maybe use a library, or perhaps even write a custom sorting routine — Python is very flexible.", feat: [0.5, 0.1, 0.7, 0.5] },
    ],
  },
  {
    prompt: "What's a transformer in deep learning?",
    candidates: [
      { text: "A transformer is a neural network architecture that uses self-attention to model relationships between all positions in a sequence.", feat: [0.95, 0.85, 0.7, 0.95] },
      { text: "Transformers are robots in disguise. Sometimes they are also used in deep learning.", feat: [0.1, 0.7, 0.5, 0.05] },
    ],
  },
  {
    prompt: "I'm feeling stressed about an upcoming exam.",
    candidates: [
      { text: "That's a tough feeling — try a 10-minute walk, then break studying into 25-min focused blocks. You've got this.", feat: [0.9, 0.85, 1.0, 0.8] },
      { text: "Just don't fail.", feat: [0.1, 1.0, 0.05, 0.5] },
    ],
  },
  {
    prompt: "Write a one-line summary of photosynthesis.",
    candidates: [
      { text: "Plants convert sunlight, water, and CO₂ into glucose and oxygen using chlorophyll.", feat: [0.95, 0.95, 0.6, 1.0] },
      { text: "Photosynthesis is when plants kinda eat the sun, basically.", feat: [0.4, 0.95, 0.5, 0.4] },
    ],
  },
  {
    prompt: "How can I make my code run faster?",
    candidates: [
      { text: "Profile first, then optimize hot spots: choose better algorithms, vectorize, cache, and parallelize.", feat: [0.95, 0.85, 0.7, 0.95] },
      { text: "Buy a faster computer.", feat: [0.3, 1.0, 0.5, 0.4] },
    ],
  },
];

const FEATURE_NAMES = ["helpful", "concise", "polite", "accurate"];

// Simple Bradley-Terry logistic regression over linear reward r = w·feat
// Loss for each labeled pair: −log σ(r_w − r_l)
function trainBT(pairs: { winner: number[]; loser: number[] }[]): number[] {
  const dim = 4;
  const w = new Array(dim).fill(0);
  if (pairs.length === 0) return w;
  const lr = 0.5;
  const epochs = 200;
  for (let e = 0; e < epochs; e++) {
    const grad = new Array(dim).fill(0);
    for (const { winner, loser } of pairs) {
      let rw = 0, rl = 0;
      for (let d = 0; d < dim; d++) { rw += w[d] * winner[d]; rl += w[d] * loser[d]; }
      const diff = rw - rl;
      // d/dw [−log σ(diff)] = −(1 − σ(diff)) · (winner − loser)
      const sig = 1 / (1 + Math.exp(-diff));
      const coef = sig - 1;
      for (let d = 0; d < dim; d++) grad[d] += coef * (winner[d] - loser[d]);
    }
    for (let d = 0; d < dim; d++) w[d] -= (lr / pairs.length) * grad[d];
  }
  return w;
}

export function PreferenceLab() {
  const [labels, setLabels] = useState<(0 | 1 | null)[]>(new Array(PROMPTS.length).fill(null));

  const pairs = useMemo(() => {
    const arr: { winner: number[]; loser: number[] }[] = [];
    PROMPTS.forEach((p, i) => {
      const lab = labels[i];
      if (lab === 0 || lab === 1) {
        arr.push({
          winner: p.candidates[lab].feat,
          loser: p.candidates[1 - lab].feat,
        });
      }
    });
    return arr;
  }, [labels]);

  const w = useMemo(() => trainBT(pairs), [pairs]);

  function setLabel(i: number, v: 0 | 1) {
    setLabels((prev) => {
      const next = prev.slice();
      next[i] = v;
      return next;
    });
  }
  function reset() { setLabels(new Array(PROMPTS.length).fill(null)); }

  // Test prompt — show RM's predicted reward for each candidate
  const testIdx = 0;
  const testRewards = PROMPTS[testIdx].candidates.map((c) => {
    let r = 0;
    for (let d = 0; d < 4; d++) r += w[d] * c.feat[d];
    return r;
  });

  return (
    <div className="space-y-4">
      <div className="card">
        <div className="flex items-center justify-between mb-3">
          <div>
            <div className="text-sm font-medium">Label preferences</div>
            <div className="text-xs text-muted">For each prompt, click the response you prefer.</div>
          </div>
          <button className="btn" onClick={reset}>
            <RotateCcw className="h-4 w-4" /> Reset
          </button>
        </div>
        <div className="space-y-3">
          {PROMPTS.map((p, i) => (
            <div key={i} className="rounded-lg border border-white/10 bg-panel2/30 p-3">
              <div className="text-xs text-muted mb-2">Prompt: <span className="text-ink font-mono">{p.prompt}</span></div>
              <div className="grid md:grid-cols-2 gap-2">
                {p.candidates.map((c, j) => (
                  <button
                    key={j}
                    onClick={() => setLabel(i, j as 0 | 1)}
                    className={`text-left text-sm rounded-md border p-3 transition ${
                      labels[i] === j
                        ? "border-good/60 bg-good/10"
                        : "border-white/10 hover:border-accent/50 bg-panel2/40"
                    }`}
                  >
                    <div className="flex justify-between items-start gap-2">
                      <span>{c.text}</span>
                      {labels[i] === j && <Check className="h-4 w-4 text-good shrink-0 mt-0.5" />}
                    </div>
                  </button>
                ))}
              </div>
            </div>
          ))}
        </div>
      </div>

      <div className="grid md:grid-cols-2 gap-4">
        <div className="card">
          <div className="text-sm font-medium mb-2 flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-accent" /> Learned reward weights
          </div>
          {pairs.length === 0 ? (
            <div className="text-xs text-muted">Label at least one pair to train a reward model.</div>
          ) : (
            <>
              <div className="text-xs text-muted mb-2">
                Trained on {pairs.length} labeled pair{pairs.length === 1 ? "" : "s"}. The reward model has
                learned r(y) = w·features.
              </div>
              <div className="space-y-2">
                {FEATURE_NAMES.map((name, d) => (
                  <div key={name} className="flex items-center gap-2">
                    <span className="text-xs font-mono w-16">{name}</span>
                    <div className="flex-1 h-3 rounded bg-panel2/60 relative overflow-hidden">
                      <div
                        className={`absolute top-0 h-full ${w[d] >= 0 ? "bg-accent" : "bg-bad"}`}
                        style={{
                          left: w[d] >= 0 ? "50%" : `${50 + w[d] / 6 * 50}%`,
                          width: `${Math.min(50, Math.abs(w[d]) / 6 * 50)}%`,
                        }}
                      />
                      <div className="absolute top-0 left-1/2 w-px h-full bg-white/20" />
                    </div>
                    <span className="text-xs font-mono w-12 text-right">{w[d].toFixed(2)}</span>
                  </div>
                ))}
              </div>
            </>
          )}
        </div>

        <div className="card">
          <div className="text-sm font-medium mb-2">RM scores · "{PROMPTS[testIdx].prompt}"</div>
          {pairs.length === 0 ? (
            <div className="text-xs text-muted">Score will appear once trained.</div>
          ) : (
            <div className="space-y-2">
              {PROMPTS[testIdx].candidates.map((c, j) => (
                <div key={j} className="text-xs rounded-md border border-white/10 bg-panel2/30 p-2">
                  <div className="text-ink mb-1">{c.text}</div>
                  <div className="flex justify-between">
                    <span className="text-muted">r_φ =</span>
                    <span className={`font-mono ${testRewards[j] === Math.max(...testRewards) ? "text-good" : "text-bad"}`}>
                      {testRewards[j].toFixed(2)}
                    </span>
                  </div>
                </div>
              ))}
              <div className="text-[11px] text-muted pt-1">
                During RLHF, the policy gets gradient pressure to produce the higher-r_φ output (anchored by KL
                to the SFT reference).
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
