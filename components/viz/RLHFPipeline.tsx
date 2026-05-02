"use client";
import { useState } from "react";

const STAGES = [
  {
    id: 1,
    title: "1. Supervised Fine-Tuning (SFT)",
    short: "SFT",
    summary: "Fine-tune the pretrained base model on a small set of high-quality (prompt, ideal-response) demonstrations written by humans.",
    inputs: ["Prompt", "Demonstration"],
    outputs: ["π_SFT"],
    detail:
      "Goal: turn a 'next-token predictor' into something that follows instructions. Cross-entropy loss on demonstrations. Often only ~10–50k examples — capability is borrowed from pretraining.",
    cost: "Small. ~1–10 GPU-days for 7B models.",
  },
  {
    id: 2,
    title: "2. Reward Model (RM) training",
    short: "RM",
    summary: "Sample multiple completions for each prompt. Humans rank them. Train a model r_φ(x, y) that scores responses — using Bradley-Terry log-likelihood on the pairs.",
    inputs: ["Prompt + N samples", "Human ranking"],
    outputs: ["r_φ(x, y)"],
    detail:
      "Loss: −log σ(r_φ(x, y_w) − r_φ(x, y_l)) for each preferred / dispreferred pair. RM usually starts from the SFT model with a scalar head. Works with as few as ~10k pairs.",
    cost: "Medium. Comparable to SFT in compute. Bottleneck is human labeling.",
  },
  {
    id: 3,
    title: "3. RL fine-tune (PPO)",
    short: "PPO",
    summary: "Optimize the policy to maximize r_φ minus a KL penalty against the SFT reference. Sample → score → update with PPO clip.",
    inputs: ["Prompts", "π_θ rollouts", "r_φ scores", "π_ref for KL"],
    outputs: ["Aligned π_θ"],
    detail:
      "Objective: 𝔼[r_φ(x, y) − β · KL(π_θ ‖ π_SFT)]. PPO's clip trick keeps each update small. The KL anchor is what prevents reward-hacking.",
    cost: "Large. Many sequential rollouts; needs both policy and RM in memory. Most expensive stage.",
  },
];

export function RLHFPipeline() {
  const [active, setActive] = useState<number>(2);
  const cur = STAGES.find((s) => s.id === active)!;

  return (
    <div className="space-y-3">
      <div className="card overflow-x-auto">
        <svg viewBox="0 0 720 200" className="w-full h-auto" style={{ minWidth: 600 }}>
          {/* Stage boxes */}
          {STAGES.map((s, i) => {
            const x = 50 + i * 220;
            const isActive = active === s.id;
            return (
              <g key={s.id} style={{ cursor: "pointer" }} onClick={() => setActive(s.id)}>
                <rect x={x} y={70} width={180} height={70} rx={10}
                  fill={isActive ? "rgba(124,92,255,0.25)" : "rgba(255,255,255,0.05)"}
                  stroke={isActive ? "#7c5cff" : "rgba(255,255,255,0.2)"}
                  strokeWidth={isActive ? 2 : 1} />
                <text x={x + 90} y={100} textAnchor="middle" fontSize={11}
                  fill={isActive ? "#e5e9f5" : "rgba(255,255,255,0.65)"} fontFamily="monospace" fontWeight="bold">
                  {s.short}
                </text>
                <text x={x + 90} y={120} textAnchor="middle" fontSize={9}
                  fill={isActive ? "rgba(229,233,245,0.85)" : "rgba(255,255,255,0.45)"}>
                  {s.title.replace(/^\d+\.\s*/, "").substring(0, 28)}
                </text>
              </g>
            );
          })}
          {/* Arrows between */}
          {[0, 1].map((i) => {
            const x1 = 50 + i * 220 + 180;
            const x2 = 50 + (i + 1) * 220;
            return (
              <line key={i} x1={x1 + 4} y1={105} x2={x2 - 4} y2={105}
                stroke="rgba(255,255,255,0.3)" strokeWidth={1.5} markerEnd="url(#rlArrow)" />
            );
          })}
          <defs>
            <marker id="rlArrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
              <path d="M0 0 L10 5 L0 10 z" fill="rgba(255,255,255,0.5)" />
            </marker>
          </defs>
          {/* Pretrained base feeds 1; ref policy in 3 */}
          <text x={50} y={35} fontSize={10} fill="rgba(255,255,255,0.55)">pretrained LM</text>
          <line x1={130} y1={42} x2={130} y2={70} stroke="rgba(255,255,255,0.2)" markerEnd="url(#rlArrow)" />
          <text x={350} y={185} fontSize={10} fill="rgba(255,255,255,0.55)" textAnchor="middle">
            π_SFT also serves as the reference for KL in stage 3
          </text>
        </svg>
      </div>

      <div className="grid md:grid-cols-[1fr_1fr] gap-4">
        <div className="card">
          <div className="text-sm font-medium mb-2">{cur.title}</div>
          <div className="text-sm text-muted leading-relaxed">{cur.summary}</div>
          <div className="mt-3 text-xs text-muted leading-relaxed">{cur.detail}</div>
        </div>
        <div className="card">
          <div className="text-xs uppercase tracking-widest text-muted mb-2">Inputs</div>
          <div className="flex flex-wrap gap-2 mb-3">
            {cur.inputs.map((i) => (
              <span key={i} className="text-xs font-mono px-2 py-1 rounded border border-white/10 bg-panel2/40">{i}</span>
            ))}
          </div>
          <div className="text-xs uppercase tracking-widest text-muted mb-2">Outputs</div>
          <div className="flex flex-wrap gap-2 mb-3">
            {cur.outputs.map((i) => (
              <span key={i} className="text-xs font-mono px-2 py-1 rounded border border-accent/40 bg-accent/10">{i}</span>
            ))}
          </div>
          <div className="text-xs uppercase tracking-widest text-muted mb-1">Cost</div>
          <div className="text-xs">{cur.cost}</div>
        </div>
      </div>
    </div>
  );
}
