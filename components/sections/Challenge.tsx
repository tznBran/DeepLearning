"use client";
import { useState } from "react";
import { Section, Callout } from "@/components/learn/Section";
import { HyperparamSandbox } from "@/components/learn/HyperparamSandbox";
import { PRESET_BASE, SCENARIOS, type Hyperparams } from "@/lib/hyperparams";
import { Check, X, Trophy } from "lucide-react";

export function Challenge() {
  const [scenarioId, setScenarioId] = useState(SCENARIOS[0].id);
  const [hp, setHp] = useState<Hyperparams>(PRESET_BASE);
  const [submitted, setSubmitted] = useState<ReturnType<typeof SCENARIOS[0]["rubric"]> | null>(null);
  const scenario = SCENARIOS.find((s) => s.id === scenarioId)!;

  function submit() {
    setSubmitted(scenario.rubric(hp));
  }

  return (
    <Section
      id="challenge"
      eyebrow="Hyperparameter challenge"
      title="Tune the Transformer for a scenario"
      subtitle="Read the scenario, adjust the sliders in the sandbox, and submit. You'll get graded feedback on each choice."
    >
      <div className="card">
        <div className="flex flex-wrap gap-2 mb-4">
          {SCENARIOS.map((s) => (
            <button
              key={s.id}
              onClick={() => { setScenarioId(s.id); setSubmitted(null); }}
              className={`btn ${scenarioId === s.id ? "border-accent/60 bg-accent/10" : ""}`}
            >
              {s.title}
            </button>
          ))}
        </div>
        <div className="rounded-xl border border-white/10 bg-panel2/40 p-4">
          <div className="text-xs uppercase tracking-widest text-accent2/80 mb-1">Scenario</div>
          <div className="text-lg font-medium mb-1">{scenario.title}</div>
          <div className="text-sm text-muted leading-relaxed">{scenario.prompt}</div>
        </div>
      </div>

      <div className="mt-4">
        <HyperparamSandbox hp={hp} setHp={setHp} />
      </div>

      <div className="mt-4 flex gap-2">
        <button className="btn-primary" onClick={submit}>Submit config</button>
        <button className="btn" onClick={() => { setHp(PRESET_BASE); setSubmitted(null); }}>Reset</button>
      </div>

      {submitted && (
        <div className="mt-4 card">
          <div className="flex items-center gap-3 mb-3">
            <Trophy className="h-5 w-5 text-warn" />
            <div className="text-lg font-medium">Score: {submitted.score} / 100</div>
          </div>
          <ul className="space-y-1 text-sm">
            {submitted.feedback.map((f, i) => {
              const good = f.startsWith("✓");
              return (
                <li key={i} className={`flex items-start gap-2 ${good ? "text-good" : "text-bad/90"}`}>
                  {good ? <Check className="h-4 w-4 mt-0.5" /> : <X className="h-4 w-4 mt-0.5" />}
                  <span className="text-muted">{f.slice(2)}</span>
                </li>
              );
            })}
          </ul>
          <Callout kind="tip" title="Tip">
            There's no single right answer — these rubrics reward choices consistent with the paper's findings and
            with computational common sense.
          </Callout>
        </div>
      )}
    </Section>
  );
}
