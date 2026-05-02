"use client";
import { useMemo, useState } from "react";
import { Section, Analogy, Callout } from "@/components/learn/Section";
import { peMatrix } from "@/lib/transformer-math";
import { Heatmap } from "@/components/viz/Heatmap";
import { Eq } from "@/components/learn/Math";
import { QuizCard } from "@/components/learn/QuizCard";
import { QUIZZES } from "@/lib/quiz-data";

export function PosEncoding() {
  const [seqLen, setSeqLen] = useState(12);
  const [dModel, setDModel] = useState(16);
  const pe = useMemo(() => peMatrix(seqLen, dModel), [seqLen, dModel]);
  return (
    <Section
      id="posenc"
      eyebrow="Step 2"
      title="Positional encoding"
      subtitle="Attention by itself ignores word order (it treats the sentence as a bag of vectors). Positional encodings inject order by adding sinusoids of different frequencies to each embedding."
    >
      <div className="grid md:grid-cols-[1.5fr_1fr] gap-4">
        <div className="card">
          <div className="flex flex-wrap gap-4 mb-4">
            <Slider label="Sequence length" value={seqLen} min={4} max={40} onChange={setSeqLen} />
            <Slider label="d_model" value={dModel} min={4} max={64} step={2} onChange={setDModel} />
          </div>
          <Heatmap
            data={pe}
            rowLabels={Array.from({ length: seqLen }, (_, i) => `pos ${i}`)}
            showValues={false}
            cell={Math.max(10, Math.min(28, 700 / dModel))}
            title="PE(pos, i) heatmap — rows are positions, columns are dimensions"
          />
        </div>

        <div className="space-y-4">
          <div className="card">
            <div className="text-sm text-muted mb-2">The formula</div>
            <Eq
              block
              tex={String.raw`PE_{(pos, 2i)} = \sin\!\left(\frac{pos}{10000^{2i/d_{model}}}\right),\quad PE_{(pos, 2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d_{model}}}\right)`}
            />
            <div className="text-sm text-muted mt-2">
              Each column uses a different wavelength. Low columns wiggle fast, high columns drift slowly — a
              continuous "binary clock" for position.
            </div>
          </div>
          <Analogy>
            Like the <strong>hour, minute, and second hands of a clock</strong>: together, their angles uniquely
            identify any moment. The model learns to read these hands.
          </Analogy>
          <Callout kind="tip" title="Why sinusoids?">
            For any fixed offset k, PE(pos+k) is a linear function of PE(pos) — making it easy for the model to
            learn relative positions, and possibly extrapolate to unseen sequence lengths.
          </Callout>
        </div>
      </div>

      <div className="mt-6">
        <QuizCard id="posenc" questions={QUIZZES.posenc} />
      </div>
    </Section>
  );
}

function Slider({
  label, value, min, max, step = 1, onChange,
}: { label: string; value: number; min: number; max: number; step?: number; onChange: (n: number) => void }) {
  return (
    <label className="text-xs text-muted flex items-center gap-3">
      <span className="w-24">{label}: <span className="text-ink font-mono">{value}</span></span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} />
    </label>
  );
}
