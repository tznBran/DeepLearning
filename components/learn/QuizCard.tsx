"use client";
import { useState } from "react";
import { Check, X } from "lucide-react";
import { cn } from "@/lib/cn";
import { useProgress } from "@/lib/progress-store";
import type { Question } from "@/lib/quiz-data";

export function QuizCard({ id, questions }: { id: string; questions: Question[] }) {
  const [i, setI] = useState(0);
  const [picked, setPicked] = useState<number | null>(null);
  const [correct, setCorrect] = useState(0);
  const [done, setDone] = useState(false);
  const record = useProgress((s) => s.recordQuiz);

  const q = questions[i];

  function choose(idx: number) {
    if (picked !== null) return;
    setPicked(idx);
    if (idx === q.answer) setCorrect((c) => c + 1);
  }

  function next() {
    if (i + 1 >= questions.length) {
      record(id, correct + (picked === q.answer ? 0 : 0), questions.length);
      setDone(true);
    } else {
      setI(i + 1);
      setPicked(null);
    }
  }

  if (done) {
    const pct = Math.round((correct / questions.length) * 100);
    return (
      <div className="card">
        <div className="text-lg font-medium">Result: {correct}/{questions.length} · {pct}%</div>
        <button className="btn mt-3" onClick={() => { setI(0); setPicked(null); setCorrect(0); setDone(false); }}>
          Try again
        </button>
      </div>
    );
  }

  return (
    <div className="card">
      <div className="flex items-center justify-between mb-3">
        <div className="text-xs text-muted">Question {i + 1} / {questions.length}</div>
        <div className="text-xs text-muted">{correct} correct</div>
      </div>
      <div className="text-lg mb-4">{q.q}</div>
      <div className="grid gap-2">
        {q.options.map((opt, idx) => {
          const isPicked = picked === idx;
          const isAnswer = picked !== null && idx === q.answer;
          const isWrong = isPicked && idx !== q.answer;
          return (
            <button
              key={idx}
              onClick={() => choose(idx)}
              className={cn(
                "text-left px-4 py-2 rounded-lg border transition flex items-center gap-2",
                picked === null
                  ? "border-white/10 hover:bg-white/5"
                  : isAnswer
                  ? "border-good/40 bg-good/10"
                  : isWrong
                  ? "border-bad/40 bg-bad/10"
                  : "border-white/5 opacity-60"
              )}
            >
              <span className="flex-1">{opt}</span>
              {isAnswer && <Check className="h-4 w-4 text-good" />}
              {isWrong && <X className="h-4 w-4 text-bad" />}
            </button>
          );
        })}
      </div>
      {picked !== null && (
        <div className="mt-3 text-sm text-muted border-t border-white/5 pt-3">
          <span className="text-ink font-medium">Explanation: </span>
          {q.explain}
        </div>
      )}
      <div className="mt-4 flex justify-end">
        <button className="btn-primary disabled:opacity-50" disabled={picked === null} onClick={next}>
          {i + 1 >= questions.length ? "Finish" : "Next"}
        </button>
      </div>
    </div>
  );
}
