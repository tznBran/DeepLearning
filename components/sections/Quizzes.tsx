"use client";
import { Section } from "@/components/learn/Section";
import { QuizCard } from "@/components/learn/QuizCard";
import { QUIZZES } from "@/lib/quiz-data";

export function Quizzes() {
  return (
    <Section
      id="quizzes"
      eyebrow="Practice"
      title="Mini-quizzes by topic"
      subtitle="Short checks for understanding. Your best scores are saved locally."
    >
      <div className="grid md:grid-cols-2 gap-4">
        <div>
          <div className="text-sm text-muted mb-2">Intro / motivation</div>
          <QuizCard id="intro" questions={QUIZZES.intro} />
        </div>
        <div>
          <div className="text-sm text-muted mb-2">Multi-head attention</div>
          <QuizCard id="multihead" questions={QUIZZES.multihead} />
        </div>
      </div>
    </Section>
  );
}
