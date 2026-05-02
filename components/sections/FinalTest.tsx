"use client";
import { Section } from "@/components/learn/Section";
import { QuizCard } from "@/components/learn/QuizCard";
import { FINAL_TEST } from "@/lib/quiz-data";

export function FinalTest() {
  return (
    <Section
      id="final"
      eyebrow="Test yourself"
      title="Final test"
      subtitle="15+ questions drawn from everything above. Aim for 80%+ for mastery."
    >
      <QuizCard id="final" questions={FINAL_TEST} />
    </Section>
  );
}
