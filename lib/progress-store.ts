"use client";
import { create } from "zustand";
import { persist } from "zustand/middleware";

type State = {
  depth: "simple" | "technical";
  setDepth: (d: "simple" | "technical") => void;
  quizScores: Record<string, { correct: number; total: number }>;
  recordQuiz: (id: string, correct: number, total: number) => void;
  finalScore: number | null;
  setFinalScore: (n: number) => void;
  visitedSections: string[];
  visit: (id: string) => void;
  visitedTopics: string[];
  markVisited: (slug: string) => void;
};

export const useProgress = create<State>()(
  persist(
    (set, get) => ({
      depth: "simple",
      setDepth: (d) => set({ depth: d }),
      quizScores: {},
      recordQuiz: (id, correct, total) =>
        set({ quizScores: { ...get().quizScores, [id]: { correct, total } } }),
      finalScore: null,
      setFinalScore: (n) => set({ finalScore: n }),
      visitedSections: [],
      visit: (id) => {
        const v = get().visitedSections;
        if (!v.includes(id)) set({ visitedSections: [...v, id] });
      },
      visitedTopics: [],
      markVisited: (slug) => {
        const v = get().visitedTopics;
        if (!v.includes(slug)) set({ visitedTopics: [...v, slug] });
      },
    }),
    { name: "transformer-learn" }
  )
);
