"use client";
import Link from "next/link";
import { Clock, Lock, Check, ArrowRight } from "lucide-react";
import { type Topic, CATEGORIES, topicBySlug } from "@/lib/topics";
import { useProgress } from "@/lib/progress-store";
import { cn } from "@/lib/cn";

export function TopicCard({ topic }: { topic: Topic }) {
  const visited = useProgress((s) => s.visitedTopics.includes(topic.slug));
  const cat = CATEGORIES[topic.category];
  const soon = topic.status === "soon";
  const Card = soon ? "div" : Link;
  return (
    <Card
      // @ts-expect-error: href only when Link
      href={soon ? undefined : `/learn/${topic.slug}`}
      className={cn(
        "card relative overflow-hidden transition group",
        soon
          ? "opacity-60 cursor-not-allowed"
          : "hover:shadow-glow hover:border-accent/40 hover:-translate-y-0.5"
      )}
    >
      <div className={cn("absolute inset-0 -z-0 bg-gradient-to-br opacity-30", cat.color)} />
      <div className="relative">
        <div className="flex items-start justify-between gap-3 mb-3">
          <div className="flex items-center gap-2">
            <span className="text-2xl">{topic.emoji}</span>
            <div>
              <div className="text-[11px] uppercase tracking-widest text-muted">{cat.label} · {topic.year}</div>
              <div className="text-lg font-medium leading-tight">{topic.title}</div>
            </div>
          </div>
          {soon ? (
            <span className="text-[10px] uppercase tracking-widest px-2 py-1 rounded-full border border-white/10 text-muted inline-flex items-center gap-1">
              <Lock className="h-3 w-3" /> Soon
            </span>
          ) : visited ? (
            <span className="text-[10px] uppercase tracking-widest px-2 py-1 rounded-full bg-good/15 text-good inline-flex items-center gap-1">
              <Check className="h-3 w-3" /> Visited
            </span>
          ) : (
            <span className="text-[10px] uppercase tracking-widest px-2 py-1 rounded-full bg-accent/15 text-accent">
              Open
            </span>
          )}
        </div>
        <p className="text-sm text-muted leading-relaxed min-h-[2.5em]">{topic.tagline}</p>
        <div className="flex flex-wrap items-center gap-2 mt-4 text-[11px] text-muted">
          <span className="inline-flex items-center gap-1">
            <Clock className="h-3 w-3" /> ~{topic.readMinutes} min
          </span>
          <span>·</span>
          <span title={`Difficulty ${topic.difficulty}/3`} className="inline-flex items-center gap-0.5">
            {[1, 2, 3].map((i) => (
              <span key={i} className={cn("h-1.5 w-1.5 rounded-full", i <= topic.difficulty ? "bg-accent" : "bg-white/10")} />
            ))}
          </span>
          {topic.prerequisites.length > 0 && (
            <>
              <span>·</span>
              <span>
                Prereq:{" "}
                {topic.prerequisites
                  .map((p) => topicBySlug(p)?.shortTitle ?? p)
                  .join(", ")}
              </span>
            </>
          )}
          {!soon && (
            <span className="ml-auto inline-flex items-center gap-1 text-accent group-hover:translate-x-0.5 transition">
              Read <ArrowRight className="h-3 w-3" />
            </span>
          )}
        </div>
      </div>
    </Card>
  );
}
