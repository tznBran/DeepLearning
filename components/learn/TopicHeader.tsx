"use client";
import Link from "next/link";
import { ArrowLeft, Clock, BookOpen } from "lucide-react";
import { topicBySlug, CATEGORIES } from "@/lib/topics";
import { useEffect } from "react";
import { useProgress } from "@/lib/progress-store";

export function TopicHeader({ slug }: { slug: string }) {
  const topic = topicBySlug(slug);
  const markVisited = useProgress((s) => s.markVisited);
  useEffect(() => {
    if (topic) markVisited(topic.slug);
  }, [topic, markVisited]);
  if (!topic) return null;
  const cat = CATEGORIES[topic.category];
  return (
    <div className="-mt-2">
      <div className="flex flex-wrap items-center gap-3 text-xs text-muted">
        <Link href="/" className="inline-flex items-center gap-1 hover:text-ink">
          <ArrowLeft className="h-3.5 w-3.5" /> All topics
        </Link>
        <span>·</span>
        <span className={`px-2 py-0.5 rounded-full bg-gradient-to-r ${cat.color} text-ink/90`}>{cat.label}</span>
        <span className="inline-flex items-center gap-1">
          <Clock className="h-3.5 w-3.5" /> ~{topic.readMinutes} min
        </span>
        <span className="inline-flex items-center gap-1">
          <BookOpen className="h-3.5 w-3.5" /> {topic.year}
        </span>
        {topic.prerequisites.length > 0 && (
          <span className="inline-flex items-center gap-1">
            Prereqs:
            {topic.prerequisites.map((p) => (
              <Link key={p} href={`/learn/${p}`} className="px-1.5 py-0.5 rounded bg-white/5 hover:bg-white/10 text-ink/80">
                {topicBySlug(p)?.shortTitle ?? p}
              </Link>
            ))}
          </span>
        )}
      </div>
    </div>
  );
}
