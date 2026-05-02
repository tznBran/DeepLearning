"use client";
import { useState, useMemo } from "react";
import Link from "next/link";
import { TopicCard } from "./TopicCard";
import { TOPICS, CATEGORIES, LEARNING_PATHS, type TopicCategory } from "@/lib/topics";
import { useProgress } from "@/lib/progress-store";
import { Search, Sparkles, ArrowRight } from "lucide-react";
import { cn } from "@/lib/cn";

const ALL: TopicCategory | "all" = "all";

export function Landing() {
  const [cat, setCat] = useState<TopicCategory | "all">("all");
  const [diff, setDiff] = useState<0 | 1 | 2 | 3>(0);
  const [q, setQ] = useState("");
  const visited = useProgress((s) => s.visitedTopics);

  const filtered = useMemo(() => {
    return TOPICS.filter((t) => {
      if (cat !== "all" && t.category !== cat) return false;
      if (diff !== 0 && t.difficulty !== diff) return false;
      if (q.trim()) {
        const needle = q.toLowerCase();
        return (
          t.title.toLowerCase().includes(needle) ||
          t.tagline.toLowerCase().includes(needle) ||
          t.shortTitle.toLowerCase().includes(needle)
        );
      }
      return true;
    });
  }, [cat, diff, q]);

  const totalAvailable = TOPICS.filter((t) => t.status === "available").length;
  const visitedCount = TOPICS.filter((t) => visited.includes(t.slug) && t.status === "available").length;

  return (
    <div className="space-y-12">
      {/* Hero */}
      <section className="grid-bg rounded-3xl border border-white/5 p-6 md:p-12">
        <div className="max-w-3xl">
          <div className="chip mb-4">
            <Sparkles className="h-3 w-3" /> Interactive deep learning lessons
          </div>
          <h1 className="text-4xl md:text-6xl font-semibold tracking-tight leading-[1.05]">
            Learn the architectures
            <br />
            <span className="bg-gradient-to-r from-accent to-accent2 bg-clip-text text-transparent">
              behind modern AI.
            </span>
          </h1>
          <p className="text-muted mt-5 text-lg leading-relaxed">
            One lesson per architecture. Each one comes with editable matrices, live visualizations,
            hyperparameter sandboxes, drag-and-drop puzzles, and quizzes. Pick a topic, click in,
            start playing.
          </p>
          <div className="mt-5 flex items-center gap-3 text-sm text-muted">
            <div className="h-2 rounded bg-white/10 overflow-hidden flex-1 max-w-xs">
              <div
                className="h-full bg-gradient-to-r from-accent to-accent2"
                style={{ width: `${(visitedCount / totalAvailable) * 100}%` }}
              />
            </div>
            <span>
              {visitedCount} / {totalAvailable} topics visited
            </span>
          </div>
        </div>
      </section>

      {/* Filters */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-center gap-2">
          <FilterChip active={cat === "all"} onClick={() => setCat("all")}>
            All
          </FilterChip>
          {(Object.keys(CATEGORIES) as TopicCategory[]).map((c) => (
            <FilterChip key={c} active={cat === c} onClick={() => setCat(c)}>
              {CATEGORIES[c].label}
            </FilterChip>
          ))}
          <span className="mx-2 text-muted">·</span>
          {[0, 1, 2, 3].map((d) => (
            <FilterChip key={d} active={diff === d} onClick={() => setDiff(d as 0 | 1 | 2 | 3)}>
              {d === 0 ? "Any difficulty" : `${"●".repeat(d)}${"○".repeat(3 - d)}`}
            </FilterChip>
          ))}
          <div className="ml-auto relative">
            <Search className="absolute left-2.5 top-1/2 -translate-y-1/2 h-3.5 w-3.5 text-muted" />
            <input
              value={q}
              onChange={(e) => setQ(e.target.value)}
              placeholder="Search topics…"
              className="pl-8 pr-3 py-1.5 text-sm rounded-lg bg-panel2 border border-white/10 focus:outline-none focus:border-accent/50 w-48"
            />
          </div>
        </div>

        {/* Grid */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {filtered.map((t) => (
            <TopicCard key={t.slug} topic={t} />
          ))}
          {filtered.length === 0 && (
            <div className="col-span-full text-center text-muted py-12">No topics match those filters.</div>
          )}
        </div>
      </section>

      {/* Learning paths */}
      <section className="space-y-4">
        <div>
          <div className="text-xs uppercase tracking-widest text-accent2/80 mb-1">Suggested paths</div>
          <h2 className="text-2xl md:text-3xl font-semibold tracking-tight">Curated learning tracks</h2>
          <p className="text-muted mt-1 max-w-2xl">
            Not sure where to start? Follow one of these sequences. Greyed-out steps are coming soon.
          </p>
        </div>
        <div className="grid md:grid-cols-2 gap-4">
          {LEARNING_PATHS.map((p) => (
            <PathCard key={p.id} path={p} />
          ))}
        </div>
      </section>

      <footer className="text-center text-xs text-muted py-8 border-t border-white/5">
        Built by curious humans. All papers cited inline. Quiz answers checked, but bring your skepticism.
      </footer>
    </div>
  );
}

function FilterChip({
  active,
  onClick,
  children,
}: {
  active?: boolean;
  onClick?: () => void;
  children: React.ReactNode;
}) {
  return (
    <button
      onClick={onClick}
      className={cn(
        "px-3 py-1.5 rounded-full text-xs border transition",
        active
          ? "bg-accent/20 border-accent/50 text-ink"
          : "border-white/10 text-muted hover:text-ink hover:bg-white/5"
      )}
    >
      {children}
    </button>
  );
}

function PathCard({ path }: { path: { id: string; title: string; description: string; topics: string[] } }) {
  return (
    <div className="card">
      <div className="text-lg font-medium mb-1">{path.title}</div>
      <div className="text-sm text-muted mb-3">{path.description}</div>
      <ol className="space-y-2">
        {path.topics.map((slug, i) => {
          const t = TOPICS.find((x) => x.slug === slug);
          if (!t) return null;
          const soon = t.status === "soon";
          const Inner = (
            <div
              className={cn(
                "flex items-center gap-3 px-3 py-2 rounded-lg border transition",
                soon
                  ? "border-white/5 bg-white/[0.02] opacity-60"
                  : "border-white/10 bg-panel2/40 hover:bg-panel2 hover:border-accent/40"
              )}
            >
              <span className="text-xs font-mono text-muted w-5 text-right">{i + 1}.</span>
              <span className="text-xl">{t.emoji}</span>
              <span className="text-sm font-medium flex-1">{t.title}</span>
              {soon ? (
                <span className="text-[10px] uppercase tracking-widest text-muted">Soon</span>
              ) : (
                <ArrowRight className="h-3.5 w-3.5 text-muted" />
              )}
            </div>
          );
          return (
            <li key={slug}>
              {soon ? Inner : <Link href={`/learn/${slug}`}>{Inner}</Link>}
            </li>
          );
        })}
      </ol>
    </div>
  );
}
