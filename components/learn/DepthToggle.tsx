"use client";
import { useProgress } from "@/lib/progress-store";
import { cn } from "@/lib/cn";

export function DepthToggle() {
  const depth = useProgress((s) => s.depth);
  const setDepth = useProgress((s) => s.setDepth);
  return (
    <div
      className="inline-flex p-1 rounded-lg border border-white/10 bg-white/5 text-xs"
      title="Simple hides math and shows analogies; Technical adds equations, parameter breakdowns, and implementation notes."
    >
      {(["simple", "technical"] as const).map((d) => (
        <button
          key={d}
          onClick={() => setDepth(d)}
          className={cn(
            "px-3 py-1 rounded-md capitalize transition",
            depth === d ? "bg-accent text-white" : "text-muted hover:text-ink"
          )}
        >
          {d}
        </button>
      ))}
    </div>
  );
}

export function SimpleOnly({ children }: { children: React.ReactNode }) {
  const depth = useProgress((s) => s.depth);
  if (depth !== "simple") return null;
  return <>{children}</>;
}
export function TechnicalOnly({ children }: { children: React.ReactNode }) {
  const depth = useProgress((s) => s.depth);
  if (depth !== "technical") return null;
  return <>{children}</>;
}
