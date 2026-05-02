"use client";
import { cn } from "@/lib/cn";
import { useProgress } from "@/lib/progress-store";

export function Section({
  id,
  eyebrow,
  title,
  subtitle,
  subtitleTechnical,
  children,
  className,
}: {
  id: string;
  eyebrow?: string;
  title: string;
  subtitle?: string;
  subtitleTechnical?: string;
  children: React.ReactNode;
  className?: string;
}) {
  const depth = useProgress((s) => s.depth);
  const sub = depth === "technical" && subtitleTechnical ? subtitleTechnical : subtitle;
  return (
    <section id={id} className={cn("section-anchor", className)}>
      <div className="mb-6">
        {eyebrow && <div className="text-xs uppercase tracking-widest text-accent2/80 mb-1">{eyebrow}</div>}
        <h2 className="text-3xl md:text-4xl font-semibold tracking-tight">{title}</h2>
        {sub && <p className="text-muted mt-2 max-w-3xl">{sub}</p>}
      </div>
      {children}
    </section>
  );
}

export function Callout({
  kind = "info",
  title,
  children,
}: {
  kind?: "info" | "tip" | "warn";
  title?: string;
  children: React.ReactNode;
}) {
  const palette = {
    info: "border-accent/30 bg-accent/5",
    tip: "border-good/30 bg-good/5",
    warn: "border-warn/30 bg-warn/5",
  }[kind];
  return (
    <div className={cn("rounded-xl border p-4 text-sm", palette)}>
      {title && <div className="font-medium mb-1">{title}</div>}
      <div className="text-muted leading-relaxed">{children}</div>
    </div>
  );
}

export function Analogy({ children }: { children: React.ReactNode }) {
  return (
    <div className="rounded-xl border border-white/10 bg-gradient-to-br from-accent/10 to-accent2/5 p-4">
      <div className="text-xs uppercase tracking-widest text-accent2/80 mb-1">Layman analogy</div>
      <div className="text-ink">{children}</div>
    </div>
  );
}
