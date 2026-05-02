"use client";
import { useState, useRef } from "react";
import { Loader2, Download, Play, Cpu, AlertTriangle } from "lucide-react";
import { Callout } from "@/components/learn/Section";

export function BERTMLMDemo() {
  const [loading, setLoading] = useState(false);
  const [progress, setProgress] = useState<{ file: string; pct: number } | null>(null);
  const [ready, setReady] = useState(false);
  const [text, setText] = useState("The quick brown [MASK] jumps over the lazy dog.");
  const [predictions, setPredictions] = useState<{ token: string; score: number }[] | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const pipeRef = useRef<any>(null);

  async function loadModel() {
    setError(null);
    setLoading(true);
    setProgress(null);
    try {
      const tr = await import("@xenova/transformers");
      tr.env.allowLocalModels = false;
      tr.env.useBrowserCache = true;
      const pipe = await tr.pipeline("fill-mask", "Xenova/bert-base-uncased", {
        progress_callback: (p: any) => {
          if (p.status === "progress") {
            setProgress({ file: p.file ?? "model", pct: Math.round(p.progress ?? 0) });
          } else if (p.status === "ready") {
            setProgress(null);
          }
        },
      });
      pipeRef.current = pipe;
      setReady(true);
    } catch (e: any) {
      setError(e?.message ?? String(e));
    } finally {
      setLoading(false);
    }
  }

  async function run() {
    if (!pipeRef.current) return;
    if (!text.includes("[MASK]")) {
      setError("Add a [MASK] token somewhere in the sentence.");
      return;
    }
    setRunning(true);
    setError(null);
    setPredictions(null);
    try {
      const out = await pipeRef.current(text, { topk: 5 });
      // out is array (when one mask) of { token_str, score }
      const arr = Array.isArray(out[0]) ? out[0] : out;
      setPredictions(arr.map((r: any) => ({ token: r.token_str, score: r.score })));
    } catch (e: any) {
      setError(e?.message ?? String(e));
    } finally {
      setRunning(false);
    }
  }

  return (
    <div className="card">
      <div className="rounded-lg border border-white/10 bg-panel2/40 p-3 mb-3 flex items-center gap-3 text-sm">
        <Cpu className="h-4 w-4 text-accent2" />
        {ready ? <span className="text-good">BERT-base loaded. Ready.</span> :
          loading ? <span>Downloading… {progress && <span className="text-muted">{progress.file} — {progress.pct}%</span>}</span> :
          <span className="text-muted">≈ 110 MB one-time download. Runs entirely in your browser.</span>}
      </div>
      {loading && progress && (
        <div className="h-2 rounded bg-white/10 overflow-hidden mb-3">
          <div className="h-full bg-gradient-to-r from-accent to-accent2 transition-all" style={{ width: `${progress.pct}%` }} />
        </div>
      )}

      <div className="flex gap-2 mb-3">
        {!ready ? (
          <button className="btn-primary" onClick={loadModel} disabled={loading}>
            {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Download className="h-4 w-4" />}
            {loading ? "Loading…" : "Load BERT"}
          </button>
        ) : (
          <button className="btn-primary" onClick={run} disabled={running}>
            {running ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
            {running ? "Predicting…" : "Predict [MASK]"}
          </button>
        )}
      </div>

      <label className="block">
        <div className="text-xs text-muted mb-1">Sentence (use <span className="kbd">[MASK]</span> exactly once)</div>
        <textarea
          value={text}
          onChange={(e) => setText(e.target.value)}
          rows={2}
          className="w-full px-3 py-2 rounded-lg bg-panel2 border border-white/10 focus:outline-none focus:border-accent/50 font-mono text-sm"
        />
      </label>

      <div className="mt-3 grid grid-cols-2 gap-2 text-xs">
        {[
          "The capital of France is [MASK].",
          "I'd like a [MASK] of coffee, please.",
          "She is a renowned [MASK] who studied at Harvard.",
          "Despite the rain, we still went for a [MASK].",
        ].map((s) => (
          <button key={s} className="btn justify-start text-left" onClick={() => setText(s)}>
            {s}
          </button>
        ))}
      </div>

      {predictions && (
        <div className="mt-4">
          <div className="text-xs uppercase tracking-widest text-accent2/80 mb-2">Top 5 predictions</div>
          <div className="space-y-2">
            {predictions.map((p, i) => (
              <div key={i} className="flex items-center gap-3">
                <div className="font-mono text-sm w-32 truncate">{p.token}</div>
                <div className="flex-1 h-2 rounded bg-white/10 overflow-hidden">
                  <div className="h-full bg-gradient-to-r from-accent to-accent2" style={{ width: `${p.score * 100}%` }} />
                </div>
                <div className="text-xs text-muted font-mono w-12 text-right">{(p.score * 100).toFixed(1)}%</div>
              </div>
            ))}
          </div>
        </div>
      )}

      {error && (
        <div className="mt-3 rounded-lg border border-bad/40 bg-bad/10 p-3 text-sm text-bad flex items-center gap-2">
          <AlertTriangle className="h-4 w-4" /> {error}
        </div>
      )}

      {!ready && !loading && (
        <Callout kind="info" title="What you'll see">
          BERT looks at left <em>and</em> right context, then assigns a probability to every word in its vocabulary
          for the masked position. Try the example with "[MASK] jumps over the lazy dog" — "fox" should win, not
          because BERT has memorized this exact sentence, but because the surrounding words make "fox" most likely.
        </Callout>
      )}
    </div>
  );
}
