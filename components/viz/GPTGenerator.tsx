"use client";
import { useState, useRef } from "react";
import { Loader2, Download, Play, Cpu, AlertTriangle, Square } from "lucide-react";
import { Callout } from "@/components/learn/Section";

export function GPTGenerator() {
  const [loading, setLoading] = useState(false);
  const [progress, setProgress] = useState<{ file: string; pct: number } | null>(null);
  const [ready, setReady] = useState(false);
  const [prompt, setPrompt] = useState("Once upon a time, in a forest far away,");
  const [out, setOut] = useState("");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [temperature, setTemperature] = useState(0.8);
  const [topK, setTopK] = useState(50);
  const [maxTokens, setMaxTokens] = useState(60);
  const pipeRef = useRef<any>(null);
  const abortRef = useRef<boolean>(false);

  async function loadModel() {
    setError(null);
    setLoading(true);
    setProgress(null);
    try {
      const tr = await import("@xenova/transformers");
      tr.env.allowLocalModels = false;
      tr.env.useBrowserCache = true;
      const pipe = await tr.pipeline("text-generation", "Xenova/gpt2", {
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
    setRunning(true);
    setError(null);
    setOut(prompt);
    abortRef.current = false;
    try {
      const res = await pipeRef.current(prompt, {
        max_new_tokens: maxTokens,
        do_sample: true,
        temperature,
        top_k: topK,
        callback_function: (beams: any[]) => {
          if (abortRef.current) return;
          const first = beams[0];
          if (first?.output_token_ids) {
            const text = pipeRef.current.tokenizer.decode(first.output_token_ids, { skip_special_tokens: true });
            setOut(text);
          }
        },
      });
      if (!abortRef.current) {
        const final = Array.isArray(res) ? res[0] : res;
        if (final?.generated_text) setOut(final.generated_text);
      }
    } catch (e: any) {
      if (!abortRef.current) setError(e?.message ?? String(e));
    } finally {
      setRunning(false);
    }
  }

  function stop() {
    abortRef.current = true;
    setRunning(false);
  }

  return (
    <div className="card">
      <div className="rounded-lg border border-white/10 bg-panel2/40 p-3 mb-3 flex items-center gap-3 text-sm">
        <Cpu className="h-4 w-4 text-accent2" />
        {ready ? <span className="text-good">GPT-2 (124M) loaded. Ready.</span> :
          loading ? <span>Downloading… {progress && <span className="text-muted">{progress.file} — {progress.pct}%</span>}</span> :
          <span className="text-muted">≈ 120 MB one-time download. Generates tokens locally in your browser.</span>}
      </div>
      {loading && progress && (
        <div className="h-2 rounded bg-white/10 overflow-hidden mb-3">
          <div className="h-full bg-gradient-to-r from-accent to-accent2 transition-all" style={{ width: `${progress.pct}%` }} />
        </div>
      )}

      <div className="grid md:grid-cols-[2fr_1fr] gap-4">
        <div className="space-y-3">
          <label className="block">
            <div className="text-xs text-muted mb-1">Prompt</div>
            <textarea
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              rows={3}
              className="w-full px-3 py-2 rounded-lg bg-panel2 border border-white/10 focus:outline-none focus:border-accent/50 font-mono text-sm"
            />
          </label>

          <div className="flex flex-wrap gap-2">
            {!ready ? (
              <button className="btn-primary" onClick={loadModel} disabled={loading}>
                {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Download className="h-4 w-4" />}
                {loading ? "Loading…" : "Load GPT-2"}
              </button>
            ) : (
              <>
                <button className="btn-primary" onClick={run} disabled={running}>
                  {running ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
                  {running ? "Generating…" : "Generate"}
                </button>
                {running && (
                  <button className="btn" onClick={stop}>
                    <Square className="h-4 w-4" /> Stop
                  </button>
                )}
              </>
            )}
          </div>

          <div className="grid grid-cols-2 gap-2 text-xs">
            {[
              "The best way to train a neural network is",
              "Scientists were surprised to discover",
              "Dear diary, today I",
              "In a shocking turn of events,",
            ].map((s) => (
              <button key={s} className="btn justify-start text-left" onClick={() => setPrompt(s)}>{s}</button>
            ))}
          </div>
        </div>

        <div className="space-y-3">
          <KnobSlider label="Temperature" v={temperature} setV={setTemperature} min={0.1} max={1.5} step={0.05} />
          <KnobSlider label="Top-k" v={topK} setV={setTopK} min={1} max={100} step={1} />
          <KnobSlider label="Max new tokens" v={maxTokens} setV={setMaxTokens} min={10} max={150} step={5} />
        </div>
      </div>

      {(out || running) && (
        <div className="mt-4">
          <div className="text-xs uppercase tracking-widest text-accent2/80 mb-2">Output</div>
          <div className="rounded-lg border border-white/10 bg-panel2/40 p-3 font-mono text-sm leading-relaxed whitespace-pre-wrap min-h-[60px]">
            <span className="text-muted">{prompt}</span>
            <span className="text-ink">{out.startsWith(prompt) ? out.slice(prompt.length) : out}</span>
            {running && <span className="inline-block w-2 h-4 bg-accent animate-pulse ml-0.5 align-middle" />}
          </div>
        </div>
      )}

      {error && (
        <div className="mt-3 rounded-lg border border-bad/40 bg-bad/10 p-3 text-sm text-bad flex items-center gap-2">
          <AlertTriangle className="h-4 w-4" /> {error}
        </div>
      )}

      {!ready && !loading && (
        <div className="mt-3">
          <Callout kind="info" title="What you'll see">
            GPT-2 (124M params, 2019) is small by modern standards but large enough to feel magical. It generates
            tokens one at a time, each conditional on all previous tokens — the full autoregressive loop.
          </Callout>
        </div>
      )}
    </div>
  );
}

function KnobSlider({ label, v, setV, min, max, step }: {
  label: string; v: number; setV: (n: number) => void; min: number; max: number; step: number;
}) {
  return (
    <label className="block">
      <div className="text-xs text-muted mb-1 flex justify-between">
        <span>{label}</span>
        <span className="font-mono text-ink">{step < 1 ? v.toFixed(2) : v}</span>
      </div>
      <input
        type="range" min={min} max={max} step={step} value={v}
        onChange={(e) => setV(Number(e.target.value))}
        className="w-full"
      />
    </label>
  );
}
