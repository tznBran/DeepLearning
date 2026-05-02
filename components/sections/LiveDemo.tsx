"use client";
import { useState, useRef } from "react";
import { Section, Callout } from "@/components/learn/Section";
import { Loader2, Download, Play, Cpu, AlertTriangle } from "lucide-react";
import { cn } from "@/lib/cn";

type TaskKey = "sentiment" | "generate";

type Task = {
  key: TaskKey;
  title: string;
  description: string;
  model: string;
  sizeNote: string;
  pipelineTask: string;
  example: string;
};

const TASKS: Task[] = [
  {
    key: "sentiment",
    title: "Sentiment analysis (DistilBERT)",
    description:
      "A DistilBERT encoder fine-tuned on SST-2 classifies text as positive or negative. Smaller and faster — good first taste of a real Transformer running in your browser.",
    model: "Xenova/distilbert-base-uncased-finetuned-sst-2-english",
    sizeNote: "≈ 65 MB one-time download",
    pipelineTask: "sentiment-analysis",
    example: "Transformers are genuinely magical.",
  },
  {
    key: "generate",
    title: "Text generation (DistilGPT-2)",
    description:
      "A decoder-only Transformer (GPT-2, distilled) generates text autoregressively — token by token, with a causal mask. This is the architecture family behind ChatGPT.",
    model: "Xenova/distilgpt2",
    sizeNote: "≈ 80 MB one-time download",
    pipelineTask: "text-generation",
    example: "Once upon a time, a small transformer",
  },
];

export function LiveDemo() {
  const [active, setActive] = useState<TaskKey>("sentiment");
  const task = TASKS.find((t) => t.key === active)!;

  const [loading, setLoading] = useState(false);
  const [progress, setProgress] = useState<{ file: string; pct: number } | null>(null);
  const [ready, setReady] = useState<Set<TaskKey>>(new Set());
  const [input, setInput] = useState(task.example);
  const [output, setOutput] = useState<string>("");
  const [error, setError] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const pipelines = useRef<Partial<Record<TaskKey, any>>>({});

  async function loadModel() {
    setError(null);
    setLoading(true);
    setProgress(null);
    try {
      // Dynamic import keeps the 3 MB+ lib out of initial bundle.
      const tr = await import("@xenova/transformers");
      tr.env.allowLocalModels = false;
      tr.env.useBrowserCache = true;
      const pipe = await tr.pipeline(task.pipelineTask as any, task.model, {
        progress_callback: (p: any) => {
          if (p.status === "progress") {
            setProgress({ file: p.file ?? "model", pct: Math.round(p.progress ?? 0) });
          } else if (p.status === "ready") {
            setProgress(null);
          }
        },
      });
      pipelines.current[active] = pipe;
      setReady((s) => new Set(s).add(active));
    } catch (e: any) {
      setError(e?.message ?? String(e));
    } finally {
      setLoading(false);
    }
  }

  async function run() {
    const pipe = pipelines.current[active];
    if (!pipe) return;
    setRunning(true);
    setError(null);
    setOutput("");
    try {
      if (active === "sentiment") {
        const res = await pipe(input);
        const r = Array.isArray(res) ? res[0] : res;
        setOutput(`${r.label}  ·  score ${(r.score * 100).toFixed(1)}%`);
      } else {
        const res = await pipe(input, { max_new_tokens: 40, temperature: 0.8, do_sample: true, top_k: 50 });
        const text = Array.isArray(res) ? res[0]?.generated_text : res?.generated_text;
        setOutput(text ?? "(no output)");
      }
    } catch (e: any) {
      setError(e?.message ?? String(e));
    } finally {
      setRunning(false);
    }
  }

  const isReady = ready.has(active);

  return (
    <Section
      id="live-demo"
      eyebrow="The real thing"
      title="Run a real Transformer in your browser"
      subtitle="Everything you've learned, applied to an actual pretrained model. Runs entirely on your device via WebAssembly — no server, no API key."
      subtitleTechnical="Powered by transformers.js + ONNX Runtime Web (WASM backend). Models are fetched from the Hugging Face CDN on first use and cached in your browser for next time."
    >
      <div className="grid md:grid-cols-[1fr_2fr] gap-4">
        <div className="card">
          <div className="text-xs uppercase tracking-widest text-muted mb-3">Pick a task</div>
          <div className="flex flex-col gap-2">
            {TASKS.map((t) => (
              <button
                key={t.key}
                onClick={() => {
                  setActive(t.key);
                  setInput(t.example);
                  setOutput("");
                  setError(null);
                }}
                className={cn(
                  "text-left px-3 py-2 rounded-lg border text-sm transition",
                  active === t.key
                    ? "border-accent/60 bg-accent/10 shadow-glow"
                    : "border-white/10 hover:bg-white/5"
                )}
              >
                <div className="font-medium">{t.title}</div>
                <div className="text-xs text-muted mt-1">{t.sizeNote}</div>
              </button>
            ))}
          </div>

          <Callout kind="warn" title="Heads up">
            <div className="flex items-start gap-2">
              <AlertTriangle className="h-4 w-4 text-warn mt-0.5 shrink-0" />
              <span>
                First load downloads the model weights. After that they're cached and loads are instant. On slower
                connections this can take a minute or two.
              </span>
            </div>
          </Callout>
        </div>

        <div className="card">
          <div className="mb-3">
            <div className="text-lg font-medium">{task.title}</div>
            <div className="text-sm text-muted mt-1 leading-relaxed">{task.description}</div>
            <div className="mt-2 text-xs font-mono text-muted">model: {task.model}</div>
          </div>

          <div className="rounded-lg border border-white/10 bg-panel2/40 p-3 mb-3 flex items-center gap-3 text-sm">
            <Cpu className="h-4 w-4 text-accent2" />
            {isReady ? (
              <span className="text-good">Model loaded. Ready to run.</span>
            ) : loading ? (
              <span>
                Downloading…
                {progress && (
                  <span className="text-muted"> {progress.file} — {progress.pct}%</span>
                )}
              </span>
            ) : (
              <span className="text-muted">Not loaded yet. Click the button to fetch weights (runs entirely in your browser).</span>
            )}
          </div>

          {loading && progress && (
            <div className="h-2 rounded bg-white/10 overflow-hidden mb-3">
              <div className="h-full bg-gradient-to-r from-accent to-accent2 transition-all" style={{ width: `${progress.pct}%` }} />
            </div>
          )}

          <div className="flex gap-2 mb-3">
            {!isReady ? (
              <button className="btn-primary" onClick={loadModel} disabled={loading}>
                {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Download className="h-4 w-4" />}
                {loading ? "Loading…" : "Load model"}
              </button>
            ) : (
              <button className="btn-primary" onClick={run} disabled={running || !input.trim()}>
                {running ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
                {running ? "Running…" : "Run"}
              </button>
            )}
          </div>

          <label className="block">
            <div className="text-xs text-muted mb-1">
              {active === "generate" ? "Prompt" : "Input text"}
            </div>
            <textarea
              value={input}
              onChange={(e) => setInput(e.target.value)}
              rows={active === "generate" ? 3 : 2}
              className="w-full px-3 py-2 rounded-lg bg-panel2 border border-white/10 focus:outline-none focus:border-accent/50 font-mono text-sm"
            />
          </label>

          {output && (
            <div className="mt-3 rounded-lg border border-accent/30 bg-accent/5 p-3">
              <div className="text-xs uppercase tracking-widest text-accent2/80 mb-1">Output</div>
              <div className="text-sm whitespace-pre-wrap font-mono">{output}</div>
            </div>
          )}

          {error && (
            <div className="mt-3 rounded-lg border border-bad/40 bg-bad/10 p-3 text-sm text-bad">
              Error: {error}
            </div>
          )}
        </div>
      </div>

      <div className="grid md:grid-cols-3 gap-4 mt-4">
        <Callout kind="info" title="How it works">
          transformers.js loads an ONNX-exported version of the model and runs it with ONNX Runtime Web's WASM
          backend (WebGPU if available). Everything — tokenizer, model weights, inference — happens in your tab.
        </Callout>
        <Callout kind="tip" title="Connecting it to the lesson">
          Sentiment uses an <em>encoder-only</em> Transformer (like BERT). Text generation uses a{" "}
          <em>decoder-only</em> Transformer (like GPT). The original paper introduced the full encoder–decoder;
          today both halves are used separately too.
        </Callout>
        <Callout kind="info" title="Privacy">
          Nothing you type is sent to a server. The model files come from Hugging Face the first time you load,
          then live in your browser's cache.
        </Callout>
      </div>
    </Section>
  );
}
