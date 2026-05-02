"use client";
import { useState, useRef } from "react";
import { Loader2, Download, Play, Cpu, Upload, AlertTriangle } from "lucide-react";
import { Callout } from "@/components/learn/Section";

const SAMPLE_IMAGES = [
  { url: "https://images.unsplash.com/photo-1574158622682-e40e69881006?w=400&h=400&fit=crop", caption: "Cat" },
  { url: "https://images.unsplash.com/photo-1552053831-71594a27632d?w=400&h=400&fit=crop", caption: "Dog" },
  { url: "https://images.unsplash.com/photo-1490750967868-88aa4486c946?w=400&h=400&fit=crop", caption: "Flower" },
  { url: "https://images.unsplash.com/photo-1494976388531-d1058494cdd8?w=400&h=400&fit=crop", caption: "Car" },
];

export function ResNetClassifier() {
  const [loading, setLoading] = useState(false);
  const [progress, setProgress] = useState<{ file: string; pct: number } | null>(null);
  const [ready, setReady] = useState(false);
  const [imgUrl, setImgUrl] = useState<string>(SAMPLE_IMAGES[0].url);
  const [predictions, setPredictions] = useState<{ label: string; score: number }[] | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const pipeRef = useRef<any>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  async function loadModel() {
    setError(null);
    setLoading(true);
    setProgress(null);
    try {
      const tr = await import("@xenova/transformers");
      tr.env.allowLocalModels = false;
      tr.env.useBrowserCache = true;
      const pipe = await tr.pipeline("image-classification", "Xenova/resnet-50", {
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
    setPredictions(null);
    try {
      const out = await pipeRef.current(imgUrl, { topk: 5 });
      setPredictions(out.map((r: any) => ({ label: r.label, score: r.score })));
    } catch (e: any) {
      setError(e?.message ?? String(e));
    } finally {
      setRunning(false);
    }
  }

  function onFile(e: React.ChangeEvent<HTMLInputElement>) {
    const f = e.target.files?.[0];
    if (!f) return;
    const reader = new FileReader();
    reader.onload = (ev) => setImgUrl(String(ev.target?.result));
    reader.readAsDataURL(f);
    setPredictions(null);
  }

  return (
    <div className="card">
      <div className="rounded-lg border border-white/10 bg-panel2/40 p-3 mb-3 flex items-center gap-3 text-sm">
        <Cpu className="h-4 w-4 text-accent2" />
        {ready ? <span className="text-good">ResNet-50 loaded. Ready.</span> :
          loading ? <span>Downloading… {progress && <span className="text-muted">{progress.file} — {progress.pct}%</span>}</span> :
          <span className="text-muted">≈ 100 MB one-time download. Runs entirely in your browser.</span>}
      </div>
      {loading && progress && (
        <div className="h-2 rounded bg-white/10 overflow-hidden mb-3">
          <div className="h-full bg-gradient-to-r from-accent to-accent2 transition-all" style={{ width: `${progress.pct}%` }} />
        </div>
      )}

      <div className="flex flex-wrap gap-2 mb-3">
        {!ready ? (
          <button className="btn-primary" onClick={loadModel} disabled={loading}>
            {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Download className="h-4 w-4" />}
            {loading ? "Loading…" : "Load ResNet-50"}
          </button>
        ) : (
          <>
            <button className="btn-primary" onClick={run} disabled={running}>
              {running ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
              {running ? "Classifying…" : "Classify"}
            </button>
            <input ref={fileRef} type="file" accept="image/*" onChange={onFile} className="hidden" />
            <button className="btn" onClick={() => fileRef.current?.click()}>
              <Upload className="h-4 w-4" /> Upload your own
            </button>
          </>
        )}
      </div>

      <div className="grid md:grid-cols-[1fr_1.2fr] gap-3">
        <div>
          <div className="text-xs text-muted mb-1">Image</div>
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            src={imgUrl}
            alt="input"
            crossOrigin="anonymous"
            className="rounded-lg border border-white/10 max-h-72 object-contain w-full bg-black/20"
          />
          <div className="grid grid-cols-4 gap-1 mt-2">
            {SAMPLE_IMAGES.map((s) => (
              <button
                key={s.url}
                onClick={() => { setImgUrl(s.url); setPredictions(null); }}
                className="rounded border border-white/10 hover:border-accent/50 overflow-hidden"
                title={s.caption}
              >
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={s.url} alt={s.caption} className="h-12 w-full object-cover" crossOrigin="anonymous" />
              </button>
            ))}
          </div>
        </div>
        <div>
          <div className="text-xs uppercase tracking-widest text-accent2/80 mb-2">Top 5 predictions</div>
          {predictions ? (
            <div className="space-y-2">
              {predictions.map((p, i) => (
                <div key={i} className="flex items-center gap-3">
                  <div className="text-sm w-40 truncate" title={p.label}>{p.label}</div>
                  <div className="flex-1 h-2 rounded bg-white/10 overflow-hidden">
                    <div className="h-full bg-gradient-to-r from-accent to-accent2" style={{ width: `${p.score * 100}%` }} />
                  </div>
                  <div className="text-xs text-muted font-mono w-12 text-right">{(p.score * 100).toFixed(1)}%</div>
                </div>
              ))}
            </div>
          ) : (
            <div className="text-sm text-muted italic">
              {ready ? "Click Classify to run the model on the image." : "Load the model to begin."}
            </div>
          )}
        </div>
      </div>

      {error && (
        <div className="mt-3 rounded-lg border border-bad/40 bg-bad/10 p-3 text-sm text-bad flex items-center gap-2">
          <AlertTriangle className="h-4 w-4" /> {error}
        </div>
      )}

      {!ready && !loading && (
        <div className="mt-3">
          <Callout kind="info" title="What you'll see">
            ResNet-50 was trained on ImageNet (1000 classes). Its predictions are over those 1000 fine-grained
            categories, so don't be surprised if it picks a specific dog breed instead of just "dog".
          </Callout>
        </div>
      )}
    </div>
  );
}
