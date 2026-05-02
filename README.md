# The Transformer, Explained — Interactive Guide

An interactive web tutorial for the Transformer architecture from *Attention Is All You Need* (Vaswani et al., 2017). Built with Next.js 14, TypeScript, TailwindCSS, framer-motion, and KaTeX.

## Features

- **Layman explanations with technical toggle** — every equation is hidden behind a "Show math" chip in Simple mode; flip the nav switch to Technical for the full treatment.
- **Interactive visualizations**
  - Clickable encoder/decoder architecture diagram
  - Live tokenization + embedding preview (type text, see vectors)
  - Positional encoding heatmap with sliders for `seq_len` and `d_model`
  - **Editable Q/K/V matrices** that recompute scaled dot-product attention in real time
  - Multi-head visual with head-count slider and dimension warnings
  - Causal masking toggle
  - Animated end-to-end forward pass
- **Quizzes**
  - Per-section MCQs with explanations
  - Final test with 15+ questions
  - Local-storage progress tracking
- **Hyperparameter sandbox** — sliders for `N`, `d_model`, `d_ff`, `h`, `d_k`, `d_v`, `P_drop`, `warmup`, `seq_len`, `vocab`, with live parameter count, memory, relative speed, a quality heuristic, and validation warnings.
- **Hyperparameter challenge** — pick a scenario (low-compute / max-quality / long-sequences), tune the model, submit, get a graded rubric of feedback.
- **Glossary & further reading**.

## Run locally

```bash
npm install
npm run dev
# open http://localhost:3000
```

## Build for production

```bash
npm run build
npm start
```

## Project structure

```
app/                    Next.js app router entry
  layout.tsx
  page.tsx              Composes all 17 sections
  globals.css           Tailwind + KaTeX + theme
components/
  learn/                Navbar, DepthToggle, Section, QuizCard, HyperparamSandbox, Math
  viz/                  Heatmap, MatrixEditor, ArchitectureDiagram
  sections/             Hero, Problem, Architecture, Tokenization, PosEncoding,
                        AttentionIntuition, ScaledDotProduct, MultiHead, Masking,
                        FFNResidual, FullFlow, WhySelfAttention, Sandbox,
                        Quizzes, FinalTest, Challenge, Glossary
lib/
  cn.ts                 className helper
  transformer-math.ts   matmul, softmax, scaled dot-product, positional encoding
  hyperparams.ts        presets, param/FLOP/memory estimates, validation, quality heuristic, scenarios
  quiz-data.ts          all questions + answers + explanations
  progress-store.ts     zustand + localStorage (depth toggle, quiz scores)
types/
  react-katex.d.ts      shim (upstream package has no types)
```

## Notes on accuracy

- All live-computed attention runs on **tiny toy matrices** so you can see every number. There is no real model inference in the browser.
- The sandbox's parameter count, FLOPs, memory, and quality score are **simplified heuristics** intended for intuition, not exact engineering. They follow the trends in Table 3 of the paper.
- Tokenization in the demo is a toy splitter, not real BPE.

## License

Code: MIT. Paper content: see arXiv attribution in the footer.
