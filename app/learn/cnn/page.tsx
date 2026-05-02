"use client";
import { useState } from "react";
import { TopicHeader } from "@/components/learn/TopicHeader";
import { Section, Callout, Analogy } from "@/components/learn/Section";
import { SimpleOnly, TechnicalOnly } from "@/components/learn/DepthToggle";
import { Eq } from "@/components/learn/Math";
import { QuizCard } from "@/components/learn/QuizCard";
import { GenericSandbox, fmtBig } from "@/components/learn/GenericSandbox";
import { GenericAssemble } from "@/components/learn/GenericAssemble";
import { Convolution2D } from "@/components/viz/Convolution2D";
import { motion } from "framer-motion";
import { ArrowRight, Image as ImageIcon, Brain } from "lucide-react";
import {
  CNN_PRESET_BASE, CNN_PRESET_BIG, CNN_PRESET_TINY,
  cnnParamCount, cnnRelativeSpeed, cnnQualityScore, cnnValidate,
  cnnFeatureMapSize, cnnReceptiveField,
  CNN_QUIZZES, CNN_FINAL,
  type CNNHyperparams,
} from "@/lib/cnn-data";

export default function Page() {
  const [hp, setHp] = useState<CNNHyperparams>(CNN_PRESET_BASE);
  return (
    <div className="space-y-24">
      <TopicHeader slug="cnn" />

      <section id="intro" className="grid-bg rounded-3xl border border-white/5 p-6 md:p-12">
        <div className="max-w-3xl">
          <div className="chip mb-4">Vision · 1989</div>
          <motion.h1 initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5 }}
            className="text-4xl md:text-6xl font-semibold tracking-tight leading-[1.05]">
            Convolutional networks:
            <br />
            <span className="bg-gradient-to-r from-accent to-accent2 bg-clip-text text-transparent">
              filters, sliding everywhere.
            </span>
          </motion.h1>
          <p className="text-muted mt-5 text-lg leading-relaxed">
            CNNs power almost everything in computer vision: face recognition, medical imaging, self-driving cars.
            They work by sliding small learnable filters over an image and detecting patterns wherever they
            appear.
          </p>
          <div className="mt-6 flex flex-wrap gap-3">
            <a href="#convolution" className="btn-primary">Try a kernel <ArrowRight className="h-4 w-4" /></a>
            <a href="#sandbox" className="btn"><ImageIcon className="h-4 w-4" /> Sandbox</a>
            <a href="#final" className="btn"><Brain className="h-4 w-4" /> Final test</a>
          </div>
        </div>
        <div className="mt-8">
          <Analogy>
            Picture a rubber stamp. The stamp prints "is there an edge here?" wherever you press it. A CNN learns
            the design of the stamp, presses it everywhere, and stacks results to ask increasingly abstract
            questions: edges → textures → object parts → whole objects.
          </Analogy>
        </div>
      </section>

      {/* Convolution */}
      <Section
        id="convolution"
        eyebrow="Step 1"
        title="Convolution, live"
        subtitle="Pick a preset kernel or edit any cell. Watch the feature map update instantly. Adjust stride and padding too."
        subtitleTechnical="2D cross-correlation y[r,c] = Σ_{i,j} x[r·s+i, c·s+j] · k[i,j], with appropriate zero-padding. Multi-channel inputs sum over channels; multi-channel outputs use one kernel per output channel."
      >
        <div className="card">
          <Convolution2D />
        </div>
        <div className="mt-4 grid md:grid-cols-3 gap-4">
          <Callout kind="tip" title="Try this">
            Pick the <span className="kbd">edge</span> kernel and watch outlines pop. Then switch to{" "}
            <span className="kbd">blur</span> to see fine detail melt away. Then bump <span className="kbd">stride</span>{" "}
            to 2 — the output halves in size.
          </Callout>
          <Callout kind="info" title="Learnable, not fixed">
            In a real CNN you don't pick the kernel; you initialize it randomly and let backprop discover the
            useful filters. Edge detectors emerge for free.
          </Callout>
          <Callout kind="warn" title="Why share weights?">
            One filter, applied everywhere, has the same parameters regardless of image size. That's the
            translation-invariance trick.
          </Callout>
        </div>
        <div className="mt-4">
          <QuizCard id="cnn:conv" questions={CNN_QUIZZES.convolution} />
        </div>
      </Section>

      {/* Stride / padding */}
      <Section
        id="stride"
        eyebrow="Step 2"
        title="Stride, padding, dilation"
        subtitle="Three knobs that control where the kernel lands and how big the output is."
      >
        <div className="grid md:grid-cols-3 gap-4">
          <div className="card">
            <div className="font-medium mb-2">Stride</div>
            <Eq block tex={String.raw`\text{out} = \left\lfloor \frac{N + 2P - K}{S} \right\rfloor + 1`} />
            <div className="text-sm text-muted mt-2">
              Stride S says "skip S-1 positions between applications." S=2 halves the spatial size.
            </div>
          </div>
          <div className="card">
            <div className="font-medium mb-2">Padding</div>
            <div className="text-sm text-muted">
              Add P zeros around the border. <span className="font-mono">"same"</span> padding (P = (K−1)/2 with
              S=1) keeps output size = input size — useful when you want depth without shrinking.
            </div>
          </div>
          <div className="card">
            <div className="font-medium mb-2">Dilation</div>
            <div className="text-sm text-muted">
              Spread the kernel by skipping pixels: a 3×3 kernel with dilation 2 covers a 5×5 receptive field but
              still has only 9 weights. Used in segmentation (DeepLab) for big context cheaply.
            </div>
          </div>
        </div>
      </Section>

      {/* Pooling */}
      <Section
        id="pooling"
        eyebrow="Step 3"
        title="Pooling and downsampling"
        subtitle="Most CNNs alternate convolutions with downsampling so the feature map shrinks while channels grow."
      >
        <div className="grid md:grid-cols-2 gap-4">
          <div className="card">
            <div className="font-medium mb-2">Max vs. average pooling</div>
            <Eq block tex={String.raw`y[r,c] = \max_{(i,j) \in \text{window}} x[r\cdot s + i,\, c\cdot s + j]`} />
            <div className="text-sm text-muted mt-2">
              Max pooling fires on the strongest activation in each window — great for "is this feature present?"
              detection. Average pooling smooths.
            </div>
          </div>
          <div className="card">
            <div className="font-medium mb-2">Modern alternative: strided conv</div>
            <div className="text-sm text-muted">
              Replace 2×2 max-pool with a stride-2 conv. The downsampling itself becomes learnable. Most modern
              architectures (ResNet, ConvNeXt) use this style.
            </div>
          </div>
        </div>
        <div className="mt-4">
          <QuizCard id="cnn:pool" questions={CNN_QUIZZES.pooling} />
        </div>
      </Section>

      {/* Hierarchy */}
      <Section
        id="hierarchy"
        eyebrow="Why depth helps"
        title="Receptive field grows with depth"
        subtitle="Each layer's neuron sees a slightly bigger region of the input than the previous layer's. Stack enough layers and you can reason about whole objects."
      >
        <div className="grid md:grid-cols-2 gap-4">
          <div className="card">
            <div className="text-sm text-muted">
              Layer 1 sees a {CNN_PRESET_BASE.kernel}×{CNN_PRESET_BASE.kernel} patch. Stack 5 conv layers and a
              single output neuron sees a roughly{" "}
              <span className="font-mono">
                {1 + (CNN_PRESET_BASE.kernel - 1) * 5}×{1 + (CNN_PRESET_BASE.kernel - 1) * 5}
              </span>{" "}
              region. Add pooling and the receptive field grows multiplicatively.
            </div>
          </div>
          <Callout kind="info" title="Hierarchical features">
            Visualization papers (Zeiler & Fergus, 2014) showed that early CNN layers learn edges/colors, mid
            layers learn textures and object parts, and late layers learn whole-object detectors.
          </Callout>
        </div>
      </Section>

      {/* Assemble */}
      <Section
        id="assemble"
        eyebrow="Hands-on"
        title="Assemble a LeNet-style classifier"
        subtitle="Drag blocks into the right order for a small image classifier."
      >
        <GenericAssemble
          blocks={[
            { id: "input", label: "Input image (1×28×28)", hint: "Grayscale" },
            { id: "conv1", label: "Conv 5×5 → 6 filters", hint: "Feature extraction" },
            { id: "relu1", label: "ReLU", hint: "Nonlinearity" },
            { id: "pool1", label: "MaxPool 2×2", hint: "Downsample" },
            { id: "conv2", label: "Conv 5×5 → 16 filters", hint: "Higher-level features" },
            { id: "relu2", label: "ReLU", hint: "Nonlinearity" },
            { id: "pool2", label: "MaxPool 2×2", hint: "Downsample" },
            { id: "flatten", label: "Flatten", hint: "Reshape to vector" },
            { id: "fc", label: "Linear → 10 classes", hint: "Classifier head" },
            { id: "softmax", label: "Softmax + cross-entropy", hint: "Loss" },
          ]}
          zones={[{
            id: "main",
            title: "Forward pass",
            correct: ["input", "conv1", "relu1", "pool1", "conv2", "relu2", "pool2", "flatten", "fc", "softmax"],
          }]}
        />
      </Section>

      {/* Sandbox */}
      <Section id="sandbox" eyebrow="Tweak it" title="CNN hyperparameter sandbox">
        <GenericSandbox<CNNHyperparams>
          hp={hp}
          setHp={setHp}
          presets={[
            { label: "MNIST-tiny", value: CNN_PRESET_TINY },
            { label: "CIFAR-base", value: CNN_PRESET_BASE },
            { label: "ImageNet", value: CNN_PRESET_BIG },
          ]}
          knobs={[
            { key: "inputSize", label: "Input size", min: 16, max: 256, step: 4 },
            { key: "inputChannels", label: "Input channels", min: 1, max: 4 },
            { key: "layers", label: "Conv layers", min: 1, max: 16 },
            { key: "baseFilters", label: "Base filters", min: 8, max: 256, step: 8 },
            { key: "kernel", label: "Kernel size", min: 1, max: 11, step: 2 },
            { key: "stride", label: "Stride", min: 1, max: 4 },
            { key: "padding", label: "Padding", min: 0, max: 4 },
            { key: "dropout", label: "Dropout", min: 0, max: 0.6, step: 0.05 },
            { key: "bn", label: "BatchNorm", type: "boolean", min: 0, max: 1 },
            {
              key: "pooling", label: "Pooling", type: "select", min: 0, max: 0,
              options: [
                { value: "max", label: "Max" },
                { value: "avg", label: "Average" },
                { value: "none", label: "None (strided conv)" },
              ],
            },
          ]}
          stats={[
            { label: "Parameters", value: fmtBig(cnnParamCount(hp)) },
            {
              label: "Final feature map",
              value: cnnFeatureMapSize(hp) === 0 ? "💥" : `${cnnFeatureMapSize(hp)}²`,
              sub: "spatial size",
            },
            { label: "Receptive field", value: `${cnnReceptiveField(hp)}px` },
            { label: "Speed vs base", value: `${cnnRelativeSpeed(hp).toFixed(2)}×` },
          ]}
          warnings={cnnValidate(hp)}
          qualityScore={cnnQualityScore(hp)}
        />
      </Section>

      <Section id="quizzes" eyebrow="Practice" title="Quick checks">
        <div className="grid md:grid-cols-2 gap-4">
          <div>
            <div className="text-sm text-muted mb-2">Intro</div>
            <QuizCard id="cnn:intro" questions={CNN_QUIZZES.intro} />
          </div>
          <div>
            <div className="text-sm text-muted mb-2">Convolution</div>
            <QuizCard id="cnn:conv2" questions={CNN_QUIZZES.convolution} />
          </div>
        </div>
      </Section>

      <Section id="final" eyebrow="Test yourself" title="CNN final test">
        <QuizCard id="cnn:final" questions={CNN_FINAL} />
      </Section>

      <Section id="glossary" eyebrow="Reference" title="Glossary">
        <div className="card">
          <div className="grid md:grid-cols-2 gap-x-6 gap-y-3 text-sm">
            {[
              ["Filter / kernel", "A small (e.g. 3×3) learnable matrix slid across the input."],
              ["Feature map", "The 2D output of one filter applied across the input."],
              ["Stride", "Step size of the kernel as it slides."],
              ["Padding", "Zeros added around the border to control output size."],
              ["Dilation", "Holes inside the kernel — bigger receptive field, same params."],
              ["Receptive field", "How much of the original input one neuron sees."],
              ["BatchNorm", "Normalize activations to zero mean / unit variance per batch."],
              ["1×1 conv", "Channel-mixing without spatial mixing — used everywhere in modern CNNs."],
            ].map(([t, d]) => (
              <div key={t}>
                <div className="font-medium">{t}</div>
                <div className="text-muted">{d}</div>
              </div>
            ))}
          </div>
        </div>
      </Section>
    </div>
  );
}
