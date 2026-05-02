"use client";
import { useState } from "react";
import { TopicHeader } from "@/components/learn/TopicHeader";
import { Section, Callout, Analogy } from "@/components/learn/Section";
import { Eq } from "@/components/learn/Math";
import { QuizCard } from "@/components/learn/QuizCard";
import { GenericSandbox, fmtBig } from "@/components/learn/GenericSandbox";
import { GNNMessage } from "@/components/viz/GNNMessage";
import { motion } from "framer-motion";
import { ArrowRight, Network, Brain } from "lucide-react";
import {
  GNN_PRESET_SMALL, GNN_PRESET_MEDIUM, GNN_PRESET_LARGE,
  gnnParamCount, gnnMessagesPerStep, gnnReceptiveField,
  gnnQualityScore, gnnValidate,
  GNN_QUIZZES, GNN_FINAL,
  type GNNHyperparams,
} from "@/lib/gnn-data";

export default function Page() {
  const [hp, setHp] = useState<GNNHyperparams>(GNN_PRESET_SMALL);
  return (
    <div className="space-y-24">
      <TopicHeader slug="gnn" />

      <section id="intro" className="grid-bg rounded-3xl border border-white/5 p-6 md:p-12">
        <div className="max-w-3xl">
          <div className="chip mb-4">Graphs · 2009–present</div>
          <motion.h1 initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5 }}
            className="text-4xl md:text-6xl font-semibold tracking-tight leading-[1.05]">
            Graph Neural Networks:
            <br />
            <span className="bg-gradient-to-r from-accent to-accent2 bg-clip-text text-transparent">
              learning by passing messages.
            </span>
          </motion.h1>
          <p className="text-muted mt-5 text-lg leading-relaxed">
            A lot of real-world data isn't a grid or a sequence — it's a graph. Molecules, social networks, 3D
            meshes, code, road systems, proteins. GNNs learn by having every node gossip with its neighbors,
            round after round, until each node "knows" the structure around it.
          </p>
          <div className="mt-6 flex flex-wrap gap-3">
            <a href="#message" className="btn-primary">Watch messages propagate <ArrowRight className="h-4 w-4" /></a>
            <a href="#sandbox" className="btn"><Network className="h-4 w-4" /> Sandbox</a>
            <a href="#final" className="btn"><Brain className="h-4 w-4" /> Final test</a>
          </div>
        </div>
        <div className="mt-8">
          <Analogy>
            Picture a rumor spreading through a friend group. At round 1, only the person who started it knows. At
            round 2, their direct friends know. At round 3, friends-of-friends. After enough rounds, everyone has
            a (possibly garbled) version. That's exactly how a GNN diffuses information.
          </Analogy>
        </div>
      </section>

      {/* Intro quiz */}
      <Section
        id="intro-concepts"
        eyebrow="Step 1"
        title="Graphs are everywhere"
        subtitle="A graph is just a set of nodes and edges — no fixed size, no fixed shape. That flexibility is the whole point."
      >
        <div className="grid md:grid-cols-2 lg:grid-cols-4 gap-3">
          {[
            ["🧪 Molecules", "Atoms as nodes, bonds as edges. Predict toxicity, binding, drug properties."],
            ["👥 Social nets", "Users as nodes, friendships/follows as edges. Classify users, suggest friends."],
            ["🛣️ Road networks", "Intersections as nodes, roads as edges. Predict travel time, traffic."],
            ["💻 Code & ASTs", "Functions as nodes, calls as edges. Bug detection, code summarization."],
          ].map(([t, d]) => (
            <div className="card" key={t}>
              <div className="text-2xl mb-1">{t.split(" ")[0]}</div>
              <div className="text-sm font-medium">{t.split(" ").slice(1).join(" ")}</div>
              <div className="text-xs text-muted mt-1">{d}</div>
            </div>
          ))}
        </div>
        <div className="mt-4">
          <QuizCard id="gnn:intro" questions={GNN_QUIZZES.intro} />
        </div>
      </Section>

      {/* Message passing viz */}
      <Section
        id="message"
        eyebrow="Step 2"
        title="Message passing, animated"
        subtitle="Press Play to watch information spread from one 'hot' node to the rest, one round at a time. Click any node to change the seed."
        subtitleTechnical="At round k: h_v^{(k)} = UPDATE(h_v^{(k-1)}, AGGREGATE({h_u^{(k-1)} : u ∈ N(v)})). Different GNN variants choose different AGGREGATE / UPDATE functions."
      >
        <GNNMessage />
        <div className="grid md:grid-cols-3 gap-4 mt-4">
          <Callout kind="tip" title="Try this">
            Switch aggregation to <span className="kbd">max</span>. Information doesn't fade — it spreads in
            distinct "waves". Now switch to <span className="kbd">mean</span> and watch the values homogenize
            within 3–4 rounds. That's over-smoothing.
          </Callout>
          <Callout kind="info" title="Receptive field = #layers">
            Each round extends the receptive field by exactly one hop. 3 layers → each node sees its 3-hop
            neighborhood. Compare to CNNs, where receptive field grows much faster via strided convs.
          </Callout>
          <Callout kind="warn" title="Why go shallow?">
            Most GNNs use only 2–4 layers. Past that, over-smoothing dominates: every node's embedding collapses
            toward the graph average, and discrimination between nodes gets lost.
          </Callout>
        </div>
        <div className="mt-4">
          <QuizCard id="gnn:passing" questions={GNN_QUIZZES.passing} />
        </div>
      </Section>

      {/* Math */}
      <Section
        id="math"
        eyebrow="Step 3"
        title="Three equations, then variants"
        subtitle="Every GNN layer is just AGGREGATE from neighbors, then UPDATE."
      >
        <div className="grid md:grid-cols-2 gap-4">
          <div className="card">
            <div className="font-medium mb-2">General message passing</div>
            <Eq block tex={String.raw`m_v^{(k)} = \text{AGGREGATE}\!\big(\{h_u^{(k-1)} : u \in \mathcal{N}(v)\}\big)`} />
            <Eq block tex={String.raw`h_v^{(k)} = \text{UPDATE}\!\big(h_v^{(k-1)}, \; m_v^{(k)}\big)`} />
            <div className="text-sm text-muted mt-2">Two learnable functions per layer.</div>
          </div>
          <div className="card">
            <div className="font-medium mb-2">GCN (Kipf & Welling, 2016)</div>
            <Eq block tex={String.raw`H^{(k)} = \sigma\!\big(\tilde D^{-1/2} \tilde A \, \tilde D^{-1/2} H^{(k-1)} W^{(k)}\big)`} />
            <div className="text-sm text-muted mt-2">
              <span className="font-mono">Ã = A + I</span> adds self-loops; the symmetric normalization
              prevents high-degree nodes from dominating.
            </div>
          </div>
          <div className="card">
            <div className="font-medium mb-2">GAT (Veličković et al., 2017)</div>
            <Eq block tex={String.raw`\alpha_{uv} = \text{softmax}_u\!\big(\text{LeakyReLU}(a^\top[W h_u \,\|\, W h_v])\big)`} />
            <Eq block tex={String.raw`h_v' = \sigma\!\Big(\sum_{u \in \mathcal{N}(v)} \alpha_{uv} W h_u\Big)`} />
            <div className="text-sm text-muted mt-2">Learned attention weights replace uniform averaging.</div>
          </div>
          <div className="card">
            <div className="font-medium mb-2">GIN (Xu et al., 2018)</div>
            <Eq block tex={String.raw`h_v^{(k)} = \text{MLP}\!\Big((1+\epsilon)\,h_v^{(k-1)} + \sum_{u \in \mathcal{N}(v)} h_u^{(k-1)}\Big)`} />
            <div className="text-sm text-muted mt-2">
              Provably as powerful as the 1-WL graph isomorphism test. Simple, surprisingly strong.
            </div>
          </div>
        </div>
        <div className="mt-4">
          <QuizCard id="gnn:variants" questions={GNN_QUIZZES.variants} />
        </div>
      </Section>

      {/* Tasks */}
      <Section
        id="tasks"
        eyebrow="Applications"
        title="Node, edge, and graph tasks"
      >
        <div className="grid md:grid-cols-3 gap-4">
          <div className="card">
            <div className="font-medium mb-2">Node-level</div>
            <div className="text-sm text-muted">
              Classify users in a social net; label pixels in a superpixel graph. Apply a classifier to each
              node's final embedding.
            </div>
          </div>
          <div className="card">
            <div className="font-medium mb-2">Edge-level</div>
            <div className="text-sm text-muted">
              Link prediction (will user A follow user B?); knowledge-graph completion. Score pairs of node
              embeddings.
            </div>
          </div>
          <div className="card">
            <div className="font-medium mb-2">Graph-level</div>
            <div className="text-sm text-muted">
              Classify a whole molecule; predict a protein property. Pool all node embeddings (mean/sum/attn)
              into a single vector, then classify.
            </div>
          </div>
        </div>
      </Section>

      {/* Sandbox */}
      <Section id="sandbox" eyebrow="Tweak it" title="GNN hyperparameter sandbox">
        <GenericSandbox<GNNHyperparams>
          hp={hp}
          setHp={setHp}
          presets={[
            { label: "Cora-like", value: GNN_PRESET_SMALL },
            { label: "Medium graph", value: GNN_PRESET_MEDIUM },
            { label: "OGB-scale", value: GNN_PRESET_LARGE },
          ]}
          knobs={[
            {
              key: "variant", label: "Variant", type: "select", min: 0, max: 0,
              options: [
                { value: "gcn", label: "GCN" },
                { value: "gat", label: "GAT" },
                { value: "graphsage", label: "GraphSAGE" },
                { value: "gin", label: "GIN" },
              ],
            },
            { key: "nodeFeatDim", label: "Input feature dim", min: 16, max: 1024, step: 16 },
            { key: "hidden", label: "Hidden dim", min: 16, max: 512, step: 16 },
            { key: "layers", label: "Layers", min: 1, max: 8 },
            { key: "heads", label: "Heads (GAT)", min: 1, max: 16 },
            { key: "dropout", label: "Dropout", min: 0, max: 0.7, step: 0.05 },
            { key: "numNodes", label: "#Nodes", min: 100, max: 5e6, step: 100 },
            { key: "numEdges", label: "#Edges", min: 200, max: 5e7, step: 200 },
            {
              key: "aggregation", label: "Aggregation", type: "select", min: 0, max: 0,
              options: [
                { value: "mean", label: "Mean" },
                { value: "sum", label: "Sum" },
                { value: "max", label: "Max" },
              ],
            },
          ]}
          stats={[
            { label: "Parameters", value: fmtBig(gnnParamCount(hp)) },
            { label: "Messages / step", value: fmtBig(gnnMessagesPerStep(hp)) },
            { label: "Receptive field", value: `${gnnReceptiveField(hp)}-hop` },
            { label: "Variant", value: hp.variant.toUpperCase() },
          ]}
          warnings={gnnValidate(hp)}
          qualityScore={gnnQualityScore(hp)}
        />
      </Section>

      <Section id="final" eyebrow="Test yourself" title="GNN final test">
        <QuizCard id="gnn:final" questions={GNN_FINAL} />
      </Section>

      <Section id="glossary" eyebrow="Reference" title="Glossary">
        <div className="card">
          <div className="grid md:grid-cols-2 gap-x-6 gap-y-3 text-sm">
            {[
              ["Node / edge features", "Vectors attached to nodes and (optionally) edges."],
              ["Message passing", "Aggregate neighbor features, update node feature, repeat."],
              ["Aggregation function", "Permutation-invariant reducer: mean, sum, max, attention."],
              ["Receptive field", "How many hops around a node it 'sees' after k layers: exactly k."],
              ["Over-smoothing", "Collapse of node embeddings toward a single value in deep GNNs."],
              ["GCN", "Spectral-inspired GNN using symmetrically-normalized adjacency."],
              ["GAT", "Learn per-edge attention weights."],
              ["GIN", "Sum aggregator + MLP — maximally expressive under 1-WL."],
              ["GraphSAGE", "Neighbor sampling for mini-batch training on huge graphs."],
              ["Link prediction", "Predict whether an edge should exist between two nodes."],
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
