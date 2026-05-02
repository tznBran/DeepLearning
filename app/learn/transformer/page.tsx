import { Hero } from "@/components/sections/Hero";
import { Problem } from "@/components/sections/Problem";
import { Architecture } from "@/components/sections/Architecture";
import { Tokenization } from "@/components/sections/Tokenization";
import { PosEncoding } from "@/components/sections/PosEncoding";
import { AttentionIntuition } from "@/components/sections/AttentionIntuition";
import { ScaledDotProduct } from "@/components/sections/ScaledDotProduct";
import { MultiHead } from "@/components/sections/MultiHead";
import { Masking } from "@/components/sections/Masking";
import { FFNResidual } from "@/components/sections/FFNResidual";
import { FullFlow } from "@/components/sections/FullFlow";
import { WhySelfAttention } from "@/components/sections/WhySelfAttention";
import { Sandbox } from "@/components/sections/Sandbox";
import { Assemble } from "@/components/sections/Assemble";
import { LiveDemo } from "@/components/sections/LiveDemo";
import { Quizzes } from "@/components/sections/Quizzes";
import { FinalTest } from "@/components/sections/FinalTest";
import { Challenge } from "@/components/sections/Challenge";
import { Glossary } from "@/components/sections/Glossary";
import { TopicHeader } from "@/components/learn/TopicHeader";

export default function Page() {
  return (
    <div className="space-y-24">
      <TopicHeader slug="transformer" />
      <Hero />
      <Problem />
      <Architecture />
      <Tokenization />
      <PosEncoding />
      <AttentionIntuition />
      <ScaledDotProduct />
      <MultiHead />
      <Masking />
      <FFNResidual />
      <FullFlow />
      <WhySelfAttention />
      <Assemble />
      <Sandbox />
      <LiveDemo />
      <Quizzes />
      <FinalTest />
      <Challenge />
      <Glossary />
    </div>
  );
}
