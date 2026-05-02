import "./globals.css";
import type { Metadata } from "next";
import { Navbar } from "@/components/learn/Navbar";

export const metadata: Metadata = {
  title: "The Transformer, Explained — Interactive Guide",
  description:
    "Learn Transformers (the architecture from 'Attention Is All You Need') with interactive visualizations, quizzes, and a hyperparameter sandbox.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen">
        <Navbar />
        <main className="mx-auto max-w-[1200px] px-4 md:px-6 pt-24 pb-32">{children}</main>
        <footer className="border-t border-white/5 py-10 text-center text-xs text-muted">
          Built as a learning aid. Paper: <a className="underline" href="https://arxiv.org/abs/1706.03762" target="_blank" rel="noreferrer">Attention Is All You Need</a> (Vaswani et al., 2017).
        </footer>
      </body>
    </html>
  );
}
