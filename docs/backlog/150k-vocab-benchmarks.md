# 150k-token BPE vocabulary micro-benchmarks

Date: 2026-12-30

## What is open

Add repeatable micro-benchmarks measuring grammar compile latency and per-step
`Masker::compute_mask` / `Masker::apply_mask` / `Masker::fast_forward` latency
on a realistic ~150k-token BPE vocabulary (matching modern LLM vocab sizes such
as Qwen / Llama 3).

## What it would take

- Build a synthetic or fixture-driven ~150k-token `TokenTrie` covering ASCII,
  multi-byte UTF-8, and common JSON/code BPE tokens.
- Benchmark `CompiledGrammar::compile` and per-step masking across
  `Grammar::Regex`, `Grammar::Lark` (with `%json`), and `Grammar::JsonSchema`
  under `gatr perf`.
- Record baseline numbers in a topic doc (or `README.md`) once measured.
