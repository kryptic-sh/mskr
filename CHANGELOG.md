# Changelog

All notable changes to this crate will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Core `TokenId`, typed `Error`/`Result`, and `Limits` compile/step resource
  budgets.
- Bitset `TokenMask` with fail-closed `apply_logits` tail masking for padded
  logit tables.
- Compact `Send + Sync` byte-prefix `TokenTrie` and `TokenTrieBuilder`
  supporting duplicate byte sequences, empty tokens, special-token separation,
  validated/deduplicated `eos_ids`, prefix matching, and iterative DFS/BFS
  traversals.
- Optional `tknz` feature providing `TokenTrie::from_tknz` integration with
  `tknz::Tokenizer`.

## [0.0.0] - 2026-12-30

### Added

- Initial crate scaffold reserving `mskr` on crates.io.
