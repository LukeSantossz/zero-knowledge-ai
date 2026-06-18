# ADR 0002 — Source the Iris dataset by download, without sklearn

- **Status:** Accepted
- **Date:** 2026-06-17

## Context

The brief forbids `sklearn`/`hummingbird`/`sk2torch` but asks for Iris (or a
similar dataset). We need the four-feature, three-class Iris data in pure
PyTorch/stdlib.

## Decision

Download the canonical Iris CSV at runtime with `urllib` from the UCI archive,
with a raw-GitHub mirror as a fallback, then parse it by hand into tensors.

## Alternatives considered

- **Synthetic Iris-like blobs** (3 Gaussian clusters): fully offline and
  deterministic, but not the *real* dataset.
- **Embed 150 rows inline**: authentic and offline, but bloats the script.

## Why this approach

Uses the genuine dataset with zero forbidden dependencies, and the mirror
fallback keeps the run robust if one host is down. The cost — a network call on
first run — is acceptable for a demo and the file is cached locally afterwards.
