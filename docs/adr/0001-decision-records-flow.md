# ADR 0001 — Architecture Decision Records flow

- **Status:** Accepted
- **Date:** 2026-06-17

## Context

This project makes a few non-obvious engineering choices (dataset sourcing, ZK
visibility configuration, EZKL version/API style). An outside reader needs to
understand *why* without digging through commit history.

## Decision

Record each significant decision as a short ADR in `docs/adr/`, numbered
sequentially. The README's *Engineering Decisions* table links here rather than
restating rationale. Each ADR states: the decision made, the alternative
considered, and why this approach won.

## Consequences

- Rationale lives in one durable place and survives refactors.
- The README stays lean and links out for depth.
