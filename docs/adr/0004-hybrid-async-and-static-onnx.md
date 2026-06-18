# ADR 0004 — Hybrid sync/async EZKL calls and a static-shape ONNX export

- **Status:** Accepted
- **Date:** 2026-06-17

## Context

Two integration realities surfaced while wiring `ezkl 23.0.5` to `torch 2.12`:

1. EZKL functions are not uniformly synchronous — some (e.g. `get_srs`) return an
   `asyncio.Future` and raise "no running event loop" if called bare.
2. torch 2.12's default ONNX exporter requires `onnxscript`, and symbolic batch
   dimensions make EZKL's `tract` parser fail with "Undetermined symbol".

## Decision

- Run the pipeline inside `asyncio.run` and route every EZKL call through a
  `_call` helper that awaits the result only when it is awaitable.
- Export ONNX with the legacy exporter (`dynamo=False`) and a **static** input
  shape (batch size 1, no `dynamic_axes`).

## Alternatives considered

- **Assume all calls are async** (await everything): fails on the synchronous
  calls, which return plain values.
- **Add `onnxscript` + the new exporter**: an extra dependency that still needs a
  static shape; the legacy path is leaner for this fixed-size model.

## Why this approach

The signatures were verified by introspecting the installed wheel rather than
assumed. A ZK circuit is a fixed constraint system, so a static input shape is
required regardless — the legacy exporter satisfies that with no extra deps.
