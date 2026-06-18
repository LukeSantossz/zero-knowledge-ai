# ADR 0003 — Make the input private via EZKL visibility settings

- **Status:** Accepted
- **Date:** 2026-06-17

## Context

The goal is to prove a model classified an input *without revealing that input*.
By default EZKL treats inputs as public, which would defeat the purpose.

## Decision

Configure `ezkl.PyRunArgs()` before `gen_settings` with:

- `input_visibility = "private"` — the input is committed to but never disclosed.
- `output_visibility = "public"` — the predicted class is the public claim.
- `param_visibility = "fixed"` — model weights are public constants of the circuit.

## Alternatives considered

- **All-public visibility** (EZKL default): simplest, but the verifier sees the
  input — no zero-knowledge property at all.
- **Private parameters too**: would also hide the model; unnecessary here and
  larger/slower, since the model is meant to be a trusted, known classifier.

## Why this approach

This is the minimal configuration that delivers the exact security claim asked
for: the verifier learns only the class, not the input. See `docs/adr/0001`.
