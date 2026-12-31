# zero-knowledge-ai — Prove a private AI classification with EZKL

A self-contained zkML demo that cryptographically proves a neural network classified a **private** input correctly, while the verifier never sees that input.

![Terminal output of python zkml_demo.py: the eight EZKL steps report OK and the verification result is True](docs/screenshots/zkml-demo-cli.png)

A full run of `python zkml_demo.py` from a clone of this repository.

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.12-EE4C2C?logo=pytorch&logoColor=white)
![EZKL](https://img.shields.io/badge/EZKL-23.0.5-6E40C9)
![License](https://img.shields.io/badge/License-MIT-green)

## What It Does

Trains a small neural network on Iris and produces a zero-knowledge proof that the model assigned a class to a hidden input — verifiable without revealing the input.

- Trains a 2-layer PyTorch MLP on the real Iris dataset and exports it to ONNX.
- Runs the full EZKL pipeline: `gen_settings → calibrate_settings → compile_circuit → get_srs → setup → gen_witness → prove → verify`.
- Marks the input as **private** and the predicted class as **public**, so the proof discloses only the class.
- Prints a confirmation per stage, the model's raw logits, and the final verification result (`True`/`False`).

## What It Is

A research/demo **CLI script** (`zkml_demo.py`). It produces a zero-knowledge proof artifact (`proof.json`) and verifies it, demonstrating verifiable machine-learning inference over confidential data. The problem it solves: letting one party convince another that "your model classified my data as X" without exposing the data itself.

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.14 |
| ML / training | PyTorch 2.12 |
| Model interchange | ONNX 1.22 (opset 17) |
| ZK / inference proof | EZKL 23.0.5 (halo2 + KZG) |
| Numerics | NumPy |

## Architecture

The model is trained in floating point, frozen into a fixed-size arithmetic circuit, and then proven over a single private input. The non-obvious part is the visibility split: the input enters the circuit as a private witness, while only the output leaves as a public instance.

```mermaid
flowchart LR
    A[Iris CSV<br/>UCI / mirror] --> B[Train 2-layer MLP<br/>PyTorch]
    B --> C[Export ONNX<br/>static shape]
    C --> D[gen_settings<br/>input=private, output=public]
    D --> E[calibrate_settings<br/>quantization scales]
    E --> F[compile_circuit]
    F --> G[get_srs<br/>KZG params]
    G --> H[setup<br/>pk + vk]
    H --> I[gen_witness<br/>private input + outputs]
    I --> J[prove<br/>proof.json]
    J --> K[verify -> True/False]
```

## Engineering Decisions

| Decision | Rationale |
|---|---|
| Record decisions as ADRs | [docs/adr/0001](docs/adr/0001-decision-records-flow.md) |
| Real Iris via download, no sklearn | [docs/adr/0002](docs/adr/0002-real-iris-via-download.md) |
| Private input via EZKL visibility flags | [docs/adr/0003](docs/adr/0003-private-input-visibility.md) |
| Hybrid sync/async calls + static-shape ONNX | [docs/adr/0004](docs/adr/0004-hybrid-async-and-static-onnx.md) |

## Results

Measured on a full end-to-end run (`python zkml_demo.py`) with `torch==2.12.1`, `onnx==1.22.0`, `ezkl==23.0.5`, Python 3.14.5. The ZK circuit reproduces the floating-point model to ~6 significant figures, and the input never appears in the proof's public inputs.

| Quantity | Value |
|---|---|
| Model accuracy (full dataset) | **0.987** |
| Circuit size (`logrows`) | 15 (2¹⁵ rows) |
| Proof size (`proof.json`) | ~17 KB |
| Quantization mean abs. percent error | 6.4 × 10⁻⁵ |
| Public inputs in proof | output logits only — input list is empty |
| Verification result | **True** |

PyTorch logits vs. the circuit's public outputs for the proven sample:

| Source | Class 0 | Class 1 | Class 2 |
|---|---|---|---|
| PyTorch (float) | 13.8374 | 3.9373 | -22.7471 |
| EZKL circuit (public output) | 13.8372 | 3.9368 | -22.7480 |

## Getting Started

### Prerequisites

- Python 3.14 (other 3.x versions with available `torch`/`ezkl` wheels also work)
- Network access on first run (downloads the Iris dataset and the KZG SRS)

### Installation

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### Running

```bash
python zkml_demo.py
```

Expected tail of the output:

```
[OK] Step 8: verify — proof checked by the verifier

=== RESULT ===
Verification result: True
```

### Tests

This is a single demonstration script; a successful end-to-end run that prints `Verification result: True` is the acceptance check.

## Project Structure

```
zero-knowledge-ai/
├── zkml_demo.py        # full pipeline: train -> ONNX -> EZKL prove/verify
├── requirements.txt    # pinned dependencies
├── LICENSE
├── docs/
│   └── adr/            # architecture decision records (rationale)
├── artifacts/          # all generated files (git-ignored, created at runtime)
├── .gitignore
└── README.md
```

Everything the script generates — the dataset cache (`iris.data`), `network.onnx`, `settings.json`, `*.key`, `kzg.srs`, `witness.json`, `proof.json` — is written under `artifacts/`, which is git-ignored, so the project root stays clean.

## Project Status

MVP complete. The script runs end-to-end and verifies successfully.

## Known Issues & Limitations

- **First run needs network access.** Iris is downloaded from UCI (with a GitHub mirror fallback) and the KZG SRS is fetched by `get_srs`; both are cached afterwards. Offline first runs will fail with a clear error.
- **No on-chain / EVM verifier.** The proof is verified in-process via `ezkl.verify`. Exporting a Solidity verifier (`create_evm_verifier`) is out of scope.
- **Single fixed input shape.** The circuit is compiled for batch size 1; proving a different batch size requires re-exporting and re-running setup.
- **Model is public, data is private.** Parameters use `fixed` visibility, so this demonstrates private-input inference, not a private (hidden) model.
- **Trusted setup assumption.** Security relies on the KZG SRS from a trusted setup ceremony, as is standard for this proving system.

## License

MIT — see [LICENSE](LICENSE).
