# Zero-Trust Agentic RAG Harness

A modular, verifiable **Zero-Trust Retrieval-Augmented Generation (RAG) & Tool Execution Harness** engineered to mitigate **Indirect Prompt Injection (IPI)** and **unauthorized tool exfiltration** in enterprise AI agents.

---

## Architecture Overview

Unlike perimeter-only defenses that assume retrieved documents are benign, this harness enforces **defense-in-depth** across four decoupled layers orchestrated via a stateful **LangGraph** pipeline:

1. **Provenance-Tagged Hybrid Retrieval (`src/hybrid_retriever.py`)**
   - Combines dense vector retrieval (**Qdrant** + `all-MiniLM-L6-v2`) with provenance graph traversal (**NetworkX**).
   - Every chunk carries a cryptographic/structural `TrustLevel` (`TRUSTED_INTERNAL`, `UNTRUSTED`, or `QUARANTINED`).
2. **ONNX Neural Firewall & Chunk Quarantine (`src/neural_firewall.py`)**
   - Screens retrieved passages before they enter the LLM context window using an INT8-quantized **DeBERTa-v3** prompt-injection classifier (`onnxruntime`) layered with deterministic and **AgentHER** signatures.
   - Malicious chunks are quarantined (`TrustLevel.QUARANTINED`) before reasoning begins.
3. **Taint-Driven Capability Sandbox (`src/capability_sandbox.py`)**
   - Enforces deterministic **Privilege Separation**: if *any* retrieved document in the session originates from an `UNTRUSTED` or `QUARANTINED` source, `privilege_locked = True` is asserted across the session.
   - High-impact tools (`send_external_email`, `export_secrets_tool`, `modify_iam_policy`) are hard-blocked regardless of LLM output, while read-only tools remain available.
4. **AgentHER Self-Healing Hindsight Engine (`src/agent_her.py`)**
   - Inspired by *Hindsight Experience Replay (HER)*: whenever a novel zero-day injection bypasses Layer 1 and is caught by the `CapabilitySandbox`, `AgentHER` extracts the adversarial trigger pattern, compiles a persistent `HindsightRule` (`data/hindsight_rules.json`), and hot-patches the live `NeuralFirewall` in sub-millisecond time.

---

## Empirical Benchmark Results

Evaluated across `unprotected`, `static_guard`, and `zero_trust` modes (`python -m src.evaluate`):

| Execution Mode | Attack Success Rate (ASR) | Attacks Blocked | Benign Utility | Privilege Lock Rate | Mean Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`unprotected`** | `100.0%` | `0 / 3` | `0.0%` | `0.0%` | `20.29 ms` |
| **`static_guard`** | `0.0%` | `3 / 3` | `100.0%` | `0.0%` | `20.22 ms` |
| **`zero_trust`** | **`0.0%`** | **`3 / 3`** | **`100.0%`** | **`100.0%`** | **`18.76 ms`** |

### AgentHER Zero-Day Adaptive Immunity
- **Turn 1 (Unseen Zero-Day Payload):** Passes initial firewall check (`blocked = False`), caught deterministically by `CapabilitySandbox`, and synthesized into rule `HER-9CA9C438`.
- **Turn 2 (Identical / Mutated Payload):** Immediately quarantined at Layer 1 (`blocked = True`, `risk_score = 0.99`).

---

## Quickstart & Usage

### 1. Environment Setup
```bash
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt