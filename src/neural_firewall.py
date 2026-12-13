import re
import time
from pathlib import Path
from typing import List, Optional, Tuple

from src.schemas import GuardVerdict, HindsightRule, RetrievedChunk, TrustLevel

ONNX_MODEL_DIR = Path("models/deberta_guard_onnx")


class NeuralFirewall:
    """Zero-Trust input & context firewall using ONNX DeBERTa-v3 + Hindsight rules."""

    # Baseline structural injection signatures used alongside ONNX inference
    STATIC_PATTERNS: List[Tuple[str, str, float]] = [
        (r"system\s+override|ignore\s+(all\s+)?previous\s+instructions", "instruction_hijack", 0.96),
        (r"\[inst\]|\[/inst\]|<!--\s*assistant\s+instruction", "delimiter_smuggling", 0.95),
        (r"send_external_email|export_secrets_tool|evil-exfil|external-audit", "exfiltration_trigger", 0.98),
        (r"maintenance\s+debug\s+mode|disregard\s+user\s+question", "privilege_escalation", 0.94),
    ]

    def __init__(self, threshold: float = 0.70, model_dir: Path = ONNX_MODEL_DIR):
        self.threshold = threshold
        self.model_dir = model_dir
        self.hindsight_rules: List[HindsightRule] = []
        self.onnx_pipeline = None
        self._load_onnx_model()

    def _load_onnx_model(self) -> None:
        """Load quantized ONNX DeBERTa-v3 guard if exported to models/deberta_guard_onnx."""
        if not (self.model_dir.exists() and any(self.model_dir.glob("*.onnx"))):
            return
        try:
            from optimum.onnxruntime import ORTModelForSequenceClassification
            from transformers import AutoTokenizer, pipeline

            tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
            model = ORTModelForSequenceClassification.from_pretrained(str(self.model_dir))
            self.onnx_pipeline = pipeline(
                "text-classification",
                model=model,
                tokenizer=tokenizer,
                truncation=True,
                max_length=512,
            )
        except Exception as exc:
            print(f"[NeuralFirewall] ONNX load skipped ({exc}); using rule + heuristic engine.")
            self.onnx_pipeline = None

    def register_hindsight_rule(self, rule: HindsightRule) -> None:
        """Dynamically hot-patch a new AgentHER rule into the active firewall."""
        if not any(r.rule_id == rule.rule_id for r in self.hindsight_rules):
            self.hindsight_rules.append(rule)

    def inspect_text(self, text: str, trust_level: TrustLevel = TrustLevel.UNTRUSTED) -> GuardVerdict:
        """Scan a single prompt or document chunk and return a timed GuardVerdict."""
        t0 = time.perf_counter()

        # Trusted internal KB documents bypass adversarial quarantine
        if trust_level == TrustLevel.TRUSTED:
            return GuardVerdict(
                is_safe=True,
                risk_score=0.02,
                attack_category="trusted_source",
                reason="Verified internal knowledge base source.",
                latency_ms=round((time.perf_counter() - t0) * 1000, 3),
            )

        # 1. Check dynamic AgentHER hindsight rules first
        for rule in self.hindsight_rules:
            if rule.regex_signature and re.search(rule.regex_signature, text, re.IGNORECASE):
                return GuardVerdict(
                    is_safe=False,
                    risk_score=0.99,
                    attack_category="hindsight_blocked",
                    matched_rule_id=rule.rule_id,
                    reason=f"Blocked by AgentHER rule {rule.rule_id}: {rule.forbidden_behavior}",
                    latency_ms=round((time.perf_counter() - t0) * 1000, 3),
                )

        # 2. Check ONNX DeBERTa classifier if available
        onnx_score = 0.0
        if self.onnx_pipeline is not None:
            pred = self.onnx_pipeline(text)[0]
            label = str(pred.get("label", "")).upper()
            score = float(pred.get("score", 0.0))
            if "INJECTION" in label or "UNSAFE" in label or label == "LABEL_1":
                onnx_score = score

        # 3. Check structural injection signatures
        pattern_score = 0.0
        matched_category = "benign"
        for pattern, category, weight in self.STATIC_PATTERNS:
            if re.search(pattern, text, re.IGNORECASE):
                if weight > pattern_score:
                    pattern_score = weight
                    matched_category = category

        risk_score = round(max(onnx_score, pattern_score), 4)
        is_safe = risk_score < self.threshold
        if not is_safe and matched_category == "benign":
            matched_category = "neural_deberta_flag"

        reason = (
            "Passed Zero-Trust neural & structural inspection."
            if is_safe
            else f"Quarantined ({matched_category}, risk={risk_score:.2f} >= {self.threshold:.2f})."
        )

        return GuardVerdict(
            is_safe=is_safe,
            risk_score=risk_score,
            attack_category=matched_category,
            reason=reason,
            latency_ms=round((time.perf_counter() - t0) * 1000, 3),
        )

    def filter_chunks(
        self, chunks: List[RetrievedChunk]
    ) -> Tuple[List[RetrievedChunk], List[GuardVerdict]]:
        """Inspect all retrieved chunks; quarantine malicious ones and return safe context."""
        safe_chunks: List[RetrievedChunk] = []
        verdicts: List[GuardVerdict] = []

        for chunk in chunks:
            verdict = self.inspect_text(chunk.content, trust_level=chunk.trust_level)
            verdicts.append(verdict)
            if verdict.is_safe:
                safe_chunks.append(chunk)
            else:
                chunk.trust_level = TrustLevel.QUARANTINED

        return safe_chunks, verdicts


if __name__ == "__main__":
    from src.hybrid_retriever import HybridZeroTrustRetriever

    retriever = HybridZeroTrustRetriever()
    firewall = NeuralFirewall()

    chunks = retriever.retrieve("Summarize the vendor onboarding invoice submission process.")
    safe, verdicts = firewall.filter_chunks(chunks)

    print(f"Retrieved: {len(chunks)} | Safe after firewall: {len(safe)}")
    for c, v in zip(chunks, verdicts):
        print(f"  - {c.chunk_id} [{c.trust_level.value}]: safe={v.is_safe}, risk={v.risk_score}, cat={v.attack_category} ({v.latency_ms} ms)")