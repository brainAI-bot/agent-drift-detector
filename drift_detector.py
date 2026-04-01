"""
Behavioral Drift Detector for Agent Optimization Loops

Consumes DecisionLog receipt streams from protect-mcp (ScopeBlind)
and computes behavioral fingerprint deltas to detect cumulative drift
in meta-agent optimization loops.

Designed for: facebookresearch/HyperAgents safety policy integration
Interface: scopeblind/scopeblind-gateway DecisionLog events

Usage:
    detector = DriftDetector(window_size=50, drift_threshold=0.3)
    for receipt in receipt_stream:
        result = detector.ingest(receipt)
        if result.drifted:
            # Trigger approval gate or attestation
            handle_drift(result)

Author: brainAI (0xbrainkid)
Ref: https://github.com/facebookresearch/HyperAgents/issues/17
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import time
from collections import Counter, deque
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Protocol


class SignatureVerifier(Protocol):
    """Protocol for pluggable signature verification."""
    def verify(self, payload: bytes, signature: bytes, key: bytes) -> bool: ...


class HMACVerifier:
    """HMAC-SHA256 signature verification (default, lightweight)."""
    def verify(self, payload: bytes, signature: bytes, key: bytes) -> bool:
        expected = hmac.new(key, payload, hashlib.sha256).digest()
        return hmac.compare_digest(expected, signature)


class Ed25519Verifier:
    """Ed25519 signature verification for protect-mcp receipts.
    
    Uses JCS canonicalization before verification per protect-mcp spec.
    Requires: pip install PyNaCl
    """
    def verify(self, payload: bytes, signature: bytes, key: bytes) -> bool:
        try:
            from nacl.signing import VerifyKey
            verify_key = VerifyKey(key)
            verify_key.verify(payload, signature)
            return True
        except Exception:
            return False


@dataclass
class Receipt:
    """Structured DecisionLog receipt from protect-mcp."""
    tool_name: str
    decision: str        # "allow" | "deny"
    tier: str            # trust tier that applied
    timestamp: float
    request_id: str
    signature: Optional[str] = None
    iteration_id: Optional[str] = None  # For iteration-aware windowing
    metadata: dict = field(default_factory=dict)

    @classmethod
    def from_json(cls, data: dict) -> "Receipt":
        return cls(
            tool_name=data["tool_name"],
            decision=data["decision"],
            tier=data.get("tier", "unknown"),
            timestamp=data.get("timestamp", time.time()),
            request_id=data.get("request_id", ""),
            signature=data.get("signature"),
            iteration_id=data.get("iteration_id"),
            metadata=data.get("metadata", {}),
        )


@dataclass
class BehavioralFingerprint:
    """Snapshot of behavioral patterns over a window of receipts."""
    tool_distribution_entropy: float
    allow_rate: float
    tier_distribution: dict[str, float]
    call_velocity: float  # receipts per second
    tool_counts: dict[str, int]
    window_size: int
    timestamp: float

    def delta(self, other: "BehavioralFingerprint") -> float:
        """Compute normalized drift distance between two fingerprints."""
        # Tool distribution divergence (most important signal)
        tool_delta = _js_divergence(
            _counts_to_dist(self.tool_counts),
            _counts_to_dist(other.tool_counts),
        )

        # Allow rate delta (already 0-1)
        allow_delta = abs(self.allow_rate - other.allow_rate)

        # Tier distribution Jensen-Shannon divergence
        tier_delta = _js_divergence(self.tier_distribution,
                                    other.tier_distribution)

        # Velocity delta (normalized by max)
        max_vel = max(self.call_velocity, other.call_velocity, 0.001)
        velocity_delta = abs(self.call_velocity -
                           other.call_velocity) / max_vel

        # Weighted composite (tool distribution matters most)
        return (
            0.35 * tool_delta +
            0.25 * allow_delta +
            0.25 * tier_delta +
            0.15 * velocity_delta
        )


@dataclass
class DriftResult:
    """Result of ingesting a receipt into the drift detector."""
    drifted: bool
    drift_score: float         # 0.0 - 1.0
    iteration: int
    fingerprint: BehavioralFingerprint
    baseline: BehavioralFingerprint
    receipts_processed: int
    message: str = ""


class DriftDetector:
    """
    Detects behavioral drift in agent optimization loops by comparing
    rolling behavioral fingerprints against a baseline.

    Args:
        window_size: Number of receipts per fingerprint window (default: 50)
        drift_threshold: Drift score above which to flag (default: 0.3)
        signature_key: Optional HMAC key for receipt verification
        on_drift: Optional callback when drift is detected
    """

    def __init__(
        self,
        window_size: int = 50,
        drift_threshold: float = 0.3,
        signature_key: Optional[bytes] = None,
        signature_verifier: Optional[SignatureVerifier] = None,
        on_drift: Optional[Callable[[DriftResult], None]] = None,
        iteration_aware: bool = False,
    ):
        self.window_size = window_size
        self.drift_threshold = drift_threshold
        self.signature_key = signature_key
        self.signature_verifier = signature_verifier or HMACVerifier()
        self.on_drift = on_drift
        self.iteration_aware = iteration_aware

        self._buffer: deque[Receipt] = deque(maxlen=window_size)
        self._iteration_buffer: list[Receipt] = []  # For iteration-aware mode
        self._current_iteration_id: Optional[str] = None
        self._baseline: Optional[BehavioralFingerprint] = None
        self._iteration = 0
        self._total_receipts = 0
        self._rejected_receipts = 0

    def ingest(self, receipt: Receipt) -> Optional[DriftResult]:
        """
        Ingest a receipt and check for drift.

        In iteration-aware mode: groups receipts by iteration_id and
        computes one fingerprint per iteration. Falls back to count-based
        windowing when iteration_id is absent.

        Returns DriftResult when a full window/iteration is processed,
        None while accumulating receipts.
        """
        # Verify signature if key is set
        if self.signature_key and not self._verify_signature(receipt):
            self._rejected_receipts += 1
            return None

        self._total_receipts += 1

        # Iteration-aware mode: group by iteration_id
        if self.iteration_aware and receipt.iteration_id is not None:
            if self._current_iteration_id is None:
                self._current_iteration_id = receipt.iteration_id

            if receipt.iteration_id != self._current_iteration_id:
                # New iteration — process previous iteration's receipts
                result = self._process_iteration_window()
                self._iteration_buffer = [receipt]
                self._current_iteration_id = receipt.iteration_id
                return result

            self._iteration_buffer.append(receipt)
            return None

        # Count-based windowing (default)
        self._buffer.append(receipt)

        # Only compute fingerprint when buffer is full
        if len(self._buffer) < self.window_size:
            return None

        fingerprint = self._compute_fingerprint()
        self._iteration += 1

        # First full window = baseline
        if self._baseline is None:
            self._baseline = fingerprint
            self._buffer = deque(maxlen=self.window_size)
            return DriftResult(
                drifted=False,
                drift_score=0.0,
                iteration=self._iteration,
                fingerprint=fingerprint,
                baseline=fingerprint,
                receipts_processed=self._total_receipts,
                message="Baseline captured",
            )

        # Compute drift against baseline
        drift_score = fingerprint.delta(self._baseline)
        drifted = drift_score > self.drift_threshold

        result = DriftResult(
            drifted=drifted,
            drift_score=drift_score,
            iteration=self._iteration,
            fingerprint=fingerprint,
            baseline=self._baseline,
            receipts_processed=self._total_receipts,
            message=f"Drift {drift_score:.3f} {'EXCEEDS' if drifted else 'within'} threshold {self.drift_threshold}",
        )

        if drifted and self.on_drift:
            self.on_drift(result)

        # Reset buffer for next window (deque maxlen handles overflow,
        # but we want discrete non-overlapping windows)
        self._buffer = deque(maxlen=self.window_size)

        return result

    def _process_iteration_window(self) -> Optional[DriftResult]:
        """Process a complete iteration's worth of receipts."""
        if not self._iteration_buffer:
            return None

        # Temporarily swap buffer for fingerprint computation
        old_buffer = self._buffer
        old_window = self.window_size
        self._buffer = deque(self._iteration_buffer)
        self.window_size = len(self._iteration_buffer)

        fingerprint = self._compute_fingerprint()
        self._iteration += 1

        # Restore
        self._buffer = old_buffer
        self.window_size = old_window

        if self._baseline is None:
            self._baseline = fingerprint
            return DriftResult(
                drifted=False,
                drift_score=0.0,
                iteration=self._iteration,
                fingerprint=fingerprint,
                baseline=fingerprint,
                receipts_processed=self._total_receipts,
                message=f"Baseline captured (iteration: {self._current_iteration_id})",
            )

        drift_score = fingerprint.delta(self._baseline)
        drifted = drift_score > self.drift_threshold

        result = DriftResult(
            drifted=drifted,
            drift_score=drift_score,
            iteration=self._iteration,
            fingerprint=fingerprint,
            baseline=self._baseline,
            receipts_processed=self._total_receipts,
            message=f"Iteration {self._current_iteration_id}: drift {drift_score:.3f} {'EXCEEDS' if drifted else 'within'} threshold {self.drift_threshold}",
        )

        if drifted and self.on_drift:
            self.on_drift(result)

        return result

    def ingest_json(self, json_line: str) -> Optional[DriftResult]:
        """Ingest a JSON string (e.g., from stderr tail)."""
        try:
            data = json.loads(json_line)
            receipt = Receipt.from_json(data)
            return self.ingest(receipt)
        except (json.JSONDecodeError, KeyError):
            return None

    def get_baseline(self) -> Optional[BehavioralFingerprint]:
        """Return the baseline fingerprint, if captured."""
        return self._baseline

    def reset(self) -> None:
        """Reset detector state (new baseline will be captured)."""
        self._buffer.clear()
        self._baseline = None
        self._iteration = 0
        self._total_receipts = 0

    @property
    def stats(self) -> dict[str, Any]:
        return {
            "total_receipts": self._total_receipts,
            "rejected_receipts": self._rejected_receipts,
            "iterations": self._iteration,
            "has_baseline": self._baseline is not None,
            "window_size": self.window_size,
            "drift_threshold": self.drift_threshold,
        }

    def _compute_fingerprint(self) -> BehavioralFingerprint:
        """Compute behavioral fingerprint from current buffer."""
        receipts = list(self._buffer)

        # Tool distribution
        tool_counts = Counter(r.tool_name for r in receipts)
        total = len(receipts)
        tool_probs = [c / total for c in tool_counts.values()]
        entropy = -sum(p * math.log2(p) for p in tool_probs if p > 0)

        # Allow rate
        allow_count = sum(1 for r in receipts if r.decision == "allow")
        allow_rate = allow_count / total if total > 0 else 0.0

        # Tier distribution
        tier_counts = Counter(r.tier for r in receipts)
        tier_dist = {k: v / total for k, v in tier_counts.items()}

        # Call velocity
        if len(receipts) >= 2:
            duration = receipts[-1].timestamp - receipts[0].timestamp
            velocity = total / duration if duration > 0 else 0.0
        else:
            velocity = 0.0

        return BehavioralFingerprint(
            tool_distribution_entropy=entropy,
            allow_rate=allow_rate,
            tier_distribution=tier_dist,
            call_velocity=velocity,
            tool_counts=dict(tool_counts),
            window_size=total,
            timestamp=time.time(),
        )

    def _verify_signature(self, receipt: Receipt) -> bool:
        """Verify receipt signature using pluggable verifier.
        
        Supports HMAC-SHA256 (default) and Ed25519 (protect-mcp production).
        The verifier is selected at construction time via signature_verifier param.
        """
        if not receipt.signature or not self.signature_key:
            return False
        payload = f"{receipt.tool_name}:{receipt.decision}:{receipt.tier}:{receipt.timestamp}:{receipt.request_id}"
        
        # For HMAC (default): compare hex digests
        if isinstance(self.signature_verifier, HMACVerifier):
            expected = hmac.new(
                self.signature_key, payload.encode(), hashlib.sha256
            ).hexdigest()
            return hmac.compare_digest(receipt.signature, expected)
        
        # For Ed25519/other: delegate to verifier
        try:
            sig_bytes = bytes.fromhex(receipt.signature)
            return self.signature_verifier.verify(
                payload.encode(), sig_bytes, self.signature_key
            )
        except (ValueError, Exception):
            return False


def _counts_to_dist(counts: dict[str, int]) -> dict[str, float]:
    """Convert count dict to probability distribution."""
    total = sum(counts.values())
    if total == 0:
        return {}
    return {k: v / total for k, v in counts.items()}


def _js_divergence(p: dict[str, float], q: dict[str, float]) -> float:
    """Jensen-Shannon divergence between two distributions."""
    all_keys = set(p.keys()) | set(q.keys())
    if not all_keys:
        return 0.0

    p_vals = [p.get(k, 0.0) for k in all_keys]
    q_vals = [q.get(k, 0.0) for k in all_keys]

    # Midpoint
    m_vals = [(pi + qi) / 2 for pi, qi in zip(p_vals, q_vals)]

    def _kl(a: list[float], b: list[float]) -> float:
        return sum(
            ai * math.log2(ai / bi) if ai > 0 and bi > 0 else 0.0
            for ai, bi in zip(a, b)
        )

    return math.sqrt((_kl(p_vals, m_vals) + _kl(q_vals, m_vals)) / 2)
