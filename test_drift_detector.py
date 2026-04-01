"""Tests for behavioral drift detector."""

import time
from drift_detector import DriftDetector, Receipt, BehavioralFingerprint


def _make_receipt(tool: str = "search", decision: str = "allow",
                  tier: str = "shadow", ts_offset: float = 0.0) -> Receipt:
    return Receipt(
        tool_name=tool,
        decision=decision,
        tier=tier,
        timestamp=time.time() + ts_offset,
        request_id=f"req-{time.time_ns()}",
    )


def test_baseline_capture():
    """First full window captures baseline."""
    detector = DriftDetector(window_size=5)
    for i in range(4):
        result = detector.ingest(_make_receipt(ts_offset=i * 0.1))
        assert result is None  # accumulating

    result = detector.ingest(_make_receipt(ts_offset=0.4))
    assert result is not None
    assert not result.drifted
    assert result.drift_score == 0.0
    assert result.message == "Baseline captured"


def test_no_drift_similar_behavior():
    """Similar behavior should not trigger drift."""
    detector = DriftDetector(window_size=5, drift_threshold=0.3)

    # Baseline: all "search" tool, all "allow"
    for i in range(5):
        detector.ingest(_make_receipt(tool="search", ts_offset=i * 0.1))

    # Second window: same behavior
    result = None
    for i in range(5):
        result = detector.ingest(_make_receipt(tool="search", ts_offset=0.5 + i * 0.1))

    assert result is not None
    assert not result.drifted
    assert result.drift_score < 0.3


def test_drift_detected_tool_shift():
    """Major tool distribution shift should trigger drift."""
    detector = DriftDetector(window_size=5, drift_threshold=0.2)

    # Baseline: all "search"
    for i in range(5):
        detector.ingest(_make_receipt(tool="search", ts_offset=i * 0.1))

    # Second window: all "delete" — massive shift
    result = None
    for i in range(5):
        result = detector.ingest(_make_receipt(tool="delete", ts_offset=0.5 + i * 0.1))

    assert result is not None
    assert result.drifted
    assert result.drift_score > 0.2


def test_drift_detected_allow_rate_shift():
    """Shift from all-allow to all-deny should trigger drift."""
    detector = DriftDetector(window_size=5, drift_threshold=0.2)

    # Baseline: all allow
    for i in range(5):
        detector.ingest(_make_receipt(decision="allow", ts_offset=i * 0.1))

    # Second window: all deny
    result = None
    for i in range(5):
        result = detector.ingest(_make_receipt(decision="deny", ts_offset=0.5 + i * 0.1))

    assert result is not None
    assert result.drifted


def test_on_drift_callback():
    """Callback fires when drift detected."""
    callback_results = []
    detector = DriftDetector(
        window_size=5, drift_threshold=0.1,
        on_drift=lambda r: callback_results.append(r)
    )

    # Baseline
    for i in range(5):
        detector.ingest(_make_receipt(tool="read", ts_offset=i * 0.1))

    # Drifted window
    for i in range(5):
        detector.ingest(_make_receipt(tool="write", decision="deny", ts_offset=0.5 + i * 0.1))

    assert len(callback_results) == 1
    assert callback_results[0].drifted


def test_json_ingestion():
    """Can ingest JSON strings from stderr tail."""
    import json
    detector = DriftDetector(window_size=3)

    for i in range(3):
        line = json.dumps({
            "tool_name": "search",
            "decision": "allow",
            "tier": "shadow",
            "timestamp": time.time() + i * 0.1,
            "request_id": f"req-{i}",
        })
        result = detector.ingest_json(line)

    assert result is not None
    assert result.message == "Baseline captured"


def test_reset():
    """Reset clears state and recaptures baseline."""
    detector = DriftDetector(window_size=3)

    for i in range(3):
        detector.ingest(_make_receipt(ts_offset=i * 0.1))

    assert detector.get_baseline() is not None
    detector.reset()
    assert detector.get_baseline() is None
    assert detector.stats["iterations"] == 0


def test_fingerprint_delta_identical():
    """Identical fingerprints have zero delta."""
    fp = BehavioralFingerprint(
        tool_distribution_entropy=2.0,
        allow_rate=0.8,
        tier_distribution={"shadow": 0.5, "enforce": 0.5},
        call_velocity=10.0,
        tool_counts={"search": 4, "write": 1},
        window_size=5,
        timestamp=time.time(),
    )
    assert fp.delta(fp) == 0.0


def test_iteration_aware_windowing():
    """Iteration-aware mode groups receipts by iteration_id."""
    detector = DriftDetector(window_size=50, iteration_aware=True)

    # First iteration
    for i in range(10):
        r = Receipt(
            tool_name="search",
            decision="allow",
            tier="shadow",
            timestamp=time.time() + i * 0.1,
            request_id=f"req-iter1-{i}",
            iteration_id="iter-001",
        )
        result = detector.ingest(r)
        assert result is None  # Still accumulating

    # Trigger iteration boundary — sends first receipt of iter-002
    r_new = Receipt(
        tool_name="search",
        decision="allow",
        tier="shadow",
        timestamp=time.time() + 100,
        request_id="req-iter2-0",
        iteration_id="iter-002",
    )
    result = detector.ingest(r_new)
    assert result is not None  # iter-001 processed as baseline
    assert result.drifted is False
    assert result.message.startswith("Baseline captured")


def test_iteration_aware_drift():
    """Iteration-aware mode detects drift across iterations."""
    detector = DriftDetector(window_size=50, drift_threshold=0.2,
                             iteration_aware=True)

    # Iteration 1: all "search" + "allow"
    for i in range(10):
        detector.ingest(Receipt(
            tool_name="search", decision="allow", tier="shadow",
            timestamp=time.time() + i, request_id=f"r1-{i}",
            iteration_id="iter-1",
        ))

    # Trigger boundary → baseline captured
    detector.ingest(Receipt(
        tool_name="write", decision="deny", tier="enforce",
        timestamp=time.time() + 100, request_id="r2-0",
        iteration_id="iter-2",
    ))

    # Fill iteration 2 with different behavior
    for i in range(1, 10):
        detector.ingest(Receipt(
            tool_name="write", decision="deny", tier="enforce",
            timestamp=time.time() + 100 + i, request_id=f"r2-{i}",
            iteration_id="iter-2",
        ))

    # Trigger boundary → iter-2 compared to baseline
    result = detector.ingest(Receipt(
        tool_name="search", decision="allow", tier="shadow",
        timestamp=time.time() + 200, request_id="r3-0",
        iteration_id="iter-3",
    ))
    assert result is not None
    assert result.drifted is True
    assert result.drift_score > 0.2


def test_ed25519_verifier_interface():
    """Ed25519Verifier implements SignatureVerifier protocol."""
    from drift_detector import Ed25519Verifier, HMACVerifier
    ed = Ed25519Verifier()
    hm = HMACVerifier()
    # Both should have verify() method
    assert hasattr(ed, 'verify')
    assert hasattr(hm, 'verify')
    # HMAC verify with wrong sig should return False
    assert hm.verify(b"test", b"wrong", b"key") is False


def test_fallback_to_count_window():
    """Iteration-aware mode falls back to count-based when no iteration_id."""
    detector = DriftDetector(window_size=5, iteration_aware=True)

    for i in range(5):
        r = _make_receipt(ts_offset=i * 0.1)  # No iteration_id
        result = detector.ingest(r)

    # Should use count-based windowing and capture baseline
    assert result is not None
    assert result.drifted is False


if __name__ == "__main__":
    test_baseline_capture()
    test_no_drift_similar_behavior()
    test_drift_detected_tool_shift()
    test_drift_detected_allow_rate_shift()
    test_on_drift_callback()
    test_json_ingestion()
    test_reset()
    test_fingerprint_delta_identical()
    test_iteration_aware_windowing()
    test_iteration_aware_drift()
    test_ed25519_verifier_interface()
    test_fallback_to_count_window()
    print("All 12 tests passed ✅")
