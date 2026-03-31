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


if __name__ == "__main__":
    test_baseline_capture()
    test_no_drift_similar_behavior()
    test_drift_detected_tool_shift()
    test_drift_detected_allow_rate_shift()
    test_on_drift_callback()
    test_json_ingestion()
    test_reset()
    test_fingerprint_delta_identical()
    print("All 8 tests passed ✅")
