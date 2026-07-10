"""Unit tests for proposal fingerprints and structured diffs."""

from apex_kg_console.proposals import (
    compute_baseline_fingerprint,
    diff_proposed_change,
)


def test_fingerprint_is_stable_across_key_ordering() -> None:
    left = compute_baseline_fingerprint(
        "checkout", {"alert_name": "A", "condition": "c"}
    )
    right = compute_baseline_fingerprint(
        "checkout", {"condition": "c", "alert_name": "A"}
    )

    assert left == right


def test_fingerprint_changes_when_affected_context_changes() -> None:
    base = compute_baseline_fingerprint("checkout", {"condition": "c"})

    assert base != compute_baseline_fingerprint(
        "payments", {"condition": "c"}
    )
    assert base != compute_baseline_fingerprint(
        "checkout", {"condition": "c2"}
    )


def test_add_correction_diff_presents_every_field_as_new() -> None:
    changes = diff_proposed_change(
        {}, {"alert_name": "CheckoutErrorRateHigh", "condition": "err > 5%"}
    )

    assert [(c.field, c.current, c.proposed) for c in changes] == [
        ("alert_name", None, "CheckoutErrorRateHigh"),
        ("condition", None, "err > 5%"),
    ]


def test_update_diff_reports_only_changed_fields() -> None:
    changes = diff_proposed_change(
        {"threshold": "0.99", "window": "30d"},
        {"threshold": "0.95", "window": "30d"},
    )

    assert [(c.field, c.current, c.proposed) for c in changes] == [
        ("threshold", "0.99", "0.95")
    ]
