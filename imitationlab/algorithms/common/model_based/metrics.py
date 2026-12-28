"""Device counters shared by the captured model-based training loop."""

DEVICE_COUNTS = (
    "dynamics/nonfinite",
    "actor/nonfinite",
    "imagine/invalid_starts",
    "imagine/risk_draws",
    "imagine/risk_hits",
    "imagine/risk_inserts",
)
