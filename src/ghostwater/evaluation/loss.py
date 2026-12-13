import pandas as pd

from ghostwater.features.night import night_summary


def true_night_flow(leaks, start=2, end=4):
    """True leak flow (m3/h) per day: night-window mean per pipe, summed over pipes.

    Ground truth. For checking estimates only, never as a model input.
    """
    return night_summary(leaks, start, end).sum(axis=1)


def compare(est, true, days):
    """Estimated vs true flow on the given days, plus summary numbers.

    The ratio is estimated / true, taken only on days where true is above zero.
    Days with no estimate (e.g. before the baseline fills) are left out of the
    summary.
    """
    df = pd.DataFrame({"estimated": est.reindex(days), "true": true.reindex(days)})
    df["ratio"] = (df["estimated"] / df["true"]).where(df["true"] > 0)
    both = df.dropna(subset=["estimated", "true"])
    summary = {
        "days": len(df),
        "scored": len(both),
        "ratio_days": int(df["ratio"].notna().sum()),
        "median_ratio": float(df["ratio"].median()),
        "corr": float(both["estimated"].corr(both["true"])),
        "over": int((both["estimated"] > both["true"]).sum()),
    }
    return df, summary
