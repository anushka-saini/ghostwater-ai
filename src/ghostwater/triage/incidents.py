import pandas as pd


def group(alerts, gap_days=7, min_shared=1):
    """Merge alerts that look like the same leak into incidents.

    Alerts are taken in date order. An alert joins an open incident when its
    day is at most gap_days after that incident's latest alert and the two
    share at least min_shared of their top-3 sensors. If several incidents
    qualify it joins the one seen most recently. Otherwise it opens a new one.

    Needs columns day, top3 (space-separated), severity_score, priority. Each incident
    keeps its first and last day, alert count, the union of its top sensors
    (in order of first appearance), and the highest severity score and priority seen.
    """
    incs = []
    for _, a in alerts.sort_values("day").iterrows():
        day = pd.Timestamp(a["day"])
        top = a["top3"].split()
        fits = [
            i for i in incs
            if (day - i["last"]).days <= gap_days
            and len(set(top) & set(i["last_top"])) >= min_shared
        ]
        if fits:
            inc = max(fits, key=lambda i: i["last"])
        else:
            inc = {"first": day, "n": 0, "sensors": [], "score": a["severity_score"], "pri": a["priority"]}
            incs.append(inc)
        inc["last"] = day
        inc["last_top"] = top
        inc["n"] += 1
        inc["sensors"] += [s for s in top if s not in inc["sensors"]]
        inc["score"] = max(inc["score"], a["severity_score"])
        inc["pri"] = max(inc["pri"], a["priority"])
    return pd.DataFrame(
        [
            {
                "first_day": i["first"].date(),
                "last_day": i["last"].date(),
                "n_alerts": i["n"],
                "top_sensors": " ".join(i["sensors"]),
                "severity_score": i["score"],
                "priority": i["pri"],
            }
            for i in incs
        ],
        columns=["first_day", "last_day", "n_alerts", "top_sensors", "severity_score", "priority"],
    )
