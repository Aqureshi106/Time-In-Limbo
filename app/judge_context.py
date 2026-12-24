"""One view at a time for the context behind the judge outcome chart."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from evaluation.charts import context_bars, workload_scatter
from evaluation.constants import COURT_LABELS
from evaluation.judicial_context import APPOINTMENTS, CONTEXT_PATH

# Single-character keys also work with Streamlit 1.50's list-based ButtonGroup test API.
VIEWS = {"O": "Outcomes", "C": "Case mix", "A": "Assignments",
         "P": "Presidential terms", "W": "Workload & service"}
TOPICS = {
    "representation": "Legal representation",
    "attendance": "Hearing attendance",
    "nationality": "Nationality",
    "requests": "Relief requested",
}
CODE_KEY = "https://www.justice.gov/eoir/page/file/eoir-case-data-code-key/dl"
SCHEDULE_KEY = "https://deportationdata.org/docs/eoir/codebook-original.html"


def _proportions(counts: dict, total: int) -> dict:
    return {k: (n / total, f"{n:,} of {total:,}") for k, n in counts.items()}


def _case_mix(court, topic, judge, show_chart):
    overall = court["overall"]
    selected = court["judges"][judge]
    st.subheader({
        "representation": "Was a legal representative on file?",
        "attendance": "How often was the person marked absent?",
        "nationality": "Which nationalities appear most often?",
        "requests": "What did people apply for?",
    }[topic])
    st.markdown(
        f"Compare **{selected['n']:,}** matched decisions for **{judge}** with "
        f"**{overall['n']:,}** across this court, including this judge."
    )

    def shares(profile):
        if topic == "attendance":
            pct = profile["absent_pct"]
            if pct is None:
                return {}
            return {key: (value / 100, f"Rounded share of {profile['n']:,} decisions")
                    for key, value in (("Marked absent", pct), ("No absence marked", 100 - pct))}
        counts = profile.get(topic, {})
        return _proportions({k: counts[k] for k in overall[topic] if k in counts}, profile["n"])

    notes = {
        "representation": "We check whether a lawyer or accredited representative filed an appearance form "
                          "by the decision date. A filing can cover another proceeding in the same case. "
                          "It cannot confirm who attended the hearing.",
        "attendance": "The absence flag concerns the decision. It cannot show attendance at every hearing "
                      "or why someone missed one. We round these shares to whole percentages.",
        "nationality": "These are the eight most common recorded nationalities among this court’s matched "
                       "decisions. Other nationalities remain in the denominator.",
        "requests": "A person can request several forms of relief. Each type counts once per proceeding "
                    "if the court received it by the decision date. Shares can exceed 100% when added. "
                    "A request tells us what someone sought, regardless of the outcome.",
    }
    st.caption(notes[topic])
    series = {}
    chosen = shares(selected)
    if chosen:
        series[judge] = chosen
    else:
        st.info("This judge has too few publishable counts for this comparison. The chart shows the court only.")
    series["Whole court"] = shares(overall)
    if not series["Whole court"]:
        st.info("There are too few records to show this breakdown.")
        return
    show_chart(context_bars("Share of matched decisions", series, whole=topic == "attendance"), key="case-mix")
    if chosen and len(chosen) < len(series["Whole court"]):
        st.caption("A missing bar means the count is unavailable or hidden. It does not indicate a zero.")
    if topic != "attendance":
        with st.expander("How often did the court order removal in each group?"):
            st.caption(
                "This breakdown includes all matched judges at the court. The percentage uses the decisions "
                "in each row. These differences cannot show why the outcomes varied."
            )
            rows = [
                {"Group": label, "Decisions": overall[topic][label], "Removal orders": orders,
                 "Share with an order": f"{orders / overall[topic][label]:.1%}"}
                for label, orders in overall["orders"][topic].items()
            ]
            if rows:
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            else:
                st.caption("There are too few records for this breakdown.")


def _assignments(court, all_courts, show_chart):
    info = court["assignment"]
    total = info["total"]
    st.subheader("Were cases assigned at random?")
    n = info["counts"].get("Random assignment recorded")
    if n:
        st.markdown(
            f"The earliest schedule entry records random assignment for **{n:,} of {total:,} "
            f"proceedings ({n / total:.1%})**. This check includes open cases."
        )
    st.caption(
        "The scheduling field is optional. An unclear entry cannot tell us how the judge was selected. "
        "A random assignment at scheduling cannot establish that the final judge was chosen at random."
    )
    chart = context_bars("Share of all proceedings", {"First entry": _proportions(info["counts"], total)})
    show_chart(chart, key="first-assignment")
    if info.get("linked"):
        n, changed = info["linked"], info["changed"]
        st.markdown(
            f"**Did the judge change?** Among {n:,} proceedings marked random with identifiable judges "
            f"at both stages, **{changed:,} ({changed / n:.1%})** listed a different judge "
            "at the hearing that ended the case."
        )
    groups = [c["assignment"] for c in all_courts.values()]
    if all("Random assignment recorded" in g["counts"] and g.get("linked") for g in groups):
        cases = sum(g["total"] for g in groups)
        random = sum(g["counts"]["Random assignment recorded"] for g in groups)
        linked = sum(g["linked"] for g in groups)
        changed = sum(g["changed"] for g in groups)
        st.caption(
            f"Across all four courts, {random:,} of {cases:,} proceedings ({random / cases:.1%}) "
            f"had a random assignment code. Of those with a name at both stages, "
            f"{changed:,} of {linked:,} ({changed / linked:.1%}) listed a different judge at the end."
        )
    with st.expander("How we read the scheduling record"):
        st.markdown(
            "We use the first schedule entry created by the cutoff and no later than case completion. "
            "Code **W** records random assignment. **A** means the system scheduled a case with an existing "
            "judge. We label missing, other, conflicting or unmatched entries as unclear. Earlier versions of a "
            "schedule may be missing. To compare names, we exclude placeholders, ambiguous codes and "
            "unnamed visiting judges. A change of judge does not explain why a case changed hands."
        )
        st.markdown(
            f"[Assignment codes]({SCHEDULE_KEY}) · [EOIR schedule fields]({CODE_KEY})"
        )


def _terms(court, code, paired, cutoff, show_chart):
    terms = court["terms"].get("both" if paired else "all", {})
    st.subheader("How did removal orders differ across administrations?")
    if set(terms) != {"Biden", "Trump"}:
        st.info("Too few matched decisions to compare both periods.")
        return
    biden, trump = terms["Biden"], terms["Trump"]
    delta = 100 * (trump["orders"] / trump["n"] - biden["orders"] / biden["n"])
    direction = "higher" if delta > 0 else "lower"
    if abs(delta) < 0.05:
        st.markdown("The shares were within 0.1 percentage points of each other.")
    else:
        st.markdown(
            f"The share of matched decisions with a removal order was **{abs(delta):.1f} percentage points "
            f"{direction}** in the second period."
        )
    if paired:
        st.caption(
            f"Both groups include the same {biden['judges']} judges with at least 50 matched decisions in each period. "
            "Each decision counts once. Judges can still have different caseloads and case types."
        )
    last_day = pd.Timestamp(cutoff)
    st.caption(
        "We use the decision date. The first period runs from January 1, 2022 through January 19, 2025. "
        f"The second runs from January 20, 2025 through {last_day:%B} {last_day.day}, {last_day.year}. "
        "Some cases span both administrations."
    )
    values = {term: (row["orders"] / row["n"], f"{row['orders']:,} of {row['n']:,} decisions")
              for term, row in terms.items()}
    show_chart(context_bars("Share with a removal order", {"Matched decisions": values}), key="administrations")
    st.markdown(
        f"**Biden** · {biden['orders']:,} orders in {biden['n']:,} decisions &nbsp; &nbsp; "
        f"**Trump** · {trump['orders']:,} orders in {trump['n']:,} decisions"
    )
    st.caption(
        "These are partial terms of different lengths. The study starts with 2022 filings. "
        "The mix of cases, the time available for a decision and which cases reached a hearing can change. "
        "The gap cannot establish the effect of a president or a policy."
    )
    with st.expander("Which scheduling policies changed?"):
        st.markdown(
            "**2021 · Biden** — A [dedicated docket](https://www.justice.gov/eoir/additional-dedicated-docket-statistics) "
            "in New York and Newark gave certain families priority. The goal was a decision within "
            "300 days of the first master calendar hearing."
        )
        if code != "NEW":
            st.markdown(
                "**May 2024 · Biden** — New York City was one of five cities in the "
                "[Recent Arrivals program](https://www.justice.gov/archives/opa/pr/"
                "departments-homeland-security-and-justice-announce-recent-arrivals-docket-process-more). "
                "It prioritized certain single adults for a decision within 180 days."
            )
        st.markdown(
            "**August 2025 · Trump** — [EOIR expanded the dedicated docket](https://www.justice.gov/eoir/media/1411511/dl) "
            "to more courts and cases in the Alternatives to Detention program. It set a 180-day decision goal "
            "from the first master calendar hearing."
        )
        st.caption("These were scheduling goals. This comparison cannot identify which policy applied to a given case.")


def _month(value: str) -> str:
    return datetime.strptime(value, "%Y-%m").strftime("%b %Y")


def _elapsed(start: str, end: str) -> float:
    year, month = map(int, start.split("-"))
    last_year, last_month = map(int, end.split("-"))
    return ((last_year - year) * 12 + last_month - month) / 12


def _workload(court, measure, show_chart):
    st.subheader("How do caseloads and experience compare?")
    appointments = json.loads(APPOINTMENTS.read_text(encoding="utf-8"))
    rows = []
    for judge, p in court["judges"].items():
        if judge not in appointments or not p.get("last_month") or measure not in p:
            continue
        entry = appointments[judge]
        rows.append(dict(
            judge=judge, volume=p[measure], start=_month(entry["start"]), last=_month(p["last_month"]),
            years=_elapsed(entry["start"], p["last_month"]), source=entry["source"],
        ))
    if not rows:
        st.info("There are too few published records for this measure.")
        return
    focus = st.selectbox("Highlight a judge", [r["judge"] for r in rows],
                         index=max(range(len(rows)), key=lambda i: rows[i]["volume"]))
    row = next(r for r in rows if r["judge"] == focus)
    label = MEASURES[measure]
    st.markdown(
        f"**{focus}** · **{row['volume']:,}** {label.lower()} · "
        f"[Appointed {row['start']}]({row['source']}) · Last matched decision in {row['last']} "
        f"({row['years']:.1f} years later)"
    )
    st.caption(
        "Each dot is a judge at this court. The time runs from the documented appointment month to the "
        "last matched decision here. It can include breaks or work elsewhere. It cannot confirm continuous service."
    )
    show_chart(workload_scatter(rows, focus, label), key="workload")
    st.caption(
        f"Showing {len(rows)} of {len(court['judges'])} judges with published decisions at this court. "
        "Case counts cover only study filings since 2022. The recorded assignment can change. "
        "A judge’s full caseload and hours worked are unavailable."
    )
    with st.expander("See dates, counts and biography sources"):
        table = pd.DataFrame(rows).rename(columns={
            "judge": "Judge", "volume": label, "start": "Appointment", "last": "Last decision",
            "years": "Years apart", "source": "Biography",
        })
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            "Years apart": st.column_config.NumberColumn(format="%.1f"),
            "Biography": st.column_config.LinkColumn(display_text="Source"),
        })


MEASURES = {"listed": "Proceedings listing the judge", "pending": "Open proceedings at cutoff",
            "n": "Matched decisions"}


def render_context(root: Path, data: dict, view: str, show_chart):
    path = root / CONTEXT_PATH
    if not path.is_file():
        st.info("Court context is unavailable for this release.")
        return
    context = json.loads(path.read_text(encoding="utf-8"))
    if context["cutoff"] != data["cutoff"]:
        st.warning("The decision and context files use different cutoffs.")
        return
    left, right = st.columns([2, 3])
    code = left.selectbox("Court", [c for c in COURT_LABELS if c in context["courts"]],
                          format_func=COURT_LABELS.get, key="judge-court")
    court = context["courts"][code]
    if view == "C":
        topic = right.selectbox("Compare cases by", list(TOPICS), format_func=TOPICS.get)
        judges = list(court["judges"])
        most = max(judges, key=lambda name: court["judges"][name]["n"])
        judge = st.selectbox("Judge", judges, index=judges.index(most))
        _case_mix(court, topic, judge, show_chart)
    elif view == "A":
        _assignments(court, context["courts"], show_chart)
    elif view == "P":
        choice = right.selectbox("Include", ["All matched decisions", "Same judges in both periods"])
        _terms(court, code, choice.startswith("Same"), context["cutoff"], show_chart)
    else:
        measure = right.selectbox("Compare judges by", list(MEASURES), format_func=MEASURES.get)
        _workload(court, measure, show_chart)

    with st.expander("What records are included?"):
        st.markdown(
            f"We follow filings from {data['start']} through {data['cutoff']}. "
            "A matched decision has the same judge on the proceeding and a hearing marked complete "
            "on the decision date. The assignment and workload views also include proceedings without "
            "a decision. Each person can have multiple proceedings."
        )
        st.markdown(
            f"We withhold groups under {context['minimum']} and other counts that might reveal them. "
            "A removal order does not confirm that a person was deported. "
            f"[EOIR data fields]({CODE_KEY}) · [Source database](https://huggingface.co/datasets/Nason/eoir-database)"
        )
