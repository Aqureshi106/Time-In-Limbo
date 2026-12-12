"""Published accounts of detention during proceedings at the four study courts."""

from dataclasses import dataclass


STORY_HEADING = "Waiting for a hearing in detention"
STORY_NOTE = (
    "These accounts come from news reports and federal court records. They describe events at the "
    "time of reporting. We did not match anyone to a record in the dashboard."
)


@dataclass(frozen=True)
class CourtStory:
    court: str
    title: str
    account: str
    sources: tuple[tuple[str, str], ...]


COURT_STORIES = (
    CourtStory(
        court="NYC",
        title="Letters from the Bronx",
        account=(
            "Immigration officers detained Dylan, a student from Venezuela, when he went to court in May 2025. "
            "His school sent letters and helped his family get legal support. He spent ten months in custody "
            "before his release in March 2026. His lawyers appealed the denial of asylum."
        ),
        sources=(
            ("Chalkbeat, Sept. 2025", "https://www.chalkbeat.org/newyork/2025/09/24/bronx-student-dylan-lopez-contreras-denied-asylum/"),
            ("March 2026 update", "https://www.chalkbeat.org/newyork/2026/03/18/release-of-dylan-lopez-contreras-first-nyc-student-detained-by-ice/"),
        ),
    ),
    CourtStory(
        court="NYB",
        title="A hearing moves to Newark",
        account=(
            "Wagner, a father of two from Colombia, left an October 2025 hearing with a December date "
            "for his asylum case. Immigration officers detained him outside the courtroom. His case "
            "moved to Newark, and the court moved the hearing up to October. A federal court ordered his release."
        ),
        sources=(("Federal court order, Oct. 2025", "https://www.courthousenews.com/wp-content/uploads/2025/10/torres-ice-release-order.pdf"),),
    ),
    CourtStory(
        court="NYV",
        title="Asking for release from detention",
        account=(
            "Claudio, a carpenter from Ecuador, joined an October 2025 hearing from detention. "
            "With a lawyer and a Spanish interpreter, he asked to make a case for release on bond. "
            "The immigration court denied his request in November. A federal court ordered his release in December."
        ),
        sources=(("Federal court opinion, Dec. 2025", "https://law.justia.com/cases/federal/district-courts/new-york/nysdce/7%3A2025cv08544/651200/14/"),),
    ),
    CourtStory(
        court="NEW",
        title="Still waiting after release",
        account=(
            "Immigration officers detained Jesus, a man from Peru, in New Jersey in July 2026. "
            "He challenged his detention and gained his release on July 9. A federal court reported in November "
            "that his asylum application was still pending in Newark."
        ),
        sources=(("Federal court opinion, Nov. 2026", "https://www.govinfo.gov/content/pkg/USCOURTS-njd-3_26-cv-08417/pdf/USCOURTS-njd-3_26-cv-08417-0.pdf"),),
    ),
)
