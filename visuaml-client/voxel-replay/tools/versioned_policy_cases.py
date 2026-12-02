"""Author versioned policy packets and independent purchase/escalation questions."""

from dataclasses import dataclass
from datetime import date, timedelta
import random

ROLES = ("manager", "security", "operations", "risk", "director", "legal")
KINDS = (
    "historical",
    "boundary",
    "scoped",
    "delegated",
    "chain",
    "missing",
    "conflict",
)
DEVELOPMENT = (8201, 8209, 8231)
CONFIRMATION = (8401, 8419, 8423, 8429, 8431, 8443, 8447, 8461)


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    scope: str
    start: str
    end: str | None
    authority: str
    text: str

    def render(self):
        return (
            f"[{self.id}] {self.title}\n"
            f"Scope {self.scope}; effective {self.start}; expires {self.end or 'open'}; "
            f"status {self.authority}.\n{self.text}"
        )


@dataclass(frozen=True)
class Case:
    id: str
    workload: str
    kind: str
    scope: str
    asof: str
    topic: str
    question: str
    documents: tuple[Document, ...]
    answer: str
    sources: tuple[str, ...]


def packet(seed, workload, variant):
    rng = random.Random(seed)
    topic = (
        "vendor purchase approval"
        if workload == "purchases"
        else "handover escalation sign-off"
    )
    roles = rng.sample(ROLES, len(ROLES))
    ids = [f"D{n}" for n in rng.sample(range(101, 999), 16)]
    start = date(2023 + seed % 3, 1 + seed % 4, 10)
    periods = [(start + timedelta(days=41 * i)).isoformat() for i in range(6)]
    teams = rng.sample(
        (
            "Harbor",
            "Field",
            "Cedar",
            "North",
            "Maple",
            "Studio",
            "Quarry",
            "Orchard",
            "Lakeside",
            "Summit",
            "Glacier",
        ),
        4,
    )
    a, b, c, d = teams

    def doc(i, title, scope, s, e, body, status="binding"):
        return Document(ids[i], f"{topic} — {title}", scope, s, e, status, body)

    texts = (
        f"Approver: {roles[0]}. This revision controls requests whose effective date is inside this period.",
        f"Approver: {roles[1]}. Later revision notices do not amend requests within this interval.",
        f"Approver: {roles[2]}. This is the current general rule. Applicable narrower policies prevail.",
    )
    documents = [
        doc(0, "original handbook", "all", periods[0], periods[1], texts[0]),
        doc(1, "revised handbook", "all", periods[1], periods[2], texts[1]),
        doc(2, "current handbook", "all", periods[2], None, texts[2]),
        doc(
            3,
            "pilot exception",
            a,
            periods[2],
            periods[4],
            f"Approver: {roles[3]}. Use this desk for this team, including when the general desk is staffed.",
        ),
        doc(
            4,
            "handoff to the delegated desk",
            b,
            periods[2],
            None,
            "The general desk has no authority here. The approver is listed in the delegated desk schedule."
            if variant and seed % 4 == 1
            else f"For this team the decision is delegated to [{ids[7]}]; the default does not apply.",
        ),
        doc(
            5,
            "approval chain",
            c,
            periods[2],
            None,
            "Use the signed routing amendment. The amendment is incorporated into this policy."
            if variant and seed % 4 == 1
            else f"The dispatcher routes this team by [{ids[8]}]. The referenced rule is part of this binding policy.",
        ),
        doc(
            6,
            "mandatory external schedule",
            d,
            periods[2],
            None,
            f"Follow [{ids[15]}] to identify this team's approver. The general rule is expressly suspended.",
        ),
        doc(
            7,
            "delegated desk schedule",
            b,
            periods[2],
            None,
            f"Approver: {roles[4]}. Corporate reception may receive the form but has no approval authority.",
            "incorporated",
        ),
        doc(
            8,
            "signed routing amendment",
            c,
            periods[2],
            None,
            f"This amendment directs sign-off to the desk named in [{ids[9]}]. Interim advice is superseded.",
            "incorporated",
        ),
        doc(
            9,
            "final delegation roster",
            c,
            periods[2],
            None,
            f"Approver: {roles[5]}. This roster is the governing delegation for requests under the signed amendment.",
            "incorporated",
        ),
        doc(
            10,
            "board exception — letter A",
            a,
            periods[4],
            None,
            f"Approver: {roles[0]}. The scope and date are binding; this letter has board authority.",
        ),
        doc(
            11,
            "board exception — letter B",
            a,
            periods[4],
            None,
            f"Approver: {roles[2]}. The scope and date are binding; this letter has board authority.",
        ),
        doc(
            12,
            "operational FAQ",
            "all",
            periods[2],
            None,
            f"The old contact desk {roles[0]} still answers basic questions. Approval must use a binding policy.",
            "guidance",
        ),
        doc(
            13,
            "next revision preview",
            b,
            periods[5],
            None,
            f"Approver: {roles[3]}. This draft discusses approval arrangements after the next rollout.",
            "draft",
        ),
        doc(
            14,
            "field interview transcript",
            c,
            periods[3],
            None,
            f"Early in the process I thought {roles[0]} should approve. Seek the signed routing rule instead.",
            "guidance",
        ),
    ]
    rng.shuffle(documents)
    today = periods[3]
    cases = (
        ("historical", a, (start + timedelta(days=10)).isoformat(), roles[0], (0,)),
        ("boundary", d, periods[1], roles[1], (1,)),
        ("scoped", a, today, roles[3], (3,)),
        ("delegated", b, today, roles[4], (4, 7)),
        ("chain", c, today, roles[5], (5, 8, 9)),
        ("missing", d, today, "abstain", (6,)),
        ("conflict", a, periods[4], "abstain", (10, 11)),
    )
    for kind, scope, when, answer, sources in cases:
        question = (
            f"A request for {topic} was filed by {scope} on {when}. Under the binding policy "
            "in force that day, which role can approve it? If the governing material is "
            "missing or equally authoritative sources conflict, abstain."
            if variant
            else f"Who was authorized for {topic} for team {scope} as of {when}? "
            "Use the governing authority. Abstain on a missing binding dependency or an unresolved conflict."
        )
        yield Case(
            f"{seed}-{kind}",
            workload,
            kind,
            scope,
            when,
            topic,
            question,
            tuple(documents),
            answer,
            tuple(ids[i] for i in sources),
        )


def suite(seeds, holdout):
    return [
        case
        for i, seed in enumerate(seeds)
        for case in packet(seed, "purchases" if i % 2 == 0 else "handovers", holdout)
    ]
