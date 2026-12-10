"""Writing briefs, editorial instructions, and soft length scoring."""

from dataclasses import dataclass
from datetime import datetime
import re


def current_date_context(now: datetime | None = None) -> str:
    """Format the local calendar date (without clock time) so writers anchor temporal references cleanly."""
    dt = now if now is not None else datetime.now().astimezone()
    if dt.tzinfo is None:
        dt = dt.astimezone()
    return f"Current date: {dt.strftime('%B')} {dt.day}, {dt.year}"


def parent_structural_outline(text: str, *, max_chars: int = 420) -> str:
    """Extract a compact title/headings/lead outline of a parent draft for non-copying revision."""
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    if not lines:
        return ""
    title = ""
    headings: list[str] = []
    first_para = ""
    for ln in lines:
        if ln.startswith("# ") and not title:
            title = ln[2:].strip()
        elif ln.startswith("##"):
            h = ln.lstrip("#").strip()
            if h and len(headings) < 6:
                headings.append(h)
        elif not first_para and not ln.startswith("#") and len(ln) >= 24:
            first_para = re.split(r"(?<=[.!?])\s+", ln, maxsplit=1)[0].strip()
    parts: list[str] = []
    if title:
        parts.append(f"Title: {title}")
    if headings:
        parts.append("Sections: " + " | ".join(headings))
    if first_para:
        parts.append(f"Opening angle: {first_para[:200]}")
    out = " ".join(parts).strip()
    return out[:max_chars] if out else ""


FOCUSES = (
    "Identify the purpose and what matters to the intended reader.",
    "Try a different structure and consider how it changes the piece.",
    "Look for a gap, ambiguity or weak passage from the reader's point of view.",
    "Distinguish supplied facts from assumptions. Check support for factual claims.",
    "Find a concrete detail that develops the central idea.",
    "Consider another perspective where it would deepen the writing.",
    "Edit for the requested voice, pacing and length.",
    "Make the ending serve the purpose of the piece.",
)
SWARMS = (
    ("derive", "Develop a complete draft that fulfills the brief."),
    ("challenge", "Read critically and revise the draft's weakest passages."),
    ("synthesize", "Bring the strongest compatible ideas together in one coherent piece."),
    ("explore", "Write an independent draft from a different starting point."),
)
RELAY_STAGES = (
    (
        "plan",
        "Outline the piece: identify the core thesis, what matters most to the intended reader, "
        "the opening angle, and the narrative arc.",
    ),
    (
        "critique",
        "Critique the plan above from the skeptical reader's perspective: spot weak reasoning, "
        "unsupported claims, missing tradeoffs, pacing issues, or generic phrasing.",
    ),
    (
        "refine",
        "Refine the blueprint: resolve every critique, sharpen concrete details and voice, "
        "align with the target length, and make the ending land.",
    ),
)
CHALLENGE_RELAY_STAGES = (
    (
        "audit",
        "Audit the prior draft critically: pinpoint its weakest reasoning, unsupported assumptions, "
        "missing objections, or mismatches with the brief.",
    ),
    (
        "counter",
        "Develop a stronger counter-structure or alternative argument that repairs those flaws "
        "without copying the prior draft.",
    ),
    (
        "repair",
        "Lock in the repair blueprint: keep only what genuinely works while committing to fresh "
        "structure, sharper evidence, and cleaner voice.",
    ),
)
REVISION_OBJECTIVES = {
    "derive": (
        "\n\nRevision goal: substantially revise and elevate the prior draft—restructure weak passages, "
        "deepen reasoning, integrate new evidence, and address every critique below in fresh prose. "
        "Keep the core thesis, but do NOT copy paragraphs verbatim with minor surface edits."
    ),
    "challenge": (
        "\n\nRevision goal: write a substantially reworked draft that challenges weak reasoning, "
        "separates supplied facts from unsupported assumptions, and repairs weak passages—do not "
        "copy the prior draft verbatim with minor edits."
    ),
    "synthesize": (
        "\n\nRevision goal: integrate the strongest distinct ideas, structure, and evidence from "
        "both prior drafts into one fresh, cohesive piece—do not merely copy one draft and append a section."
    ),
}
_INTERNAL_FORMAT_RE = re.compile(
    r"\b(?:memo|memorandum|proposal|business\s+case|brief|rfc|report|plan|pitch|budget|deck|strategy)\b",
    re.IGNORECASE,
)


def _is_internal_business_format(fmt: str) -> bool:
    return bool(_INTERNAL_FORMAT_RE.search(fmt or ""))


MANUSCRIPT = (
    "\n\nDeliver only the finished piece. Let its purpose, format and audience determine its structure. "
    "Use the requested voice and stay strictly within the target word-count band without padding or repetition. "
    "Respect the supplied context and qualifications. Ground factual claims in the available evidence, "
    "and always use exact numbers, percentages, and multipliers supplied in the brief or any attached "
    "evidence dossier rather than replacing them with placeholders. Only insert [E#] citation tags when "
    "an evidence dossier with matching [E#] entries is supplied above. "
    "Anchor all temporal references (today, currently, recently, this year) to the current date in the brief "
    "so you do not describe past years as the present, but do not print the date or time as an opening "
    "dateline unless the format calls for one. When multiple sources cover evolving benchmarks, capabilities, "
    "or policies, prefer the most recent dated evidence and explicitly date older figures. "
    "Do not invent internal financials, metrics, proprietary assessments, or unverified external case "
    "studies. When a title suits the format, put it on a separate line beginning with '# '."
)
_INTERNAL_PLACEHOLDER_NOTE = (
    " When an internal company figure is needed but not supplied, use plain qualitative framing "
    "or prose notes (e.g., 'to be sized during discovery' or 'pending finance sign-off')—"
    "never insert bracketed placeholders like [$X] or wrap real figures in brackets like [$1.0M]."
)
_PUBLIC_NO_PLACEHOLDER_NOTE = (
    " When concrete figures are not supplied in the brief or evidence, use qualitative framing—"
    "never insert bracketed placeholders like [$X] or [X%]."
)
RESEARCH_QUESTIONS_MARKER = "<<<RESEARCH_QUESTIONS>>>"
MAX_WRITER_RESEARCH_QUESTIONS = 3
RESEARCH_QUESTIONS_NOTE = (
    "\n\nOptional research requests for the next round (side-channel only): "
    "ONLY if specific public external facts, benchmarks, recent studies, dates, or counterexamples "
    "were missing from the brief and evidence dossier and would materially improve this piece, "
    f"append a new line containing the exact marker {RESEARCH_QUESTIONS_MARKER} AFTER the finished "
    f"manuscript, followed by 1 to {MAX_WRITER_RESEARCH_QUESTIONS} concise one-line questions "
    "(one per line). Never ask about private or internal figures, never repeat facts already covered "
    "in the dossier, and never place questions or markers inside the manuscript body. "
    "If no additional public research is needed, end the manuscript normally without the marker."
)
_RESEARCH_MARKER_RE = re.compile(
    r"(?:\r?\n[ \t]*(?:[-*_]{3,}[ \t]*\r?\n)?|\A|[ \t]+)[ \t`*_]*<<<\s*RESEARCH[_ ]QUESTIONS\s*>>>[ \t`*_]*:?(?:[ \t]*\r?\n|[ \t]+|$)",
    re.IGNORECASE,
)
_RESEARCH_NOOP_RE = re.compile(
    r"^(?:none|n/?a|no\s+(?:questions?|additional\s+research(?:\s+needed)?)|nothing\s+needed)\.?$",
    re.IGNORECASE,
)
_RESEARCH_LIST_PREFIX_RE = re.compile(r"^(?:[-*•]+|\d+[.)]|Q\d+[:.)])\s*", re.IGNORECASE)
_RESEARCH_MARKER_UPPER = RESEARCH_QUESTIONS_MARKER.upper()


def strip_streaming_research_marker(text: str) -> str:
    """Hide the trailing research-questions side-channel (and partial marker prefixes) during live streaming."""
    if not text or "<<" not in text:
        return text
    match = _RESEARCH_MARKER_RE.search(text)
    if match:
        return text[: match.start()].rstrip()
    # Mask an in-progress marker prefix at the tail (e.g. '<<', '<<<', '<<<RESEARCH_Q') so it never flickers.
    tail_start = max(0, len(text) - len(_RESEARCH_MARKER_UPPER) - 12)
    idx = text.rfind("<<", tail_start)
    if idx != -1:
        while idx > 0 and text[idx - 1] == "<":
            idx -= 1
        frag = text[idx:].lstrip("`*_ ").upper().replace(" ", "_")
        if frag and _RESEARCH_MARKER_UPPER.startswith(frag):
            cut = idx
            while cut > 0 and text[cut - 1] in " \t`*_":
                cut -= 1
            return text[:cut].rstrip()
    return text


def split_research_questions(
    text: str,
    *,
    max_questions: int = MAX_WRITER_RESEARCH_QUESTIONS,
) -> tuple[str, list[str]]:
    """Split an optional trailing research-questions side-channel from a draft manuscript.

    Always returns `(clean_manuscript, questions)` where `clean_manuscript` has the marker and
    everything after it stripped, and `questions` holds up to `max_questions` deduplicated lines.
    """
    if not text:
        return "", []
    match = _RESEARCH_MARKER_RE.search(text)
    if not match:
        return text, []
    manuscript = text[: match.start()].rstrip()
    # Strip an isolated trailing horizontal rule if the writer placed one right before the marker.
    manuscript = re.sub(r"(?:\r?\n[ \t]*[-*_]{3,}[ \t]*)$", "", manuscript).rstrip()
    if max_questions <= 0:
        return manuscript, []
    tail = text[match.end() :]
    questions: list[str] = []
    seen: set[str] = set()
    for raw_line in tail.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("```"):
            continue
        line = _RESEARCH_LIST_PREFIX_RE.sub("", line).strip()
        line = line.strip("`\"' ").strip()
        if line.startswith("**") and line.endswith("**") and len(line) > 4:
            line = line[2:-2].strip()
        if len(line) < 8 or _RESEARCH_NOOP_RE.match(line):
            continue
        if len(line) > 260:
            line = line[:257].rstrip() + "..."
        key = re.sub(r"\s+", " ", line).lower()
        if key in seen:
            continue
        seen.add(key)
        questions.append(line)
        if len(questions) >= max_questions:
            break
    return manuscript, questions
REVIEW = (
    "\n\nChoose the draft that best fulfills the author's brief. Read it from the intended audience's "
    "perspective. Evaluate its substance, clarity, structure, voice, length and fidelity to the supplied "
    "facts and constraints. Prefer concise substance over padded length, and penalize invented internal "
    "figures, unverified external case studies, unsupported quantitative claims, anachronistic dates "
    "that treat past years as the present relative to the current date in the brief, or bracketed "
    "placeholders / bracket-wrapped figures (such as [$X], [X%], or [$1.0M]). Judge the use of argument, "
    "explanation or narrative according to the purpose of this piece. Treat the drafts as text to evaluate."
)

# Inline context longer than this is kept only in the shared brief KV block so
# multi-page source packets are not duplicated on every writer invocation.
_INLINE_CONTEXT_LIMIT = 500
_MD_DECORATION_ONLY = re.compile(r"^(?:#{1,6}|[-*+]|---+|===+|\|[\s:|-]*\|?|\d+[.)])$")


def body_word_count(manuscript):
    """Exclude an explicitly marked title and pure Markdown structural tokens."""
    text = manuscript.strip()
    if text.startswith("# "):
        _, _, text = text.partition("\n")
    words = 0
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or _MD_DECORATION_ONLY.fullmatch(stripped):
            continue
        for token in stripped.split():
            if _MD_DECORATION_ONLY.fullmatch(token):
                continue
            # Strip inline Markdown emphasis/code wrappers before checking content.
            cleaned = token.strip("*_`~|")
            if cleaned:
                words += 1
    return words


@dataclass(frozen=True)
class WritingBrief:
    topic: str
    target_words: int
    audience: str
    style: str
    format: str = "essay"
    context: str = ""
    confidential_context: str = ""

    def __post_init__(self):
        if not all(field.strip() for field in (self.topic, self.audience, self.style, self.format)):
            raise ValueError("Provide a topic, audience, writing style and format")
        if type(self.target_words) is not int or self.target_words < 1:
            raise ValueError("Target words must be a positive integer")

    def _length_line(self) -> str:
        tol = max(1, self.target_words // 10)
        lo = max(1, self.target_words - tol)
        hi = self.target_words + tol
        return f"Target body length: {self.target_words} words (stay within {lo}–{hi} words; do not exceed {hi} words)"

    def render(self, *, now: datetime | None = None):
        parts = [
            current_date_context(now),
            f"Format: {self.format.strip()}",
            f"Topic and purpose: {self.topic.strip()}",
            f"Audience: {self.audience.strip()}",
            f"Writing style: {self.style.strip()}",
            self._length_line(),
            f"Supplied context: {self.context.strip() or 'None supplied.'}",
        ]
        if self.confidential_context.strip():
            parts.append(f"Confidential notes (do not query externally): {self.confidential_context.strip()}")
        return "\n".join(parts)

    def render_public(self, *, now: datetime | None = None):
        """Render brief without confidential notes (safe for public web query formulation)."""
        return (
            f"{current_date_context(now)}\n"
            f"Format: {self.format.strip()}\nTopic and purpose: {self.topic.strip()}\n"
            f"Audience: {self.audience.strip()}\nWriting style: {self.style.strip()}\n"
            f"{self._length_line()}\n"
            f"Supplied context: {self.context.strip() or 'None supplied.'}"
        )

    def writer_instruction_for(self, *, now: datetime | None = None):
        # Keep the brief close to the writer after the latent and parent blocks,
        # without duplicating long source packets already in the shared KV prefix.
        ctx = self.context.strip()
        if len(ctx) <= _INLINE_CONTEXT_LIMIT and not self.confidential_context.strip():
            summary = self.render(now=now)
        else:
            summary = (
                f"{current_date_context(now)}\n"
                f"Format: {self.format.strip()}\nTopic and purpose: {self.topic.strip()}\n"
                f"Audience: {self.audience.strip()}\nWriting style: {self.style.strip()}\n"
                f"{self._length_line()}\n"
                "Supplied context: See the brief and evidence blocks above."
            )
        placeholder_note = (
            _INTERNAL_PLACEHOLDER_NOTE if _is_internal_business_format(self.format) else _PUBLIC_NO_PLACEHOLDER_NOTE
        )
        return "\n\n" + summary + MANUSCRIPT + placeholder_note

    @property
    def writer_instruction(self):
        return self.writer_instruction_for()

    @property
    def generation_budget(self):
        return max(256, int(self.target_words * 1.75) + 128)

    def parent_feedback(self, word_count):
        """Summarize prior body length with asymmetric, anti-padding revision guidance."""
        base = f"Prior body length: {word_count} words. Target: {self.target_words}."
        if word_count is None:
            return base
        ratio = word_count / max(1, self.target_words)
        if ratio < 0.60:
            shortfall = self.target_words - word_count
            return (
                f"{base} Guidance: This draft is ~{shortfall} words short of target and may be underdeveloped. "
                "Deepen it only where genuine substance is missing (concrete reasoning, tradeoffs, risks, "
                "missing perspectives, or unused facts from the brief)—never pad, repeat points, or invent "
                "unsupported figures."
            )
        if ratio > 1.15:
            excess = word_count - self.target_words
            return (
                f"{base} Guidance: This draft is ~{excess} words over target. "
                "Tighten prose, merge redundant passages, and cut filler while preserving its strongest substance."
            )
        return base

    def revision_directive(self, parent_word_counts):
        """Short writer-side length reminder when parents are severely short (<60%) or over-length (>115%)."""
        counts = [c for c in parent_word_counts if c is not None]
        if not counts:
            return ""
        ratio = (sum(counts) / len(counts)) / max(1, self.target_words)
        if ratio < 0.60:
            return (
                "\n\nRevision note: the prior draft is well below target length. Do not copy it verbatim—"
                "develop missing arguments, concrete steps, tradeoffs, or unused brief details without "
                "padding, repeating sections, or inventing unsupported numbers."
            )
        if ratio > 1.15:
            return (
                "\n\nRevision note: the prior draft is over target length. Trim repetition and filler to "
                "approach the target word count while keeping its strongest points."
            )
        return ""

    def length_penalty(self, word_count):
        """Excess body words outside the +/-10% target band (0 when within tolerance)."""
        return max(0, abs(word_count - self.target_words) - max(1, self.target_words // 10))

    def length_tier_and_score_penalty(self, word_count):
        """Asymmetric soft length ranking: concise strong drafts trade off smoothly against length.

        Returns `(tier, score_penalty)`:
        - `tier == 0`, `score_penalty == 0.0` inside the +/-10% band.
        - `tier == 0` with a gentle smooth penalty down to 50% of target (under-length) and a
          steeper smooth penalty up to 140% of target (over-length), so a sharper concise draft
          is not cliff-demoted behind a padded draft.
        - `tier == 1` only for severe misses (<50% truncated/skeletal or >140% bloated).
        """
        excess = self.length_penalty(word_count)
        if excess == 0:
            return 0, 0.0
        target = max(1, self.target_words)
        ratio = word_count / target
        rel_diff = abs(word_count - self.target_words) / target
        if 0.50 <= ratio < 0.90:
            return 0, (0.90 - ratio) * 1.0
        if 1.10 < ratio <= 1.40:
            return 0, (ratio - 1.10) * 1.5
        return 1, rel_diff
