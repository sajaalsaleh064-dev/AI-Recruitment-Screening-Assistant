"""Step 8 - Compare one candidate with every job requirement.

For each requirement the candidate gets one of three results:

    Meets the Requirement
    Partially Meets the Requirement
    Does Not Meet the Requirement

Two techniques are combined:

1. Rules (exact, easy to explain)
   - a skill named in the requirement is in the candidate's skill list
   - years of relevant experience compared with the minimum as numbers
   - degree level (diploma < bachelor < master < PhD)
   - language name and level

2. Semantic similarity (meaning, not exact words)
   The requirement and the candidate's information are turned into
   vectors ("embeddings") with sentence-transformers/all-MiniLM-L6-v2.
   Cosine similarity between two vectors says how close their meanings
   are: about 1.0 = same meaning, about 0 = unrelated. This is how
   "GitHub" can match "Git for version control" without shared wording.

Every result carries evidence: lines copied directly from the CV. A result
without evidence is always "Does Not Meet" with "No evidence found".
Nothing here rejects anyone: the output is information for HR to review.

Finalised matching (Step 10) adds:
- common alternative names for skills ("Postgres" = "PostgreSQL",
  "GitHub" shows "Git", "MS Excel" = "Excel", ...)
- requirements that name several tools ("Advanced Excel and SQL") are only
  fully met when every tool is found; otherwise "Partially Meets"
- the Must-Have requirements that are not satisfied are listed per candidate
- a requirement that cannot be evaluated (unexpected error) is flagged for
  HR to check by hand instead of stopping the whole candidate
- when the embedding model cannot be loaded (for example no internet on the
  first run), a simple keyword-based similarity is used and this is shown

Run on the stored CVs:  python -m src.matching
"""
import logging
import re
from datetime import date

import numpy as np

from src.ai_extraction import calculate_years_experience
from src.config import (EMBEDDING_MODEL, SIMILARITY_MEETS, SIMILARITY_PARTIAL,
                        SIMILARITY_RELEVANT)

logger = logging.getLogger(__name__)

MEETS = "Meets the Requirement"
PARTIAL = "Partially Meets the Requirement"
NOT_MET = "Does Not Meet the Requirement"
NO_EVIDENCE = "No evidence found"

# A line that only expresses a wish is not evidence of a skill.
INTENT_PATTERN = re.compile(
    r"\b(interested in|interest in|would like to|want to|wish to|hope to|plan to|"
    r"planning to|eager to|willing to learn|keen to|currently learning|"
    r"in the future|aspire|aspiring)\b", re.IGNORECASE)
# Words in the CV that mark a skill as only basic.
BASIC_WORDS = r"(?:basic|basics|beginner|elementary|familiar|learning|introductory)"

# Other names for the same skill. A candidate skill on the left also counts
# as the skill on the right (rule-based, so the result is easy to explain).
SKILL_ALIASES = {
    "postgres": ["postgresql"], "postgresql": ["postgres"],
    "js": ["javascript"], "javascript": ["js"],
    "ts": ["typescript"], "typescript": ["ts"],
    "k8s": ["kubernetes"], "kubernetes": ["k8s"],
    "ml": ["machine learning"], "machine learning": ["ml"],
    "ms excel": ["excel"], "microsoft excel": ["excel"], "excel": ["microsoft excel"],
    "microsoft power bi": ["power bi"], "powerbi": ["power bi"],
    "amazon web services": ["aws"], "aws": ["amazon web services"],
    "google cloud platform": ["gcp", "google cloud"], "gcp": ["google cloud"],
    "microsoft azure": ["azure"],
    "github": ["git"], "gitlab": ["git"], "bitbucket": ["git"],
    "restful apis": ["rest apis", "rest api"], "rest api": ["rest apis"],
    "node": ["node.js"], "nodejs": ["node.js"], "node.js": ["nodejs"],
    "sklearn": ["scikit-learn"], "scikit-learn": ["sklearn"],
    "english language": ["english"],
}

# Tool and technology names. When a requirement joins several of them with
# "and" or commas, each one is checked separately.
TECH_TERMS = (
    "python", "sql", "excel", "power bi", "tableau", "pandas", "numpy",
    "java", "javascript", "typescript", "c++", "c#", "golang", "rust", "php", "ruby",
    "kotlin", "swift", "html", "css", "react", "angular", "vue", "node.js",
    "django", "flask", "fastapi", "spring", "docker", "kubernetes", "aws", "azure",
    "gcp", "git", "linux", "postgresql", "mysql", "mongodb", "redis", "spark",
    "hadoop", "airflow", "jira", "figma", "photoshop", "illustrator", "pytest",
    "scikit-learn", "tensorflow", "pytorch", "looker", "sas", "spss", "vba",
)

DEGREE_LEVELS = [  # (level number, name, pattern), highest level first
    (4, "PhD", r"\b(ph\.?\s?d|doctorate|doctoral)\b"),
    (3, "Master's", r"\b(master'?s?|m\.?\s?sc|msc|m\.?s\.?c?|mba|m\.?eng|m\.?a)\b"),
    (2, "Bachelor's", r"\b(bachelor'?s?|b\.?\s?sc|bsc|b\.?s|b\.?eng|b\.?a|b\.?tech|undergraduate degree)\b"),
    (1, "Diploma", r"\b(diploma|associate'?s?( degree)?|certificate)\b"),
]
LANGUAGE_LEVELS = [  # (level number, pattern), highest first
    (3, r"\b(native|mother tongue|fluent|fluency|professional|proficient|proficiency|"
        r"advanced|bilingual|excellent|c1|c2)\b"),
    (2, r"\b(intermediate|upper[- ]intermediate|good|conversational|working knowledge|b1|b2)\b"),
    (1, r"\b(basic|beginner|elementary|limited|a1|a2)\b"),
]


# ---------------------------------------------------------------------------
# 1. Embeddings and cosine similarity
# ---------------------------------------------------------------------------
class Embedder:
    """Turns text into vectors with a Sentence Transformers model.

    The model is loaded only when first needed (it takes a while), and
    every text is remembered so it is never embedded twice.
    """

    def __init__(self, model_name=EMBEDDING_MODEL, allow_fallback=False):
        self.model_name = model_name
        self.allow_fallback = allow_fallback
        self.fallback = None          # KeywordEmbedder when the model failed
        self.fallback_reason = None
        self._model = None
        self._cache = {}

    @property
    def description(self):
        if self.fallback:
            return (f"keyword similarity (embedding model unavailable: "
                    f"{self.fallback_reason})")
        return f"embeddings ({self.model_name})"

    def _load_model(self):
        # Imported here because loading PyTorch is slow.
        from sentence_transformers import SentenceTransformer
        logger.info("Loading embedding model %s ...", self.model_name)
        self._model = SentenceTransformer(self.model_name)

    def encode(self, texts):
        """Return one vector (384 numbers for all-MiniLM-L6-v2) per text."""
        texts = list(texts)
        if self.fallback:
            return self.fallback.encode(texts)
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            if self._model is None:
                try:
                    self._load_model()
                except Exception as e:  # not installed, no internet, broken download
                    if not self.allow_fallback:
                        raise
                    self.fallback_reason = f"{type(e).__name__}: {e}"[:200]
                    self.fallback = KeywordEmbedder()
                    logger.warning("Embedding model could not be loaded (%s). Using "
                                   "keyword similarity instead; results are less "
                                   "accurate.", self.fallback_reason)
                    return self.fallback.encode(texts)
            vectors = self._model.encode(missing, show_progress_bar=False)
            for text, vector in zip(missing, vectors):
                self._cache[text] = np.asarray(vector, dtype=float)
        return [self._cache[t] for t in texts]


class KeywordEmbedder:
    """Simple offline stand-in for the embedding model.

    Each text becomes a vector of word and two-word counts, hashed into a
    fixed number of positions, so cosine similarity measures shared words.
    It does not understand meaning ("GitHub" vs "version control"), which is
    why it is only used when the real model cannot be loaded.
    """
    description = "keyword similarity"
    SIZE = 2048
    STOP_WORDS = {"a", "an", "the", "and", "or", "of", "in", "with", "for", "to",
                  "at", "on", "as", "such", "least", "good", "strong", "experience",
                  "knowledge", "skills", "years", "year"}

    # Word endings removed so "developer" and "development" both become
    # "develop", and "analyst" and "analysis" both become "analys".
    SUFFIXES = (("ysis", "ys"), ("yst", "ys"), ("ments", ""), ("ment", ""),
                ("ers", ""), ("er", ""), ("ing", ""), ("ists", ""), ("ist", ""),
                ("ies", "y"), ("es", ""), ("s", ""))

    @classmethod
    def stem(cls, word):
        for suffix, replacement in cls.SUFFIXES:
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                return word[: -len(suffix)] + replacement
        return word

    def encode(self, texts):
        import hashlib
        vectors = []
        for text in texts:
            words = [self.stem(w) for w in re.findall(r"[a-z0-9+#]+", (text or "").lower())
                     if w not in self.STOP_WORDS]
            tokens = words + [f"{a} {b}" for a, b in zip(words, words[1:])]
            vector = np.zeros(self.SIZE)
            for token in tokens:
                digest = hashlib.md5(token.encode("utf-8")).digest()
                vector[int.from_bytes(digest[:4], "little") % self.SIZE] += 1
            vectors.append(vector)
        return vectors


_shared_embedders = {}


def get_embedder(allow_fallback=False):
    """Return a shared Embedder so the model is loaded only once.

    With allow_fallback=True a keyword similarity is used when the model
    cannot be loaded, so screening still works offline. Without it, a
    missing model raises an error (used by the tests of the real model).
    """
    if allow_fallback not in _shared_embedders:
        _shared_embedders[allow_fallback] = Embedder(allow_fallback=allow_fallback)
    return _shared_embedders[allow_fallback]


def cosine_similarity(a, b):
    """Cosine of the angle between two vectors.

        similarity = (a . b) / (|a| * |b|)

    1 means same direction (same meaning), 0 means unrelated.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm == 0:
        return 0.0
    return float(np.dot(a, b) / norm)


def best_match(embedder, query, candidates):
    """Return (similarity, candidate text) for the candidate closest in
    meaning to the query, or (0.0, None) when there are no candidates."""
    candidates = [c for c in candidates if c]
    if not candidates:
        return 0.0, None
    vectors = embedder.encode([query] + candidates)
    scores = [cosine_similarity(vectors[0], v) for v in vectors[1:]]
    index = int(np.argmax(scores))
    return scores[index], candidates[index]


# ---------------------------------------------------------------------------
# 2. Evidence: lines copied from the CV
# ---------------------------------------------------------------------------
def cv_lines(cv_text):
    """Split the CV text into clean lines."""
    lines = []
    for line in (cv_text or "").split("\n"):
        line = line.strip().lstrip("-").strip()
        if line:
            lines.append(line)
    return lines


def is_intent_only(line):
    """True for lines such as "Interested in learning Python"."""
    return bool(INTENT_PATTERN.search(line))


def _contains_term(text, term):
    """Whole-word search that also works for "C++", "C#" and plurals."""
    term = term.lower().strip()
    if not term:
        return False
    if len(term) > 3 and term.endswith("s"):
        term = term[:-1]
    pattern = r"(?<![a-z0-9])" + re.escape(term) + r"s?(?![a-z0-9+#])"
    return re.search(pattern, text.lower()) is not None


def find_evidence(lines, phrases, limit=3):
    """Return CV lines that mention any of the phrases (wish lines excluded).

    If a phrase is not found word for word, the line sharing most of its
    words is used, provided at least half of the words are there.
    """
    evidence = []
    usable = [line for line in lines if not is_intent_only(line)]
    for phrase in phrases:
        if not phrase:
            continue
        found = [line for line in usable if _contains_term(line, phrase)]
        if not found:
            words = [w for w in re.findall(r"[a-z0-9+#]+", phrase.lower()) if len(w) > 2]
            scored = [(sum(w in line.lower() for w in words), line) for line in usable]
            best = max(scored, default=(0, None))
            if words and best[0] * 2 >= len(words) and best[0] > 0:
                found = [best[1]]
        for line in found[:1]:
            if line not in evidence:
                evidence.append(line)
    return evidence[:limit]


# ---------------------------------------------------------------------------
# 3. One result
# ---------------------------------------------------------------------------
def _result(requirement, status, explanation, evidence=(), similarity=None, method="rule"):
    """Build one result. Enforces: no evidence -> cannot meet the requirement."""
    evidence = list(evidence)
    if status != NOT_MET and not evidence:
        status = NOT_MET
        explanation += " No supporting line could be found in the CV, so it is not counted."
    if status == NOT_MET:
        evidence = []
    return {
        "requirement_id": requirement["id"],
        "category": requirement["category"],
        "requirement": requirement["requirement"],
        "must_have": requirement["must_have"],
        "status": status,
        "evidence": evidence if evidence else [NO_EVIDENCE],
        "similarity": None if similarity is None else round(similarity, 2),
        "method": method,
        "explanation": explanation,
        "needs_manual_check": False,
    }


def _manual_check_result(requirement, error):
    """A requirement that could not be evaluated: HR checks it by hand.

    Counted as not met in the score, but never treated as a missing
    Must-Have, because the program does not know the answer.
    """
    return {
        "requirement_id": requirement["id"],
        "category": requirement["category"],
        "requirement": requirement["requirement"],
        "must_have": requirement["must_have"],
        "status": NOT_MET,
        "evidence": [NO_EVIDENCE],
        "similarity": None,
        "method": "error",
        "explanation": (f"Could not be evaluated automatically ({type(error).__name__}: "
                        f"{error}). HR should check this requirement in the CV."),
        "needs_manual_check": True,
    }


def _status_from_similarity(score):
    if score >= SIMILARITY_MEETS:
        return MEETS
    if score >= SIMILARITY_PARTIAL:
        return PARTIAL
    return NOT_MET


# ---------------------------------------------------------------------------
# 4. Matching per category
# ---------------------------------------------------------------------------
def _semantic_units(profile):
    """Texts a requirement may be compared with: the extracted skills and
    the CV's sentences (not contact lines, not wishes)."""
    sentences = [line for line in profile["lines"]
                 if len(line.split()) >= 3 and "@" not in line and not is_intent_only(line)]
    return list(dict.fromkeys(profile["info"]["skills"] + sentences))


def skill_names(skill):
    """The skill and its other common names ("Postgres" -> also "PostgreSQL")."""
    return [skill] + SKILL_ALIASES.get(skill.lower().strip(), [])


def names_skill(text, skill):
    """True when the text names this skill or one of its other names."""
    return any(_contains_term(text, name) for name in skill_names(skill))


def requirement_parts(text):
    """Split "Advanced Excel and SQL" into the tools it asks for, all required.

    Only parts that name a known tool are returned; "or" stays inside a part
    because it lists alternatives ("Power BI or Tableau" = one part).
    Returns [] when the requirement does not join several tools.
    """
    pieces = re.split(r",|;|\band\b|&|\bas well as\b|\bplus\b", text, flags=re.IGNORECASE)
    parts = [p.strip() for p in pieces
             if p.strip() and any(_contains_term(p, term) for term in TECH_TERMS)]
    return parts if len(parts) >= 2 else []


def _part_is_covered(part, skills, usable_text):
    """A part is covered when a candidate skill names it, or when one of its
    tool names appears in the CV outside wish statements."""
    if any(names_skill(part, s) for s in skills):
        return True
    terms = [t for t in TECH_TERMS if _contains_term(part, t)]
    return any(_contains_term(usable_text, t) for t in terms)


def match_skill(requirement, profile, embedder):
    text = requirement["requirement"]
    info, lines = profile["info"], profile["lines"]

    # Rule: a skill from the candidate's list (or another name for it) is
    # named in the requirement.
    named = [s for s in info["skills"] if names_skill(text, s)]
    evidence = find_evidence(lines, named)
    if named and evidence:
        parts = requirement_parts(text)
        usable = "\n".join(line for line in lines if not is_intent_only(line))
        missing = [p for p in parts if not _part_is_covered(p, info["skills"], usable)]
        if missing:
            found = [p for p in parts if p not in missing]
            return _result(requirement, PARTIAL,
                           f"The requirement asks for {len(parts)} things. Found in the CV: "
                           f"{'; '.join(found)}. {NO_EVIDENCE} for: {'; '.join(missing)}.",
                           evidence)
        only_basic = all(
            re.search(re.escape(s.lower()) + r"\s*\(\s*" + BASIC_WORDS,
                      profile["text"].lower()) for s in named)
        if only_basic:
            return _result(requirement, PARTIAL,
                           f"The CV lists {', '.join(named)}, but describes it as basic.",
                           evidence)
        return _result(requirement, MEETS,
                       f"The CV lists {', '.join(named)}, named in this requirement.",
                       evidence)

    # Semantic: closest skill or sentence by meaning.
    score, closest = best_match(embedder, text, _semantic_units(profile))
    status = _status_from_similarity(score)
    if status == NOT_MET:
        return _result(requirement, NOT_MET,
                       f"{NO_EVIDENCE}. Nothing in the CV is close in meaning "
                       f"(highest similarity {score:.2f}).", similarity=score,
                       method="rule+semantic")
    evidence = find_evidence(lines, [closest])
    strength = ("closely matches" if status == MEETS
                else "is only loosely related to")
    return _result(requirement, status,
                   f'No exact keyword match, but "{closest}" {strength} this '
                   f"requirement in meaning (similarity {score:.2f}).",
                   evidence, score, "semantic")


def experience_topic(requirement_text):
    """"At least 2 years of experience in Python development" -> "Python development"."""
    topic = re.sub(
        r"^\s*(?:at least|minimum(?: of)?|min\.?|over|more than)?\s*\d+(?:\.\d+)?\s*\+?\s*"
        r"(?:years?|yrs?)(?:\s+of)?(?:\s+[\w-]+){0,2}?\s+experience(?:\s+(?:in|with|as|of))?\s*",
        "", requirement_text, flags=re.IGNORECASE).strip()
    return topic or requirement_text


def match_experience(requirement, profile, embedder, today=None):
    info, lines = profile["info"], profile["lines"]
    jobs = info["work_experience"]
    if not jobs:
        return _result(requirement, NOT_MET,
                       f"{NO_EVIDENCE}. The CV lists no work experience.")

    # Which jobs are related to the field the requirement asks for?
    topic = experience_topic(requirement["requirement"])
    scored = []
    for job in jobs:
        title = job["job_title"] or ""
        texts = [title, f"{title}: {job['description']}" if job["description"] else None]
        score, _ = best_match(embedder, topic, texts)
        scored.append((score, job))
    relevant = [job for score, job in scored if score >= SIMILARITY_RELEVANT]
    top_score, top_job = max(scored, key=lambda pair: pair[0])

    if not relevant:
        return _result(
            requirement, NOT_MET,
            f"{NO_EVIDENCE} of related experience. The CV lists {len(jobs)} job(s), "
            f'but none is related to "{topic}" (closest: {top_job["job_title"]}, '
            f"similarity {top_score:.2f}).", similarity=top_score, method="rule+semantic")

    evidence = find_evidence(lines, [j["company"] or j["job_title"] for j in relevant])
    titles = ", ".join(j["job_title"] or "?" for j in relevant)
    minimum = requirement.get("min_years")
    if minimum is None:
        status = _status_from_similarity(top_score)
        status = PARTIAL if status == NOT_MET else status
        return _result(requirement, status,
                       f"Related experience found: {titles} (similarity {top_score:.2f}).",
                       evidence, top_score, "rule+semantic")

    years = calculate_years_experience(relevant, today)
    source = "calculated from the job dates"
    if years is None and info["stated_years_experience"] is not None:
        years, source = info["stated_years_experience"], "stated in the CV"
    if years is None:
        return _result(requirement, PARTIAL,
                       f"Related experience found ({titles}), but the CV gives no dates, "
                       f"so the {minimum:g} year minimum cannot be checked.",
                       evidence, top_score, "rule+semantic")
    detail = f"{years:g} year(s) of related experience ({titles}), {source}"
    if years >= minimum:
        return _result(requirement, MEETS,
                       f"{detail}; the minimum is {minimum:g}.",
                       evidence, top_score, "rule+semantic")
    return _result(requirement, PARTIAL,
                   f"{detail}; this is below the minimum of {minimum:g}.",
                   evidence, top_score, "rule+semantic")


def degree_level(text):
    """Return (level number, level name) for the highest degree named in the text."""
    for level, name, pattern in DEGREE_LEVELS:
        if re.search(pattern, (text or "").lower()):
            return level, name
    return 0, None


def match_education(requirement, profile, embedder):
    text = requirement["requirement"]
    info, lines = profile["info"], profile["lines"]
    if not info["education"]:
        return _result(requirement, NOT_MET,
                       f"{NO_EVIDENCE}. The CV lists no education.")

    required_level, required_name = degree_level(text)
    best = None
    for entry in info["education"]:
        described = " in ".join(v for v in (entry["degree"], entry["field"]) if v)
        level, level_name = degree_level(entry["degree"])
        score, _ = best_match(embedder, text, [described])
        field_ok = bool(entry["field"] and _contains_term(text, entry["field"])) \
            or score >= SIMILARITY_MEETS
        level_ok = required_level == 0 or level >= required_level
        rank = (level_ok + field_ok, score)
        if best is None or rank > best[0]:
            best = (rank, entry, described, level_name, level_ok, field_ok, score)

    _, entry, described, level_name, level_ok, field_ok, score = best
    evidence = find_evidence(lines, [entry["institution"], entry["degree"], entry["field"]],
                             limit=2)
    if level_ok and field_ok:
        return _result(requirement, MEETS,
                       f'"{described}" has the required level and a matching field '
                       f"(similarity {score:.2f}).", evidence, score, "rule+semantic")
    if level_ok:
        return _result(requirement, PARTIAL,
                       f'"{described}" has the required level, but the field does not '
                       f"clearly match (similarity {score:.2f}). HR should judge whether "
                       "it is a related field.", evidence, score, "rule+semantic")
    if field_ok:
        return _result(requirement, PARTIAL,
                       f'"{described}" is in a matching field, but the level '
                       f"({level_name or 'not stated'}) is below the required "
                       f"{required_name}.", evidence, score, "rule+semantic")
    return _result(requirement, NOT_MET,
                   f'{NO_EVIDENCE} of the required education. The CV lists "{described}", '
                   f"which has neither the required level nor a matching field "
                   f"(similarity {score:.2f}).", similarity=score, method="rule+semantic")


def language_level(text):
    for level, pattern in LANGUAGE_LEVELS:
        if re.search(pattern, (text or "").lower()):
            return level
    return 0  # not stated


def match_language(requirement, profile, embedder=None):
    text = requirement["requirement"]
    info, lines = profile["info"], profile["lines"]
    spoken = [l for l in info["languages"] if _contains_term(text, l["language"])]
    if not spoken:
        return _result(requirement, NOT_MET,
                       f"{NO_EVIDENCE}. The CV does not list this language.")
    language = spoken[0]
    evidence = find_evidence(lines, [language["language"]], limit=1)
    required = language_level(text)
    actual = language_level(language["level"])
    shown = language["level"] or "level not stated"
    if required == 0 or actual >= required:
        return _result(requirement, MEETS,
                       f"The CV lists {language['language']} ({shown}).", evidence)
    return _result(requirement, PARTIAL,
                   f"The CV lists {language['language']} ({shown}), which is below "
                   "the level the requirement asks for.", evidence)


def match_certification(requirement, profile, embedder):
    text = requirement["requirement"]
    info, lines = profile["info"], profile["lines"]
    certificates = info["certifications"]
    if not certificates:
        return _result(requirement, NOT_MET,
                       f"{NO_EVIDENCE}. The CV lists no certifications.")

    def short(name):  # "AWS Cloud Practitioner (2023)" -> "AWS Cloud Practitioner"
        return re.sub(r"\s*\(.*?\)\s*$", "", name).strip()

    named = [c for c in certificates if _contains_term(text, short(c))]
    if named:
        return _result(requirement, MEETS,
                       f"The CV lists {named[0]}, named in this requirement.",
                       find_evidence(lines, [short(named[0])]))

    score, closest = best_match(embedder, text, certificates)
    status = _status_from_similarity(score)
    if status == NOT_MET:
        return _result(requirement, NOT_MET,
                       f"{NO_EVIDENCE}. The CV's certifications are not related "
                       f'(closest: "{closest}", similarity {score:.2f}).',
                       similarity=score, method="rule+semantic")
    return _result(requirement, status,
                   f'"{closest}" is similar in meaning (similarity {score:.2f}). '
                   "HR should confirm it is equivalent.",
                   find_evidence(lines, [short(closest)]), score, "semantic")


MATCHERS = {
    "skill": match_skill,
    "experience": match_experience,
    "education": match_education,
    "language": match_language,
    "certification": match_certification,
}


# ---------------------------------------------------------------------------
# 5. One candidate against the whole job
# ---------------------------------------------------------------------------
def match_candidate(job, record, embedder=None, today=None):
    """Compare one stored CV record with every requirement of the job."""
    candidate = {
        "name": (record.get("cv_info") or {}).get("name")
                or record["candidate"]["name_from_email"] or "Unknown",
        "email": record["candidate"]["email_from_email"],
        "message_id": record.get("message_id"),
        "cv_file": record.get("cv_file"),
    }
    outcome = {"candidate": candidate, "job_title": job.get("job_title"),
               "analysed": False, "results": [], "summary": {}}
    if not record.get("cv_info"):
        outcome["note"] = ("This CV could not be analysed automatically "
                           "(unreadable file or AI extraction failed). "
                           "It needs manual review by HR.")
        return outcome

    embedder = embedder or get_embedder(allow_fallback=True)
    profile = {"info": record["cv_info"], "text": record.get("cv_text", ""),
               "lines": cv_lines(record.get("cv_text", ""))}
    for requirement in job["requirements"]:
        # Each requirement is evaluated on its own: an error in one of them
        # is flagged for HR and the other requirements are still checked.
        try:
            matcher = MATCHERS[requirement["category"]]
            if requirement["category"] == "experience":
                result = matcher(requirement, profile, embedder, today or date.today())
            else:
                result = matcher(requirement, profile, embedder)
        except Exception as e:
            logger.exception("Requirement %s could not be evaluated", requirement.get("id"))
            result = _manual_check_result(requirement, e)
        outcome["results"].append(result)

    statuses = [r["status"] for r in outcome["results"]]
    outcome["analysed"] = True
    outcome["similarity_method"] = getattr(embedder, "description", "embeddings")
    outcome["summary"] = {"meets": statuses.count(MEETS),
                          "partially_meets": statuses.count(PARTIAL),
                          "does_not_meet": statuses.count(NOT_MET)}
    outcome.update(must_have_check(outcome["results"]))
    return outcome


def must_have_check(results):
    """Which Must-Have requirements are not satisfied, and why.

    unmet_must_haves     "Does Not Meet": no evidence in the CV
    partial_must_haves   only partially met: HR has to decide
    manual_must_haves    could not be evaluated: HR checks by hand
    all_must_haves_met   True only when every Must-Have is fully met
    """
    def item(r):
        return {"requirement_id": r["requirement_id"], "requirement": r["requirement"],
                "explanation": r["explanation"]}

    must = [r for r in results if r["must_have"]]
    manual = [r for r in must if r.get("needs_manual_check")]
    unmet = [r for r in must if r["status"] == NOT_MET and not r.get("needs_manual_check")]
    partial = [r for r in must if r["status"] == PARTIAL]
    return {"unmet_must_haves": [item(r) for r in unmet],
            "partial_must_haves": [item(r) for r in partial],
            "manual_must_haves": [item(r) for r in manual],
            "all_must_haves_met": all(r["status"] == MEETS for r in must)}


def format_match(outcome):
    """Readable report for one candidate."""
    lines = [f"Candidate: {outcome['candidate']['name']} "
             f"<{outcome['candidate']['email']}>  |  Job: {outcome['job_title']}"]
    if not outcome["analysed"]:
        return "\n".join(lines + [outcome["note"]])
    for r in outcome["results"]:
        priority = "MUST-HAVE" if r["must_have"] else "optional"
        lines.append(f"\n{r['requirement_id']} [{priority}] {r['requirement']}")
        lines.append(f"   Result  : {r['status']}")
        lines.append(f"   Why     : {r['explanation']}")
        for quote in r["evidence"]:
            lines.append(f"   Evidence: {quote}")
    s = outcome["summary"]
    lines.append(f"\nSummary: {s['meets']} met, {s['partially_meets']} partially met, "
                 f"{s['does_not_meet']} not met")
    lines.append(f"Similarity: {outcome.get('similarity_method', 'embeddings')}")
    if outcome.get("all_must_haves_met"):
        lines.append("All Must-Have requirements are met.")
    for title, key in (("Must-Have requirements NOT satisfied", "unmet_must_haves"),
                       ("Must-Have requirements only partially met", "partial_must_haves"),
                       ("Must-Have requirements HR must check by hand", "manual_must_haves")):
        if outcome.get(key):
            lines.append(f"{title}:")
            lines.extend(f"   - {r['requirement_id']} {r['requirement']}"
                         for r in outcome[key])
    return "\n".join(lines)


if __name__ == "__main__":
    from src.job_description import JobDescriptionError, load_job
    from src.text_extractor import load_cv_records

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    try:
        current_job = load_job()
    except JobDescriptionError as e:
        raise SystemExit(f"Job description problem: {e}")
    stored = load_cv_records()
    if not stored:
        print("No stored CVs. Run 'python main.py' first.")
    for cv_record in stored:
        print("\n" + "=" * 78)
        print(format_match(match_candidate(current_job, cv_record)))
