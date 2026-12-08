"""
RAG agent for the Digital Mine Safety Officer.

Pipeline: dense FAISS + BM25 -> reciprocal-rank fusion -> cross-encoder rerank
          -> Gemini (google-genai) with exponential backoff and a fallback model.

Public API (all blocking - call from a worker thread):
    load_resources()                          warm the index/models (idempotent, thread-safe)
    ask(query)                                strict, cited Q&A over the report
    run_task(task_prompt, retrieval_query)    grounded free-form task (audit report, update analysis)

Gemini failures are RAISED, never returned as text, so callers can avoid caching them.
"""
import os
import pathlib
import pickle
import random
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv()

# =========================
# Configuration
# =========================
BASE_DIR = pathlib.Path(__file__).resolve().parent
VECTORSTORE_DIR = BASE_DIR / "vectorstore"


def _resolve_path(env_var: str, filename: str) -> pathlib.Path:
    """Env override -> vectorstore/<file> -> next to agent.py (first one that exists)."""
    if os.getenv(env_var):
        return pathlib.Path(os.environ[env_var])
    for folder in (VECTORSTORE_DIR, BASE_DIR):
        if (folder / filename).exists():
            return folder / filename
    return VECTORSTORE_DIR / filename  # not found: reported by load_resources()


INDEX_PATH = _resolve_path("FAISS_INDEX_PATH", "coal.faiss")
META_PATH = _resolve_path("FAISS_META_PATH", "coal.pkl")

EMBED_MODEL = "all-MiniLM-L6-v2"  # must match the model used to build the index
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

DENSE_K = 30
BM25_K = 30
TAG_K = 30             # tag-matched accident cases injected as a third ranking (guaranteed recall)
RRF_K = 60
FUSED_POOL = 25
LIST_POOL = 40         # candidate pool for "list/some/all" questions
FINAL_K = 6            # excerpts for ordinary Q&A
LIST_K = 10            # excerpts for list / multi-case questions
TASK_K = 10            # excerpts for reports / analysis (broader context)
MIN_RERANK_SCORE = -6.0
TAG_BOOST = 2.0        # added to the reranker score when a chunk's tags match the question's topic
YEAR_BOOST = 1.0
NAME_BOOST = 1.5       # state / mine named in the question

# Free-tier friendly models. Override via env vars if you hit quota issues.
PRIMARY_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.1-flash-lite")

MAX_RETRIES = 5
BASE_DELAY = 2.0       # seconds: 2, 4, 8, 16 (+ jitter)
MAX_DELAY = 30.0
KEY_ROTATE_CODES = {401, 403, 429}  # invalid/forbidden/exhausted key: try the next configured key
TRANSIENT_CODES = {500, 503, 504}   # temporary provider failure: retry the same key with backoff
RETRYABLE_CODES = KEY_ROTATE_CODES | TRANSIENT_CODES
FALLBACK_MODEL_CODES = {404, 429, 500, 503, 504}

QA_MAX_TOKENS = 3000
LIST_MAX_TOKENS = 5000
TASK_MAX_TOKENS = 2048
ANALYTICAL_K = 18       # evidence supplied for role-aware, multi-part answers

NO_ANSWER = "I don't know based on the provided report."


# =========================
# Lazy, cached resources
# =========================
@dataclass
class _Resources:
    index: Any
    texts: list
    sources: list
    embedder: Any
    reranker: Any
    bm25: Any
    tags: list = None      # per-chunk keyword tags (fire, explosion, ...) written by build_index.py
    kinds: list = None     # "case" | "text" | "table"
    meta: list = None      # per-chunk dict(year, mine, state, ...) for accident cases
    states: set = None
    mines: set = None


_resources = None
_load_lock = threading.Lock()


def tokenize(text: str):
    return re.findall(r"\w+", text.lower())


def _find_docs(obj):
    """Fallback for legacy index.pkl layouts: locate the list of document strings."""
    if isinstance(obj, list) and obj and all(isinstance(x, str) for x in obj):
        return obj
    if isinstance(obj, dict):
        for v in obj.values():
            found = _find_docs(v)
            if found:
                return found
    if isinstance(obj, tuple):
        for v in obj:
            found = _find_docs(v)
            if found:
                return found
    return None


def _load_metadata(path: pathlib.Path):
    with open(path, "rb") as f:
        meta = pickle.load(f)

    extra = {}
    if isinstance(meta, dict) and "texts" in meta:
        texts = list(meta["texts"])
        sources = list(meta.get("sources") or [])
        extra = {k: meta.get(k) for k in ("tags", "kinds", "meta")}
    else:
        texts = _find_docs(meta)
        sources = []
        if texts is None:
            raise TypeError(f"❌ Could not locate any list of documents inside {path.name}. "
                            "Rebuild the vectorstore.")

    if len(sources) != len(texts):
        sources = [f"document {i + 1}" for i in range(len(texts))]
    n = len(texts)
    tags = extra.get("tags") if extra.get("tags") and len(extra["tags"]) == n else [[] for _ in range(n)]
    kinds = extra.get("kinds") if extra.get("kinds") and len(extra["kinds"]) == n else ["text"] * n
    meta_l = extra.get("meta") if extra.get("meta") and len(extra["meta"]) == n else [{} for _ in range(n)]
    return texts, sources, tags, kinds, meta_l


def load_resources() -> _Resources:
    """Load FAISS index, metadata, embedder, reranker and BM25 once, on first use."""
    global _resources
    if _resources is not None:
        return _resources

    with _load_lock:
        if _resources is not None:
            return _resources

        import faiss
        from rank_bm25 import BM25Okapi
        from sentence_transformers import CrossEncoder, SentenceTransformer

        for p in (INDEX_PATH, META_PATH):
            if not p.exists():
                raise FileNotFoundError(f"❌ {p} not found. Put coal.faiss and coal.pkl in "
                                        f"{VECTORSTORE_DIR} (or set FAISS_INDEX_PATH / FAISS_META_PATH).")

        print("🔄 Loading FAISS index and metadata...")
        index = faiss.read_index(str(INDEX_PATH))
        texts, sources, tags, kinds, meta_l = _load_metadata(META_PATH)
        if index.ntotal != len(texts):
            raise ValueError(f"❌ Index has {index.ntotal} vectors but metadata has {len(texts)} "
                             "documents - they were not built together.")

        print("🔄 Loading embedding + rerank models...")
        embedder = SentenceTransformer(EMBED_MODEL)
        reranker = CrossEncoder(RERANK_MODEL, max_length=512)

        print("🔄 Building BM25 index...")
        bm25 = BM25Okapi([tokenize(t) for t in texts])

        states = {m["state"].lower() for m in meta_l if m.get("state")}
        mines = {m["mine"].lower() for m in meta_l if m.get("mine") and len(m["mine"]) >= 4}
        _resources = _Resources(index, texts, sources, embedder, reranker, bm25,
                                tags, kinds, meta_l, states, mines)
        n_tagged = sum(1 for t in tags if t)
        if not any(k == "summary" for k in kinds):
            print(f"⚠️ {INDEX_PATH} has NO summary chunks - it is an old index. Re-run build_index.py "
                  "(it now writes to vectorstore/) and restart.")
        print(f"✅ RAG resources ready ({len(texts)} chunks, {n_tagged} tagged accident chunks).")
    return _resources


_clients = None
_client_index = 0
_client_lock = threading.Lock()


def _configured_api_keys():
    """Read a sequence of Gemini keys while retaining single-key compatibility."""
    values = []
    multi = os.getenv("GEMINI_API_KEYS", "")
    for key in re.split(r"[,;\n]+", multi):
        key = key.strip()
        if key and key not in values:
            values.append(key)
    single = os.getenv("GEMINI_API_KEY", "").strip()
    if single and single not in values:
        values.append(single)
    if not values:
        raise ValueError("❌ Configure GEMINI_API_KEYS (comma-separated) or GEMINI_API_KEY.")
    return values


def _ensure_clients():
    global _clients
    if _clients is None:
        with _client_lock:
            if _clients is None:
                keys = _configured_api_keys()
                _clients = [genai.Client(api_key=key) for key in keys]
                print(f"✅ Gemini key pool ready ({len(_clients)} key(s)).")
    return _clients


def _get_client():
    clients = _ensure_clients()
    with _client_lock:
        return clients[_client_index]


def _rotate_client(error_code=None):
    """Move to the next key without ever printing secret material."""
    global _client_index
    clients = _ensure_clients()
    if len(clients) <= 1:
        return False
    with _client_lock:
        previous = _client_index
        _client_index = (_client_index + 1) % len(clients)
        current = _client_index
    print(f"🔄 Gemini key {previous + 1} unavailable ({error_code}); trying key {current + 1}.")
    return True


# =========================
# Query understanding
# =========================
# topic -> (regex on the question, words appended to the lexical/dense query)
TOPICS = {
    "fire": (r"\bfires?\b|\bburn\w*|\bblaze|\bignit\w*|spontaneous heating|\bflames?\b",
             "fire burn burns burnt injuries caught fire ignite ignition flames spontaneous heating firefighting"),
    "explosion": (r"explo\w+|\bblast\w*|misfire|fire-?damp",
                  "explosion blast exploded misfire explosive"),
    "electrical": (r"electr\w+|\bshock\b|\bvoltage\b",
                   "electric shock electrocuted electrical cable voltage"),
    "roof_fall": (r"\broof\b|side fall|\brib\b|highwall|fall of ground|\bsidewall",
                  "roof fall side fall rib highwall coal sandstone"),
    "transport_hemm": (r"tipper|dumper|dozer|\btruck|excavator|\bhemm\b|conveyor|haulage|winding|\bcage\b",
                       "tipper dumper dozer truck excavator HEMM conveyor"),
    "gas": (r"\bgas(?:es)?\b|suffocat|asphyx|noxious|methane",
            "gas suffocation asphyxiation noxious gases"),
    "water": (r"inundat|drown\w*|irruption|flood\w*",
              "water inundation drowned irruption flood"),
    "blasting": (r"blasting|shot[- ]?fir\w*|drilling",
                 "blasting shotfirer shots drilling explosive"),
    "slope_dump": (r"dump\s+slope|slope\s+fail\w*|high\s*wall|highwall|overburden\s+dump|\bOB\s+dump|"
                   r"dump\s+fail\w*|slope\s+stabil\w*",
                   "dump slope slope failure highwall high wall overburden dump OB dump bench stability"),
}
TOPIC_RES = {k: re.compile(v[0], re.I) for k, v in TOPICS.items()}
EXTRA_EXPANSIONS = [
    (re.compile(r"precaution|prevent|avoid|safety measure|measures|could have|should have|might have", re.I),
     "could have been averted regulation required provisions Had"),
    (re.compile(r"injur\w*|hurt|victim|killed|died|death|fatal", re.I),
     "injuries injured killed persons succumbed hospital"),
    (re.compile(r"\bcause[sd]?\b|why|reason", re.I),
     "cause resulted while"),
    (RANK_RE := re.compile(r"\bsaf(?:e|er|est)\b|\bleast\b|\bfewest\b|\blowest\b|less(?:er)? number|\bminimum\b|"
                           r"\bbest\b|\brank\w*|\bworst\b|unsafe|dangerous", re.I),
     "company-wise subsidiary coalfields limited state wise fatal accidents fatalities summary"),
]
# a ranking question that is about places / organisations (not about one accident topic)
ENTITY_RE = re.compile(r"\bmines?\b|compan\w+|\bowners?\b|subsidiar\w+|coalfield\w*|\bstates?\b|\bwhere\b|\bsites?\b", re.I)
LIST_RE = re.compile(r"\b(some|few|several|list|all|every|examples?|cases|incidents|which mines|mines where|"
                     r"show me|give me|names? of|different|various|top|safer|safest|fewest|least)\b", re.I)
STAT_RE = re.compile(r"how many|number of|\bcount\b|\btotal\b|trend|percent\w*|statistic\w*|per year|"
                     r"year[- ]wise|compare|comparison|increase|decrease|highest|lowest|maximum|minimum", re.I)
YEAR_RE = re.compile(r"\b(20(?:1[6-9]|2[0-2]))\b")


# Common Coal India/subsidiary abbreviations are expanded before retrieval. The expansion is
# not new accident knowledge; it only connects the wording users normally type to the owner
# names already present in the SANKET index.
ORG_ALIASES = {
    "ecl": "Eastern Coalfields Ltd.",
    "bccl": "Bharat Coking Coal Ltd.",
    "ccl": "Central Coalfields Ltd.",
    "ncl": "Northern Coalfields Ltd.",
    "wcl": "Western Coalfields Ltd.",
    "secl": "South Eastern Coalfields Ltd.",
    "mcl": "Mahanadi Coalfields Ltd.",
    "sccl": "Singareni Collieries Company Ltd.",
}
ORG_ALIASES = {k.lower(): v for k, v in ORG_ALIASES.items()}

ROLE_PATTERNS = [
    (re.compile(r"\b(?:chairman(?:[- ]cum[- ]managing)?\s+director|cmd)\b", re.I), "CMD / Chairman-cum-Managing Director"),
    (re.compile(r"\b(?:director|executive director)\b", re.I), "Director"),
    (re.compile(r"\b(?:assistant|asst\.?|assitant|assiatant)\s+manager\b", re.I), "Assistant Manager"),
    (re.compile(r"\b(?:general manager|gm)\b", re.I), "General Manager"),
    (re.compile(r"\bmanager\b", re.I), "Manager"),
    (re.compile(r"\b(?:foreman|supervisor|overman|mining sirdar|sirdar)\b", re.I), "Field Supervisor / Foreman"),
    (re.compile(r"\b(?:engineer|safety officer)\b", re.I), "Engineer / Safety Officer"),
    (re.compile(r"\b(?:aspirant|student|trainee|candidate|job seeker)\b", re.I), "Student / Mining Aspirant"),
    (re.compile(r"\b(?:worker|employee|operator)\b", re.I), "Mine Employee / Operator"),
]

RECOMMEND_RE = re.compile(
    r"recommend|suggest|what (?:should|can|could) (?:i|we)|what steps?|steps? (?:i|we|should|to|from)|action plan|priority|"
    r"precaution|prevent|improv|mitigat|avoid", re.I)
EXPLAIN_RE = re.compile(r"explain|understand|why|how|details?|tell me|describe|lesson", re.I)
COMPARE_RE = re.compile(r"compare|versus|\bvs\b|difference|better|best|safer|safest|rank|fewest|least|most", re.I)
VAGUE_ACCIDENT_RE = re.compile(
    r"^(?:tell me about|explain|show me|what about)?\s*(?:mine\s+)?(?:accidents?|incidents?|safety)\s*[?.!]*$",
    re.I,
)
RESPONSE_MODES = {"simple", "detailed", "executive", "comparison"}


@dataclass
class QuestionPlan:
    """Deterministic understanding of the user's information need.

    Gemini still performs the nuanced reasoning, but this plan makes retrieval role-, entity-
    and intent-aware without spending a second LLM request before every answer.
    """
    role: str
    organization: str
    organizations: list
    topics: list
    years: list
    intents: list
    is_list: bool
    search_query: str
    evidence_queries: list
    original_query: str
    response_mode: str = "detailed"
    needs_clarification: bool = False
    clarification_question: str = ""


def _detect_role(query: str, default_role: str = "") -> str:
    for rx, role in ROLE_PATTERNS:
        if rx.search(query):
            return role
    return default_role.strip() or "General mining professional / user"


def _detect_organizations(query: str, default_organization: str = "") -> list:
    q_low = query.lower()
    found = []
    for alias, full_name in ORG_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", q_low):
            if full_name not in found:
                found.append(full_name)
    for full_name in ORG_ALIASES.values():
        if full_name.lower() in q_low:
            if full_name not in found:
                found.append(full_name)
    if found:
        return found
    default_organization = default_organization.strip()
    if not default_organization:
        return []
    resolved = ORG_ALIASES.get(default_organization.lower(), default_organization)
    return [resolved]


def analyse_question(query: str, user_context=None, response_mode: str = "detailed") -> QuestionPlan:
    """Understand audience and task, then create focused evidence searches."""
    user_context = user_context or {}
    topics, expanded, is_list = analyse_query(query)
    role = _detect_role(query, str(user_context.get("role") or ""))
    organizations = _detect_organizations(query, str(user_context.get("organization") or ""))
    organization = organizations[0] if organizations else ""
    years = sorted({int(y) for y in YEAR_RE.findall(query)})
    response_mode = response_mode if response_mode in RESPONSE_MODES else "detailed"

    intents = []
    if LIST_RE.search(query):
        intents.append("incident list")
    if STAT_RE.search(query):
        intents.append("statistics or trend analysis")
    if COMPARE_RE.search(query) or RANK_RE.search(query):
        intents.append("comparison or ranking")
    if RECOMMEND_RE.search(query):
        intents.append("source-grounded recommendations")
    if EXPLAIN_RE.search(query) or not intents:
        intents.append("detailed explanation")

    # Add the full owner name so ECL/BCCL/etc. can match the PDF text and metadata.
    search_query = expanded
    for owner_name in organizations:
        if owner_name.lower() not in search_query.lower():
            search_query = f"{search_query} {owner_name}"

    evidence_queries = [search_query]
    if "source-grounded recommendations" in intents:
        evidence_queries.append(
            f"{search_query} precautions that could have prevented it safety measures management findings"
        )
    if any(i in intents for i in ("statistics or trend analysis", "comparison or ranking")):
        evidence_queries.append(
            f"{search_query} statistics trend summary fatal accident cases mine owner company state year"
        )
    elif "incident list" in intents:
        evidence_queries.append(f"{search_query} accident cases what happened cause persons killed injuries")

    # Keep at most three distinct retrievals; this is intentionally deterministic and quota-free.
    unique = []
    for item in evidence_queries:
        item = re.sub(r"\s+", " ", item).strip()
        if item and item not in unique:
            unique.append(item)
    needs_clarification = bool(VAGUE_ACCIDENT_RE.match(query.strip())) and not (
        topics or organization or years
    )
    clarification_question = ""
    if needs_clarification:
        clarification_question = (
            "I can analyse this properly, but I need a little more direction. "
            "Do you want all accident cases in SANKET, or should I focus on a company, mine, "
            "state, year, hazard, cause or type of precaution?"
        )

    return QuestionPlan(
        role, organization, organizations, topics, years, intents, is_list, search_query, unique[:3], query,
        response_mode, needs_clarification, clarification_question
    )


def analyse_query(query: str):
    topics = [k for k, rx in TOPIC_RES.items() if rx.search(query)]
    extra = [TOPICS[k][1] for k in topics]
    extra += [words for rx, words in EXTRA_EXPANSIONS if rx.search(query)]
    expanded = (query + " " + " ".join(extra)).strip()
    is_list = bool(LIST_RE.search(query))
    return topics, expanded, is_list


# =========================
# Retrieval: dense + BM25 + tag list -> RRF -> cross-encoder rerank (+ metadata boosts)
# =========================
def reciprocal_rank_fusion(rankings, k: int = RRF_K):
    scores = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


def _dense_ids(r, text, k):
    q = r.embedder.encode([text], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    _, I = r.index.search(q, min(k, len(r.texts)))
    return [int(i) for i in I[0] if i >= 0]


def retrieve(query: str, final_k: int = FINAL_K, is_list: bool = None):
    """Return [(text, source, score), ...] best-first. `score` includes metadata boosts."""
    r = load_resources()
    topics, expanded, auto_list = analyse_query(query)
    if is_list is None:
        is_list = auto_list
    if is_list:
        final_k = max(final_k, LIST_K)
    pool = LIST_POOL if is_list else FUSED_POOL

    rankings = [_dense_ids(r, query, DENSE_K)]
    if expanded != query:
        rankings.append(_dense_ids(r, expanded, DENSE_K))

    bm25_scores = r.bm25.get_scores(tokenize(expanded))
    rankings.append([int(i) for i in np.argsort(bm25_scores)[::-1][:BM25_K] if bm25_scores[i] > 0])

    # Guaranteed recall for topic questions ("fire accidents"): every accident chunk whose
    # keyword tags match the topic is a candidate, ordered by lexical relevance.
    # Statistics questions ("how many ... in 2018") should be answered from tables, so topic tags
    # are only used for case-style questions.
    topic_set = set(topics) if not STAT_RE.search(query) else set()
    tagged = [i for i, t in enumerate(r.tags or []) if r.kinds[i] == "case" and topic_set.intersection(t)] \
        if topic_set else []
    if tagged:
        tagged.sort(key=lambda i: bm25_scores[i], reverse=True)
        rankings.append(tagged[:TAG_K])

    fused_ids = reciprocal_rank_fusion(rankings)[:pool]
    if not fused_ids:
        return []

    ce = r.reranker.predict([(query, r.texts[i]) for i in fused_ids])
    years = {int(y) for y in YEAR_RE.findall(query)}
    q_low = query.lower()
    scored = []
    for i, s in zip(fused_ids, ce):
        s = float(s)
        if topic_set and r.kinds[i] == "case" and topic_set.intersection(r.tags[i]):
            s += TAG_BOOST
        m = r.meta[i] if r.meta else {}
        if m:
            if years and m.get("year") in years:
                s += YEAR_BOOST
            if (m.get("state") and m["state"].lower() in q_low) or (m.get("mine") and len(m["mine"]) >= 4 and m["mine"].lower() in q_low):
                s += NAME_BOOST
        scored.append((s, i))
    scored.sort(reverse=True)
    hits = [(r.texts[i], r.sources[i], s) for s, i in scored[:final_k]]

    # Ranking questions ("safer mines", "fewest accidents"): the reranker buries the computed summary
    # chunks, so put the relevant ones into the context directly instead of hoping they rank.
    if RANK_RE.search(query) and ENTITY_RE.search(query):
        wanted = ["owner", "state"] + (["mine"] if re.search(r"\bmines?\b|\bwhere\b|\bsites?\b", query, re.I) else [])
        picked, per_kind = [], {}
        for i, k in enumerate(r.kinds):
            if k != "summary":
                continue
            sk = (r.meta[i] or {}).get("summary")
            if sk in wanted and per_kind.get(sk, 0) < (2 if sk == "mine" else 2):
                per_kind[sk] = per_kind.get(sk, 0) + 1
                picked.append((r.texts[i], r.sources[i], 10.0))
        if picked:
            hits = picked + hits[:5]
    return hits


def _case_matches_plan(r, index: int, plan: QuestionPlan) -> bool:
    """Exact metadata/topic filter used alongside probabilistic retrieval."""
    if r.kinds[index] != "case":
        return False
    meta = r.meta[index] or {}
    text = r.texts[index]
    allowed_owners = {name.lower() for name in plan.organizations}
    if allowed_owners and meta.get("owner", "").strip().lower() not in allowed_owners:
        return False
    if plan.years and meta.get("year") not in plan.years:
        return False
    if plan.topics:
        tags = set(r.tags[index] or [])
        if not any(topic in tags or TOPIC_RES[topic].search(text) for topic in plan.topics):
            return False
    return True


def _matching_case_indices(r, plan: QuestionPlan):
    """Return unique matching accident records; a few legacy cases have duplicate chunks."""
    # Do not interpret an unfiltered broad request as a request to inject all 338 cases.
    if not (plan.organizations or plan.years or plan.topics):
        return []
    found, seen = [], set()
    for i in range(len(r.texts)):
        if not _case_matches_plan(r, i, plan):
            continue
        case_id = (r.meta[i] or {}).get("case_id") or f"chunk-{i}"
        if case_id in seen:
            continue
        seen.add(case_id)
        found.append(i)
    return found


def _exact_case_hits(plan: QuestionPlan, limit: int = 12):
    """Guarantee that explicit company/year/hazard filters are represented in evidence."""
    r = load_resources()
    indices = _matching_case_indices(r, plan)
    if not indices:
        return []
    lexical = r.bm25.get_scores(tokenize(plan.search_query))
    indices.sort(key=lambda i: float(lexical[i]), reverse=True)
    return [(r.texts[i], r.sources[i], 20.0 + float(lexical[i])) for i in indices[:limit]]


def _computed_case_analysis(plan: QuestionPlan):
    """Create deterministic statistics from structured SANKET case metadata.

    The text is supplied as an explicitly labelled computed excerpt, so Gemini can explain
    counts without trying to count arbitrary prose snippets itself.
    """
    r = load_resources()
    indices = _matching_case_indices(r, plan)
    if not indices:
        return []
    records = [r.meta[i] or {} for i in indices]
    by_year = Counter(m.get("year") for m in records if m.get("year"))
    by_mine = Counter(m.get("mine") for m in records if m.get("mine"))
    by_owner = Counter(m.get("owner") for m in records if m.get("owner"))
    by_state = Counter(m.get("state") for m in records if m.get("state"))

    def line(label, counter, limit=15):
        values = sorted(counter.items(), key=lambda item: (-item[1], str(item[0])))[:limit]
        return f"{label}: " + ("; ".join(f"{name}: {count}" for name, count in values) or "not available")

    filters = []
    if plan.organizations:
        filters.append("owners=" + ", ".join(plan.organizations))
    if plan.years:
        filters.append("years=" + ", ".join(map(str, plan.years)))
    if plan.topics:
        filters.append("topics=" + ", ".join(plan.topics))
    text = "\n".join([
        "COMPUTED ANALYSIS OF STRUCTURED SANKET ACCIDENT-CASE RECORDS",
        "Applied filters: " + ("; ".join(filters) or "none"),
        f"Matching unique fatal-accident case records: {len(indices)}",
        line("Cases by year", by_year),
        line("Cases by mine", by_mine),
        line("Cases by owner company", by_owner),
        line("Cases by state", by_state),
        "Interpretation limit: these are case counts in the indexed SANKET report, not an overall "
        "safety rating and not adjusted for workforce size, production, exposure hours, near misses, "
        "or incidents absent from the report.",
    ])
    source = "SANKET knowledge base - computed analysis of indexed accident cases"
    return [(text, source, 30.0)]


def research_evidence(plan: QuestionPlan):
    """Multi-query research with exact matching, deterministic analytics and deduplication."""
    merged = {}
    for evidence_query in plan.evidence_queries:
        for text, source, score in retrieve(evidence_query, final_k=10, is_list=True):
            previous = merged.get(source)
            if previous is None or score > previous[2]:
                merged[source] = (text, source, score)
    for hit in _exact_case_hits(plan):
        previous = merged.get(hit[1])
        if previous is None or hit[2] > previous[2]:
            merged[hit[1]] = hit
    for hit in _computed_case_analysis(plan):
        merged[hit[1]] = hit

    # Computed and exact-filter evidence sorts first; semantic evidence fills the remaining slots.
    return sorted(merged.values(), key=lambda hit: hit[2], reverse=True)[:ANALYTICAL_K]


# =========================
# Prompts
# =========================
QA_TEMPLATE = """You are Minebot, a capable conversational mining-safety analyst. Answer with the same \
clarity, depth and helpfulness as a high-quality general-purpose assistant, but treat the supplied SANKET \
knowledge-base evidence as the ONLY allowed source of mining-accident facts, figures, cases, trends, causes \
and safety actions.

USER AND TASK PROFILE
{profile}

KNOWLEDGE-BASE ORGANISATION
- ACCIDENT CASE excerpts are fatal-accident write-ups from 2016-2022. They may contain date, mine, owner, \
district, state, persons killed, injuries in the narrative, cause and precautions that could have prevented it.
- TABLE and report-text excerpts hold statistics, analysis and major-accident information.
- SUMMARY excerpts contain deterministic counts computed from indexed cases by owner, state or mine.
- COMPUTED ANALYSIS excerpts contain deterministic filtering/grouping of structured SANKET case metadata. \
They are calculations over the knowledge base, not outside information.

CORE BEHAVIOUR
1. First answer the user's actual question directly. Do not merely copy excerpts or say that relevant \
documents were found. Synthesize them into a complete, natural explanation.
2. You MAY reason, compare, group, calculate, identify repeated patterns and draw cautious conclusions from \
the supplied evidence. Clearly distinguish recorded facts from your synthesis. Never introduce an accident \
fact, statistic, regulation, technical requirement or safety action that is absent from <context>.
3. Adapt the answer to the user's role. A senior leader needs an executive view, repeated patterns and \
source-backed priorities; a manager needs operational implications; a foreman/supervisor needs clear \
case lessons and report-backed precautions; a student or aspirant needs patient explanations and comparison \
limits. Role adaptation changes presentation and prioritisation, not the factual source boundary.
4. For recommendations, use ONLY precautions/findings present in the evidence. You may combine repeated \
precautions into role-appropriate priorities, but cite the supporting cases and phrase them as conclusions \
derived from SANKET—not as universal external advice.
5. For a complex question, cover every requested part. A useful detailed answer normally includes: a direct \
answer or executive summary; relevant cases/data; analysis of causes or patterns; what the evidence means for \
the stated role; source-backed actions when requested; and important limitations. Omit sections that would be \
artificial for a simple question.
6. For multi-case questions, provide a readable case-by-case list or table. Include mine, owner, state/date, \
persons affected when available, what happened/cause, and stated precautions when relevant. Then synthesize \
patterns across the cases instead of ending after the list.
7. For safer/best/fewest-accident questions, never claim that a mine is objectively safe or best. Report only \
the lowest observed fatal-case counts among entities represented in the indexed report. Explain that zero-case \
mines are absent and counts are not adjusted for workforce, production, exposure, near misses or current conditions.
8. Copy names, years and numbers exactly. Do not estimate missing values. If you calculate from supplied values, \
show or explain the basis. If evidence conflicts, describe the conflict.
9. Cite every factual claim inline by copying its excerpt source label in square brackets. Cite synthesized \
patterns with all important supporting sources. Do not invent page numbers or citations.
10. If evidence supports only part of the request, give the supported answer and explicitly identify the missing \
information. Use exactly "{no_answer}" only when none of the supplied evidence is relevant.
11. Earlier conversation turns may be used to resolve follow-ups and tailor the response. Any new factual claim \
must still come from <context>.
12. Return clean plain text, not Markdown. Use short plain-text headings and numbered lists when useful. Never use \
asterisks, hash headings, backticks, Markdown links, Markdown tables or decorative formatting. Do not expose internal \
retrieval scores, hidden reasoning or implementation details unless the user asks about them.

<context>
{context}
</context>"""

TASK_TEMPLATE = """You are a mining safety analyst for the Digital Mine Safety Officer system.

The <context> below holds excerpts from the DGMS SANKET report "Key Evaluation of Trends in Coal \
Mine Accidents" (India). It is your only source of historical accident data.

RULES
1. Follow the task instructions and the required output format exactly.
2. Every statistic, count, year, percentage or name about historical accidents must come from \
<context> and be copied exactly. Never invent or estimate figures. If the context lacks the data \
for a point, write "Not available in the report." for that point instead of guessing.
3. Cite report facts inline as [file - page N] using the excerpt labels. Do not cite for your own \
classification or judgement of newly supplied text.

<context>
{context}
</context>"""


def _format_context(hits):
    if not hits:
        return "(no relevant excerpts found)"
    return "\n\n".join(f'<excerpt source="{src}">\n{txt}\n</excerpt>' for txt, src, _ in hits)


def _plan_profile(plan: QuestionPlan) -> str:
    return "\n".join([
        f"- Audience/role: {plan.role}",
        f"- Organisations explicitly mentioned: {', '.join(plan.organizations) or 'Not specified'}",
        f"- Detected task: {', '.join(plan.intents)}",
        f"- Detected accident topics: {', '.join(plan.topics) or 'No single topic detected'}",
        f"- Requested years: {', '.join(map(str, plan.years)) or 'Not specified'}",
        f"- Response mode: {plan.response_mode}",
        "- Simple mode: explain briefly in easy language. Detailed mode: cover evidence, analysis, implications, "
        "actions and limits. Executive mode: lead with decisions, patterns and priorities. Comparison mode: organise "
        "the answer entity by entity using aligned plain-text fields.",
        "- Expected style: answer naturally, thoroughly and helpfully; use evidence rather than returning raw passages.",
    ])


def build_qa_prompt(hits, plan: QuestionPlan):
    return QA_TEMPLATE.format(no_answer=NO_ANSWER, profile=_plan_profile(plan),
                              context=_format_context(hits))


def build_task_prompt(hits):
    return TASK_TEMPLATE.format(context=_format_context(hits))


# =========================
# Gemini call with exponential backoff
# =========================
def generate_with_backoff(client, model, system_prompt, contents, temperature=0.0,
                          max_tokens=QA_MAX_TOKENS):
    for attempt in range(MAX_RETRIES):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=temperature,
                    max_output_tokens=max_tokens,
                ),
            )
            return resp.text or ""
        except errors.APIError as e:
            code = getattr(e, "code", None)
            # Quota/authentication errors belong to this key, so the caller should rotate
            # immediately instead of sleeping and retrying the same exhausted key.
            if code in KEY_ROTATE_CODES:
                raise
            if code not in TRANSIENT_CODES or attempt == MAX_RETRIES - 1:
                raise
            delay = min(MAX_DELAY, BASE_DELAY * (2 ** attempt)) + random.uniform(0, 1)
            print(f"⏳ Gemini {code} on {model}, retrying in {delay:.1f}s "
                  f"(attempt {attempt + 1}/{MAX_RETRIES})...")
            time.sleep(delay)


def generate_with_key_rotation(model, system_prompt, contents, temperature=0.0,
                               max_tokens=QA_MAX_TOKENS):
    """Generate using configured keys in sequence when one is exhausted or invalid."""
    clients = _ensure_clients()
    last_error = None
    for key_attempt in range(len(clients)):
        client = _get_client()
        try:
            return generate_with_backoff(
                client, model, system_prompt, contents, temperature, max_tokens
            )
        except errors.APIError as e:
            last_error = e
            code = getattr(e, "code", None)
            if code not in KEY_ROTATE_CODES or key_attempt == len(clients) - 1:
                raise
            _rotate_client(code)
    if last_error:
        raise last_error
    raise RuntimeError("No Gemini client was available.")


def ask_gemini(system_prompt: str, contents, temperature=0.0, max_tokens=QA_MAX_TOKENS) -> str:
    """Key rotation + primary model backoff + fallback model."""
    try:
        out = generate_with_key_rotation(
            PRIMARY_MODEL, system_prompt, contents, temperature, max_tokens
        )
    except errors.APIError as e:
        code = getattr(e, "code", None)
        if code not in FALLBACK_MODEL_CODES:
            raise
        print(f"⚠️ {PRIMARY_MODEL} still failing ({code}); trying {FALLBACK_MODEL}...")
        out = generate_with_key_rotation(
            FALLBACK_MODEL, system_prompt, contents, temperature, max_tokens
        )

    if not out.strip():
        raise RuntimeError("Gemini returned an empty response.")
    return out.strip()


def _stream_model_with_key_rotation(model, system_prompt, contents, temperature=0.0,
                                    max_tokens=QA_MAX_TOKENS):
    """Stream a model response, rotating keys only if failure occurs before output starts."""
    clients = _ensure_clients()
    for key_attempt in range(len(clients)):
        emitted = False
        try:
            stream = _get_client().models.generate_content_stream(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=temperature,
                    max_output_tokens=max_tokens,
                ),
            )
            for response in stream:
                chunk = response.text or ""
                if chunk:
                    emitted = True
                    yield chunk
            return
        except errors.APIError as e:
            code = getattr(e, "code", None)
            setattr(e, "minebot_partial_output", emitted)
            if emitted or code not in KEY_ROTATE_CODES or key_attempt == len(clients) - 1:
                raise
            _rotate_client(code)


def stream_gemini(system_prompt: str, contents, temperature=0.0, max_tokens=QA_MAX_TOKENS):
    """Stream using the primary model, falling back only before any output was emitted."""
    try:
        yield from _stream_model_with_key_rotation(
            PRIMARY_MODEL, system_prompt, contents, temperature, max_tokens
        )
    except errors.APIError as e:
        code = getattr(e, "code", None)
        if getattr(e, "minebot_partial_output", False) or code not in FALLBACK_MODEL_CODES:
            raise
        print(f"⚠️ {PRIMARY_MODEL} stream failed ({code}); trying {FALLBACK_MODEL}...")
        yield from _stream_model_with_key_rotation(
            FALLBACK_MODEL, system_prompt, contents, temperature, max_tokens
        )


# =========================
# Public pipelines
# =========================
# =========================
# Conversation memory + answer cleaning
# =========================
MAX_HISTORY_MESSAGES = 8       # last 4 exchanges are sent to the model
MAX_HISTORY_CHARS = 1500       # per earlier message (long answers are truncated)

FOLLOWUP_RE = re.compile(
    r"\b(it|its|that|those|these|this|they|them|their|he|she|his|her|there|same|above|previous|earlier|"
    r"former|latter|first|second|third|last|more|another|also|else|other|further)\b|^\s*(and|also|what about|how about|why)\b",
    re.I)

# a trailing "I don't know ..." sentence/line (optionally wrapped in markdown) at the very end of an answer
_IDK_TAIL = re.compile(r"[\s*_>\-]*I\s+(?:don['’]?t|do\s+not)\s+know\b[^\n]*$", re.I)
_MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\((?:[^()]|\([^)]*\))+\)")
_LEADING_MARKDOWN = re.compile(r"^\s*(?:#{1,6}\s*|>\s*|[-+*]\s+)", re.M)


def clean_answer(text: str) -> str:
    """Return readable plain text and remove accidental Markdown decoration."""
    out = text.strip()
    for _ in range(3):  # the model sometimes repeats it
        stripped = _IDK_TAIL.sub("", out).rstrip()
        if stripped == out:
            break
        out = stripped
    if len(out) < 40:   # nothing of substance besides the phrase: keep the genuine refusal
        out = text.strip()
    out = _MARKDOWN_LINK.sub(r"\1", out)
    out = _LEADING_MARKDOWN.sub("", out)
    out = out.replace("**", "").replace("__", "").replace("`", "").replace("*", "")
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def _trim_history(history):
    """Keep the last N messages, starting with a user turn and strictly alternating roles."""
    msgs = []
    for m in (history or [])[-MAX_HISTORY_MESSAGES:]:
        role = "user" if m.get("role") == "user" else "model"
        content = str(m.get("content", "")).strip()
        if not content:
            continue
        if len(content) > MAX_HISTORY_CHARS:
            content = content[:MAX_HISTORY_CHARS] + " ..."
        if msgs and msgs[-1][0] == role:          # merge consecutive same-role turns
            msgs[-1] = (role, msgs[-1][1] + "\n" + content)
        else:
            msgs.append((role, content))
    while msgs and msgs[0][0] != "user":
        msgs.pop(0)
    return msgs


def _build_contents(history, query: str):
    """Gemini multi-turn contents: earlier turns + the new question."""
    contents = [types.Content(role=r, parts=[types.Part(text=t)]) for r, t in _trim_history(history)]
    if contents and contents[-1].role == "user":  # keep strict alternation before the new user turn
        contents.pop()
    contents.append(types.Content(role="user", parts=[types.Part(text=f"Question: {query}")]))
    return contents


def _standalone_query(query: str, history) -> str:
    """Rewrite a follow-up ('what precautions?') into a self-contained search query.
    One LLM call, single attempt; falls back to previous question + this one."""
    msgs = _trim_history(history)
    if not msgs:
        return query
    short = len(tokenize(query)) <= 10
    if not (short or FOLLOWUP_RE.search(query)):
        return query                                   # already self-contained: no extra API call
    last_user = next((t for r, t in reversed(msgs) if r == "user"), "")
    fallback = f"{last_user[:300]} {query}".strip()
    try:
        transcript = "\n".join(f"{'User' if r == 'user' else 'Assistant'}: {t[:400]}" for r, t in msgs[-4:])
        rewritten_text = ask_gemini(
            ("Rewrite the latest user message as ONE standalone search question about coal mine accidents "
             "in India, resolving pronouns and references (it, that mine, the second case...) from the "
             "conversation. Keep names, years and places exactly. Output only the question."),
            f"{transcript}\n\nLatest user message: {query}",
            temperature=0.0,
            max_tokens=120,
        )
        rewritten = rewritten_text.strip().strip('"').splitlines()[0]
        return rewritten[:400] if len(rewritten) >= 8 else fallback
    except Exception as e:
        print(f"⚠️ follow-up rewrite failed ({type(e).__name__}); using fallback query")
        return fallback


# =========================
# Public pipelines
# =========================
@dataclass
class PreparedAnswer:
    query: str
    plan: QuestionPlan
    hits: list
    contents: Any
    system_prompt: str
    max_tokens: int
    status: str = "answer"
    direct_answer: str = ""


def _evidence_sources(hits):
    sources = []
    for text, label, _score in hits[:12]:
        page = ""
        page_match = re.search(r"\bpages?\s+([0-9-]+)", label, re.I)
        if page_match:
            page = page_match.group(1)
        case_id = ""
        case_match = re.search(r"\bcase\s+([0-9]+)", label, re.I)
        if case_match:
            case_id = case_match.group(1)
        sources.append({
            "label": label,
            "page": page,
            "case_id": case_id,
            "excerpt": re.sub(r"\s+", " ", text).strip()[:520],
        })
    return sources


def _suggested_followups(plan: QuestionPlan):
    suggestions = []
    if plan.topics:
        suggestions.append("Compare these cases by year and mine.")
        suggestions.append("Show the source-backed precautions for each case.")
    if plan.organization:
        suggestions.append(f"Compare {plan.organization} with other owner companies in SANKET.")
    if "comparison or ranking" in plan.intents:
        suggestions.append("Explain the limitations of this comparison in simple language.")
    if "source-grounded recommendations" not in plan.intents:
        suggestions.append("What practical lessons can be derived from these SANKET findings?")
    suggestions.append("Which source pages support the most important conclusions?")
    unique = []
    for item in suggestions:
        if item not in unique:
            unique.append(item)
    return unique[:3]


def _answer_limitations(plan: QuestionPlan):
    limitations = ["The answer uses only evidence available in the indexed SANKET knowledge base."]
    if "comparison or ranking" in plan.intents:
        limitations.append(
            "Reported case counts are not a complete safety rating and are not adjusted for workforce, "
            "production, exposure hours, near misses or current conditions."
        )
    return limitations


def _comparison_case_indices(plan: QuestionPlan):
    r = load_resources()
    filtered = _matching_case_indices(r, plan)
    if filtered:
        return r, filtered
    # An unfiltered comparison such as "compare mines with fewer accidents" needs the
    # complete unique case set rather than an arbitrary retrieved subset.
    found, seen = [], set()
    for i, kind in enumerate(r.kinds):
        if kind != "case":
            continue
        case_id = (r.meta[i] or {}).get("case_id") or f"chunk-{i}"
        if case_id in seen:
            continue
        seen.add(case_id)
        found.append(i)
    return r, found


def build_comparison_table(plan: QuestionPlan):
    if plan.response_mode != "comparison" and "comparison or ranking" not in plan.intents:
        return None
    r, indices = _comparison_case_indices(plan)
    if not indices:
        return None

    # Dimension selection must use the user's words. ``search_query`` contains
    # retrieval expansions such as "company-wise" which must not change a
    # request to compare mines into a company comparison.
    q_low = plan.original_query.lower()
    mentioned_states = sorted({(r.meta[i] or {}).get("state") for i in indices
                               if (r.meta[i] or {}).get("state") and
                               (r.meta[i] or {})["state"].lower() in q_low})
    mentioned_mines = sorted({(r.meta[i] or {}).get("mine") for i in indices
                              if (r.meta[i] or {}).get("mine") and
                              len((r.meta[i] or {})["mine"]) >= 4 and
                              (r.meta[i] or {})["mine"].lower() in q_low})
    if plan.organizations or re.search(r"compan\w*|owners?|subsidiar", q_low):
        dimension = "owner"
    elif len(plan.topics) > 1:
        dimension = "hazard"
    elif mentioned_states or re.search(r"\bstates?\b", q_low):
        dimension = "state"
    elif plan.years or re.search(r"year|annual", q_low):
        dimension = "year"
    else:
        dimension = "mine"

    if dimension == "state" and mentioned_states:
        indices = [i for i in indices if (r.meta[i] or {}).get("state") in mentioned_states]
    if dimension == "mine" and mentioned_mines:
        indices = [i for i in indices if (r.meta[i] or {}).get("mine") in mentioned_mines]

    groups = {}
    if dimension == "hazard":
        for topic in plan.topics:
            bucket = groups.setdefault(topic.replace("_", " ").title(),
                                       {"cases": 0, "mines": set(), "owners": set(),
                                        "states": set(), "years": set()})
            for i in indices:
                text = r.texts[i]
                if topic not in set(r.tags[i] or []) and not TOPIC_RES[topic].search(text):
                    continue
                meta = r.meta[i] or {}
                bucket["cases"] += 1
                if meta.get("mine"):
                    bucket["mines"].add(meta["mine"])
                if meta.get("owner"):
                    bucket["owners"].add(meta["owner"])
                if meta.get("state"):
                    bucket["states"].add(meta["state"])
                if meta.get("year"):
                    bucket["years"].add(str(meta["year"]))
    else:
        for i in indices:
            meta = r.meta[i] or {}
            key = meta.get(dimension)
            if key in (None, ""):
                continue
            bucket = groups.setdefault(str(key), {"cases": 0, "mines": set(), "owners": set(),
                                                 "states": set(), "years": set()})
            bucket["cases"] += 1
            if meta.get("mine"):
                bucket["mines"].add(meta["mine"])
            if meta.get("owner"):
                bucket["owners"].add(meta["owner"])
            if meta.get("state"):
                bucket["states"].add(meta["state"])
            if meta.get("year"):
                bucket["years"].add(str(meta["year"]))

    ascending = bool(re.search(r"fewest|least|lowest|safer|safest|best|minimum", q_low))
    ordered = sorted(groups.items(), key=lambda item: (item[1]["cases"], item[0])
                     if ascending else (-item[1]["cases"], item[0]))[:15]

    if dimension == "hazard":
        columns = [
            {"key": "entity", "label": "Hazard"},
            {"key": "cases", "label": "Reported cases"},
            {"key": "mines", "label": "Mines represented"},
            {"key": "owners", "label": "Owners represented"},
        ]
        rows = [{"entity": name, "cases": data["cases"], "mines": len(data["mines"]),
                 "owners": len(data["owners"])} for name, data in ordered]
    elif dimension == "owner":
        columns = [
            {"key": "entity", "label": "Owner company"},
            {"key": "cases", "label": "Reported cases"},
            {"key": "mines", "label": "Mines represented"},
            {"key": "years", "label": "Years represented"},
        ]
        rows = [{"entity": name, "cases": data["cases"], "mines": len(data["mines"]),
                 "years": ", ".join(sorted(data["years"]))} for name, data in ordered]
    elif dimension == "state":
        columns = [
            {"key": "entity", "label": "State"},
            {"key": "cases", "label": "Reported cases"},
            {"key": "mines", "label": "Mines represented"},
            {"key": "owners", "label": "Owners represented"},
        ]
        rows = [{"entity": name, "cases": data["cases"], "mines": len(data["mines"]),
                 "owners": len(data["owners"])} for name, data in ordered]
    elif dimension == "year":
        columns = [
            {"key": "entity", "label": "Year"},
            {"key": "cases", "label": "Reported cases"},
            {"key": "mines", "label": "Mines represented"},
            {"key": "owners", "label": "Owners represented"},
        ]
        rows = [{"entity": name, "cases": data["cases"], "mines": len(data["mines"]),
                 "owners": len(data["owners"])} for name, data in ordered]
    else:
        columns = [
            {"key": "entity", "label": "Mine"},
            {"key": "cases", "label": "Reported cases"},
            {"key": "owner", "label": "Owner"},
            {"key": "state", "label": "State"},
            {"key": "years", "label": "Years represented"},
        ]
        rows = [{"entity": name, "cases": data["cases"],
                 "owner": ", ".join(sorted(data["owners"])),
                 "state": ", ".join(sorted(data["states"])),
                 "years": ", ".join(sorted(data["years"]))} for name, data in ordered]

    return {
        "title": f"SANKET comparison by {dimension}",
        "columns": columns,
        "rows": rows,
        "note": ("Counts represent unique fatal-accident case records in the indexed SANKET report. "
                 "They are not an overall safety rating and are not exposure-adjusted."),
    }


def prepare_answer(query: str, history=None, user_context=None,
                   response_mode: str = "detailed") -> PreparedAnswer:
    """Plan, clarify and retrieve once so non-streaming and streaming use identical evidence."""
    search_query = _standalone_query(query, history) if history else query
    plan = analyse_question(search_query, user_context, response_mode)
    if plan.needs_clarification:
        return PreparedAnswer(
            query, plan, [], None, "", 0, "clarification", plan.clarification_question
        )
    hits = research_evidence(plan)
    if not hits:
        return PreparedAnswer(
            query, plan, [], None, "", 0, "answer",
            f"{NO_ANSWER} I couldn't find a relevant passage."
        )
    # Only give up when probabilistic retrieval found nothing credible and no explicit
    # topic/entity filter produced exact or computed evidence.
    if hits[0][2] < MIN_RERANK_SCORE and not (plan.topics or plan.organization or plan.years):
        return PreparedAnswer(
            query, plan, hits, None, "", 0, "answer",
            f"{NO_ANSWER} I couldn't find a relevant passage."
        )
    analytical = plan.is_list or len(plan.intents) > 1 or any(
        intent in plan.intents for intent in (
            "statistics or trend analysis", "comparison or ranking", "source-grounded recommendations"
        )
    )
    mode_tokens = {"simple": 1400, "detailed": LIST_MAX_TOKENS,
                   "executive": 3000, "comparison": LIST_MAX_TOKENS}
    tokens = mode_tokens.get(plan.response_mode, LIST_MAX_TOKENS if analytical else QA_MAX_TOKENS)
    contents = _build_contents(history, query) if history else f"Question: {query}"
    return PreparedAnswer(query, plan, hits, contents, build_qa_prompt(hits, plan), tokens)


def finalize_answer(prepared: PreparedAnswer, generated_text: str = ""):
    answer_text = clean_answer(prepared.direct_answer or generated_text)
    return {
        "status": prepared.status,
        "answer": answer_text,
        "response": answer_text,  # backwards-compatible field
        "role_detected": prepared.plan.role,
        "organization_detected": prepared.plan.organization,
        "organizations_detected": prepared.plan.organizations,
        "response_mode": prepared.plan.response_mode,
        "analysis_type": list(prepared.plan.intents),
        "sources": _evidence_sources(prepared.hits),
        "limitations": _answer_limitations(prepared.plan),
        "comparison_table": None if prepared.status == "clarification" else build_comparison_table(prepared.plan),
        "suggested_followups": [] if prepared.status == "clarification" else _suggested_followups(prepared.plan),
    }


def answer(query: str, history=None, user_context=None, response_mode: str = "detailed"):
    prepared = prepare_answer(query, history, user_context, response_mode)
    if prepared.direct_answer:
        return finalize_answer(prepared)
    generated = ask_gemini(
        prepared.system_prompt, prepared.contents, max_tokens=prepared.max_tokens
    )
    return finalize_answer(prepared, generated)


def stream_prepared_answer(prepared: PreparedAnswer):
    if prepared.direct_answer:
        yield prepared.direct_answer
        return
    yield from stream_gemini(
        prepared.system_prompt, prepared.contents, max_tokens=prepared.max_tokens
    )


def ask(query: str, history=None) -> str:
    """Backwards-compatible text-only entry point."""
    return answer(query, history)["answer"]


def run_task(task_prompt: str, retrieval_query: str) -> str:
    """
    Grounded free-form task (audit report, update analysis). Retrieval uses the short
    `retrieval_query` - not the long task prompt, which would swamp the retriever.
    """
    hits = retrieve(retrieval_query, TASK_K)
    return ask_gemini(build_task_prompt(hits), task_prompt, temperature=0.2, max_tokens=TASK_MAX_TOKENS)


# ---------------------------
# CLI testing
# ---------------------------
if __name__ == "__main__":
    while True:
        q = input("\nAsk me anything about mining (prefix with '?' to only show retrieval): ")
        if q.startswith("?"):
            for txt, srcl, sc in retrieve(q[1:].strip()):
                print(f"\n[{sc:.2f}] {srcl}\n{txt[:300]}...")
            continue
        print("\n🔍 Searching...")
        print("💬 Answer:", ask(q))
