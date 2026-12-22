import hashlib
import json
import math
import os
import re
import sys
import time
import unicodedata
import warnings
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable

from llama_index.core import (
    PromptTemplate,
    PropertyGraphIndex,
    Settings,
    SimpleDirectoryReader,
)
from llama_index.core.graph_stores.types import (
    KG_NODES_KEY,
    KG_RELATIONS_KEY,
    EntityNode,
    Relation,
)
from llama_index.core.indices.property_graph import SimpleLLMPathExtractor
from llama_index.core.node_parser import MarkdownNodeParser
from llama_index.core.schema import MetadataMode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.graph_stores.neo4j import Neo4jPropertyGraphStore
from llama_index.llms.openai_like import OpenAILike
from llama_index.readers.file import MarkdownReader
from neo4j import GraphDatabase

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
for _p in (SCRIPT_DIR, PROJECT_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from Utils.API_Agent import KEY_PATH, get_ali_config  # noqa: E402

try:
    import numpy as np
except ImportError:  # pragma: no cover - fallback for minimal environments
    np = None

warnings.filterwarnings("ignore")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

MODEL = "deepseek-v4-flash"


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value is not None else default


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    return float(value) if value is not None else default


def _load_neo4j_config(txt_path: Path = KEY_PATH) -> tuple[str, str, str, str]:
    config: dict[str, str] = {}
    with open(txt_path, "r", encoding="utf-8") as file:
        for line in file:
            if "=" in line:
                key, value = line.split("=", 1)
                config[key.strip()] = value.strip()

    required = ["NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD", "NEO4J_DATABASE"]
    missing = [key for key in required if not config.get(key)]
    if missing:
        raise ValueError(f"Missing Neo4j configuration items in {txt_path}: {missing}")

    return (
        config["NEO4J_URI"],
        config["NEO4J_USERNAME"],
        config["NEO4J_PASSWORD"],
        config["NEO4J_DATABASE"],
    )


NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD, NEO4J_DATABASE = _load_neo4j_config()
ALI_API_KEY, ALI_URL = get_ali_config()
AUTH = (NEO4J_USERNAME, NEO4J_PASSWORD)

NUM_ALI_THREADS = _env_int("KG_LLM_WORKERS", 100)
LLM_MODEL_NAME = os.getenv("KG_LLM_MODEL", MODEL)
EMB_MODEL_PATH = os.getenv(
    "KG_EMBED_MODEL",
    str(PROJECT_ROOT / "hugging_face_cache/models--BAAI--bge-m3"),
)
EMBED_DEVICE = os.getenv("KG_EMBED_DEVICE", "cuda")
EMBED_BATCH_SIZE = max(1, _env_int("KG_EMBED_BATCH_SIZE", 16))
# Without a bounded worker pool, LlamaIndex starts every embedding batch at
# once. That multiplies BGE-M3's peak VRAM use and can easily exhaust the GPU.
EMBED_WORKERS = max(2, _env_int("KG_EMBED_WORKERS", 2))
SOURCE_DIR = (
    Path(os.getenv("KG_SOURCE_DIR", str(PROJECT_ROOT / "industrial_specs")))
    .expanduser()
    .resolve()
)
IMPORT_BATCH_SIZE = max(1, _env_int("KG_IMPORT_BATCH_SIZE", 25))
IMPORT_MAX_ATTEMPTS = max(1, _env_int("KG_IMPORT_MAX_ATTEMPTS", 1))
IMPORT_RETRY_DELAY = max(0.0, _env_float("KG_IMPORT_RETRY_DELAY", 5.0))
IMPORT_CHECKPOINT_PATH = (
    Path(
        os.getenv(
            "KG_IMPORT_CHECKPOINT",
            str(SCRIPT_DIR / ".checkpoints" / "neo4j_import.json"),
        )
    )
    .expanduser()
    .resolve()
)
LLM_RESPONSE_CACHE_DIR = (
    Path(
        os.getenv(
            "KG_LLM_CACHE_DIR",
            str(SCRIPT_DIR / ".checkpoints" / "llm_responses"),
        )
    )
    .expanduser()
    .resolve()
)

# Graph post-processing switches. Defaults favor precision over aggressive merging.
AUTO_ALIAS_ENABLED = _env_bool("KG_AUTO_ALIAS_ENABLED", True)
AUTO_ALIAS_NODE_BATCH = _env_int("KG_AUTO_ALIAS_NODE_BATCH", 64)
AUTO_ALIAS_MAX_NODES_PER_RUN = _env_int("KG_AUTO_ALIAS_MAX_NODES_PER_RUN", 0)
AUTO_ALIAS_MAX_CANDIDATES = _env_int("KG_AUTO_ALIAS_MAX_CANDIDATES", 24)
AUTO_ALIAS_MIN_EMBEDDING = _env_float("KG_AUTO_ALIAS_MIN_EMBEDDING", 0.945)
AUTO_ALIAS_STRONG_EMBEDDING = _env_float("KG_AUTO_ALIAS_STRONG_EMBEDDING", 0.980)
AUTO_ALIAS_MIN_CONTEXT = _env_float("KG_AUTO_ALIAS_MIN_CONTEXT", 0.45)
AUTO_ALIAS_MIN_LEXICAL = _env_float("KG_AUTO_ALIAS_MIN_LEXICAL", 0.72)
AUTO_ALIAS_MIN_TOKEN_OVERLAP = _env_float("KG_AUTO_ALIAS_MIN_TOKEN_OVERLAP", 0.40)
AUTO_ALIAS_MERGE_ENABLED = _env_bool("KG_AUTO_ALIAS_MERGE_ENABLED", True)
AUTO_ALIAS_MERGE_BATCH = _env_int("KG_AUTO_ALIAS_MERGE_BATCH", 25)
AUTO_ALIAS_ENTITY_TYPES = tuple(
    item.strip()
    for item in os.getenv("KG_AUTO_ALIAS_ENTITY_TYPES", "Component,Region").split(",")
    if item.strip()
)
MAX_PART_OF_HOPS = _env_int("KG_MAX_PART_OF_HOPS", 8)
NORMALIZE_BATCH_SIZE = _env_int("KG_NORMALIZE_BATCH_SIZE", 2000)
PROVENANCE_BATCH_SIZE = _env_int("KG_PROVENANCE_BATCH_SIZE", 1000)
STRUCTURE_REPAIR_BATCH_SIZE = _env_int("KG_STRUCTURE_REPAIR_BATCH_SIZE", 1000)
NORMALIZATION_VERSION = "unicode-signature-v9"
ALIAS_RESOLVER_VERSION = "automatic-contextual-v9"
GRAPH_SCHEMA_VERSION = "industrial-kg-v9-document-locked"
EXTRACTION_SCHEMA_VERSION = "industrial-rule-extraction-v3"
DOCUMENT_PROVENANCE_VERSION = "stable-source-document-v3"
EXACT_MERGE_VERSION = "incremental-exact-v2"
REBUILD_ON_SCHEMA_CHANGE = _env_bool("KG_REBUILD_ON_SCHEMA_CHANGE", True)
STRICT_GRAPH_AUDIT = _env_bool("KG_STRICT_GRAPH_AUDIT", True)
DROP_INVALID_RELATIONSHIPS = _env_bool("KG_DROP_INVALID_RELATIONSHIPS", True)
STRUCTURE_REPAIR_VERSION = "physical-entity-product-bridge-v3"
CANONICAL_NAME_VERSION = "generic-informative-name-v3"
STORAGE_NAMESPACE_SEPARATOR = "|||"
DOCUMENT_PRODUCT_MARKER_OPEN = "<document_product>"
DOCUMENT_PRODUCT_MARKER_CLOSE = "</document_product>"

# These are relation-role rules, not product/defect dictionaries. They define
# which endpoint may safely be decomposed when an extracted phrase explicitly
# enumerates multiple physical entities.
ATOMIC_PHYSICAL_ENDPOINTS = {
    ("part_of", "source"),
    ("has_normal_state", "source"),
    ("allows_variation", "source"),
    ("affects_region", "target"),
    ("applies_to", "target"),
}

ALLOWED_RELATIONS = {
    "part_of",
    "has_normal_state",
    "allows_variation",
    "has_possible_defect",
    "affects_region",
    "has_visual_cue",
    "distinguished_from",
    "has_decision_rule",
    "applies_to",
    "confirmed_by",
    "excluded_by",
    "requires_condition",
    "recommends_action",
}

# Generic taxonomy/workflow words are rejected only when they appear as complete
# entities. No product category, component, or defect name is hard-coded here.
FORBIDDEN_ENTITIES = {
    "product",
    "component",
    "region",
    "defect",
    "anomaly",
    "normal state",
    "allowed variation",
    "visual cue",
    "confounder",
    "decision rule",
    "inspection condition",
    "reinspection action",
    "inspection",
    "recommendation",
    "tool",
    "image",
    "reference",
    "confidence",
    "uncertainty",
}

DOMAIN_LABELS = (
    "Product",
    "Component",
    "Region",
    "NormalState",
    "AllowedVariation",
    "Defect",
    "VisualCue",
    "Confounder",
    "DecisionRule",
    "InspectionCondition",
    "ReinspectionAction",
    "UnknownEntity",
)

# Relation-role constraints are the only source of semantic typing. This keeps
# the pipeline independent of product-specific or defect-specific vocabularies.
RELATION_TYPE_CONSTRAINTS: dict[str, dict[str, tuple[str, ...]]] = {
    "part_of": {
        "source": ("Component", "Region"),
        "target": ("Product", "Component", "Region"),
    },
    "has_normal_state": {
        "source": ("Product", "Component", "Region"),
        "target": ("NormalState",),
    },
    "allows_variation": {
        "source": ("Product", "Component", "Region", "NormalState"),
        "target": ("AllowedVariation",),
    },
    "has_possible_defect": {
        "source": ("Product",),
        "target": ("Defect",),
    },
    "affects_region": {
        "source": ("Defect",),
        "target": ("Region",),
    },
    "has_visual_cue": {
        "source": ("Defect",),
        "target": ("VisualCue",),
    },
    "distinguished_from": {
        "source": ("Defect",),
        "target": ("Confounder",),
    },
    "has_decision_rule": {
        "source": ("Defect",),
        "target": ("DecisionRule",),
    },
    "applies_to": {
        "source": ("DecisionRule",),
        "target": ("Product", "Component", "Region"),
    },
    "confirmed_by": {
        "source": ("DecisionRule",),
        "target": ("VisualCue",),
    },
    "excluded_by": {
        "source": ("DecisionRule",),
        "target": ("Confounder",),
    },
    "requires_condition": {
        "source": ("DecisionRule",),
        "target": ("InspectionCondition",),
    },
    "recommends_action": {
        "source": ("DecisionRule",),
        "target": ("ReinspectionAction",),
    },
}


def split_storage_name(value: Any) -> tuple[str | None, str]:
    raw = str(value or "")
    if STORAGE_NAMESPACE_SEPARATOR not in raw:
        return None, raw
    product, entity = raw.split(STORAGE_NAMESPACE_SEPARATOR, 1)
    product_name = normalize_entity_text(product)
    return product_name or None, entity


def make_storage_name(product: str, entity: str) -> str:
    product_name = normalize_entity_text(product)
    entity_name = normalize_entity_text(entity)
    if not product_name or not entity_name:
        return ""
    return f"{product_name}{STORAGE_NAMESPACE_SEPARATOR}{entity_name}"


def normalize_entity_text(value: Any) -> str:
    """Unicode-safe deterministic normalization without domain alias tables.

    This normalization changes presentation only. More aggressive English
    morphology and ``X of Y`` canonicalization are isolated in
    :func:`build_entity_signature`, which is used for candidate retrieval rather
    than as the stored display name.
    """
    text = unicodedata.normalize("NFKC", str(value or "")).casefold().strip()
    text = text.replace("`", " ")
    text = re.sub(r"[\[\]{}()\"'“”‘’]", " ", text)
    text = re.sub(r"[_/\\]+", " ", text)
    text = re.sub(r"[-‐‑‒–—]+", " ", text)
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^(?:a|an|the)\s+", "", text)
    text = re.sub(r"\b(?:a|an|the)\b", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _tokens(name: str) -> list[str]:
    return [token for token in normalize_entity_text(name).split() if token]


def _identity_key(value: Any) -> str:
    """Whitespace/punctuation-insensitive identity key for one document."""
    return "".join(_tokens(str(value or "")))


def _singularize_signature_token(token: str) -> str:
    """Conservative English inflection normalization used only for blocking.

    Non-ASCII tokens and short words are left untouched. This avoids changing
    stored names and avoids a manually maintained industrial vocabulary.
    """
    if not token.isascii() or not token.isalpha() or len(token) <= 3:
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith(("ches", "shes", "xes", "zes")) and len(token) > 5:
        return token[:-2]
    if token.endswith("ses") and len(token) > 4 and not token.endswith("sses"):
        return token[:-1]
    if token.endswith("s") and not token.endswith(("ss", "us", "is", "ous")):
        return token[:-1]
    return token


def _contains_collection_syntax(value: Any) -> bool:
    raw = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return bool(re.search(r"(?:[,;]|\b(?:and|or)\b)", raw))


def build_entity_signature(value: Any) -> str:
    """Build a cautious alias signature without altering the entity name."""
    normalized = normalize_entity_text(value)
    if not normalized:
        return ""

    # Generic grammatical normalization: ``rim of opening`` and ``opening rim``
    # receive the same signature. It is deliberately disabled for enumerations.
    if not _contains_collection_syntax(value):
        match = re.fullmatch(r"(.{1,80}?)\s+of\s+(.{1,160})", normalized)
        if match:
            left = match.group(1).strip()
            right = match.group(2).strip()
            if left and right and len(left.split()) <= 4:
                normalized = f"{right} {left}"

    return " ".join(_singularize_signature_token(token) for token in normalized.split())


def _split_collection_phrase(value: Any) -> list[str]:
    """Conservatively split an explicitly enumerated physical phrase.

    The routine is relation-role gated by the caller. It handles comma/semicolon
    lists and conjunctions, and propagates a shared prefix/suffix only when one
    list item is a single head token. It does not use product or defect words.
    """
    raw = unicodedata.normalize("NFKC", str(value or "")).strip()
    raw = re.sub(r"^[\[({\"'“”‘’]+|[\])}\"'“”‘’.,;:]+$", "", raw).strip()
    if not _contains_collection_syntax(raw):
        normalized = normalize_entity_text(raw)
        return [normalized] if normalized else []

    parts = [
        normalize_entity_text(part)
        for part in re.split(r"\s*(?:[,;]|\b(?:and|or)\b)\s*", raw, flags=re.IGNORECASE)
    ]
    parts = [part for part in parts if part]
    if not 2 <= len(parts) <= 12:
        normalized = normalize_entity_text(raw)
        return [normalized] if normalized else []

    token_parts = [part.split() for part in parts]
    multi = [index for index, tokens in enumerate(token_parts) if len(tokens) > 1]

    # ``metal terminals and pins`` -> ``metal terminals``, ``metal pins``.
    if len(multi) == 1:
        anchor_index = multi[0]
        anchor = token_parts[anchor_index]
        if anchor_index == 0 and all(len(tokens) == 1 for tokens in token_parts[1:]):
            prefix = anchor[:-1]
            token_parts = [anchor] + [prefix + tokens for tokens in token_parts[1:]]
        elif anchor_index == len(token_parts) - 1 and all(
            len(tokens) == 1 for tokens in token_parts[:-1]
        ):
            suffix = anchor[1:]
            token_parts = [tokens + suffix for tokens in token_parts[:-1]] + [anchor]

    output: list[str] = []
    for tokens in token_parts:
        item = normalize_entity_text(" ".join(tokens))
        if item and item not in output:
            output.append(item)
    return output


def _expand_atomic_triplet(
    raw_subject: Any,
    relation: str,
    raw_object: Any,
) -> list[tuple[str, str, str]]:
    subject_values = (
        _split_collection_phrase(raw_subject)
        if (relation, "source") in ATOMIC_PHYSICAL_ENDPOINTS
        else [normalize_entity_text(raw_subject)]
    )
    object_values = (
        _split_collection_phrase(raw_object)
        if (relation, "target") in ATOMIC_PHYSICAL_ENDPOINTS
        else [normalize_entity_text(raw_object)]
    )
    subject_values = [value for value in subject_values if value]
    object_values = [value for value in object_values if value]

    if not subject_values or not object_values:
        return []
    if len(subject_values) > 1 and len(object_values) > 1:
        if len(subject_values) != len(object_values):
            return []
        return list(
            zip(subject_values, [relation] * len(subject_values), object_values)
        )
    return [
        (subject, relation, object_)
        for subject in subject_values
        for object_ in object_values
        if subject != object_
    ]


def build_blocking_keys(normalized_name: str) -> list[str]:
    """Generate indexed alias blocks from a cautious lexical signature."""
    signature = build_entity_signature(normalized_name)
    tokens = [token for token in signature.split() if token]
    if not tokens:
        return []

    keys = {f"h1:{tokens[-1]}"}
    if len(tokens) >= 2:
        keys.add(f"h2:{' '.join(tokens[-2:])}")
    if len(tokens) >= 3:
        keys.add(f"h3:{' '.join(tokens[-3:])}")

    unique_tokens = sorted(set(tokens))
    if len(unique_tokens) >= 2:
        keys.add(f"tok:{'|'.join(unique_tokens[:8])}")

    compact = "".join(tokens)
    if len(compact) >= 6:
        keys.add(f"pre:{compact[:6]}")
        keys.add(f"suf:{compact[-6:]}")
    return sorted(keys)


def _token_jaccard(left: str, right: str) -> float:
    a, b = set(_tokens(left)), set(_tokens(right))
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _context_jaccard(left: Iterable[str], right: Iterable[str]) -> float:
    a, b = set(left), set(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _cosine_similarity(left: Any, right: Any) -> float:
    if not isinstance(left, list) or not isinstance(right, list):
        return 0.0
    if not left or len(left) != len(right):
        return 0.0

    if np is not None:
        a = np.asarray(left, dtype=np.float32)
        b = np.asarray(right, dtype=np.float32)
        denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
        return float(np.dot(a, b) / denominator) if denominator else 0.0

    dot = sum(float(a) * float(b) for a, b in zip(left, right))
    norm_a = math.sqrt(sum(float(a) * float(a) for a in left))
    norm_b = math.sqrt(sum(float(b) * float(b) for b in right))
    denominator = norm_a * norm_b
    return dot / denominator if denominator else 0.0


def _alias_score(left: dict[str, Any], right: dict[str, Any]) -> tuple[bool, float]:
    """High-precision generic alias decision for atomic physical entities."""
    if left.get("product_scope") != right.get("product_scope"):
        return False, 0.0
    if left.get("entity_type") != right.get("entity_type"):
        return False, 0.0
    if left.get("entity_type") not in AUTO_ALIAS_ENTITY_TYPES:
        return False, 0.0
    if bool(left.get("is_collection")) or bool(right.get("is_collection")):
        return False, 0.0

    name_a = normalize_entity_text(left.get("normalized_name"))
    name_b = normalize_entity_text(right.get("normalized_name"))
    if not name_a or not name_b:
        return False, 0.0
    if name_a == name_b:
        return True, 1.0

    signature_a = left.get("normalized_signature") or build_entity_signature(name_a)
    signature_b = right.get("normalized_signature") or build_entity_signature(name_b)
    lexical = max(
        SequenceMatcher(None, name_a, name_b).ratio(),
        SequenceMatcher(None, signature_a, signature_b).ratio(),
    )
    token_overlap = _token_jaccard(signature_a, signature_b)
    context_overlap = _context_jaccard(
        left.get("context", []), right.get("context", [])
    )
    embedding = _cosine_similarity(left.get("embedding"), right.get("embedding"))

    tokens_a = set(signature_a.split())
    tokens_b = set(signature_b.split())
    containment = bool(
        tokens_a and tokens_b and (tokens_a <= tokens_b or tokens_b <= tokens_a)
    )
    same_head = bool(
        signature_a.split()
        and signature_b.split()
        and signature_a.split()[-1] == signature_b.split()[-1]
    )
    signature_equal = bool(signature_a and signature_a == signature_b)

    accepted = False
    if (
        signature_equal
        and embedding >= max(0.90, AUTO_ALIAS_MIN_EMBEDDING - 0.04)
        and context_overlap >= 0.15
    ):
        accepted = True
    elif (
        embedding >= AUTO_ALIAS_STRONG_EMBEDDING
        and lexical >= AUTO_ALIAS_MIN_LEXICAL
        and token_overlap >= AUTO_ALIAS_MIN_TOKEN_OVERLAP
    ):
        accepted = True
    elif (
        embedding >= AUTO_ALIAS_MIN_EMBEDDING
        and context_overlap >= AUTO_ALIAS_MIN_CONTEXT
        and lexical >= AUTO_ALIAS_MIN_LEXICAL
        and token_overlap >= AUTO_ALIAS_MIN_TOKEN_OVERLAP
    ):
        accepted = True
    elif (
        containment
        and same_head
        and abs(len(tokens_a) - len(tokens_b)) <= 1
        and embedding >= AUTO_ALIAS_MIN_EMBEDDING
        and context_overlap >= max(0.30, AUTO_ALIAS_MIN_CONTEXT - 0.10)
        and token_overlap >= 0.60
    ):
        accepted = True

    score = (
        0.48 * embedding
        + 0.22 * lexical
        + 0.20 * token_overlap
        + 0.10 * context_overlap
    )
    return accepted, round(score, 6)


def _canonical_name_rank(name: str, entity_type: str) -> tuple[Any, ...]:
    """Choose a deterministic, informative surface form without a dictionary."""
    normalized = normalize_entity_text(name)
    tokens = _tokens(normalized)
    # Physical entities benefit from retaining specific qualifiers. Semantic
    # aliases are accepted only under strict overlap/context checks above.
    if entity_type in AUTO_ALIAS_ENTITY_TYPES:
        return (-len(set(tokens)), -len(tokens), len(normalized), normalized)
    return (0, 0, len(normalized), normalized)


def _representative_rank(node: dict[str, Any]) -> tuple[Any, ...]:
    name = node.get("normalized_name") or ""
    entity_type = node.get("entity_type") or "Unknown"
    name_rank = _canonical_name_rank(name, entity_type)
    return (
        *name_rank[:-1],
        -int(node.get("degree") or 0),
        name_rank[-1],
        node.get("canonical_id") or node.get("element_id") or "",
    )


INDUSTRIAL_KG_TEMPLATE = """
You extract a product-scoped industrial inspection knowledge graph from one
source chunk. The source may contain prose, headings, lists, summaries, and
bracketed relation statements.

Extract only facts that are directly asserted by the source. Do not add common
knowledge, infer hidden structure, invent tolerances, or convert uncertainty
into certainty. A fact may come from prose or an explicit relation statement,
but its wording must remain traceable to the source.

Return only one JSON object with exactly these keys:

{{
  "product": "concrete product category",
  "triplets": [["subject", "relation", "object"]]
}}

The source chunk begins with a pipeline control marker:

<document_product>...</document_product>

Copy the text inside that marker exactly into the JSON ``product`` field for
all chunks from the document. The marker is not an industrial entity and must
never become a node or triplet. Do not re-space, paraphrase, translate, or infer
a different product spelling. If the marker is missing, use the concrete product
category directly asserted by the chunk; otherwise return an empty result.

Allowed relations and directions:

1. part_of
   physical component or region -> parent component or product
   Convert a source relation written as has_component into this direction.

2. has_normal_state
   product/component/region -> concise expected visible state

3. allows_variation
   product/component/region/normal state -> explicitly acceptable variation or
   tolerance. Preserve quantities, comparison operators, units, and ranges when
   the source states them.

4. has_possible_defect
   product -> defect

5. affects_region
   defect -> concrete component or region

6. has_visual_cue
   defect -> directly observable image characteristic

7. distinguished_from
   defect -> specific normal condition, imaging artifact, or competing condition

8. has_decision_rule
   defect -> concise decision rule stated by the source. Preserve its logical
   conditions. Do not invent thresholds.

9. applies_to
   decision rule -> product/component/region to which the rule applies

10. confirmed_by
    decision rule -> directly observable cue required or strongly supporting the
    rule

11. excluded_by
    decision rule -> condition that invalidates or argues against the rule

12. requires_condition
    decision rule -> explicitly stated inspection/acquisition condition needed to
    apply the rule reliably

13. recommends_action
    decision rule -> explicitly stated follow-up action when evidence is
    insufficient or ambiguous

Extraction rules:

- Prefer explicit bracketed relations when present, but also extract directly
  asserted normal variations, decision logic, inspection conditions, and
  ambiguity-resolution actions from prose.
- Do not extract unsupported implications from explanatory prose.
- Keep one atomic fact per triplet.
- Split lists only when they clearly name independent entities or independent
  cues. Do not split fixed compound noun phrases.
- Use the source's most specific noun phrase. Do not replace it with a generic
  category word and do not generate synonyms.
- Normalize only presentation noise: lowercase, surrounding brackets or quotes,
  trailing punctuation, repeated whitespace, and unnecessary leading articles.
- Preserve meaningful qualifiers, negation, units, ranges, and logical words.
- Do not translate names or rewrite official product/defect identifiers.
- Reject entities that consist only of generic taxonomy or workflow labels.
- Runtime confidence scores are not stable knowledge and must not become nodes.
- A recommendation may be extracted only through recommends_action and only when
  the source explicitly states it.
- Do not create duplicate semantic triplets within the response.
- Every triplet must contain exactly three non-empty strings, use one allowed
  relation, and have different subject and object values.
- If a source statement conflicts with the relation direction or cannot be
  represented safely, omit it.

Decision-rule guidance:

- A decision rule must be a compact source-grounded proposition, normally
  expressing when evidence supports, excludes, or leaves a defect uncertain.
- Link the rule to its visible evidence with confirmed_by, to confounders with
  excluded_by, to its physical scope with applies_to, and to any required
  acquisition condition or follow-up action when these are explicitly stated.
- Do not manufacture a rule merely because a defect and a cue occur in the same
  chunk.

Return valid JSON only. Do not include Markdown fences, comments, explanations,
or additional keys.

Source chunk:

{text}

JSON:
"""


def normalize_document_product(product: str) -> str:
    return normalize_entity_text(product)


def _extract_document_product_marker(value: Any) -> str:
    text = str(value or "")
    match = re.search(
        re.escape(DOCUMENT_PRODUCT_MARKER_OPEN)
        + r"\s*(.*?)\s*"
        + re.escape(DOCUMENT_PRODUCT_MARKER_CLOSE),
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    return normalize_document_product(match.group(1)) if match else ""


def resolve_product_identity(products: list[str]) -> str:
    """Resolve spacing/punctuation variants without merging unrelated names."""
    normalized = [normalize_document_product(value) for value in products if value]
    normalized = [value for value in normalized if value]
    if not normalized:
        return ""

    groups: dict[str, list[str]] = defaultdict(list)
    for value in normalized:
        groups[_identity_key(value)].append(value)
    ranked_groups = sorted(
        groups.items(),
        key=lambda item: (-len(item[1]), min(len(value) for value in item[1]), item[0]),
    )
    winning_key, values = ranked_groups[0]
    if not winning_key:
        return ""
    counts = Counter(values)
    return sorted(counts, key=lambda value: (-counts[value], len(value), value))[0]


def _infer_document_product(document: Any) -> tuple[str, float, list[str]]:
    """Infer one product identity once per document using generic evidence."""
    content = _document_content(document)
    metadata = dict(getattr(document, "metadata", {}) or {})
    evidence: list[tuple[str, float]] = []

    # Highest-confidence evidence: explicit product-origin relations.
    relation_pattern = re.compile(
        r"\[\s*([^\]\n]{1,240}?)\s*\]\s*"
        r"(?:has_component|has_possible_defect)\s*\[",
        flags=re.IGNORECASE,
    )
    for candidate in relation_pattern.findall(content):
        evidence.append((candidate, 8.0))

    # Generic structured metadata/front-matter labels.
    field_pattern = re.compile(
        r"(?im)^\s*(?:product(?:\s+category)?|category|object(?:\s+category)?)\s*[:=]\s*"
        r"([^\n#]{1,240})$"
    )
    for candidate in field_pattern.findall(content):
        evidence.append((candidate, 6.0))

    # A top-level heading is weaker evidence and is used only as a fallback.
    heading_match = re.search(r"(?m)^#\s+([^#\n]{1,240})$", content)
    if heading_match:
        evidence.append((heading_match.group(1), 0.5))

    locator = (
        metadata.get("file_name")
        or metadata.get("file_path")
        or metadata.get("source_uri")
        or ""
    )
    if locator:
        stem = Path(str(locator)).stem
        # Double separators commonly delimit a category from document purpose;
        # this is a filename convention, not a product vocabulary rule.
        fallback = re.split(r"(?:__+|--+)", stem, maxsplit=1)[0]
        evidence.append((fallback, 1.0))

    scored: dict[str, float] = defaultdict(float)
    forms: dict[str, list[str]] = defaultdict(list)
    for raw, weight in evidence:
        normalized = normalize_document_product(raw)
        key = _identity_key(normalized)
        if not normalized or not key or normalized in FORBIDDEN_ENTITIES:
            continue
        scored[key] += weight
        forms[key].append(normalized)

    if not scored:
        return "", 0.0, []

    ranked = sorted(scored, key=lambda key: (-scored[key], -len(forms[key]), key))
    winning_key = ranked[0]
    values = forms[winning_key]
    counts = Counter(values)
    product = sorted(counts, key=lambda value: (-counts[value], len(value), value))[0]
    total = sum(scored.values()) or 1.0
    confidence = min(1.0, scored[winning_key] / total)
    return product, confidence, sorted(set(values))


def _decode_json_object_resilient(response_str: str) -> dict[str, Any] | None:
    """Recover the first JSON-like object without failing the whole chunk."""
    clean = str(response_str or "").strip()
    clean = re.sub(r"^```(?:json)?\s*", "", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\s*```$", "", clean)

    try:
        value = json.loads(clean)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for index, character in enumerate(clean):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(clean[index:])
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            continue

    # Last-resort recovery for otherwise valid quoted triplet arrays.
    product_match = re.search(
        r'["\']product["\']\s*:\s*["\']([^"\']+)["\']', clean, flags=re.IGNORECASE
    )
    triplet_pattern = re.compile(
        r"\[\s*[\"']([^\"']+)[\"']\s*,\s*"
        r"[\"']([^\"']+)[\"']\s*,\s*"
        r"[\"']([^\"']+)[\"']\s*\]"
    )
    triplets = [list(match) for match in triplet_pattern.findall(clean)]
    if product_match or triplets:
        return {
            "product": product_match.group(1) if product_match else "",
            "triplets": triplets,
        }
    return None


def parse_json_triplets(response_str: str) -> list[tuple[str, str, str]]:
    """Parse each triplet independently and enforce one product namespace."""
    relation_aliases = {
        "has_component": "part_of",
        "allow_variation": "allows_variation",
        "has_allowed_variation": "allows_variation",
        "decision_rule": "has_decision_rule",
        "rule_applies_to": "applies_to",
        "rule_confirmed_by": "confirmed_by",
        "rule_excluded_by": "excluded_by",
        "rule_requires_condition": "requires_condition",
        "rule_recommends_action": "recommends_action",
    }

    data = _decode_json_object_resilient(response_str)
    if not isinstance(data, dict):
        return []
    triplets = data.get("triplets", [])
    if not isinstance(triplets, list):
        triplets = []

    raw_product = normalize_document_product(data.get("product", ""))
    product_candidates: list[str] = [raw_product] if raw_product else []
    raw_valid_triplets: list[tuple[Any, str, Any, str]] = []

    for triplet in triplets:
        if not isinstance(triplet, (list, tuple)) or len(triplet) != 3:
            continue
        raw_subject, raw_relation, raw_object = triplet
        original_relation = normalize_entity_text(raw_relation).replace(" ", "_")
        relation = relation_aliases.get(original_relation, original_relation)
        if relation not in ALLOWED_RELATIONS:
            continue

        if original_relation == "has_component":
            raw_subject, raw_object = raw_object, raw_subject

        subject_preview = normalize_entity_text(raw_subject)
        object_preview = normalize_entity_text(raw_object)
        if relation == "has_possible_defect" and subject_preview:
            product_candidates.append(subject_preview)
        elif relation == "part_of" and object_preview:
            product_candidates.append(object_preview)
        raw_valid_triplets.append(
            (raw_subject, relation, raw_object, original_relation)
        )

    # When present, the product came from the document-lock marker and is
    # authoritative. Other relation endpoints must never outvote it.
    product = raw_product or resolve_product_identity(product_candidates)
    if not product or product in FORBIDDEN_ENTITIES:
        return []
    product_key = _identity_key(product)

    normalized_facts: list[tuple[str, str, str]] = []
    for raw_subject, relation, raw_object, _ in raw_valid_triplets:
        for subject, expanded_relation, object_ in _expand_atomic_triplet(
            raw_subject, relation, raw_object
        ):
            # The document product spelling is locked. Equivalent spacing or
            # punctuation variants are rewritten to the exact document form.
            if _identity_key(subject) == product_key:
                subject = product
            if _identity_key(object_) == product_key:
                object_ = product
            normalized_facts.append((subject, expanded_relation, object_))

    declared_defects = {
        object_
        for _, relation, object_ in normalized_facts
        if relation == "has_possible_defect" and object_
    }
    declared_rules = {
        object_
        for _, relation, object_ in normalized_facts
        if relation == "has_decision_rule" and object_
    }

    def resolve_local_reference(value: str, candidates: set[str]) -> str:
        if value in candidates or not candidates:
            return value
        signature = build_entity_signature(value)
        ranked: list[tuple[float, str]] = []
        for candidate in candidates:
            candidate_signature = build_entity_signature(candidate)
            lexical = SequenceMatcher(None, signature, candidate_signature).ratio()
            overlap = _token_jaccard(signature, candidate_signature)
            if lexical >= 0.90 and overlap >= 0.70:
                ranked.append((0.65 * lexical + 0.35 * overlap, candidate))
        return max(ranked)[1] if ranked else value

    defect_source_relations = {
        "affects_region",
        "has_visual_cue",
        "distinguished_from",
        "has_decision_rule",
    }
    rule_source_relations = {
        "applies_to",
        "confirmed_by",
        "excluded_by",
        "requires_condition",
        "recommends_action",
    }

    cleaned: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for subject, relation, object_ in normalized_facts:
        if relation in defect_source_relations:
            subject = resolve_local_reference(subject, declared_defects)
        elif relation in rule_source_relations:
            subject = resolve_local_reference(subject, declared_rules)

        if (
            not subject
            or not object_
            or subject == object_
            or subject in FORBIDDEN_ENTITIES
            or object_ in FORBIDDEN_ENTITIES
        ):
            continue

        fact = (
            make_storage_name(product, subject),
            relation,
            make_storage_name(product, object_),
        )
        if not fact[0] or not fact[2] or fact in seen:
            continue
        seen.add(fact)
        cleaned.append(fact)
    return cleaned


class CheckpointingLLMPathExtractor(SimpleLLMPathExtractor):
    """Persist each completed LLM response before the enclosing batch can fail."""

    def _prompt_fingerprint(self) -> str:
        template = getattr(self.extract_prompt, "template", self.extract_prompt)
        return _sha256_text(str(template))

    def _cache_path(self, chunk_id: str) -> Path:
        safe_chunk_id = re.sub(r"[^A-Za-z0-9_.-]", "_", chunk_id)
        return LLM_RESPONSE_CACHE_DIR / f"{safe_chunk_id}.json"

    def _load_cached_response(self, chunk_id: str) -> str | None:
        cache_path = self._cache_path(chunk_id)
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            return None

        if (
            payload.get("chunk_id") != chunk_id
            or payload.get("model") != LLM_MODEL_NAME
            or payload.get("prompt_fingerprint") != self._prompt_fingerprint()
            or payload.get("extraction_schema_version") != EXTRACTION_SCHEMA_VERSION
        ):
            return None
        response = payload.get("response")
        return response if isinstance(response, str) else None

    def _cache_response(self, chunk_id: str, response: str) -> None:
        LLM_RESPONSE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_path = self._cache_path(chunk_id)
        temporary_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
        temporary_path.write_text(
            json.dumps(
                {
                    "chunk_id": chunk_id,
                    "model": LLM_MODEL_NAME,
                    "prompt_fingerprint": self._prompt_fingerprint(),
                    "extraction_schema_version": EXTRACTION_SCHEMA_VERSION,
                    "response": response,
                    "cached_at_unix": time.time(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        os.replace(temporary_path, cache_path)

    async def _aextract(self, node: Any) -> Any:
        """Extract one node, reusing a previously completed API response."""
        chunk_id = str(node.id_)
        llm_response = self._load_cached_response(chunk_id)
        if llm_response is None:
            text = node.get_content(metadata_mode=MetadataMode.LLM)
            llm_response = await self.llm.apredict(
                self.extract_prompt,
                text=text,
                max_knowledge_triplets=self.max_paths_per_chunk,
            )
            self._cache_response(chunk_id, llm_response)

        try:
            triples = self.parse_fn(llm_response)
        except ValueError:
            triples = []

        existing_nodes = node.metadata.pop(KG_NODES_KEY, [])
        existing_relations = node.metadata.pop(KG_RELATIONS_KEY, [])
        metadata = node.metadata.copy()
        for subject, relation, object_ in triples:
            subject_node = EntityNode(name=subject, properties=metadata)
            object_node = EntityNode(name=object_, properties=metadata)
            relation_node = Relation(
                label=relation,
                source_id=subject_node.id,
                target_id=object_node.id,
                properties=metadata,
            )
            existing_nodes.extend([subject_node, object_node])
            existing_relations.append(relation_node)

        node.metadata[KG_NODES_KEY] = existing_nodes
        node.metadata[KG_RELATIONS_KEY] = existing_relations
        return node


def _run_write(session, query: str, **parameters: Any) -> int:
    result = session.run(query, **parameters)
    record = result.single()
    if not record:
        return 0
    value = record.get("count")
    if value is None and len(record.values()) == 1:
        value = record.values()[0]
    return int(value or 0)


def prepare_graph_schema() -> None:
    """Rebuild once when switching from the legacy global-name graph schema."""
    with GraphDatabase.driver(NEO4J_URI, auth=AUTH) as driver:
        driver.verify_connectivity()
        with driver.session(database=NEO4J_DATABASE) as session:
            record = session.run(
                """
                OPTIONAL MATCH (meta:KGMeta {key: 'graph_schema'})
                OPTIONAL MATCH (n)
                WHERE NOT n:KGMeta
                RETURN meta.version AS version, count(n) AS data_nodes
                """
            ).single()
            current_version = record["version"] if record else None
            data_nodes = int(record["data_nodes"] if record else 0)

            if data_nodes > 0 and current_version != GRAPH_SCHEMA_VERSION:
                if not REBUILD_ON_SCHEMA_CHANGE:
                    raise RuntimeError(
                        "Existing graph uses the legacy non-namespaced schema. "
                        "Set KG_REBUILD_ON_SCHEMA_CHANGE=1 to rebuild it safely."
                    )
                print(
                    "Graph schema changed; rebuilding the dedicated Neo4j knowledge graph "
                    f"({current_version!r} -> {GRAPH_SCHEMA_VERSION!r})..."
                )
                session.run("MATCH (n) DETACH DELETE n").consume()

            session.run(
                """
                MERGE (meta:KGMeta {key: 'graph_schema'})
                SET meta.version = $version, meta.updated_at = datetime()
                """,
                version=GRAPH_SCHEMA_VERSION,
            ).consume()


def check_neo4j_has_data() -> bool:
    with GraphDatabase.driver(NEO4J_URI, auth=AUTH) as driver:
        driver.verify_connectivity()
        with driver.session(database=NEO4J_DATABASE) as session:
            record = session.run(
                "MATCH (n) WHERE NOT n:Chunk AND NOT n:KGMeta RETURN count(n) > 0 AS has_data"
            ).single()
            return bool(record and record["has_data"])


def _existing_imported_chunk_ids(chunk_ids: list[str]) -> set[str]:
    """Return chunks already committed to Neo4j, in bounded query batches."""
    imported: set[str] = set()
    if not chunk_ids:
        return imported

    with GraphDatabase.driver(NEO4J_URI, auth=AUTH) as driver:
        driver.verify_connectivity()
        with driver.session(database=NEO4J_DATABASE) as session:
            for offset in range(0, len(chunk_ids), 2000):
                rows = session.run(
                    """
                    UNWIND $chunk_ids AS chunk_id
                    MATCH (chunk:Chunk {id: chunk_id})
                    RETURN chunk.id AS chunk_id
                    """,
                    chunk_ids=chunk_ids[offset : offset + 2000],
                )
                imported.update(str(row["chunk_id"]) for row in rows)
    return imported


def _write_import_checkpoint(
    *,
    all_chunk_ids: list[str],
    completed_chunk_ids: set[str],
    failures: dict[str, str],
) -> None:
    """Atomically write human-readable progress; Neo4j remains the source of truth."""
    IMPORT_CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint_version": 1,
        "graph_schema_version": GRAPH_SCHEMA_VERSION,
        "extraction_schema_version": EXTRACTION_SCHEMA_VERSION,
        "source_dir": str(SOURCE_DIR),
        "source_fingerprint": _sha256_text("\n".join(sorted(all_chunk_ids))),
        "total_chunks": len(all_chunk_ids),
        "completed_chunks": len(completed_chunk_ids),
        "pending_chunks": len(all_chunk_ids) - len(completed_chunk_ids),
        "completed_chunk_ids": sorted(completed_chunk_ids),
        "failures": failures,
        "updated_at_unix": time.time(),
    }
    temporary_path = IMPORT_CHECKPOINT_PATH.with_suffix(
        IMPORT_CHECKPOINT_PATH.suffix + ".tmp"
    )
    temporary_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary_path, IMPORT_CHECKPOINT_PATH)


def _is_cuda_out_of_memory(error: Exception) -> bool:
    message = f"{type(error).__name__}: {error}".lower()
    return "cuda" in message and (
        "out of memory" in message or "cudaerrormemoryallocation" in message
    )


def _create_base_indexes(session) -> None:
    statements = [
        "CREATE INDEX kg_entity_normalized_name IF NOT EXISTS FOR (n:KGEntity) ON (n.normalized_name)",
        "CREATE INDEX kg_entity_exact_key IF NOT EXISTS FOR (n:KGEntity) ON (n.exact_key)",
        "CREATE INDEX kg_entity_type IF NOT EXISTS FOR (n:KGEntity) ON (n.entity_type)",
        "CREATE INDEX kg_entity_scope IF NOT EXISTS FOR (n:KGEntity) ON (n.product_scope)",
        "CREATE INDEX kg_entity_group IF NOT EXISTS FOR (n:KGEntity) ON (n.canonical_group_id)",
        "CREATE INDEX kg_entity_signature IF NOT EXISTS FOR (n:KGEntity) ON (n.product_scope, n.entity_type, n.normalized_signature)",
        "CREATE INDEX kg_entity_collection IF NOT EXISTS FOR (n:KGEntity) ON (n.is_collection)",
        "CREATE INDEX kg_alias_h1 IF NOT EXISTS FOR (n:KGEntity) ON (n.product_scope, n.entity_type, n.alias_head1)",
        "CREATE INDEX kg_alias_h2 IF NOT EXISTS FOR (n:KGEntity) ON (n.product_scope, n.entity_type, n.alias_head2)",
        "CREATE INDEX kg_alias_token IF NOT EXISTS FOR (n:KGEntity) ON (n.product_scope, n.entity_type, n.alias_token_key)",
        "CREATE INDEX kg_chunk_id IF NOT EXISTS FOR (n:Chunk) ON (n.chunk_id)",
        "CREATE INDEX kg_source_document_id IF NOT EXISTS FOR (n:Chunk) ON (n.source_document_id)",
        "CREATE CONSTRAINT kg_meta_key IF NOT EXISTS FOR (n:KGMeta) REQUIRE n.key IS UNIQUE",
    ]
    for statement in statements:
        try:
            session.run(statement).consume()
        except Exception as error:
            print(f"[WARN] Schema statement skipped: {error}")


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()


def _canonical_source_locator(value: Any) -> str:
    raw = unicodedata.normalize("NFKC", str(value or "")).strip().replace("\\", "/")
    if not raw:
        return ""
    candidate = Path(raw).expanduser()
    try:
        resolved = candidate.resolve()
        try:
            return resolved.relative_to(SOURCE_DIR).as_posix()
        except ValueError:
            return resolved.as_posix()
    except (OSError, RuntimeError):
        return re.sub(r"/+", "/", raw)


def _document_content(document: Any) -> str:
    getter = getattr(document, "get_content", None)
    if callable(getter):
        try:
            return str(getter())
        except Exception:
            pass
    return str(getattr(document, "text", "") or "")


def _prepare_document_identity(document: Any) -> None:
    metadata = dict(getattr(document, "metadata", {}) or {})
    locator = _canonical_source_locator(
        metadata.get("file_path")
        or metadata.get("source_uri")
        or metadata.get("file_name")
        or getattr(document, "id_", "")
    )
    if not locator:
        locator = f"anonymous:{_sha256_text(_document_content(document))}"

    source_document_id = _sha256_text(locator)
    version_hash = _sha256_text(_document_content(document))
    document_product, confidence, product_aliases = _infer_document_product(document)
    if not document_product:
        raise ValueError(
            f"Unable to determine one product identity for source document: {locator}"
        )

    metadata.update(
        {
            "source_uri": locator,
            "source_document_id": source_document_id,
            "document_id": source_document_id,
            "document_version_hash": version_hash,
            "document_product": document_product,
            "document_product_key": _identity_key(document_product),
            "document_product_confidence": confidence,
            "document_product_aliases": product_aliases,
            "provenance_version": DOCUMENT_PROVENANCE_VERSION,
        }
    )
    document.metadata = metadata
    try:
        document.id_ = source_document_id
    except Exception:
        pass


def _set_node_content(node: Any, content: str) -> None:
    setter = getattr(node, "set_content", None)
    if callable(setter):
        setter(content)
        return
    if hasattr(node, "text"):
        node.text = content
        return
    raise TypeError(f"Node type does not support content updates: {type(node)!r}")


def _prepare_node_identity(node: Any) -> None:
    metadata = dict(getattr(node, "metadata", {}) or {})
    source_document_id = str(metadata.get("source_document_id") or "").strip()
    if not source_document_id:
        locator = _canonical_source_locator(
            metadata.get("source_uri")
            or metadata.get("file_path")
            or metadata.get("file_name")
        )
        source_document_id = _sha256_text(locator or "anonymous-source")
        metadata["source_document_id"] = source_document_id

    getter = getattr(node, "get_content", None)
    if callable(getter):
        try:
            original_content = str(getter())
        except Exception:
            original_content = str(getattr(node, "text", "") or "")
    else:
        original_content = str(getattr(node, "text", "") or "")

    document_product = normalize_document_product(metadata.get("document_product", ""))
    if not document_product:
        # Generic fallback for externally generated nodes whose metadata was not
        # inherited by the parser.
        locator = metadata.get("file_name") or metadata.get("file_path") or ""
        fallback = re.split(r"(?:__+|--+)", Path(str(locator)).stem, maxsplit=1)[0]
        document_product = normalize_document_product(fallback)
    if not document_product:
        raise ValueError(
            f"Chunk has no document-level product identity: {source_document_id}"
        )

    marker = f"{DOCUMENT_PRODUCT_MARKER_OPEN}{document_product}{DOCUMENT_PRODUCT_MARKER_CLOSE}"
    extraction_content = original_content
    if not original_content.lstrip().startswith(DOCUMENT_PRODUCT_MARKER_OPEN):
        extraction_content = f"{marker}\n{original_content}"
        _set_node_content(node, extraction_content)

    chunk_basis = "|".join(
        [
            source_document_id,
            document_product,
            str(metadata.get("header_path") or ""),
            str(getattr(node, "start_char_idx", "") or ""),
            str(getattr(node, "end_char_idx", "") or ""),
            _sha256_text(original_content),
        ]
    )
    chunk_id = _sha256_text(chunk_basis)
    metadata.update(
        {
            "chunk_id": chunk_id,
            "document_id": source_document_id,
            "document_product": document_product,
            "document_product_key": _identity_key(document_product),
            "provenance_version": DOCUMENT_PROVENANCE_VERSION,
        }
    )
    node.metadata = metadata
    try:
        node.id_ = chunk_id
    except Exception:
        pass


def _normalize_chunk_provenance(driver) -> int:
    """Attach stable document and chunk identifiers without loading all chunks."""
    updated = 0
    cursor = ""

    while True:
        with driver.session(database=NEO4J_DATABASE) as session:
            rows = list(
                session.run(
                    """
                    MATCH (c:Chunk)
                    WHERE coalesce(c.provenance_version, '') <> $version
                      AND elementId(c) > $cursor
                    RETURN elementId(c) AS element_id,
                           c.id AS stored_chunk_id,
                           c.file_path AS file_path,
                           c.file_name AS file_name,
                           c.source_uri AS source_uri,
                           c.source_document_id AS existing_source_document_id,
                           c.document_id AS document_id,
                           c.doc_id AS doc_id,
                           c.ref_doc_id AS ref_doc_id,
                           c.header_path AS header_path,
                           c.document_product AS document_product,
                           c.text AS text
                    ORDER BY elementId(c)
                    LIMIT $limit
                    """,
                    cursor=cursor,
                    limit=PROVENANCE_BATCH_SIZE,
                    version=DOCUMENT_PROVENANCE_VERSION,
                )
            )

        if not rows:
            break

        payload: list[dict[str, Any]] = []
        for row in rows:
            locator = _canonical_source_locator(
                row.get("source_uri") or row.get("file_path") or row.get("file_name")
            )
            existing_doc_id = str(
                row.get("existing_source_document_id")
                or row.get("document_id")
                or row.get("doc_id")
                or row.get("ref_doc_id")
                or ""
            ).strip()
            source_document_id = (
                _sha256_text(locator)
                if locator
                else existing_doc_id or _sha256_text(row["element_id"])
            )
            chunk_id = str(row.get("stored_chunk_id") or "").strip()
            if not chunk_id:
                chunk_basis = "|".join(
                    [
                        source_document_id,
                        str(row.get("header_path") or ""),
                        _sha256_text(str(row.get("text") or "")),
                    ]
                )
                chunk_id = _sha256_text(chunk_basis)

            payload.append(
                {
                    "element_id": row["element_id"],
                    "source_uri": locator or None,
                    "source_document_id": source_document_id,
                    "chunk_id": chunk_id,
                    "upstream_ref_doc_id": str(row.get("ref_doc_id") or "") or None,
                    "document_product": (
                        normalize_document_product(row.get("document_product", ""))
                        or _extract_document_product_marker(row.get("text", ""))
                        or normalize_document_product(
                            re.split(
                                r"(?:__+|--+)",
                                Path(
                                    str(
                                        row.get("file_name")
                                        or row.get("file_path")
                                        or ""
                                    )
                                ).stem,
                                maxsplit=1,
                            )[0]
                        )
                        or None
                    ),
                }
            )

        if payload:
            with driver.session(database=NEO4J_DATABASE) as session:
                session.run(
                    """
                    UNWIND $rows AS row
                    MATCH (c:Chunk)
                    WHERE elementId(c) = row.element_id
                    SET c.source_uri = row.source_uri,
                        c.source_document_id = row.source_document_id,
                        c.chunk_id = row.chunk_id,
                        c.upstream_ref_doc_id = row.upstream_ref_doc_id,
                        c.document_product = row.document_product,
                        c.provenance_version = $version,
                        c.provenance_updated_at = datetime()
                    """,
                    rows=payload,
                    version=DOCUMENT_PROVENANCE_VERSION,
                ).consume()
            updated += len(payload)

        cursor = rows[-1]["element_id"]

    return updated


def _attach_relationship_provenance(session) -> int:
    """Resolve source document IDs from LlamaIndex triplet source chunk IDs."""
    result = session.run(
        """
        CALL apoc.periodic.iterate(
            "MATCH (source:KGEntity)-[r]->(target:KGEntity)
             WHERE toLower(type(r)) IN $allowed
             RETURN elementId(source) AS source_id,
                    elementId(target) AS target_id,
                    type(r) AS relation_type,
                    coalesce(r.triplet_source_ids,
                             CASE WHEN r.triplet_source_id IS NULL
                                  THEN [] ELSE [r.triplet_source_id] END) AS source_ids",
            "MATCH (source:KGEntity)-[r]->(target:KGEntity)
             WHERE elementId(source) = source_id
               AND elementId(target) = target_id
               AND type(r) = relation_type
             UNWIND source_ids AS source_chunk_id
             OPTIONAL MATCH (chunk:Chunk {chunk_id: source_chunk_id})
             WITH r, source_ids,
                  [value IN collect(DISTINCT chunk.source_document_id)
                   WHERE value IS NOT NULL] AS document_ids
             SET r.triplet_source_ids = source_ids,
                 r.source_document_ids = document_ids,
                 r.extraction_schema_version = $schema_version,
                 r.provenance_updated_at = datetime()",
            {
                batchSize: $batch_size,
                parallel: false,
                retries: 1,
                params: {
                    allowed: $allowed,
                    schema_version: $schema_version
                }
            }
        )
        YIELD total, failedOperations, errorMessages
        RETURN total AS count, failedOperations, errorMessages
        """,
        allowed=sorted(ALLOWED_RELATIONS),
        schema_version=EXTRACTION_SCHEMA_VERSION,
        batch_size=max(100, PROVENANCE_BATCH_SIZE),
    )
    record = result.single()
    if record and int(record["failedOperations"] or 0) > 0:
        print(
            f"[WARN] relationship provenance failures: {dict(record['errorMessages'] or {})}"
        )
    return int(record["count"] if record else 0)


def _lock_entity_namespaces_to_documents(driver) -> int:
    """Force every extracted entity into its document-level product namespace.

    This is the hard guarantee behind product locking. It does not depend on the
    LLM copying the marker correctly. Entities mentioned by chunks from one
    canonical product are renamed in bounded batches before type assignment and
    exact deduplication. Product-equivalent spellings are rewritten to the exact
    document product display form.
    """
    updated = 0
    cursor = ""
    while True:
        with driver.session(database=NEO4J_DATABASE) as session:
            rows = list(
                session.run(
                    """
                    MATCH (chunk:Chunk)-[:MENTIONS]-(entity)
                    WHERE NOT entity:Chunk
                      AND NOT entity:KGMeta
                      AND entity.name IS NOT NULL
                      AND chunk.document_product IS NOT NULL
                      AND elementId(entity) > $cursor
                    WITH entity,
                         collect(DISTINCT chunk.document_product) AS products
                    WHERE size(products) = 1
                    RETURN elementId(entity) AS element_id,
                           entity.name AS name,
                           products[0] AS document_product
                    ORDER BY elementId(entity)
                    LIMIT $limit
                    """,
                    cursor=cursor,
                    limit=NORMALIZE_BATCH_SIZE,
                )
            )
        if not rows:
            break

        payload: list[dict[str, Any]] = []
        for row in rows:
            _, entity_text = split_storage_name(row["name"])
            product = normalize_document_product(row["document_product"])
            entity_text = normalize_entity_text(entity_text)
            if not product or not entity_text:
                continue
            if _identity_key(entity_text) == _identity_key(product):
                entity_text = product
            storage_name = make_storage_name(product, entity_text)
            if not storage_name:
                continue
            payload.append(
                {
                    "element_id": row["element_id"],
                    "storage_name": storage_name,
                    "document_product": product,
                }
            )

        if payload:
            with driver.session(database=NEO4J_DATABASE) as session:
                session.run(
                    """
                    UNWIND $rows AS row
                    MATCH (entity)
                    WHERE elementId(entity) = row.element_id
                    SET entity.prelock_storage_name = coalesce(
                            entity.prelock_storage_name, entity.name
                        ),
                        entity.name = row.storage_name,
                        entity.id = row.storage_name,
                        entity.document_product_hint = row.document_product,
                        entity.normalization_version = NULL,
                        entity.exact_merge_version = NULL,
                        entity.alias_resolution_version = NULL,
                        entity.namespace_lock_version = $version,
                        entity.namespace_locked_at = datetime()
                    """,
                    rows=payload,
                    version=DOCUMENT_PROVENANCE_VERSION,
                ).consume()
            updated += len(payload)
        cursor = rows[-1]["element_id"]
    return updated


def _normalize_entity_properties(driver) -> int:
    """Stream names, signatures, and collection flags in bounded batches."""
    updated = 0
    cursor = ""

    while True:
        with driver.session(database=NEO4J_DATABASE) as session:
            rows = list(
                session.run(
                    """
                    MATCH (n:KGEntity)
                    WHERE n.name IS NOT NULL
                      AND coalesce(n.normalization_version, '') <> $normalization_version
                      AND elementId(n) > $cursor
                    RETURN elementId(n) AS element_id, n.name AS name
                    ORDER BY elementId(n)
                    LIMIT $limit
                    """,
                    cursor=cursor,
                    limit=NORMALIZE_BATCH_SIZE,
                    normalization_version=NORMALIZATION_VERSION,
                )
            )
        if not rows:
            break

        payload = []
        for row in rows:
            product_hint, entity_text = split_storage_name(row["name"])
            normalized = normalize_entity_text(entity_text)
            if not normalized:
                continue
            signature = build_entity_signature(entity_text)
            is_collection = _contains_collection_syntax(entity_text)
            blocking_keys = [] if is_collection else build_blocking_keys(signature)
            blocking_map = {key.split(":", 1)[0]: key for key in blocking_keys}
            payload.append(
                {
                    "element_id": row["element_id"],
                    "normalized_name": normalized,
                    "normalized_signature": signature,
                    "is_collection": is_collection,
                    "source_product_hint": product_hint,
                    "blocking_keys": blocking_keys,
                    "alias_head1": blocking_map.get("h1"),
                    "alias_head2": blocking_map.get("h2"),
                    "alias_head3": blocking_map.get("h3"),
                    "alias_token_key": blocking_map.get("tok"),
                }
            )

        if payload:
            with driver.session(database=NEO4J_DATABASE) as session:
                session.run(
                    """
                    UNWIND $rows AS row
                    MATCH (n:KGEntity)
                    WHERE elementId(n) = row.element_id
                    SET n.raw_name = coalesce(n.raw_name, n.name),
                        n.normalized_name = row.normalized_name,
                        n.normalized_signature = row.normalized_signature,
                        n.is_collection = row.is_collection,
                        n.source_product_hint = row.source_product_hint,
                        n.blocking_keys = row.blocking_keys,
                        n.alias_head1 = row.alias_head1,
                        n.alias_head2 = row.alias_head2,
                        n.alias_head3 = row.alias_head3,
                        n.alias_token_key = row.alias_token_key,
                        n.normalization_version = $normalization_version,
                        n.exact_merge_version = NULL,
                        n.alias_resolution_version = NULL
                    """,
                    rows=payload,
                    normalization_version=NORMALIZATION_VERSION,
                ).consume()
            updated += len(payload)
        cursor = rows[-1]["element_id"]
    return updated


def _preflight_cypher(
    session,
    named_queries: list[tuple[str, str, dict[str, Any]]],
) -> None:
    """Parse and plan critical Cypher statements without mutating the graph.

    Neo4j validates the syntax and query plan for ``EXPLAIN <query>`` but does
    not execute updates. This catches compatibility errors before labels or
    properties are modified.
    """
    for name, query, parameters in named_queries:
        try:
            session.run(f"EXPLAIN {query}", **parameters).consume()
        except Exception as error:
            raise RuntimeError(
                f"Cypher preflight failed for {name}: {error}"
            ) from error


def _classify_entities(session) -> None:
    """Assign semantic labels exclusively from product identity and relation roles."""
    remove_labels = ":".join(DOMAIN_LABELS)
    reset_query = (
        f"MATCH (n:KGEntity) REMOVE n:{remove_labels} SET n.entity_type = 'Unknown'"
    )

    queries: list[tuple[str, str]] = [
        (
            "classify_product_by_namespace_identity",
            """
            MATCH (n:KGEntity)
            WHERE n.source_product_hint IS NOT NULL
              AND n.normalized_name = n.source_product_hint
            SET n.entity_type = 'Product'
            """,
        ),
        (
            "classify_product_by_defect_relation",
            """
            MATCH (n:KGEntity)-[r]->(:KGEntity)
            WHERE toLower(type(r)) = 'has_possible_defect'
            SET n.entity_type = 'Product'
            """,
        ),
        (
            "classify_defect",
            """
            MATCH (:KGEntity)-[r]->(n:KGEntity)
            WHERE toLower(type(r)) = 'has_possible_defect'
            SET n.entity_type = 'Defect'
            """,
        ),
        (
            "classify_decision_rule",
            """
            MATCH (:KGEntity)-[r]->(n:KGEntity)
            WHERE toLower(type(r)) = 'has_decision_rule'
            SET n.entity_type = 'DecisionRule'
            """,
        ),
        (
            "classify_normal_state",
            """
            MATCH (:KGEntity)-[r]->(n:KGEntity)
            WHERE toLower(type(r)) = 'has_normal_state'
              AND n.entity_type = 'Unknown'
            SET n.entity_type = 'NormalState'
            """,
        ),
        (
            "classify_allowed_variation",
            """
            MATCH (:KGEntity)-[r]->(n:KGEntity)
            WHERE toLower(type(r)) = 'allows_variation'
              AND n.entity_type = 'Unknown'
            SET n.entity_type = 'AllowedVariation'
            """,
        ),
        (
            "classify_visual_cue",
            """
            MATCH (:KGEntity)-[r]->(n:KGEntity)
            WHERE toLower(type(r)) IN ['has_visual_cue', 'confirmed_by']
              AND n.entity_type = 'Unknown'
            SET n.entity_type = 'VisualCue'
            """,
        ),
        (
            "classify_confounder",
            """
            MATCH (:KGEntity)-[r]->(n:KGEntity)
            WHERE toLower(type(r)) IN ['distinguished_from', 'excluded_by']
              AND n.entity_type = 'Unknown'
            SET n.entity_type = 'Confounder'
            """,
        ),
        (
            "classify_inspection_condition",
            """
            MATCH (:KGEntity)-[r]->(n:KGEntity)
            WHERE toLower(type(r)) = 'requires_condition'
              AND n.entity_type = 'Unknown'
            SET n.entity_type = 'InspectionCondition'
            """,
        ),
        (
            "classify_reinspection_action",
            """
            MATCH (:KGEntity)-[r]->(n:KGEntity)
            WHERE toLower(type(r)) = 'recommends_action'
              AND n.entity_type = 'Unknown'
            SET n.entity_type = 'ReinspectionAction'
            """,
        ),
        (
            "classify_affected_region",
            """
            MATCH (:KGEntity)-[r]->(n:KGEntity)
            WHERE toLower(type(r)) = 'affects_region'
              AND n.entity_type = 'Unknown'
            SET n.entity_type = 'Region'
            """,
        ),
        (
            "classify_part_child",
            """
            MATCH (n:KGEntity)-[r]->(:KGEntity)
            WHERE toLower(type(r)) = 'part_of'
              AND n.entity_type = 'Unknown'
            SET n.entity_type = 'Component'
            """,
        ),
        (
            "classify_part_parent",
            """
            MATCH (:KGEntity)-[r]->(n:KGEntity)
            WHERE toLower(type(r)) = 'part_of'
              AND n.entity_type = 'Unknown'
            SET n.entity_type = 'Component'
            """,
        ),
        (
            "classify_normal_state_subject",
            """
            MATCH (n:KGEntity)-[r]->(:KGEntity)
            WHERE toLower(type(r)) = 'has_normal_state'
              AND n.entity_type = 'Unknown'
            SET n.entity_type = 'Component'
            """,
        ),
        (
            "classify_variation_subject",
            """
            MATCH (n:KGEntity)-[r]->(:KGEntity)
            WHERE toLower(type(r)) = 'allows_variation'
              AND n.entity_type = 'Unknown'
            SET n.entity_type = 'Component'
            """,
        ),
        (
            "classify_defect_by_outgoing_role",
            """
            MATCH (n:KGEntity)-[r]->(:KGEntity)
            WHERE toLower(type(r)) IN [
                'affects_region',
                'has_visual_cue',
                'distinguished_from',
                'has_decision_rule'
            ]
              AND n.entity_type = 'Unknown'
            SET n.entity_type = 'Defect'
            """,
        ),
        (
            "classify_rule_target",
            """
            MATCH (rule:KGEntity)-[r]->(n:KGEntity)
            WHERE rule.entity_type = 'DecisionRule'
              AND toLower(type(r)) = 'applies_to'
              AND n.entity_type = 'Unknown'
            SET n.entity_type = 'Region'
            """,
        ),
    ]

    label_queries: list[tuple[str, str, dict[str, Any]]] = []
    for label in DOMAIN_LABELS:
        entity_type = "Unknown" if label == "UnknownEntity" else label
        label_queries.append(
            (
                f"apply_label_{label}",
                f"MATCH (n:KGEntity) WHERE n.entity_type = $entity_type SET n:{label}",
                {"entity_type": entity_type},
            )
        )

    preflight_queries: list[tuple[str, str, dict[str, Any]]] = [
        ("reset_entity_labels", reset_query, {}),
        *[(name, query, {}) for name, query in queries],
        *label_queries,
    ]
    _preflight_cypher(session, preflight_queries)

    session.run(reset_query).consume()
    for _, query in queries:
        session.run(query).consume()
    for _, query, parameters in label_queries:
        session.run(query, **parameters).consume()


def _remove_invalid_relationships(session) -> int:
    """Drop or report facts whose endpoint types violate the schema."""
    roles = [
        {
            "relation": relation,
            "source_types": list(constraint["source"]),
            "target_types": list(constraint["target"]),
        }
        for relation, constraint in sorted(RELATION_TYPE_CONSTRAINTS.items())
    ]
    query = """
        UNWIND $roles AS role
        MATCH (source:KGEntity)-[r]->(target:KGEntity)
        WHERE toLower(type(r)) = role.relation
          AND (
              NOT source.entity_type IN role.source_types
              OR NOT target.entity_type IN role.target_types
          )
        WITH DISTINCT r
        DELETE r
        RETURN count(r) AS count
    """
    if not DROP_INVALID_RELATIONSHIPS:
        record = session.run(
            """
            UNWIND $roles AS role
            MATCH (source:KGEntity)-[r]->(target:KGEntity)
            WHERE toLower(type(r)) = role.relation
              AND (
                  NOT source.entity_type IN role.source_types
                  OR NOT target.entity_type IN role.target_types
              )
            RETURN count(DISTINCT r) AS count
            """,
            roles=roles,
        ).single()
        return int(record["count"] if record else 0)

    _preflight_cypher(
        session, [("remove_invalid_relationships", query, {"roles": roles})]
    )
    record = session.run(query, roles=roles).single()
    return int(record["count"] if record else 0)


def _assign_product_scope(session) -> None:
    """Assign product scope from the mandatory storage namespace."""
    session.run(
        """
        MATCH (n:KGEntity)
        WHERE n.source_product_hint IS NOT NULL
        SET n.product_ids = [n.source_product_hint],
            n.product_scope = n.source_product_hint
        """
    ).consume()

    # Fallback for legacy or externally inserted nodes that lack a namespace.
    for _ in range(3):
        session.run(
            """
            MATCH (n:KGEntity)-[r]-(neighbor:KGEntity)
            WHERE n.product_scope IS NULL
              AND neighbor.product_scope IS NOT NULL
              AND toLower(type(r)) IN $allowed
            WITH n,
                 apoc.coll.sort(
                     apoc.coll.toSet(
                         apoc.coll.flatten(collect(neighbor.product_ids))
                     )
                 ) AS scopes
            WHERE size(scopes) > 0
            SET n.product_ids = scopes,
                n.product_scope = apoc.text.join(scopes, '|')
            """,
            allowed=sorted(ALLOWED_RELATIONS),
        ).consume()

    session.run(
        """
        MATCH (n:KGEntity)
        WHERE n.product_scope IS NULL
        SET n.product_ids = ['global'], n.product_scope = 'global'
        """
    ).consume()

    session.run(
        """
        MATCH (n:KGEntity)
        WITH n, n.product_scope + '::' + n.entity_type + '::' + n.normalized_name AS new_key
        SET n.exact_merge_version = CASE
                WHEN n.exact_key IS NULL OR n.exact_key <> new_key THEN NULL
                ELSE n.exact_merge_version
            END,
            n.alias_resolution_version = CASE
                WHEN n.exact_key IS NULL OR n.exact_key <> new_key THEN NULL
                ELSE n.alias_resolution_version
            END,
            n.exact_key = new_key
        """
    ).consume()


def _merge_exact_duplicates(session) -> int:
    """Incrementally merge duplicate exact keys and preserve all provenance."""
    result = session.run(
        """
        CALL apoc.periodic.iterate(
            "MATCH (seed:KGEntity)
             WHERE seed.exact_key IS NOT NULL
               AND coalesce(seed.exact_merge_version, '') <> $merge_version
             RETURN DISTINCT seed.exact_key AS exact_key",
            "MATCH (n:KGEntity {exact_key: exact_key})
             WITH exact_key, collect(n) AS nodes,
                  apoc.coll.toSet(
                      apoc.coll.flatten(
                          collect(
                              coalesce(n.aliases, []) +
                              CASE
                                  WHEN coalesce(n.raw_name, n.name) IS NULL THEN []
                                  ELSE [coalesce(n.raw_name, n.name)]
                              END
                          )
                      )
                  ) AS alias_names
             CALL {
                 WITH exact_key, nodes, alias_names
                 WITH exact_key, nodes, alias_names
                 WHERE size(nodes) = 1
                 WITH head(nodes) AS node, alias_names
                 SET node.aliases = [value IN alias_names WHERE value IS NOT NULL],
                     node.canonical_name = node.normalized_name,
                     node.canonical_id = node.exact_key,
                     node.canonical_group_id = node.exact_key,
                     node.canonicalization_method = coalesce(
                         node.canonicalization_method,
                         'exact_deterministic_v6'
                     ),
                     node.exact_merge_version = $merge_version
                 RETURN node, 0 AS merged
                 UNION
                 WITH exact_key, nodes, alias_names
                 WITH exact_key, nodes, alias_names
                 WHERE size(nodes) > 1
                 CALL apoc.refactor.mergeNodes(
                     nodes,
                     {
                         properties: {
                             name: 'discard',
                             id: 'discard',
                             embedding: 'discard',
                             normalized_name: 'discard',
                             exact_key: 'discard',
                             entity_type: 'discard',
                             product_scope: 'discard',
                             product_ids: 'discard',
                             aliases: 'discard',
                             canonical_id: 'discard',
                             canonical_group_id: 'discard',
                             `.*`: 'discard'
                         },
                         mergeRels: true,
                         produceSelfRel: false,
                         preserveExistingSelfRels: false
                     }
                 ) YIELD node
                 SET node.aliases = [value IN alias_names WHERE value IS NOT NULL],
                     node.canonical_name = node.normalized_name,
                     node.canonical_id = node.exact_key,
                     node.canonical_group_id = node.exact_key,
                     node.canonicalization_method = 'exact_deterministic_v6',
                     node.exact_merge_version = $merge_version
                 RETURN node, size(nodes) - 1 AS merged
             }
             RETURN merged",
            {
                batchSize: 100,
                parallel: false,
                retries: 1,
                params: {merge_version: $merge_version}
            }
        )
        YIELD total, failedOperations, errorMessages
        RETURN total AS count, failedOperations, errorMessages
        """,
        merge_version=EXACT_MERGE_VERSION,
    )
    record = result.single()
    if record and int(record["failedOperations"] or 0) > 0:
        print(f"[WARN] exact merge failures: {dict(record['errorMessages'] or {})}")

    session.run(
        """
        MATCH (n:KGEntity)-[r]->(n)
        WHERE toLower(type(r)) IN $allowed OR type(r) = 'ALIAS_OF'
        DELETE r
        """,
        allowed=sorted(ALLOWED_RELATIONS),
    ).consume()
    return int(record["count"] if record else 0)


def _create_canonical_constraint(session) -> None:
    try:
        session.run(
            "CREATE CONSTRAINT kg_entity_canonical_id IF NOT EXISTS "
            "FOR (n:KGEntity) REQUIRE n.canonical_id IS UNIQUE"
        ).consume()
    except Exception as error:
        print(f"[WARN] canonical_id uniqueness constraint skipped: {error}")


def _fetch_alias_sources(session, limit: int) -> list[dict[str, Any]]:
    rows = session.run(
        """
        MATCH (n:KGEntity)
        WHERE n.entity_type IN $entity_types
          AND n.embedding IS NOT NULL
          AND n.product_scope <> 'global'
          AND coalesce(n.is_collection, false) = false
          AND coalesce(n.alias_resolution_version, '') <> $resolver_version
          AND (n.alias_head1 IS NOT NULL OR n.alias_head2 IS NOT NULL OR n.alias_token_key IS NOT NULL)
        OPTIONAL MATCH (n)-[r]-(neighbor:KGEntity)
        WITH n,
             (collect(DISTINCT toLower(type(r)) + '|' +
                 coalesce(neighbor.entity_type, '') + '|' +
                 coalesce(neighbor.normalized_name, '')))[0..48] AS context
        RETURN elementId(n) AS element_id,
               n.canonical_id AS canonical_id,
               n.canonical_group_id AS canonical_group_id,
               n.normalized_name AS normalized_name,
               n.normalized_signature AS normalized_signature,
               n.is_collection AS is_collection,
               n.embedding AS embedding,
               n.entity_type AS entity_type,
               n.product_scope AS product_scope,
               n.alias_head1 AS alias_head1,
               n.alias_head2 AS alias_head2,
               n.alias_token_key AS alias_token_key,
               size(context) AS degree,
               context
        ORDER BY coalesce(n.canonical_id, n.exact_key), elementId(n)
        LIMIT $limit
        """,
        entity_types=list(AUTO_ALIAS_ENTITY_TYPES),
        resolver_version=ALIAS_RESOLVER_VERSION,
        limit=limit,
    )
    return [dict(row) for row in rows]


def _fetch_alias_candidates(
    session,
    sources: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    if not sources:
        return {}

    request_rows = [
        {
            "element_id": source["element_id"],
            "product_scope": source["product_scope"],
            "entity_type": source["entity_type"],
            "canonical_group_id": source["canonical_group_id"],
            "alias_head1": source.get("alias_head1"),
            "alias_head2": source.get("alias_head2"),
            "alias_token_key": source.get("alias_token_key"),
            "normalized_signature": source.get("normalized_signature"),
            "is_collection": bool(source.get("is_collection")),
        }
        for source in sources
    ]

    rows = session.run(
        """
        UNWIND $rows AS row
        CALL {
            WITH row
            MATCH (candidate:KGEntity)
            WHERE row.alias_head2 IS NOT NULL
              AND candidate.product_scope = row.product_scope
              AND candidate.entity_type = row.entity_type
              AND coalesce(candidate.is_collection, false) = false
              AND candidate.alias_head2 = row.alias_head2
              AND elementId(candidate) <> row.element_id
              AND candidate.canonical_group_id <> row.canonical_group_id
            RETURN candidate, 0 AS priority
            UNION ALL
            WITH row
            MATCH (candidate:KGEntity)
            WHERE row.alias_token_key IS NOT NULL
              AND candidate.product_scope = row.product_scope
              AND candidate.entity_type = row.entity_type
              AND coalesce(candidate.is_collection, false) = false
              AND candidate.alias_token_key = row.alias_token_key
              AND elementId(candidate) <> row.element_id
              AND candidate.canonical_group_id <> row.canonical_group_id
            RETURN candidate, 1 AS priority
            UNION ALL
            WITH row
            MATCH (candidate:KGEntity)
            WHERE row.alias_head1 IS NOT NULL
              AND candidate.product_scope = row.product_scope
              AND candidate.entity_type = row.entity_type
              AND coalesce(candidate.is_collection, false) = false
              AND candidate.alias_head1 = row.alias_head1
              AND elementId(candidate) <> row.element_id
              AND candidate.canonical_group_id <> row.canonical_group_id
            RETURN candidate, 2 AS priority
        }
        WITH row, candidate, min(priority) AS priority
        ORDER BY priority, coalesce(candidate.canonical_id, candidate.exact_key), elementId(candidate)
        WITH row, collect(candidate)[0..$max_candidates] AS candidates
        UNWIND candidates AS candidate
        OPTIONAL MATCH (candidate)-[r]-(neighbor:KGEntity)
        WITH row, candidate,
             (collect(DISTINCT toLower(type(r)) + '|' +
                 coalesce(neighbor.entity_type, '') + '|' +
                 coalesce(neighbor.normalized_name, '')))[0..48] AS context
        RETURN row.element_id AS source_id,
               collect({
                   element_id: elementId(candidate),
                   canonical_id: candidate.canonical_id,
                   canonical_group_id: candidate.canonical_group_id,
                   normalized_name: candidate.normalized_name,
                   normalized_signature: candidate.normalized_signature,
                   is_collection: candidate.is_collection,
                   embedding: candidate.embedding,
                   degree: size(context),
                   context: context,
                   entity_type: candidate.entity_type,
                   product_scope: candidate.product_scope,
                   alias_head1: candidate.alias_head1,
                   alias_head2: candidate.alias_head2,
                   alias_token_key: candidate.alias_token_key
               }) AS candidates
        """,
        rows=request_rows,
        max_candidates=AUTO_ALIAS_MAX_CANDIDATES,
    )
    return {str(row["source_id"]): list(row["candidates"] or []) for row in rows}


def _write_alias_pairs(session, pairs: list[dict[str, Any]]) -> int:
    """Write one temporary ALIAS_OF edge per alias node."""
    if not pairs:
        return 0

    result = session.run(
        """
        UNWIND $pairs AS pair
        MATCH (alias:KGEntity)
        MATCH (representative:KGEntity)
        WHERE elementId(alias) = pair.alias_id
          AND elementId(representative) = pair.representative_id
          AND alias <> representative
          AND alias.entity_type = representative.entity_type
          AND alias.product_scope = representative.product_scope
        OPTIONAL MATCH (alias)-[old:ALIAS_OF]->()
        WITH alias, representative, pair,
             collect(old) AS old_edges,
             max(coalesce(old.score, -1.0)) AS old_best_score
        WHERE size(old_edges) = 0 OR pair.score > old_best_score
        FOREACH (edge IN old_edges | DELETE edge)
        MERGE (alias)-[r:ALIAS_OF]->(representative)
        SET r.method = $resolver_version,
            r.score = pair.score,
            r.block = pair.block,
            r.updated_at = datetime(),
            alias.canonical_group_id = representative.canonical_group_id,
            alias.canonical_name = representative.canonical_name,
            alias.canonicalization_method = 'automatic_alias_candidate',
            representative.aliases = reduce(
                acc = coalesce(representative.aliases, []),
                value IN [alias.raw_name, alias.name, alias.normalized_name]
                | CASE WHEN value IS NULL OR value IN acc THEN acc ELSE acc + value END
            )
        RETURN count(r) AS count
        """,
        pairs=pairs,
        resolver_version=ALIAS_RESOLVER_VERSION,
    )
    record = result.single()
    return int(record["count"] if record else 0)


def _merge_alias_groups(session) -> int:
    """Move relationships to deterministic representatives and delete aliases."""
    if not AUTO_ALIAS_MERGE_ENABLED:
        return 0

    result = session.run(
        """
        CALL apoc.periodic.iterate(
            "MATCH (root:KGEntity)
             WHERE NOT (root)-[:ALIAS_OF]->()
               AND EXISTS { MATCH (:KGEntity)-[:ALIAS_OF*1..12]->(root) }
             RETURN elementId(root) AS root_id",
            "MATCH (root:KGEntity)
             WHERE elementId(root) = root_id
             MATCH (alias:KGEntity)-[:ALIAS_OF*1..12]->(root)
             WITH root, collect(DISTINCT alias) AS aliases
             WHERE size(aliases) > 0
             WITH root, aliases,
                  reduce(
                      accumulated = coalesce(root.aliases, []),
                      alias IN aliases |
                      reduce(
                          inner = accumulated,
                          value IN coalesce(alias.aliases, []) +
                              [alias.raw_name, alias.name, alias.normalized_name]
                          | CASE
                                WHEN value IS NULL OR value IN inner THEN inner
                                ELSE inner + value
                            END
                      )
                  ) AS merged_aliases
             CALL apoc.refactor.mergeNodes(
                 [root] + aliases,
                 {
                     properties: {
                         name: 'discard',
                         id: 'discard',
                         embedding: 'discard',
                         normalized_name: 'discard',
                         exact_key: 'discard',
                         canonical_id: 'discard',
                         canonical_group_id: 'discard',
                         canonical_name: 'discard',
                         entity_type: 'discard',
                         product_scope: 'discard',
                         product_ids: 'discard',
                         aliases: 'discard',
                         `.*`: 'discard'
                     },
                     mergeRels: true,
                     produceSelfRel: false,
                     preserveExistingSelfRels: false
                 }
             ) YIELD node
             SET node.aliases = merged_aliases,
                 node.canonical_name = node.normalized_name,
                 node.canonicalization_method = 'automatic_contextual_merge_v6',
                 node.alias_merge_version = $resolver_version,
                 node.alias_resolution_version = $resolver_version,
                 node.exact_merge_version = NULL,
                 node.alias_merged_at = datetime()",
            {
                batchSize: $batch_size,
                parallel: false,
                retries: 1,
                params: {resolver_version: $resolver_version}
            }
        )
        YIELD total, failedOperations, errorMessages
        RETURN total AS count, failedOperations, errorMessages
        """,
        batch_size=max(1, AUTO_ALIAS_MERGE_BATCH),
        resolver_version=ALIAS_RESOLVER_VERSION,
    )
    record = result.single()
    if record and int(record["failedOperations"] or 0) > 0:
        print(f"[WARN] alias merge failures: {dict(record['errorMessages'] or {})}")
    return int(record["count"] if record else 0)


def _promote_informative_physical_names(driver) -> int:
    """Select a deterministic informative physical name once per resolver version."""
    changed_count = 0
    cursor = ""

    while True:
        with driver.session(database=NEO4J_DATABASE) as session:
            rows = list(
                session.run(
                    """
                    MATCH (n:KGEntity)
                    WHERE n.entity_type IN $entity_types
                      AND coalesce(n.canonical_name_version, '') <> $version
                      AND elementId(n) > $cursor
                    RETURN elementId(n) AS element_id,
                           n.entity_type AS entity_type,
                           n.normalized_name AS normalized_name,
                           n.canonical_name AS canonical_name,
                           n.raw_name AS raw_name,
                           n.name AS stored_name,
                           coalesce(n.aliases, []) AS aliases
                    ORDER BY elementId(n)
                    LIMIT $limit
                    """,
                    cursor=cursor,
                    limit=NORMALIZE_BATCH_SIZE,
                    entity_types=list(AUTO_ALIAS_ENTITY_TYPES),
                    version=CANONICAL_NAME_VERSION,
                )
            )

        if not rows:
            break

        payload: list[dict[str, Any]] = []
        for row in rows:
            candidates: set[str] = set()
            values = [
                row["normalized_name"],
                row["canonical_name"],
                row["raw_name"],
                row["stored_name"],
                *(row["aliases"] or []),
            ]
            for value in values:
                if value is None:
                    continue
                _, entity_text = split_storage_name(value)
                normalized = normalize_entity_text(entity_text)
                if normalized:
                    candidates.add(normalized)

            current = normalize_entity_text(row["normalized_name"])
            entity_type = str(row["entity_type"] or "Unknown")
            preferred = (
                min(
                    candidates,
                    key=lambda candidate: _canonical_name_rank(candidate, entity_type),
                )
                if candidates
                else current
            )
            changed = bool(preferred and preferred != current)
            blocking_keys = build_blocking_keys(preferred or current)
            blocking_map = {key.split(":", 1)[0]: key for key in blocking_keys}
            payload.append(
                {
                    "element_id": row["element_id"],
                    "preferred_name": preferred or current,
                    "changed": changed,
                    "blocking_keys": blocking_keys,
                    "alias_head1": blocking_map.get("h1"),
                    "alias_head2": blocking_map.get("h2"),
                    "alias_head3": blocking_map.get("h3"),
                    "alias_token_key": blocking_map.get("tok"),
                }
            )
            changed_count += int(changed)

        if payload:
            with driver.session(database=NEO4J_DATABASE) as session:
                session.run(
                    """
                    UNWIND $rows AS row
                    MATCH (n:KGEntity)
                    WHERE elementId(n) = row.element_id
                    SET n.aliases = CASE
                            WHEN row.changed THEN reduce(
                                acc = coalesce(n.aliases, []),
                                value IN [n.normalized_name, n.canonical_name]
                                | CASE
                                      WHEN value IS NULL OR value IN acc THEN acc
                                      ELSE acc + value
                                  END
                            )
                            ELSE n.aliases
                        END,
                        n.normalized_name = row.preferred_name,
                        n.canonical_name = row.preferred_name,
                        n.exact_key = n.product_scope + '::' +
                                      n.entity_type + '::' + row.preferred_name,
                        n.blocking_keys = row.blocking_keys,
                        n.alias_head1 = row.alias_head1,
                        n.alias_head2 = row.alias_head2,
                        n.alias_head3 = row.alias_head3,
                        n.alias_token_key = row.alias_token_key,
                        n.canonical_name_version = $version,
                        n.exact_merge_version = CASE
                            WHEN row.changed THEN NULL ELSE n.exact_merge_version
                        END,
                        n.alias_resolution_version = CASE
                            WHEN row.changed THEN NULL ELSE n.alias_resolution_version
                        END,
                        n.canonical_name_updated_at = datetime()
                    """,
                    rows=payload,
                    version=CANONICAL_NAME_VERSION,
                ).consume()

        cursor = rows[-1]["element_id"]

    return changed_count


def _repair_affected_region_product_paths(session) -> int:
    """Connect orphan affected regions to the product implied by their defect.

    The bridge is a transparent fallback, not extracted source knowledge. It is
    marked as inferred and retains the source chunk IDs from both supporting
    relations so retrieval can distinguish it from document-authored facts.
    """
    query = """
        MATCH (product:Product)-[product_defect]->(defect:Defect)-[defect_region]->(region:Region)
        WHERE toLower(type(product_defect)) = 'has_possible_defect'
          AND toLower(type(defect_region)) = 'affects_region'
          AND NOT EXISTS {
              MATCH path = (region)-[*1..__MAX_HOPS__]->(product)
              WHERE all(edge IN relationships(path) WHERE toLower(type(edge)) = 'part_of')
          }
        WITH DISTINCT product, defect, region, product_defect, defect_region,
             apoc.coll.toSet(
                 CASE
                     WHEN product_defect.triplet_source_ids IS NOT NULL
                         THEN product_defect.triplet_source_ids
                     WHEN product_defect.triplet_source_id IS NOT NULL
                         THEN [product_defect.triplet_source_id]
                     ELSE []
                 END +
                 CASE
                     WHEN defect_region.triplet_source_ids IS NOT NULL
                         THEN defect_region.triplet_source_ids
                     WHEN defect_region.triplet_source_id IS NOT NULL
                         THEN [defect_region.triplet_source_id]
                     ELSE []
                 END
             ) AS supporting_source_ids
        MERGE (region)-[bridge:part_of]->(product)
        ON CREATE SET bridge.created_at = datetime()
        SET bridge.inferred = true,
            bridge.inference_rule = $repair_version,
            bridge.inference_support_defect = defect.canonical_name,
            bridge.triplet_source_ids = supporting_source_ids,
            bridge.triplet_source_id = CASE
                WHEN size(supporting_source_ids) > 0 THEN supporting_source_ids[0]
                ELSE bridge.triplet_source_id
            END,
            bridge.updated_at = datetime()
        RETURN count(DISTINCT bridge) AS count
    """.replace("__MAX_HOPS__", str(MAX_PART_OF_HOPS))
    _preflight_cypher(
        session,
        [
            (
                "repair_affected_region_product_paths",
                query,
                {"repair_version": STRUCTURE_REPAIR_VERSION},
            )
        ],
    )
    record = session.run(
        query,
        repair_version=STRUCTURE_REPAIR_VERSION,
    ).single()
    return int(record["count"] if record else 0)


def _repair_all_physical_product_paths(session) -> int:
    """Attach every semantic physical entity to its namespaced product graph.

    Work is executed with ``apoc.periodic.iterate`` so the repair remains bounded
    for very large graphs. The document-locked namespace is the only bridge
    criterion; no product/component vocabulary is used.
    """
    query = f"""
        CALL apoc.periodic.iterate(
            "MATCH (node:KGEntity)
             WHERE node.entity_type IN ['Component', 'Region']
               AND node.product_scope IS NOT NULL
               AND node.product_scope <> 'global'
             MATCH (product:Product)
             WHERE product.product_scope = node.product_scope
               AND node <> product
               AND NOT EXISTS {{
                   MATCH path = (node)-[*1..{MAX_PART_OF_HOPS}]->(product)
                   WHERE all(edge IN relationships(path)
                             WHERE toLower(type(edge)) = 'part_of')
               }}
             RETURN elementId(node) AS node_id,
                    elementId(product) AS product_id",
            "MATCH (node) WHERE elementId(node) = node_id
             MATCH (product) WHERE elementId(product) = product_id
             OPTIONAL MATCH (node)-[e]-(neighbor:KGEntity)
             WHERE e IS NULL OR toLower(type(e)) IN $allowed
             WITH node, product,
                  apoc.coll.toSet(
                      apoc.coll.flatten(
                          collect(
                              CASE
                                  WHEN e.triplet_source_ids IS NOT NULL
                                      THEN e.triplet_source_ids
                                  WHEN e.triplet_source_id IS NOT NULL
                                      THEN [e.triplet_source_id]
                                  ELSE []
                              END
                          )
                      )
                  ) AS source_ids
             MERGE (node)-[bridge:part_of]->(product)
             ON CREATE SET bridge.created_at = datetime()
             SET bridge.inferred = true,
                 bridge.inference_rule = $repair_version,
                 bridge.triplet_source_ids = source_ids,
                 bridge.triplet_source_id = CASE
                     WHEN size(source_ids) > 0 THEN source_ids[0]
                     ELSE bridge.triplet_source_id
                 END,
                 bridge.updated_at = datetime()",
            {{
                batchSize: {STRUCTURE_REPAIR_BATCH_SIZE},
                parallel: false,
                retries: 1,
                params: {{
                    allowed: $allowed,
                    repair_version: $repair_version
                }}
            }}
        )
        YIELD total, failedOperations, errorMessages
        RETURN total AS count, failedOperations, errorMessages
    """
    record = session.run(
        query,
        allowed=sorted(ALLOWED_RELATIONS),
        repair_version=STRUCTURE_REPAIR_VERSION,
    ).single()
    if record and int(record["failedOperations"] or 0) > 0:
        raise RuntimeError(
            "Physical product-path repair failed: "
            + json.dumps(dict(record["errorMessages"] or {}), ensure_ascii=False)
        )
    return int(record["count"] if record else 0)


def _deduplicate_business_relationships(session) -> int:
    """Remove duplicate semantic edges while retaining all source chunk IDs."""
    result = session.run(
        """
        MATCH (source:KGEntity)-[r]->(target:KGEntity)
        WHERE toLower(type(r)) IN $allowed
        WITH source, target, type(r) AS relation_type, collect(r) AS relationships
        WHERE size(relationships) > 1
        WITH relationships,
             head(relationships) AS keep,
             tail(relationships) AS duplicates,
             apoc.coll.toSet(
                 apoc.coll.flatten(
                     [rel IN relationships |
                         CASE
                             WHEN rel.triplet_source_ids IS NOT NULL
                                 THEN rel.triplet_source_ids
                             WHEN rel.triplet_source_id IS NOT NULL
                                 THEN [rel.triplet_source_id]
                             ELSE []
                         END
                     ]
                 )
             ) AS source_ids
        SET keep.triplet_source_ids = source_ids,
            keep.triplet_source_id = CASE
                WHEN keep.triplet_source_id IS NOT NULL THEN keep.triplet_source_id
                WHEN size(source_ids) > 0 THEN source_ids[0]
                ELSE NULL
            END
        FOREACH (duplicate IN duplicates | DELETE duplicate)
        RETURN sum(size(duplicates)) AS count
        """,
        allowed=sorted(ALLOWED_RELATIONS),
    )
    record = result.single()
    return int(record["count"] if record and record["count"] is not None else 0)


def _resolve_automatic_aliases(driver) -> tuple[int, int, int]:
    if not AUTO_ALIAS_ENABLED or not AUTO_ALIAS_ENTITY_TYPES:
        print("Automatic alias resolution disabled.")
        return 0, 0, 0

    total_pairs = 0
    processed_nodes = 0

    while (
        AUTO_ALIAS_MAX_NODES_PER_RUN <= 0
        or processed_nodes < AUTO_ALIAS_MAX_NODES_PER_RUN
    ):
        if AUTO_ALIAS_MAX_NODES_PER_RUN <= 0:
            limit = AUTO_ALIAS_NODE_BATCH
        else:
            limit = min(
                AUTO_ALIAS_NODE_BATCH,
                AUTO_ALIAS_MAX_NODES_PER_RUN - processed_nodes,
            )

        with driver.session(database=NEO4J_DATABASE) as session:
            sources = _fetch_alias_sources(session, limit)
        if not sources:
            break

        with driver.session(database=NEO4J_DATABASE) as session:
            candidates_by_source = _fetch_alias_candidates(session, sources)

        pairs_by_alias: dict[str, dict[str, Any]] = {}
        for source in sources:
            candidates = candidates_by_source.get(source["element_id"], [])
            for candidate in candidates:
                accepted, score = _alias_score(source, candidate)
                if not accepted:
                    continue

                representative, alias = sorted(
                    (source, candidate), key=_representative_rank
                )
                shared_keys = [
                    key_name
                    for key_name in ("alias_head2", "alias_token_key", "alias_head1")
                    if source.get(key_name)
                    and source.get(key_name) == candidate.get(key_name)
                ]
                proposed = {
                    "alias_id": alias["element_id"],
                    "representative_id": representative["element_id"],
                    "score": score,
                    "block": shared_keys[0] if shared_keys else "indexed_candidate",
                    "representative_rank": _representative_rank(representative),
                }
                current = pairs_by_alias.get(alias["element_id"])
                if current is None or proposed["score"] > current["score"]:
                    pairs_by_alias[alias["element_id"]] = proposed
                elif proposed["score"] == current["score"]:
                    if proposed["representative_rank"] < current["representative_rank"]:
                        pairs_by_alias[alias["element_id"]] = proposed

        payload = []
        for pair in pairs_by_alias.values():
            item = dict(pair)
            item.pop("representative_rank", None)
            payload.append(item)

        source_ids = [source["element_id"] for source in sources]
        with driver.session(database=NEO4J_DATABASE) as session:
            total_pairs += _write_alias_pairs(session, payload)
            session.run(
                """
                UNWIND $element_ids AS element_id
                MATCH (n:KGEntity)
                WHERE elementId(n) = element_id
                SET n.alias_resolution_version = $resolver_version,
                    n.alias_resolved_at = datetime()
                """,
                element_ids=source_ids,
                resolver_version=ALIAS_RESOLVER_VERSION,
            ).consume()

        processed_nodes += len(sources)

    with driver.session(database=NEO4J_DATABASE) as session:
        merged_groups = _merge_alias_groups(session)
        duplicate_edges_removed = _deduplicate_business_relationships(session)
        session.run("MATCH ()-[r:ALIAS_OF]->() DELETE r").consume()

    return total_pairs, merged_groups, duplicate_edges_removed


def _audit_graph(session) -> dict[str, Any]:
    summary: dict[str, Any] = {}

    record = session.run(
        """
        MATCH (n:KGEntity)
        RETURN count(n) AS entities,
               count(CASE WHEN n.normalized_name IS NULL THEN 1 END) AS missing_normalized,
               count(CASE WHEN n.product_scope = 'global' THEN 1 END) AS global_scope,
               count(CASE WHEN n.entity_type = 'Unknown' THEN 1 END) AS unknown_type
        """
    ).single()
    if record:
        summary.update(dict(record))

    record = session.run(
        "MATCH (:KGEntity)-[r:ALIAS_OF]->(:KGEntity) RETURN count(r) AS alias_edges"
    ).single()
    summary["alias_edges"] = int(record["alias_edges"] if record else 0)

    record = session.run(
        """
        MATCH (n:KGEntity)
        WITH n.product_scope AS scope, n.entity_type AS entity_type,
             n.normalized_name AS name, count(n) AS count
        WHERE count > 1
        RETURN coalesce(sum(count - 1), 0) AS duplicate_entities
        """
    ).single()
    summary["duplicate_entities"] = int(record["duplicate_entities"] if record else 0)

    record = session.run(
        """
        MATCH (source:KGEntity)-[r]->(target:KGEntity)
        WHERE toLower(type(r)) IN $allowed
        WITH source, target, type(r) AS relation_type, count(r) AS count
        WHERE count > 1
        RETURN coalesce(sum(count - 1), 0) AS duplicate_business_edges
        """,
        allowed=sorted(ALLOWED_RELATIONS),
    ).single()
    summary["duplicate_business_edges"] = int(
        record["duplicate_business_edges"] if record else 0
    )

    roles = [
        {
            "relation": relation,
            "source_types": list(constraint["source"]),
            "target_types": list(constraint["target"]),
        }
        for relation, constraint in sorted(RELATION_TYPE_CONSTRAINTS.items())
    ]
    record = session.run(
        """
        UNWIND $roles AS role
        MATCH (source:KGEntity)-[r]->(target:KGEntity)
        WHERE toLower(type(r)) = role.relation
          AND (
              NOT source.entity_type IN role.source_types
              OR NOT target.entity_type IN role.target_types
          )
        RETURN count(DISTINCT r) AS invalid_relation_roles
        """,
        roles=roles,
    ).single()
    summary["invalid_relation_roles"] = int(
        record["invalid_relation_roles"] if record else 0
    )

    record = session.run(
        f"""
        MATCH (:Defect)-[r]->(region:Region)
        WHERE toLower(type(r)) = 'affects_region'
          AND NOT EXISTS {{
              MATCH path = (region)-[*1..{MAX_PART_OF_HOPS}]->(:Product)
              WHERE all(edge IN relationships(path) WHERE toLower(type(edge)) = 'part_of')
          }}
        RETURN count(DISTINCT region) AS affected_regions_without_product_path
        """
    ).single()
    summary["affected_regions_without_product_path"] = int(
        record["affected_regions_without_product_path"] if record else 0
    )

    record = session.run(
        """
        MATCH (:Region)-[r:part_of]->(:Product)
        WHERE coalesce(r.inferred, false) = true
          AND r.inference_rule = $repair_version
        RETURN count(r) AS inferred_structure_bridges
        """,
        repair_version=STRUCTURE_REPAIR_VERSION,
    ).single()
    summary["inferred_structure_bridges"] = int(
        record["inferred_structure_bridges"] if record else 0
    )

    record = session.run(
        """
        MATCH (c:Chunk)
        RETURN count(c) AS chunks,
               count(CASE WHEN c.source_document_id IS NULL THEN 1 END) AS chunks_missing_source_document_id,
               count(CASE WHEN c.chunk_id IS NULL THEN 1 END) AS chunks_missing_chunk_id
        """
    ).single()
    if record:
        summary.update(dict(record))

    record = session.run(
        """
        MATCH (:KGEntity)-[r]->(:KGEntity)
        WHERE toLower(type(r)) IN $allowed
        RETURN count(r) AS business_edges,
               count(CASE
                   WHEN size(coalesce(r.triplet_source_ids,
                       CASE WHEN r.triplet_source_id IS NULL THEN [] ELSE [r.triplet_source_id] END)) = 0
                   THEN 1 END) AS business_edges_missing_chunk_source,
               count(CASE WHEN size(coalesce(r.source_document_ids, [])) = 0 THEN 1 END)
                   AS business_edges_missing_source_document
        """,
        allowed=sorted(ALLOWED_RELATIONS),
    ).single()
    if record:
        summary.update(dict(record))

    record = session.run(
        """
        MATCH (d:Defect)
        OPTIONAL MATCH (d)-[r]->(:DecisionRule)
        WHERE toLower(type(r)) = 'has_decision_rule'
        WITH count(DISTINCT d) AS defects,
             count(DISTINCT CASE WHEN r IS NOT NULL THEN d END) AS defects_with_rules
        OPTIONAL MATCH (v:AllowedVariation)
        RETURN defects, defects_with_rules, count(v) AS allowed_variations
        """
    ).single()
    if record:
        summary.update(dict(record))
    else:
        summary.update({"defects": 0, "defects_with_rules": 0, "allowed_variations": 0})

    record = session.run(
        """
        MATCH (rule:DecisionRule)
        WHERE NOT EXISTS {
            MATCH (:Defect)-[r]->(rule)
            WHERE toLower(type(r)) = 'has_decision_rule'
        }
        RETURN count(rule) AS orphan_decision_rules
        """
    ).single()
    summary["orphan_decision_rules"] = int(
        record["orphan_decision_rules"] if record else 0
    )

    record = session.run(
        """
        MATCH (variation:AllowedVariation)
        WHERE NOT EXISTS {
            MATCH (:KGEntity)-[r]->(variation)
            WHERE toLower(type(r)) = 'allows_variation'
        }
        RETURN count(variation) AS orphan_allowed_variations
        """
    ).single()
    summary["orphan_allowed_variations"] = int(
        record["orphan_allowed_variations"] if record else 0
    )

    record = session.run(
        """
        MATCH (chunk:Chunk)-[:MENTIONS]-(entity:KGEntity)
        WHERE chunk.source_document_id IS NOT NULL
        WITH chunk.source_document_id AS document_id,
             collect(DISTINCT entity.product_scope) AS scopes
        WHERE size(scopes) > 1
        RETURN count(*) AS documents_with_multiple_product_scopes
        """
    ).single()
    summary["documents_with_multiple_product_scopes"] = int(
        record["documents_with_multiple_product_scopes"] if record else 0
    )

    record = session.run(
        f"""
        MATCH (node:KGEntity)
        WHERE node.entity_type IN ['Component', 'Region']
          AND NOT EXISTS {{
              MATCH path = (node)-[*1..{MAX_PART_OF_HOPS}]->(:Product)
              WHERE all(edge IN relationships(path) WHERE toLower(type(edge)) = 'part_of')
          }}
        RETURN count(node) AS physical_entities_without_product_path
        """
    ).single()
    summary["physical_entities_without_product_path"] = int(
        record["physical_entities_without_product_path"] if record else 0
    )

    record = session.run(
        """
        MATCH (node:KGEntity)
        WHERE node.entity_type IN ['Component', 'Region']
          AND coalesce(node.is_collection, false) = true
        RETURN count(node) AS unresolved_physical_collections
        """
    ).single()
    summary["unresolved_physical_collections"] = int(
        record["unresolved_physical_collections"] if record else 0
    )

    type_rows = session.run(
        """
        MATCH (n:KGEntity)
        RETURN n.entity_type AS entity_type, count(n) AS count
        ORDER BY count DESC
        """
    )
    summary["types"] = {row["entity_type"]: row["count"] for row in type_rows}
    return summary


def _validate_graph_audit(summary: dict[str, Any]) -> None:
    if not STRICT_GRAPH_AUDIT:
        return

    strict_keys = (
        "alias_edges",
        "duplicate_entities",
        "duplicate_business_edges",
        "invalid_relation_roles",
        "affected_regions_without_product_path",
        "physical_entities_without_product_path",
        "documents_with_multiple_product_scopes",
        "chunks_missing_source_document_id",
        "chunks_missing_chunk_id",
        "business_edges_missing_chunk_source",
        "business_edges_missing_source_document",
        "orphan_decision_rules",
        "orphan_allowed_variations",
    )
    failures = {
        key: int(summary.get(key, 0) or 0)
        for key in strict_keys
        if int(summary.get(key, 0) or 0) > 0
    }
    if failures:
        raise RuntimeError(
            "Strict graph audit failed: " + json.dumps(failures, ensure_ascii=False)
        )


def normalize_and_resolve_graph() -> None:
    """Normalize, type-check, deduplicate, resolve aliases, and audit the graph."""
    try:
        with GraphDatabase.driver(NEO4J_URI, auth=AUTH) as driver:
            driver.verify_connectivity()

            with driver.session(database=NEO4J_DATABASE) as session:
                session.run(
                    "MATCH (n) WHERE NOT n:Chunk AND NOT n:KGMeta SET n:KGEntity"
                ).consume()
                _create_base_indexes(session)

            chunk_provenance_count = _normalize_chunk_provenance(driver)
            namespace_locked_count = _lock_entity_namespaces_to_documents(driver)
            normalized_count = _normalize_entity_properties(driver)

            with driver.session(database=NEO4J_DATABASE) as session:
                _classify_entities(session)
                cleanup_orphan_unknown_entities(session)
                _assign_product_scope(session)
                invalid_edges_removed = _remove_invalid_relationships(session)
                if invalid_edges_removed and DROP_INVALID_RELATIONSHIPS:
                    _classify_entities(session)
                    cleanup_orphan_unknown_entities(session)
                    _assign_product_scope(session)
                exact_groups = _merge_exact_duplicates(session)
                _create_canonical_constraint(session)

            alias_pairs, alias_merge_groups, duplicate_edges_removed = (
                _resolve_automatic_aliases(driver)
            )
            promoted_physical_names = _promote_informative_physical_names(driver)

            with driver.session(database=NEO4J_DATABASE) as session:
                _classify_entities(session)
                cleanup_orphan_unknown_entities(session)
                _assign_product_scope(session)
                post_alias_invalid_edges = _remove_invalid_relationships(session)
                if post_alias_invalid_edges and DROP_INVALID_RELATIONSHIPS:
                    _classify_entities(session)
                    cleanup_orphan_unknown_entities(session)
                    _assign_product_scope(session)

                post_alias_exact_groups = _merge_exact_duplicates(session)
                repaired_region_paths = _repair_affected_region_product_paths(session)
                repaired_physical_paths = _repair_all_physical_product_paths(session)
                _assign_product_scope(session)
                post_repair_duplicate_edges = _deduplicate_business_relationships(
                    session
                )
                relationship_provenance_count = _attach_relationship_provenance(session)
                _create_canonical_constraint(session)
                summary = _audit_graph(session)
                _validate_graph_audit(summary)

            print(
                "Graph normalization completed: "
                f"chunks_with_stable_provenance={chunk_provenance_count}, "
                f"document_locked_entities={namespace_locked_count}, "
                f"normalized_entities={normalized_count}, "
                f"invalid_edges_removed={invalid_edges_removed}, "
                f"exact_merge_batches={exact_groups}, "
                f"automatic_alias_candidates={alias_pairs}, "
                f"alias_groups_merged={alias_merge_groups}, "
                f"promoted_physical_names={promoted_physical_names}, "
                f"duplicate_edges_removed={duplicate_edges_removed}, "
                f"post_alias_invalid_edges={post_alias_invalid_edges}, "
                f"post_alias_exact_merge_batches={post_alias_exact_groups}, "
                f"repaired_region_paths={repaired_region_paths}, "
                f"repaired_physical_paths={repaired_physical_paths}, "
                f"post_repair_duplicate_edges={post_repair_duplicate_edges}, "
                f"relationships_with_provenance={relationship_provenance_count}"
            )
            print("Graph audit:", json.dumps(summary, ensure_ascii=False, indent=2))

    except Exception as error:
        raise RuntimeError(f"Graph normalization failed: {error}") from error


def auto_clean_neo4j_graph() -> None:
    normalize_and_resolve_graph()


graph_store = Neo4jPropertyGraphStore(
    username=NEO4J_USERNAME,
    password=NEO4J_PASSWORD,
    url=NEO4J_URI,
    database=NEO4J_DATABASE,
)

llm = OpenAILike(
    model=LLM_MODEL_NAME,
    api_base=ALI_URL,
    api_key=ALI_API_KEY,
    context_window=128000,
    is_chat_model=True,
    is_function_calling_model=False,
    temperature=0.1,
    max_tokens=8192,
    max_retries=_env_int("KG_LLM_MAX_RETRIES", 2),
    additional_kwargs={
        "reasoning_effort": "low",
        "extra_body": {"thinking": {"type": "enabled"}},
    },
    timeout=_env_float("KG_LLM_TIMEOUT", 600.0),
)

embed_model = HuggingFaceEmbedding(
    model_name=EMB_MODEL_PATH,
    device=EMBED_DEVICE,
    embed_batch_size=EMBED_BATCH_SIZE,
)
# This is a BaseEmbedding scheduling field, but this HuggingFaceEmbedding
# version forwards unknown constructor kwargs to SentenceTransformer.
embed_model.num_workers = EMBED_WORKERS

Settings.llm = llm
Settings.embed_model = embed_model

text_extractor = CheckpointingLLMPathExtractor(
    llm=llm,
    extract_prompt=PromptTemplate(INDUSTRIAL_KG_TEMPLATE),
    parse_fn=parse_json_triplets,
    num_workers=NUM_ALI_THREADS,
)


def build_or_load_index() -> PropertyGraphIndex:
    prepare_graph_schema()

    if not SOURCE_DIR.is_dir():
        raise FileNotFoundError(f"Knowledge source directory not found: {SOURCE_DIR}")

    documents = SimpleDirectoryReader(
        str(SOURCE_DIR),
        file_extractor={".md": MarkdownReader()},
        recursive=True,
    ).load_data()
    if not documents:
        raise RuntimeError(f"No readable source documents found under: {SOURCE_DIR}")

    for document in documents:
        _prepare_document_identity(document)

    node_parser = MarkdownNodeParser()
    nodes = node_parser.get_nodes_from_documents(documents)
    for node in nodes:
        _prepare_node_identity(node)

    all_chunk_ids = [str(node.id_) for node in nodes]
    completed_chunk_ids = _existing_imported_chunk_ids(all_chunk_ids)
    pending_nodes = [node for node in nodes if str(node.id_) not in completed_chunk_ids]
    failures: dict[str, str] = {}
    _write_import_checkpoint(
        all_chunk_ids=all_chunk_ids,
        completed_chunk_ids=completed_chunk_ids,
        failures=failures,
    )

    print(
        f"Prepared {len(documents)} documents and {len(nodes)} stable chunks; "
        f"resuming with {len(completed_chunk_ids)} completed and "
        f"{len(pending_nodes)} pending."
    )
    print(f"Import checkpoint: {IMPORT_CHECKPOINT_PATH}")

    index = PropertyGraphIndex.from_existing(
        property_graph_store=graph_store,
        llm=llm,
        embed_model=embed_model,
        kg_extractors=[text_extractor],
        show_progress=True,
    )

    for offset in range(0, len(pending_nodes), IMPORT_BATCH_SIZE):
        batch = pending_nodes[offset : offset + IMPORT_BATCH_SIZE]
        batch_ids = [str(node.id_) for node in batch]
        batch_number = offset // IMPORT_BATCH_SIZE + 1
        batch_count = math.ceil(len(pending_nodes) / IMPORT_BATCH_SIZE)

        for attempt in range(1, IMPORT_MAX_ATTEMPTS + 1):
            try:
                print(
                    f"Importing batch {batch_number}/{batch_count} "
                    f"({len(batch)} chunk(s), attempt "
                    f"{attempt}/{IMPORT_MAX_ATTEMPTS})..."
                )
                index.insert_nodes(batch)
                completed_chunk_ids.update(batch_ids)
                for chunk_id in batch_ids:
                    failures.pop(chunk_id, None)
                _write_import_checkpoint(
                    all_chunk_ids=all_chunk_ids,
                    completed_chunk_ids=completed_chunk_ids,
                    failures=failures,
                )
                break
            except Exception as error:
                error_summary = f"{type(error).__name__}: {error}"
                for chunk_id in batch_ids:
                    failures[chunk_id] = error_summary
                _write_import_checkpoint(
                    all_chunk_ids=all_chunk_ids,
                    completed_chunk_ids=completed_chunk_ids,
                    failures=failures,
                )
                if _is_cuda_out_of_memory(error):
                    raise RuntimeError(
                        "CUDA ran out of memory while generating embeddings. "
                        "Completed LLM responses are cached. Restart the process "
                        "to reset CUDA, then re-run to resume without repeating "
                        "those API calls. If necessary, lower "
                        f"KG_EMBED_BATCH_SIZE (current: {EMBED_BATCH_SIZE})."
                    ) from error
                if attempt < IMPORT_MAX_ATTEMPTS:
                    delay = IMPORT_RETRY_DELAY * (2 ** (attempt - 1))
                    print(
                        f"Batch {batch_number} failed ({error_summary}); "
                        f"retrying in {delay:.1f}s."
                    )
                    time.sleep(delay)
                else:
                    print(
                        f"Batch {batch_number} remains pending after "
                        f"{IMPORT_MAX_ATTEMPTS} attempt(s): {error_summary}"
                    )

    if failures:
        raise RuntimeError(
            f"Knowledge graph import is incomplete: {len(failures)} chunk(s) "
            f"remain pending. Re-run the script to resume. Details: "
            f"{IMPORT_CHECKPOINT_PATH}"
        )

    normalize_and_resolve_graph()
    return index


def _validate_source_cypher_guards() -> None:
    """Fail fast if a known SQL-style construct slips into Cypher strings."""
    source = Path(__file__).read_text(encoding="utf-8")
    forbidden_patterns = {
        r"\b[A-Za-z_][A-Za-z0-9_.]*\s+NOT\s+IN\s*\[": (
            "Cypher uses `NOT <expression> IN <list>`; SQL-style `value NOT IN` "
            "is invalid. Prefer explicit inequalities for compatibility."
        ),
        r"\*\s*\d*\s*\.\.\s*\$[A-Za-z_]": (
            "Neo4j relationship-length bounds must be compile-time integer literals; "
            "do not parameterize `[*min..max]`."
        ),
    }
    for pattern, explanation in forbidden_patterns.items():
        if re.search(pattern, source, flags=re.IGNORECASE):
            raise RuntimeError(f"Static Cypher guard failed: {explanation}")


def cleanup_orphan_unknown_entities(session) -> int:
    """Remove extracted noise nodes that have no semantic graph role."""
    result = session.run("""
        MATCH (n:KGEntity)
        WHERE coalesce(n.entity_type, 'Unknown') = 'Unknown'
          AND NOT (n)--(:KGEntity)
        WITH n LIMIT 50000
        DETACH DELETE n
        RETURN count(*) AS c
    """).single()
    return int(result["c"] if result else 0)


def main() -> None:
    _validate_source_cypher_guards()
    build_or_load_index()


if __name__ == "__main__":
    main()
