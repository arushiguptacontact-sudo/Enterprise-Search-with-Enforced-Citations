"""Reword a question for search with one small-model call.

Questions are often phrased nothing like the document that answers them, so searching only the
original wording misses it. The model returns:
- keywords: terms such a document would probably use (good for BM25)
- rephrased: the same question in workplace vocabulary
- passage: a short imagined extract of the answering document, embedded like a document

These are only used to search. They are never shown to the answer model, so an invented detail
in one can't end up in an answer. Any failure returns None, and search uses the original only.
"""

from __future__ import annotations

import hashlib
import json

from es.config import get_settings
from es.providers import chat_client

SYSTEM = """You help an internal company search engine find the document that answers a \
question. The company, Redwood Inference, serves AI models through an API. Its documents are \
Slack threads, emails, tickets, pull requests, wiki pages, CRM records and meeting notes.

The question may describe things indirectly. Work out what the document itself would say.
- keywords: 6 to 14 search terms the document probably contains: technical terms, synonyms of \
the question's words, likely product, metric or field names. No filler words.
- rephrased: the question again, in the words an engineer or salesperson there would use.
- passage: 2 or 3 sentences written as if copied from the document that answers it.
Keep every name, date, region and number the question gives. Don't answer the question."""

FIELDS = ("keywords", "rephrased", "passage")
SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "rewording",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {f: {"type": "string"} for f in FIELDS},
            "required": list(FIELDS),
        },
    },
}


def rewrite(question: str, model: str = "anthropic/claude-haiku-5.5") -> dict[str, str] | None:
    folder = get_settings().cache_dir / "rewrites"
    folder.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps([model, SYSTEM, question]).encode()).hexdigest()[:32]
    path = folder / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    try:
        r = chat_client().chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Question: {question}"},
            ],
            response_format=SCHEMA,
            max_tokens=600,
            temperature=0,
        )
        out = json.loads(r.choices[0].message.content or "{}")
        out = {f: str(out[f]).strip() for f in FIELDS}
    except Exception:  # noqa: BLE001 - rewording is optional; never fail the search
        return None
    tmp = path.with_suffix(f".{id(out)}.tmp")
    tmp.write_text(json.dumps(out))
    tmp.replace(path)
    return out
