"""Access-leak eval on the real index: `python -m evals.acl_eval`.

Issues temporary API keys for realistic users, sends every dev question to /search through the
real FastAPI app (auth -> groups -> Qdrant ACL filter), and checks each returned chunk:
its stored acl_groups must share at least one group with the user, or be "everyone".
No LLM calls; free. Keys live in a temp file and are discarded.

Also reports how much each user's view shrinks vs admin, to show the filter is doing work
rather than passing trivially.
"""

from __future__ import annotations

import json
import tempfile
import uuid
from pathlib import Path

from fastapi.testclient import TestClient

from es.api.auth import KeyStore, add_key, load_keys
from es.api.main import create_app
from es.api.ratelimit import RateLimiter
from es.config import get_settings
from es.qdrant import get_client
from evals.dataset import load_split

PERSONAS = {
    "sre_engineer": [
        "slack:eng-sre",
        "slack:incidents",
        "slack:eng-oncall",
        "slack:eng-platform",
        "github:redwood",
        "linear:engineering",
        "jira:internal-support",
        "drive:engineering",
        "user:karthik_iyer",
    ],
    "sales_rep": [
        "dept:sales",
        "slack:sales",
        "fireflies:sales-calls",
        "drive:go-to-market",
        "user:ben_carter",
    ],
    "new_hire": [],  # company-wide documents only
}


def main() -> None:
    s = get_settings()
    qs = load_split("dev")
    with tempfile.TemporaryDirectory() as d:
        kf = Path(d) / "keys.json"
        # Admin first, so each user's results can be compared with what admin sees.
        keys = {"admin": add_key("admin", ["*"], 10_000, path=kf)}
        keys.update({n: add_key(n, g, 10_000, path=kf) for n, g in PERSONAS.items()})
        client = TestClient(create_app(keys=KeyStore(load_keys(kf)), limiter=RateLimiter()))

        qd = get_client()
        acl_cache: dict[str, list[str]] = {}

        def acls(chunk_ids: list[str]) -> dict[str, list[str]]:
            """Read ACLs back from Qdrant itself, independent of what the API returned.
            Point ids are uuid5(chunk_id), so this is one batched lookup by id (chunk_id has no
            payload index; a filtered scroll per chunk would scan every payload)."""
            todo = [c for c in chunk_ids if c not in acl_cache]
            if todo:
                ids = {str(uuid.uuid5(uuid.NAMESPACE_URL, c)): c for c in todo}
                for pt in qd.retrieve(s.collection, ids=list(ids), with_payload=["acl_groups"]):
                    acl_cache[ids[str(pt.id)]] = pt.payload["acl_groups"]
                for c in todo:
                    acl_cache.setdefault(c, ["<missing>"])
            return {c: acl_cache[c] for c in chunk_ids}

        report = {}
        admin_hits: dict[str, list[str]] = {}  # question id -> admin's chunk ids
        for name, key in keys.items():
            allowed = set(PERSONAS.get(name, [])) | {"everyone"}
            checked = leaks = empty = 0
            examples = []
            for q in qs:
                r = client.post(
                    "/search",
                    json={"query": q.question, "limit": 50},
                    headers={"Authorization": f"Bearer {key}"},
                )
                assert r.status_code == 200, (name, r.status_code, r.text[:200])
                hits = r.json()["results"]
                empty += not hits
                if name == "admin":
                    checked += len(hits)
                    admin_hits[q.question_id] = [h["chunk_id"] for h in hits]
                    continue
                found = acls([h["chunk_id"] for h in hits])
                for h in hits:
                    checked += 1
                    acl = found[h["chunk_id"]]
                    if not set(acl) & allowed:
                        leaks += 1
                        if len(examples) < 3:
                            examples.append(
                                {"q": q.question_id, "chunk": h["chunk_id"], "acl": acl}
                            )
            # How much of admin's view is off-limits to this user? If that's large and leaks are
            # 0, the filter is removing real documents, not passing trivially.
            off_limits = 0
            if name != "admin":
                for cids in admin_hits.values():
                    off_limits += sum(not set(a) & allowed for a in acls(cids).values())
            report[name] = {
                "groups": PERSONAS.get(name, ["*"]),
                "admin_results_off_limits": off_limits,
                "results_checked": checked,
                "leaks": leaks,
                "queries_with_no_results": empty,
                "leak_examples": examples,
            }
            print(
                f"{name:13} checked {checked:5d} results  leaks {leaks}  "
                f"queries with no results {empty}/{len(qs)}",
                flush=True,
            )

    admin = report["admin"]["results_checked"]
    for name in PERSONAS:
        off = report[name]["admin_results_off_limits"]
        print(
            f"  {name:13} {off} of admin's {admin} results ({off / admin:.0%}) are off-limits "
            f"to this user; {report[name]['leaks']} restricted results reached them"
        )
    total = sum(report[n]["leaks"] for n in PERSONAS)
    print("\nPASS: no restricted document returned" if total == 0 else f"\nFAIL: {total} leaks")
    (s.results_dir / "acl_eval.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
