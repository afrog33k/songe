#!/usr/bin/env python3
"""Investigate the 1 raw secret pattern match in `parts` and the 368 unextracted exchanges."""

from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from songe import parts, steps
from songe.reading.timeline import kind_of
from songe.redact import redact_secrets

PATTERNS = {
    "PEM": re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY"),
    "sk-": re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"),
    "gh_token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    "AWS_KEY": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "slack_xox": re.compile(r"\bxox[abposr]-[A-Za-z0-9\-]{10,}"),
    "hf_token": re.compile(r"\bhf_[A-Za-z0-9]{30,}"),
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-secret", action="store_true")
    parser.add_argument("--only-unextracted", action="store_true")
    parser.add_argument("--redact-part-id", type=int, default=None)
    parser.add_argument("--inspect-session", default=None)
    args = parser.parse_args()

    db_path = Path("/srv/horde-ssd/songe-t3114/songe-data/experience.sqlite3")
    if args.inspect_session:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30)
        conn.row_factory = sqlite3.Row
        eids = [
            int(r[0])
            for r in conn.execute(
                "SELECT exchange_id FROM imported_exchanges WHERE session_id = ? ORDER BY exchange_id ASC LIMIT 10",
                (args.inspect_session,),
            )
        ]
        ph = ",".join("?" for _ in eids)
        with parts.snapshot(conn):
            cache = {}
            rows = conn.execute(f"SELECT * FROM exchanges WHERE id IN ({ph}) ORDER BY id ASC", eids).fetchall()
            ex_list = [
                {c: v for c, v in dict(r).items() if c != "refs"}
                | {"request": parts.request(conn, r, cache), "response": json.loads(r["response"])}
                for r in rows
            ]
        for i, ex in enumerate(ex_list[:5]):
            msgs = ex["request"].get("messages") or []
            print(
                f"turn {i} eid={ex['id']} roles={[m.get('role') for m in msgs]} "
                f"kind={kind_of(ex['request'])} complete={ex['complete']} status={ex['status']}",
                flush=True,
            )
        ext = steps.extract(ex_list, public_model="qwen4-35b-a3b")
        print(f"extracted={len(ext)} / {len(ex_list)}", flush=True)
        conn.close()
        return 0
    if args.redact_part_id is not None:
        rw = sqlite3.connect(db_path, timeout=30)
        try:
            row = rw.execute("SELECT body FROM parts WHERE id = ?", (args.redact_part_id,)).fetchone()
            if row is None:
                print(f"part_id={args.redact_part_id} not found", flush=True)
                return 1
            new_body = redact_secrets(row[0])
            rw.execute("UPDATE parts SET body = ? WHERE id = ?", (new_body, args.redact_part_id))
            rw.commit()
            still = any(p.search(new_body) for p in PATTERNS.values())
            print(f"Redacted part_id={args.redact_part_id}; still_matches={still}", flush=True)
        finally:
            rw.close()
        return 0

    run_secret = not args.only_unextracted
    run_unextracted = not args.only_secret
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30)
    conn.row_factory = sqlite3.Row

    # 1. Find the 1 raw secret pattern match in parts (NEVER print the secret value!)
    if run_secret:
        print("=== 1. RAW SECRET MATCH AUDIT (NO SECRETS PRINTED) ===", flush=True)
        cols = [r[1] for r in conn.execute("PRAGMA table_info(parts)").fetchall()]
        print("parts columns:", cols, flush=True)
        key_col = cols[0]
        matches_found = 0
        like_sql = (
            f"SELECT {key_col}, body FROM parts WHERE "
            "body LIKE '%PRIVATE KEY%' OR body LIKE '%sk-%' OR body LIKE '%ghp_%' "
            "OR body LIKE '%gho_%' OR body LIKE '%ghu_%' OR body LIKE '%ghs_%' "
            "OR body LIKE '%ghr_%' OR body LIKE '%AKIA%' OR body LIKE '%ASIA%' "
            "OR body LIKE '%xox%' OR body LIKE '%hf_%'"
        )
        for row in conn.execute(like_sql):
            body = row["body"]
            if not isinstance(body, str):
                continue
            for pname, pat in PATTERNS.items():
                m = pat.search(body)
                if m:
                    matches_found += 1
                    token_len = len(m.group(0))
                    prefix_hint = m.group(0)[:4] + "..."  # only pattern prefix, never secret
                    redacted_check = pat.search(redact_secrets(body))
                    # Safe non-secret window around match with token masked out
                    start = max(0, m.start() - 60)
                    end = min(len(body), m.end() + 60)
                    masked_ctx = (
                        body[start : m.start()] + f"<MATCH:{pname}:len={token_len}>" + body[m.end() : end]
                    )
                    print(
                        json.dumps(
                            {
                                "part_key": row[key_col],
                                "pattern": pname,
                                "token_len": token_len,
                                "prefix_hint": prefix_hint,
                                "still_matches_after_songe_redact": bool(redacted_check),
                                "masked_context": redact_secrets(masked_ctx),
                            },
                            indent=2,
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )
        print(f"Total raw matches in parts: {matches_found}", flush=True)

    if not run_unextracted:
        conn.close()
        return 0

    # 2. Reproduce exact 70-session sample (seed=42, min=10, max=10, max_turns=80) and classify unextracted
    print("\n=== 2. UNEXTRACTED EXCHANGES BREAKDOWN (70-SESSION SAMPLE) ===", flush=True)
    session_eids: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for r in conn.execute(
        "SELECT source, host, session_id, exchange_id FROM imported_exchanges ORDER BY exchange_id ASC"
    ):
        session_eids[(r["source"], r["host"], r["session_id"])].append(int(r["exchange_id"]))

    by_source_keys: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for k in session_eids:
        by_source_keys[k[0]].append(k)

    rng = random.Random(42)
    reasons_by_source: dict[str, Counter] = defaultdict(Counter)
    total_by_source: Counter = Counter()

    for src in sorted(by_source_keys):
        keys = sorted(by_source_keys[src])
        picked = keys if len(keys) <= 10 else rng.sample(keys, 10)
        for k in picked:
            eids = session_eids[k][:80]
            placeholders = ",".join("?" for _ in eids)
            with parts.snapshot(conn):
                cache = {}
                rows = conn.execute(
                    f"SELECT * FROM exchanges WHERE id IN ({placeholders}) ORDER BY id ASC",
                    eids,
                ).fetchall()
                ex_list = [
                    {c: v for c, v in dict(r).items() if c != "refs"}
                    | {"request": parts.request(conn, r, cache), "response": json.loads(r["response"])}
                    for r in rows
                ]
            total_by_source[src] += len(ex_list)
            ext = steps.extract(ex_list, public_model="qwen4-35b-a3b")
            ext_eids = {st.source_id for st in ext}

            # Trace exact drop reason for every exchange not in ext_eids
            prefixes = {}
            seen_sids = set()
            for ex in ex_list:
                req, resp = ex["request"], ex["response"]
                msgs = req.get("messages") or []
                tools = req.get("tools") or []
                action = (resp.get("choices") or [{}])[0].get("message") if isinstance(resp, dict) else None
                if ex["id"] in ext_eids:
                    # Simulate prefix registration
                    root = None
                    for length in range(len(msgs), 0, -1):
                        pk = next((p for p in steps.prefix_keys(msgs[:length]) if p in prefixes), None)
                        if pk:
                            root = prefixes[pk]
                            break
                    if root is None:
                        root = steps.digest(msgs)
                    sid = steps.digest({"root": root, "messages": msgs, "action": action, "tools": tools})
                    seen_sids.add(sid)
                    prefixes[steps.digest(msgs + [action])] = root
                    continue

                if kind_of(req) == "client":
                    reasons_by_source[src]["client_request_filtered"] += 1
                elif not isinstance(action, dict) or action.get("role") != "assistant":
                    reasons_by_source[src]["invalid_action"] += 1
                else:
                    root = None
                    for length in range(len(msgs), 0, -1):
                        pk = next((p for p in steps.prefix_keys(msgs[:length]) if p in prefixes), None)
                        if pk:
                            root = prefixes[pk]
                            break
                    if root is None and any(m.get("role") == "assistant" for m in msgs):
                        reasons_by_source[src]["unlinked_prior_assistant_turn"] += 1
                    else:
                        if root is None:
                            root = steps.digest(msgs)
                        sid = steps.digest({"root": root, "messages": msgs, "action": action, "tools": tools})
                        if sid in seen_sids:
                            reasons_by_source[src]["duplicate_step_digest"] += 1
                        else:
                            reasons_by_source[src]["other"] += 1
        print(f"{src} (sampled={total_by_source[src]}): {dict(reasons_by_source[src])}", flush=True)

    conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
