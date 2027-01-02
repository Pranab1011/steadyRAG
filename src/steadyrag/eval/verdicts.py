"""Judge the phase 1 answers against the dataset's answers, without knowing the setup.

1. Code settles the exact matches: the short answer has the same words as the gold answer.
   Refusals need no reading either: on a question with its evidence they count as not correct.
2. Everything else goes on a sheet for a reader, one row per different short answer to a
   question, shuffled, with no setup named. Setups that gave the same short answer share
   one verdict.
3. Verdicts are kept in labels/ohr-bench/answer_verdicts.jsonl, one row per question and
   short answer: {"id", "short_answer", "verdict", "note"}, verdict one of
   - correct: the short and full answer together say what the gold answer says;
   - wrong: a different value, or only part of it;
   - key wrong: the gold answer is wrong and this one is right, checked on the page itself;
   - unclear: the question has more than one defensible answer.

Two scores come out. Strict counts only "correct", so it can be compared with other work on
this dataset. Checked also counts "key wrong", and no longer counts an answer that agrees
with a gold answer the page shows to be wrong. Only answers that differ from the gold answer
are checked on the page, so a wrong gold answer that every setup repeats stays unnoticed.

Usage: python -m steadyrag.eval.verdicts sheet|score [--split tune]
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from steadyrag.datasets import REPO_ROOT, dataset_dir
from steadyrag.datasets.ohrbench import NAME, load_jsonl
from steadyrag.eval.parsing import words

VERDICTS = REPO_ROOT / "labels" / NAME / "answer_verdicts.jsonl"


def key(question_id: str, short_answer: str) -> tuple[str, str]:
    return question_id, " ".join(short_answer.lower().split())


def exact(short_answer: str, gold: str) -> bool:
    signs = [text.count("-") + text.count("(") for text in (short_answer, gold)]
    return bool(words(gold)) and words(short_answer) == words(gold) and signs[0] == signs[1]


def load_replies(split: str) -> dict[str, dict[str, dict]]:
    """{setup: {question ID: reply}}; replies with removed evidence are left out."""
    out = {}
    for path in sorted((dataset_dir(NAME) / "answers").glob(f"{split}-*.jsonl")):
        setup = path.stem.removeprefix(f"{split}-")
        if not setup.endswith("no-evidence"):
            out[setup] = {r["id"]: r for r in load_jsonl(path) if "error" not in r}
    return out


def load_verdicts(path: Path = VERDICTS) -> dict[tuple[str, str], dict]:
    return {key(r["id"], r["short_answer"]): r for r in load_jsonl(path)} if path.exists() else {}


def to_read(replies: dict, questions: dict[str, dict], verdicts: dict, seed: int = 0) -> list[dict]:
    """Rows a reader still has to judge, in random order."""
    rows = {}
    for by_id in replies.values():
        for q, reply in by_id.items():
            k = key(q, reply["short_answer"])
            if not reply["refused"] and k not in verdicts and not exact(reply["short_answer"], questions[q]["answer"]):
                rows.setdefault(k, {"id": q, "short_answer": reply["short_answer"], "answer": reply["answer"]})
    return random.Random(seed).sample(sorted(rows.values(), key=lambda r: (r["id"], r["short_answer"])), len(rows))


def outcome(reply: dict | None, question: dict, verdicts: dict) -> str:
    if reply is None:
        return "error"
    if reply["refused"]:
        return "refused"
    if exact(reply["short_answer"], question["answer"]):
        return "correct"
    return verdicts[key(question["id"], reply["short_answer"])]["verdict"]


def checked(outcomes: dict[str, str], questions: list[dict], verdicts: dict) -> dict[str, bool]:
    """{question ID: right}, going by the page where the gold answer is wrong."""
    bad_keys = {q for (q, _), row in verdicts.items() if row["verdict"] == "key wrong"}
    return {
        q["id"]: outcomes[q["id"]] == "key wrong"
        or outcomes[q["id"]] == "correct" and q["id"] not in bad_keys
        for q in questions
    }


def score(replies: dict, questions: list[dict], verdicts: dict) -> dict[str, dict[str, str]]:
    return {setup: {q["id"]: outcome(by_id.get(q["id"]), q, verdicts) for q in questions} for setup, by_id in replies.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["sheet", "score"])
    parser.add_argument("--split", choices=["tune", "heldout"], default="tune")
    args = parser.parse_args()
    questions = [q for q in load_jsonl(dataset_dir(NAME) / "goldset" / "gold.jsonl") if q["split"] == args.split]
    by_id, replies, verdicts = {q["id"]: q for q in questions}, load_replies(args.split), load_verdicts()
    if args.action == "sheet":
        for n, row in enumerate(to_read(replies, by_id, verdicts)):
            q = by_id[row["id"]]
            print(json.dumps({"n": n, "q": q["question"], "gold": q["answer"], "got": row["short_answer"]}, ensure_ascii=False))
        return
    for setup, results in score(replies, questions, verdicts).items():
        groups = defaultdict(list)
        for q in questions:
            groups["all"].append(results[q["id"]])
            groups[q["type"]].append(results[q["id"]])
        counts = {o: groups["all"].count(o) for o in ("correct", "wrong", "key wrong", "unclear", "refused", "error")}
        right = checked(results, questions, verdicts)
        cited = [bool(set(r["cited_pages"]) & set(by_id[i]["pages"])) for i, r in replies[setup].items() if not r["refused"]]
        print(f"{setup:15} strict {counts['correct'] / len(questions):.3f}, checked {sum(right.values()) / len(questions):.3f} {counts}; right page cited {sum(cited) / len(cited):.3f}; "
              + ", ".join(f"{g} {v.count('correct')}/{len(v)}" for g, v in groups.items() if g != "all"))


if __name__ == "__main__":
    main()
