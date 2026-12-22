"""Choose a border reclamation rule before evaluating any external chart witnesses."""

import json
from pathlib import Path

from piece_natural import score
from piece_score import DEV, choice, report, summarize
from sources import digest

PLAN = Path(__file__).with_name("restore_protocol.json")
RESULT = Path("results/pieces-restore.json")


def choose(groups, settings):
    eligible = []
    for weak, strong in settings:
        rows = [g[f"restore{weak}-{strong}"] for g in groups]
        if all(
            r["quads"] * 10 >= 9 * g["raw"]["quads"]
            and r["good_joined"] * 10 >= 9 * r["good"]
            for r, g in zip(rows, groups, strict=True)
        ):
            key = [
                sum(r[metric] for r in rows)
                for metric in ("bad_separated", "bad_removed", "good_joined")
            ]
            eligible.append((*key, weak, strong))
    return list(max(eligible)[-2:]) if eligible else [8, 19], bool(eligible)


def main():
    settings = [(w, s) for w in (6, 8) for s in (12, 14, 16, 19)]
    records = {s: score(s, [choice()], settings) for s in ("v0", "new")}
    groups = [summarize(list(r.values())) for r in records.values()]
    rule, viable = choose(groups, settings)
    result = {
        "protocol_sha256": digest(PLAN),
        "dev_sha256": digest(DEV),
        "rule": rule,
        "viable": viable,
    }
    for subset, records_for_subset in records.items():
        result[subset] = report(records_for_subset, rule, "restore")
        print(subset, "selected", rule, "viable", viable)
        for name, r in result[subset]["methods"].items():
            print(
                name,
                "retained",
                r["retained_area"],
                r["retained_good"],
                "blocked",
                r["bad_removed"],
                "separated",
                r["bad_separated"],
                "shifted",
                r["shifted_removed"],
            )
    RESULT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
