"""Scores a counts file of Part 2 with the official metrics.

    python evaluate.py --gt fruits_part2/train/counts.json --pred counts.json
    python evaluate.py --gt ... --pred ... --sequences 1 3       # only these sequences (e.g. a validation split)
    python evaluate.py --gt ... --pred ... --out metrics.json

The error of a sequence adds the differences between the predicted and the true
count of every species, and divides them by the true number of fruits of the tree:

    error = (|orange - orange*| + |apple - apple*| + |pear - pear*| + |lemon - lemon*|) / total*

    count_error       mean error of the sequences (main metric, lower is better, 0 is perfect)
    total_error       the same, with all the species merged into "fruit": |total - total*| / total*
    bias              mean of (total - total*) / total*: positive if you count too many, negative if too few
    species_accuracy  fraction of the sequences where the species with the highest count is the right one
    error_<species>   mean error of the sequences whose tree is of that species

This is the same script we use to score the test set.
"""

import argparse
import json
import sys
from pathlib import Path


class InvalidPredictions(ValueError):
    pass


def load_gt(path):
    """Ground truth: ({category_id: name}, {sequence_id: {category_id: count}})."""
    data = json.loads(Path(path).read_text())
    names = {c["id"]: c["name"] for c in sorted(data["categories"], key=lambda c: c["id"])}
    counts = {}
    for c in data["counts"]:
        counts.setdefault(c["sequence_id"], {})[c["category_id"]] = c["count"]
    return names, counts


def validate(preds, names, seq_ids, known_ids=None):
    """Checks the predictions. Returns ({sequence_id: {category_id: count}}, warnings).

    Species without a prediction count as 0. Raises InvalidPredictions if the file breaks the format.
    known_ids: the ids that may appear in the file (default: seq_ids, the ones to score).
    """
    if not isinstance(preds, list):
        raise InvalidPredictions("the file must contain a JSON list of counts")
    known = set(known_ids if known_ids is not None else seq_ids)
    counts = {s: {} for s in known}
    for k, p in enumerate(preds):
        where = f"element {k}"
        if not isinstance(p, dict):
            raise InvalidPredictions(f"{where}: must be a JSON object")
        for key in ("sequence_id", "category_id", "count"):
            if key not in p:
                raise InvalidPredictions(f"{where}: missing '{key}'")
            if not isinstance(p[key], int) or isinstance(p[key], bool):
                raise InvalidPredictions(f"{where}: {key} must be an integer, not {p[key]!r}")
        s, c, n = p["sequence_id"], p["category_id"], p["count"]
        if s not in known:
            raise InvalidPredictions(f"{where}: unknown sequence_id {s}")
        if c not in names:
            raise InvalidPredictions(f"{where}: unknown category_id {c}")
        if n < 0:
            raise InvalidPredictions(f"{where}: count must be 0 or more")
        if c in counts[s]:
            raise InvalidPredictions(f"{where}: repeated count of category {c} in sequence {s}")
        counts[s][c] = n
    warnings = []
    for s in seq_ids:
        missing = [names[c] for c in names if c not in counts[s]]
        if missing:
            warnings.append(f"sequence {s}: no count of {', '.join(missing)}, taken as 0")
    return {s: {c: counts[s].get(c, 0) for c in names} for s in seq_ids}, warnings


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def evaluate(names, gt, preds):
    """All the metrics, as a dict. preds: the output of validate, for the sequences to score."""
    errors, totals, bias, right = {}, {}, {}, {}
    species = {}
    for s, pred in preds.items():
        true = gt[s]
        n = sum(true.values())
        species[s] = max(true, key=true.get)
        errors[s] = sum(abs(pred[c] - true[c]) for c in names) / n
        bias[s] = (sum(pred.values()) - n) / n
        totals[s] = abs(bias[s])
        best = max(pred.values())
        right[s] = best > 0 and [c for c in names if pred[c] == best] == [species[s]]
    m = {"count_error": mean(errors.values()), "total_error": mean(totals.values()), "bias": mean(bias.values()),
         "species_accuracy": mean(right.values())}
    for c, name in names.items():
        m[f"error_{name}"] = mean(errors[s] for s in preds if species[s] == c)
    m["sequences"] = len(preds)
    return m


def format_table(names, gt, preds):
    """Predicted / true count of every species, and the error, one row per sequence."""
    rows = [["sequence"] + list(names.values()) + ["error"]]
    for s, pred in preds.items():
        err = sum(abs(pred[c] - gt[s][c]) for c in names) / sum(gt[s].values())
        rows.append([str(s)] + [f"{pred[c]} / {gt[s][c]}" for c in names] + [f"{err:.4f}"])
    widths = [max(len(r[k]) for r in rows) for k in range(len(rows[0]))]
    return "\n".join("  " + "  ".join(v.rjust(w) for v, w in zip(r, widths)) for r in rows)


def format_metrics(m, indent=2):
    rows = [(k, f"{v:.4f}" if isinstance(v, float) else str(v)) for k, v in m.items()]
    w = max(len(k) for k, _ in rows)
    return "\n".join(f"{' ' * indent}{k:<{w}}  {v}" for k, v in rows)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--gt", type=Path, required=True, help="true counts (counts.json of the train set)")
    p.add_argument("--pred", type=Path, required=True, help="your counts file")
    p.add_argument("--sequences", type=int, nargs="+", help="score only these sequence ids")
    p.add_argument("--out", type=Path, help="write the metrics to this JSON file")
    args = p.parse_args()

    names, gt = load_gt(args.gt)
    seq_ids = sorted(set(args.sequences)) if args.sequences else sorted(gt)
    unknown = set(seq_ids) - set(gt)
    if unknown:
        sys.exit(f"error: unknown sequence ids {sorted(unknown)}")
    try:
        preds, warnings = validate(json.loads(args.pred.read_text()), names, seq_ids, known_ids=gt)
    except (InvalidPredictions, json.JSONDecodeError) as e:
        sys.exit(f"error: invalid counts file: {e}")
    for w in warnings:
        print("warning:", w)
    print("Predicted / true counts:")
    print(format_table(names, gt, preds))
    print()
    m = evaluate(names, gt, preds)
    print(format_metrics(m))
    if args.out:
        args.out.write_text(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
