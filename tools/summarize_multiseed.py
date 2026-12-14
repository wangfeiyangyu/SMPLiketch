import argparse
import glob
import json
import math
import os

import numpy as np


DEFAULT_METRICS = [
    "MPJPE CNN",
    "Reconstruction Error CNN",
    "Shape Error (CNN)",
]


def expand_patterns(patterns):
    paths = []
    for pattern in patterns or []:
        matches = sorted(glob.glob(pattern))
        paths.extend(matches if matches else [pattern])
    return paths


def load_json_metrics(paths):
    rows = []
    for path in paths:
        with open(path, "r") as f:
            row = json.load(f)
        row["_path"] = path
        rows.append(row)
    return rows


def summarize_json_metrics(paths, metric_names):
    rows = load_json_metrics(paths)
    if not rows:
        return []

    summary = []
    for metric_name in metric_names:
        values = [float(row[metric_name]) for row in rows if metric_name in row]
        if not values:
            continue
        values = np.asarray(values, dtype=np.float64)
        std = float(values.std(ddof=1)) if values.size > 1 else 0.0
        summary.append({
            "metric": metric_name,
            "n": int(values.size),
            "mean": float(values.mean()),
            "std": std,
        })
    return summary


def print_metric_summary(label, summary):
    print("\n=== {} multi-seed summary ===".format(label))
    if not summary:
        print("No metrics found.")
        return
    for row in summary:
        print("{metric}: {mean:.3f} ± {std:.3f} (n={n})".format(**row))

    latex_cells = []
    for row in summary:
        latex_cells.append("${:.2f} \\pm {:.2f}$".format(row["mean"], row["std"]))
    print("LaTeX cells: {}".format(" & ".join(latex_cells)))


def metric_index_key(metric_name):
    if metric_name == "shape_error_mm":
        return "shape_sample_index"
    return "pose_sample_index"


def load_per_sample_mean(paths, metric_name):
    index_key = metric_index_key(metric_name)
    sample_to_values = {}

    for path in paths:
        with np.load(path, allow_pickle=True) as data:
            if metric_name not in data:
                raise KeyError("{} not found in {}".format(metric_name, path))
            if index_key not in data:
                raise KeyError("{} not found in {}".format(index_key, path))
            indices = data[index_key].astype(np.int64)
            values = data[metric_name].astype(np.float64)
            if indices.shape[0] != values.shape[0]:
                raise ValueError("Index/value length mismatch in {}".format(path))
            for sample_index, value in zip(indices.tolist(), values.tolist()):
                sample_to_values.setdefault(int(sample_index), []).append(float(value))

    return {
        sample_index: float(np.mean(values))
        for sample_index, values in sample_to_values.items()
    }


def paired_permutation_pvalue(differences, num_permutations, seed):
    differences = np.asarray(differences, dtype=np.float64)
    differences = differences[np.isfinite(differences)]
    if differences.size == 0:
        return math.nan

    observed = abs(float(differences.mean()))
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(num_permutations):
        signs = rng.choice(np.array([-1.0, 1.0]), size=differences.size)
        permuted = abs(float((differences * signs).mean()))
        if permuted >= observed:
            count += 1
    return float((count + 1) / (num_permutations + 1))


def paired_significance(ours_paths, baseline_paths, metric_name, num_permutations, seed):
    ours = load_per_sample_mean(ours_paths, metric_name)
    baseline = load_per_sample_mean(baseline_paths, metric_name)
    common = sorted(set(ours).intersection(baseline))
    if not common:
        raise ValueError("No overlapping sample indices for paired comparison.")

    ours_values = np.asarray([ours[idx] for idx in common], dtype=np.float64)
    baseline_values = np.asarray([baseline[idx] for idx in common], dtype=np.float64)
    differences = baseline_values - ours_values
    p_value = paired_permutation_pvalue(differences, num_permutations, seed)
    return {
        "metric": metric_name,
        "num_samples": int(len(common)),
        "ours_mean": float(ours_values.mean()),
        "baseline_mean": float(baseline_values.mean()),
        "mean_improvement": float(differences.mean()),
        "p_value": p_value,
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Summarize multi-seed metrics and run paired significance tests."
    )
    parser.add_argument("--label", default="method", help="Label used in printed summaries")
    parser.add_argument("--metrics", nargs="*", default=[],
                        help="Metric JSON files or glob patterns from evaluate_sketch_body_net.py")
    parser.add_argument("--metric_names", nargs="*", default=DEFAULT_METRICS,
                        help="Metric names to summarize from JSON")
    parser.add_argument("--ours_npz", nargs="*", default=[],
                        help="Per-sample NPZ files or glob patterns for our method")
    parser.add_argument("--baseline_npz", nargs="*", default=[],
                        help="Per-sample NPZ files or glob patterns for the baseline")
    parser.add_argument("--paired_metric", default="mpjpe_mm",
                        choices=["mpjpe_mm", "pa_mpjpe_mm", "shape_error_mm"],
                        help="Per-sample metric used for paired significance testing")
    parser.add_argument("--num_permutations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--output_json", default=None,
                        help="Optional path to save the summary/significance results")
    return parser.parse_args()


def main():
    args = parse_args()
    metric_paths = expand_patterns(args.metrics)
    ours_npz = expand_patterns(args.ours_npz)
    baseline_npz = expand_patterns(args.baseline_npz)

    output = {}
    if metric_paths:
        summary = summarize_json_metrics(metric_paths, args.metric_names)
        print_metric_summary(args.label, summary)
        output["summary"] = summary

    if ours_npz and baseline_npz:
        stats = paired_significance(
            ours_npz,
            baseline_npz,
            args.paired_metric,
            args.num_permutations,
            args.seed,
        )
        print("\n=== paired significance: ours vs baseline ===")
        print("metric: {}".format(stats["metric"]))
        print("samples: {}".format(stats["num_samples"]))
        print("ours mean: {:.3f}".format(stats["ours_mean"]))
        print("baseline mean: {:.3f}".format(stats["baseline_mean"]))
        print("mean improvement (baseline - ours): {:.3f}".format(stats["mean_improvement"]))
        print("paired permutation p-value: {:.6f}".format(stats["p_value"]))
        output["paired_significance"] = stats

    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w") as f:
            json.dump(output, f, indent=4)
        print("\nSaved summary: {}".format(args.output_json))


if __name__ == "__main__":
    main()
