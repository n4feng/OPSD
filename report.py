import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from typing import TextIO


EVALUATION_METRICS = ("pass_at_n_pct", "average_at_n_pct", "majority_vote_at_n_pct", "format_rate")
EVALUATION_SETTINGS = (
    "dataset", "val_n", "enable_thinking", "base_model", "temperature", "top_p", "top_k",
    "min_p", "presence_penalty", "max_new_tokens", "num_samples",
)
TRAJECTORY_PERPLEXITY = "mean_trajectory_perplexity"


def is_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def write_plot(series: dict, path: Path, *, step_label: str = "Step") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    columns = min(2, len(series))
    rows = math.ceil(len(series) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(6 * columns, 3 * rows), squeeze=False)
    for axis, (metric, groups) in zip(axes.flat, sorted(series.items())):
        for label, points in groups.items():
            steps, values = zip(*sorted(points.items()))
            axis.plot(steps, values, label=label, marker="." if len(steps) < 30 else None)
        axis.set_title(metric)
        axis.set_xlabel(step_label)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        if any(label for label in groups):
            axis.legend()
    for axis in axes.flat[len(series):]:
        axis.set_visible(False)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def _write_trajectory_plot(points: dict, database: Path) -> Path | None:
    if not points:
        return None
    prefix = "" if database.name == "metrics.sqlite3" else f"{database.stem}."
    path = database.with_name(f"{prefix}trajectory_perplexity.png")
    write_plot({"Mean trajectory perplexity": {"": points}}, path, step_label="Optimizer step")
    return path


def plot_run_trajectory_perplexity(database: Path) -> Path | None:
    """Write the per-update trajectory perplexity plot when training finishes."""
    uri = f"{database.resolve().as_uri()}?mode=ro"
    points = {}
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        rows = connection.execute("SELECT step, payload_json FROM events WHERE kind = 'trajectory_perplexity' ORDER BY id")
        for step, payload in rows:
            value = json.loads(payload).get(TRAJECTORY_PERPLEXITY)
            if step is not None and is_number(value):
                points[step] = value
    return _write_trajectory_plot(points, database)


def stream_report(connection: sqlite3.Connection, file: TextIO) -> tuple[Counter, dict, dict]:
    row = connection.execute("SELECT * FROM run").fetchone()
    if row is None:
        raise ValueError("No run metadata in the database")
    run = dict(row)
    run["config"] = json.loads(run.pop("config_json"))
    status = "finished" if run["finished_at"] else "incomplete"
    print(f"{run['name']} ({run['kind']}, {status})", flush=True)

    file.write('{\n  "run": ')
    json.dump(run, file, ensure_ascii=False, allow_nan=False)
    file.write(',\n  "events": [')

    counts = Counter()
    latest_metrics = {}
    evaluation_groups = {}
    series = defaultdict(lambda: defaultdict(dict))
    separator = "\n"
    for row in connection.execute("SELECT id, kind, step, payload_json FROM events ORDER BY id"):
        event = dict(row)
        kind = event["kind"]
        step = event["step"]
        payload = json.loads(event.pop("payload_json"))
        event["payload"] = payload
        file.write(separator + "    ")
        json.dump(event, file, ensure_ascii=False, allow_nan=False)
        separator = ",\n"
        counts[kind] += 1

        if kind == "metrics":
            for name, value in payload.items():
                if is_number(value):
                    latest_metrics[name] = (step, value)
                    if step is not None:
                        series[name][""][step] = value
        elif kind == "trajectory_perplexity":
            value = payload.get(TRAJECTORY_PERPLEXITY)
            if step is not None and is_number(value):
                latest_metrics[TRAJECTORY_PERPLEXITY] = (step, value)
                series[TRAJECTORY_PERPLEXITY][""][step] = value
        elif kind == "evaluation":
            settings = tuple(payload.get(name) for name in EVALUATION_SETTINGS)
            dataset, val_n, thinking = settings[:3]
            mode = "thinking" if thinking else "non-thinking"
            label = evaluation_groups.setdefault(
                settings, f"{dataset} N={val_n} {mode} (#{len(evaluation_groups) + 1})"
            )
            scores = {name: payload.get(name) for name in EVALUATION_METRICS}
            summary = ", ".join(f"{name}={value:.4g}" for name, value in scores.items() if is_number(value))
            print(f"Evaluation {label}, step {step}  {summary}")
            for name, value in scores.items():
                if is_number(value) and step is not None:
                    series[name][label][step] = value

    file.write("\n  ]\n}\n")
    return counts, latest_metrics, series


def write_report(database: Path) -> None:
    prefix = "" if database.name == "metrics.sqlite3" else f"{database.stem}."
    json_path = database.with_name(f"{prefix}report.json")
    uri = f"{database.resolve().as_uri()}?mode=ro"
    with TemporaryDirectory(prefix=".report-", dir=json_path.parent) as directory:
        staged_json = Path(directory) / json_path.name
        with closing(sqlite3.connect(uri, uri=True)) as connection, staged_json.open("w", encoding="utf-8") as file:
            connection.row_factory = sqlite3.Row
            connection.execute("BEGIN")
            counts, latest_metrics, series = stream_report(connection, file)
        staged_json.replace(json_path)

    if counts:
        print("Events  " + ", ".join(f"{kind}={count}" for kind, count in sorted(counts.items())))
    for name, (step, value) in sorted(latest_metrics.items()):
        print(f"{name}={value:.6g} (step {step})")
    print(f"JSON report saved to {json_path}")

    trajectory_points = series.pop(TRAJECTORY_PERPLEXITY, {}).get("", {})
    trajectory_plot = _write_trajectory_plot(trajectory_points, database)
    if trajectory_plot is not None:
        print(f"Plot saved to {trajectory_plot}")

    if series:
        plot_path = database.with_name(f"{prefix}metrics.png")
        write_plot(series, plot_path)
        print(f"Plot saved to {plot_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export an OPSD run as a console, JSON, and Matplotlib report.")
    parser.add_argument("run", type=Path, help="Run directory or path to its metrics.sqlite3 file")
    args = parser.parse_args()
    database = args.run / "metrics.sqlite3" if args.run.is_dir() else args.run
    if not database.is_file():
        parser.error(f"SQLite database does not exist at {database}")
    write_report(database)


if __name__ == "__main__":
    main()
