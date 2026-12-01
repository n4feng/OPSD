"""Local experiment records shared by training and evaluation."""

import json
import math
import sqlite3
from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timezone
from numbers import Integral, Real
from pathlib import Path


def _json_value(value):
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, bool):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value) if math.isfinite(value) else None
    return value


def _encode(payload):
    return json.dumps(_json_value(payload), ensure_ascii=False, allow_nan=False, default=str)


def _now():
    return datetime.now(timezone.utc).isoformat()


def _insert_event(connection, kind, step, payload):
    with connection:
        connection.execute(
            "INSERT INTO events (kind, step, payload_json) VALUES (?, ?, ?)",
            (kind, step, _encode(payload)),
        )


class RunStore:
    def __init__(self, output_dir, name, kind, config, *, resume_step=None, database_path=None):
        self.path = Path(database_path) if database_path is not None else Path(output_dir) / "metrics.sqlite3"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        exists = self.path.exists()
        if exists and resume_step is None:
            raise FileExistsError(f"Run database already exists at {self.path}. Use a fresh output directory.")
        self.connection = sqlite3.connect(self.path)
        try:
            with self.connection:
                self.connection.execute("BEGIN IMMEDIATE")
                if exists:
                    self.connection.execute("DELETE FROM events WHERE step > ?", (resume_step,))
                    self.connection.execute(
                        "UPDATE run SET config_json = ?, finished_at = NULL WHERE id = 1", (_encode(config),)
                    )
                else:
                    self.connection.execute(
                        """CREATE TABLE run (
                            id INTEGER PRIMARY KEY CHECK (id = 1),
                            name TEXT NOT NULL,
                            kind TEXT NOT NULL,
                            config_json TEXT NOT NULL,
                            started_at TEXT NOT NULL,
                            finished_at TEXT
                        )"""
                    )
                    self.connection.execute(
                        """CREATE TABLE events (
                            id INTEGER PRIMARY KEY,
                            kind TEXT NOT NULL,
                            step INTEGER,
                            payload_json TEXT NOT NULL
                        )"""
                    )
                    self.connection.execute(
                        "INSERT INTO run (id, name, kind, config_json, started_at) VALUES (1, ?, ?, ?, ?)",
                        (name, kind, _encode(config), _now()),
                    )
        except BaseException:
            self.close()
            raise

    def record(self, kind, step, payload):
        _insert_event(self.connection, kind, step, payload)

    def finish(self):
        with self.connection:
            self.connection.execute("UPDATE run SET finished_at = ? WHERE id = 1", (_now(),))

    def close(self):
        self.connection.close()


def record_evaluation(database_path, *, step, payload):
    path = Path(database_path).resolve()
    with closing(sqlite3.connect(path)) as connection:
        if step is None and path.name == "metrics.sqlite3" and payload["checkpoint_dir"] == str(path.parent):
            step = connection.execute(
                """SELECT MAX(step) FROM events
                   WHERE kind = 'metrics' AND EXISTS (SELECT 1 FROM run WHERE finished_at IS NOT NULL)"""
            ).fetchone()[0]
            payload["checkpoint_step"] = step
        _insert_event(connection, "evaluation", step, payload)


def track_trajectory_perplexity(trainer, token_logps, response_mask):
    """Accumulate one perplexity per nonempty response in the current optimizer step."""
    totals = getattr(trainer, "_trajectory_perplexity_totals", None)
    if totals is None:
        return

    mask = response_mask.bool()
    lengths = mask.sum(dim=-1)
    logp_sums = token_logps.detach().masked_fill(~mask, 0).sum(dim=-1, dtype=totals.dtype)
    perplexities = (-logp_sums / lengths.clamp_min(1)).exp()
    totals[0] += perplexities.masked_fill(lengths == 0, 0).sum()
    totals[1] += (lengths > 0).sum()


def run_training(
    trainer, *, name, kind, script_args, model_args, checkpoint=None, completion_rows=None, save_generations=None
):
    from transformers import TrainerCallback

    track_perplexity = kind in ("grpo", "opsd")

    class SQLiteCallback(TrainerCallback):
        last_completion_step = None

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not state.is_world_process_zero or not logs:
                return
            store.record("metrics", state.global_step, logs)
            if completion_rows is not None and self.last_completion_step != state.global_step:
                rows = completion_rows(state.global_step)
                if rows:
                    store.record("completions", state.global_step, {"samples": rows})
                    self.last_completion_step = state.global_step

        def on_step_end(self, args, state, control, **kwargs):
            if track_perplexity:
                totals = trainer._trajectory_perplexity_totals
                summed = trainer.accelerator.reduce(totals, reduction="sum")
                perplexity_sum, count = summed.tolist()
                totals.zero_()
                if store is not None:
                    store.record(
                        "trajectory_perplexity", state.global_step,
                        {"mean_trajectory_perplexity": perplexity_sum / count if count else None,
                         "num_trajectories": int(count)},
                    )
            if state.is_world_process_zero and save_generations is not None and state.global_step % 5 == 0:
                save_generations(store, state.global_step)

        def on_train_end(self, args, state, control, **kwargs):
            if state.is_world_process_zero and save_generations is not None:
                save_generations(store, state.global_step)

    store = None
    try:
        if trainer.is_world_process_zero():
            config = {
                "script": asdict(script_args),
                "model": asdict(model_args),
                "training": trainer.args.to_dict(),
                "world_size": trainer.args.world_size,
            }
            if checkpoint is not None:
                config["resume_from_checkpoint"] = str(checkpoint)
            resume_step = int(Path(checkpoint).name.rsplit("-", 1)[-1]) if checkpoint is not None else None
            store = RunStore(trainer.args.output_dir, name, kind, config, resume_step=resume_step)
            print(f"Experiment database: {store.path}", flush=True)
        if track_perplexity:
            import torch

            trainer._trajectory_perplexity_totals = torch.zeros(2, device=trainer.accelerator.device, dtype=torch.float64)
        if store is not None or track_perplexity:
            trainer.add_callback(SQLiteCallback())
        trainer.train(resume_from_checkpoint=checkpoint)
        trainer.save_model(trainer.args.output_dir)
        if store is not None:
            store.finish()
            if track_perplexity:
                from report import plot_run_trajectory_perplexity

                plot_path = plot_run_trajectory_perplexity(store.path)
                if plot_path is not None:
                    print(f"Plot saved to {plot_path}", flush=True)
    finally:
        if store is not None:
            store.close()
