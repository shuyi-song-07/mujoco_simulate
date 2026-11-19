"""Standard ACT: task-bound single oblique Safe Stitch baseline and gesture auxiliary supervision.

config/training_baseline.json is the current entry. Dataset owns all curation
and sequence certificates; this trainer only fits normalization and K targets.
Historical three-view reproduction stays in the original project.
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict
from datetime import datetime
import copy
from training.protocol import VERSION as PROTOCOL, fixed_last, validate_training_data, record as protocol_record
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

from training.act.act_model import ACTConfig, ACTPolicy, compute_loss, IMPLEMENTATION
from training.act.data import file_sha256
from training.act.engine import move_batch, targets_masks, precision_context, run_loop

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_VERSION = "papera-act-official-checkpoint-v2"
EXPERIMENTS = ("baseline", "gesture")


def json_write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                          encoding="utf-8", newline="\n")


def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def resolve_path(path):
    p = Path(path)
    return p.resolve() if p.is_absolute() else (ROOT / p).resolve()


def seed_everything(seed):
    # cuDNN alone is insufficient: BF16 attention/other CUDA reductions can
    # diverge after restore despite identical samples and RNG. Configure this
    # before the first CUDA matmul and reject nondeterministic implementations.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    # Fixed seed and recorded numerical settings support comparison; different
    # GPU libraries/machines are not promised bitwise reproducible.
    torch.backends.cudnn.deterministic = True


class StatefulBatchSampler(Sampler):
    """Checkpoint consumed batches, not batches merely prefetched by workers."""
    def __init__(self, size, batch_size, seed, prefetch_safe=False):
        if size < 1 or batch_size < 1:
            raise ValueError("Positive sample and batch counts required")
        self.size, self.batch_size = int(size), int(batch_size)
        self.generator = torch.Generator().manual_seed(seed)
        self.order = torch.randperm(size, generator=self.generator)
        self.cursor, self.epoch = 0, 0
        self.prefetch_safe = prefetch_safe
        self._pending = deque()
        self._committed = self._issued_state()

    def __iter__(self):
        while True:
            if self.cursor == self.size:
                self.order = torch.randperm(self.size, generator=self.generator)
                self.cursor = 0; self.epoch += 1
            end = min(self.size, self.cursor + self.batch_size)
            batch = self.order[self.cursor:end].tolist()
            self.cursor = end
            if self.prefetch_safe:
                self._pending.append(self._issued_state())
            yield batch

    def _issued_state(self):
        return {"size": self.size, "batch_size": self.batch_size, "order": self.order,
                "cursor": self.cursor, "epoch": self.epoch, "generator": self.generator.get_state()}

    def mark_consumed(self):
        if self.prefetch_safe:
            if not self._pending:
                raise RuntimeError("No issued batch to commit")
            self._committed = self._pending.popleft()

    def state_dict(self):
        return self._committed if self.prefetch_safe else self._issued_state()

    def load_state_dict(self, state):
        if (state["size"], state["batch_size"]) != (self.size, self.batch_size):
            raise ValueError("Resume sample count/batch size changed")
        order = state["order"].cpu()
        if not torch.equal(torch.sort(order).values, torch.arange(self.size)):
            raise ValueError("Checkpoint sampler order is not a permutation")
        if not 0 <= state["cursor"] <= self.size:
            raise ValueError("Checkpoint sampler cursor invalid")
        self.order, self.cursor, self.epoch = order, state["cursor"], state["epoch"]
        self.generator.set_state(state["generator"].cpu())
        self._pending.clear()
        self._committed = self._issued_state()


def rng_state():
    state = np.random.get_state()
    return {"python": random.getstate(), "numpy": [state[0], state[1].tolist(), *state[2:]],
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n[0], np.asarray(n[1], np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([v.cpu() for v in state["cuda"]])


def lr_multiplier(step, config):
    continuation = config.get("lr_schedule")
    if continuation is not None:
        if continuation["kind"] == "constant_checkpoint_lr":
            # Continue from the exact LR stored in the source checkpoint.  The
            # 20k schedule has already reached its floor; do not jump back up
            # when the cumulative budget is extended.
            return 1.0
        raise ValueError(f"Unsupported learning-rate schedule: {continuation['kind']}")
    # The authors' ACT example uses a constant AdamW learning rate.  Cosine is
    # an explicit experiment setting, not an implicit change to the baseline.
    # Missing fields retain the callable's historical diagnostic convention;
    # they do not authorize resuming incompatible old model checkpoints.
    if config.get("lr_scheduler", "cosine") == "constant":
        return 1.0
    warmup = config["warmup_steps"]
    if warmup and step < warmup:
        return (step + 1) / warmup
    fraction = (step - warmup) / max(1, config["steps"] - warmup)
    floor = config["minimum_lr_fraction"]
    return floor + (1 - floor) * .5 * (1 + math.cos(math.pi * min(1., max(0., fraction))))


@torch.no_grad()
def validate(model, loader, normalizer, device, precision="bf16", max_batches=None):
    """Always use prior z=0; never choose a checkpoint by future-informed loss."""
    was_training = model.training
    model.eval()
    sums, counts = {}, {}
    xyz_sum = grip_sum = angle_sum = 0.; physical_count = 0
    valid_action_sum = 0.; valid_action_coordinates = 0
    horizons = {}
    action_dim = getattr(model.config, 'action_dim', 14)
    arm_count = action_dim // 7
    offsets = tuple(range(0, action_dim, 7))
    confusion = np.zeros((arm_count, 3, 3), dtype=np.int64)
    stage_correct = stage_count = 0
    try:
        for number, cpu_batch in enumerate(loader):
            if max_batches is not None and number >= max_batches:
                break
            b = move_batch(cpu_batch, device)
            with precision_context(device, precision):
                out = model(b["images"], b["state"])  # No future target enters the model.
                targets, masks = targets_masks(b)
                losses = compute_loss(out, targets, masks, variant=model.config.variant)
            for key in ("action", "gesture", "skeleton", "stage"):
                count = (out["action"].numel() if key == "action"
                         else float(losses[key + "_count"].detach().cpu()))
                value = float(losses[key].detach().cpu())
                if not math.isfinite(value):
                    raise FloatingPointError(f"Validation {key} is not finite")
                sums[key] = sums.get(key, 0.) + value * count
                counts[key] = counts.get(key, 0.) + count
            supported = (~b["is_pad"])[..., None].expand_as(out["action"])
            valid_action_sum += float((out["action"].float()[supported] - b["action"].float()[supported]).abs().sum())
            valid_action_coordinates += int(supported.sum())
            pred = normalizer.decode_action(out["action"].float().cpu().numpy())
            actual = normalizer.decode_action(b["action"].float().cpu().numpy())
            valid = (~b["is_pad"]).cpu().numpy()
            for h in (0, 4, 9, 29):
                if h >= pred.shape[1]:
                    continue
                row = horizons.setdefault(h, {"samples": 0, "xyz": 0., "grip": 0., "rpy": 0.})
                supported = valid[:, h]
                row["samples"] += int(supported.sum())
                for offset in offsets:
                    estimate, target = pred[supported, h], actual[supported, h]
                    row["xyz"] += float(np.linalg.norm(
                        estimate[:, offset:offset + 3] - target[:, offset:offset + 3], axis=-1).sum())
                    row["grip"] += float(np.abs(estimate[:, offset + 6] - target[:, offset + 6]).sum())
                    delta = estimate[:, offset + 3:offset + 6] - target[:, offset + 3:offset + 6]
                    row["rpy"] += float(np.abs((delta + np.pi) % (2 * np.pi) - np.pi).sum())
            for offset in offsets:
                xyz_sum += float(np.linalg.norm(pred[..., offset:offset+3] - actual[..., offset:offset+3], axis=-1)[valid].sum())
                grip_sum += float(np.abs(pred[..., offset+6] - actual[..., offset+6])[valid].sum())
                delta = pred[..., offset+3:offset+6] - actual[..., offset+3:offset+6]
                wrapped = (delta + np.pi) % (2 * np.pi) - np.pi
                angle_sum += float(np.abs(wrapped)[valid].sum())
            physical_count += int(valid.sum()) * arm_count
            predicted_class = out["gesture_logits"].argmax(-1).cpu().numpy()
            labels, mask = b["gesture"].cpu().numpy(), b["gesture_mask"].cpu().numpy()
            for side in range(arm_count):
                for true, estimated in zip(labels[mask[:, side], side], predicted_class[mask[:, side], side]):
                    confusion[side, int(true), int(estimated)] += 1
            stage_correct += int((out["stage_logits"].argmax(-1) == b["stage"]).sum().cpu())
            stage_count += len(b["stage"])
        if valid_action_coordinates <= 0:
            raise ValueError("Validation has no valid action targets; cannot select a checkpoint")
        prior_valid_l1 = valid_action_sum / valid_action_coordinates
        result = {"prior_action_l1": prior_valid_l1,
            "prior_valid_action_l1": prior_valid_l1,
            "official_action_l1": sums.get("action", 0.) / counts["action"],
            "optimization_action_reduction": "masked_mean_over_batch_chunk_action_dimensions",
            "xyz_error_mm": xyz_sum / max(1, physical_count) * 1000,
            "gripper_error_mm": grip_sum / max(1, physical_count) * 1000,
            "rpy_mae_degrees": angle_sum / max(1, physical_count * 3) * 180 / np.pi,
            "valid_action_coordinates": valid_action_coordinates, "prior_only": True,
            "success_rate": None}
        for h, row in horizons.items():
            arms = row["samples"] * arm_count
            result.update({
                f"h{h}_valid_samples": row["samples"],
                f"h{h}_xyz_error_mm": row["xyz"] / arms * 1000 if arms else None,
                f"h{h}_gripper_error_mm": row["grip"] / arms * 1000 if arms else None,
                f"h{h}_rpy_mae_degrees": row["rpy"] / (arms * 3) * 180 / np.pi if arms else None,
            })
        if model.config.variant in ("gesture", "gesture_skeleton"):
            result["gesture_confusion"] = confusion.tolist()
            support = confusion.sum()
            result["gesture_accuracy"] = float(np.trace(confusion.sum(0)) / support) if support else None
            result["gesture_loss"] = sums["gesture"] / max(1., counts["gesture"])
            result["gesture_support"] = int(support)
        if model.config.variant == "gesture_skeleton":
            result["skeleton_huber"] = sums["skeleton"] / max(1., counts["skeleton"])
            result["skeleton_coordinate_count"] = counts["skeleton"]
        if model.config.variant == "robot_stage":
            result["stage_accuracy"] = stage_correct / max(1, stage_count)
        return result
    finally:
        model.train(was_training)


def atomic_checkpoint(path, payload):
    temporary = path.with_suffix(".writing")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def candidate_due(config, step):
    """Retention is optional I/O; old frozen configurations keep it disabled."""
    every = config.get("candidate_save_every", 0)
    return bool(every and (step % every == 0 or step == config["steps"]))


def retain_candidate(output, save, config, step, signature, validation=None):
    """Keep a complete checkpoint without changing best/last selection or math.

    Validation is attached only when it describes this exact update. Saving a
    candidate never schedules additional validation or borrows older metrics.
    The caller commits last.pt first, so exact resume cannot repeat this step.
    """
    if not candidate_due(config, step):
        return None
    if validation is not None and validation.get("step") != step:
        raise ValueError("Candidate validation must describe its saved step")
    directory = Path(output) / "checkpoints"
    name = f"step_{step:06d}.pt"
    if (directory / name).exists():
        raise ValueError(f"Candidate checkpoint already exists: {directory / name}")
    index_path = directory / "candidates.json"
    index = (json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists()
             else {"version": "papera-act-checkpoint-candidates-v1",
                   "run_signature": signature, "candidates": []})
    if (index.get("version") != "papera-act-checkpoint-candidates-v1"
            or index.get("run_signature") != signature):
        raise ValueError("Candidate index belongs to a different run")
    save(name)  # Same complete payload as best.pt/last.pt, including resume state.
    entry = {"checkpoint": name, "step": step, "saved_step": step,
             "validation_step": step if validation is not None else None,
             "validation_scope": validation.get("validation_scope") if validation is not None else None,
             "validation_source": "metrics.jsonl:validation" if validation is not None else None,
             "validation": copy.deepcopy(validation), "selection": "not_selected"}
    index["candidates"].append(entry)
    temporary = index_path.with_suffix(".writing")
    json_write(temporary, index)
    os.replace(temporary, index_path)
    return entry


def load_checkpoint(path, expected_signature):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("version") != CHECKPOINT_VERSION:
        raise ValueError("Not a compatible official-core ACT checkpoint; legacy local ACT/Task3 weights require a new run")
    if checkpoint.get("signature") != expected_signature:
        raise ValueError("Resume rejected: data/split/normalization/model/config/variant differs")
    return checkpoint


def checkpoint_elapsed(checkpoint, run_dir):
    """Committed elapsed time; older checkpoints fall back to logs at/before step.

    The fallback is approximate by at most the logging interval, not a reset to
    zero. Ignore log entries produced after the checkpoint being restored.
    """
    value = checkpoint.get("elapsed_s")
    if value is not None:
        if not math.isfinite(value) or value < 0:
            raise ValueError("Invalid checkpoint elapsed_s")
        return float(value)
    elapsed = 0.0
    metrics = Path(run_dir) / "metrics.jsonl"
    if metrics.is_file():
        for line in metrics.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            value = row.get("elapsed_s", 0.)
            if row.get("step", 0) <= checkpoint["step"] and math.isfinite(value):
                elapsed = max(elapsed, value)
    return elapsed


def load_extension_source(checkpoint_path, target_steps, *, allow_budget_extension=False):
    """Read a completed ACT last.pt for a same-variant, lineage-tracked run."""
    checkpoint_path = Path(checkpoint_path).resolve()
    if checkpoint_path.name != "last.pt" or checkpoint_path.parent.name != "checkpoints":
        raise ValueError("--continue-from must name a run's checkpoints/last.pt")
    source_run = checkpoint_path.parent.parent
    fixed_budget = False
    if (source_run / "config.json").is_file():
        frozen = json.loads((source_run / "config.json").read_text(encoding="utf-8"))
        fixed_budget = fixed_last(frozen)
        if fixed_budget and not allow_budget_extension:
            raise ValueError("Fixed-budget experiments require explicit --allow-budget-extension for a separate continuation experiment")
    required = (source_run / "run.json", source_run / "config.json", source_run / "completion.json",
                source_run / "pack_binding.json", source_run / "split.json", source_run / "stats.json")
    if not fixed_budget:
        required += (source_run / "checkpoints/best.pt",)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise ValueError(f"Cannot extend an incomplete or unfrozen source run; missing: {missing}")
    run_doc = json.loads((source_run / "run.json").read_text(encoding="utf-8"))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    if checkpoint.get("version") != CHECKPOINT_VERSION:
        raise ValueError("Legacy local ACT checkpoint cannot continue into the official-core network; start a new run")
    provenance = run_doc.get("provenance", {})
    signature = run_doc.get("signature")
    if not signature or canonical_hash(provenance) != signature:
        raise ValueError("Source run provenance signature is invalid")
    from training.act.source_compatibility import verify_training_sources
    verify_training_sources(provenance)
    frozen_config = provenance.get("config")
    if not isinstance(frozen_config, dict) or frozen_config.get("steps") is None:
        raise ValueError("Source run has no frozen training configuration")
    if provenance.get("variant") not in EXPERIMENTS or provenance.get("engineering_overfit"):
        raise ValueError("Only a completed full-data ACT baseline or gesture run can be extended")
    if file_sha256(source_run / "config.json") != json_file_hash(frozen_config):
        raise ValueError("Source config.json differs from the run's frozen provenance")
    for filename, value in (("pack_binding.json", provenance.get("pack_binding")),
                            ("split.json", provenance.get("pack_binding", {}).get("split")),
                            ("stats.json", provenance.get("pack_binding", {}).get("stats"))):
        if value is None or file_sha256(source_run / filename) != json_file_hash(value):
            raise ValueError(f"Source run frozen file differs: {filename}")
    if (checkpoint.get("version") != CHECKPOINT_VERSION
            or checkpoint.get("signature") != signature
            or checkpoint.get("provenance") != provenance):
        raise ValueError("Source last.pt does not match its frozen run provenance")
    completion = json.loads((source_run / "completion.json").read_text(encoding="utf-8"))
    if any(record.get("engineering_smoke", False) is not False
           for record in (run_doc.get("runtime", {}), completion, checkpoint)):
        raise ValueError("A completed smoke run cannot be promoted to full-data continuation")
    if (completion.get("completed") is not True
            or completion.get("step") != checkpoint.get("step")
            or completion.get("step") != frozen_config["steps"]
            or completion.get("target_steps") != frozen_config["steps"]):
        raise ValueError("Source run must be fully completed at its frozen target step")
    if type(target_steps) is not int or target_steps <= checkpoint["step"]:
        raise ValueError("The new cumulative target must be greater than the source checkpoint step")
    if fixed_budget:
        validate_training_data(frozen_config, provenance["pack_binding"])
        if provenance.get("validation_scope") != "none_all_train":
            raise ValueError("All-train continuation requires the original no-validation protocol")
        metric = checkpoint.get("best_prior_action_l1")
        if type(metric) not in (int, float) or math.isnan(metric):
            raise ValueError("Invalid source checkpoint training metric state")
    elif type(checkpoint.get("best_prior_action_l1")) not in (int, float) or not math.isfinite(checkpoint["best_prior_action_l1"]):
        raise ValueError("Source checkpoint has no finite validation-selected best metric")
    param_groups = checkpoint.get("optimizer", {}).get("param_groups", [])
    start_lrs = [float(group["lr"]) for group in param_groups]
    if len(start_lrs) != 2 or any(not math.isfinite(lr) or lr <= 0 for lr in start_lrs):
        raise ValueError("Source checkpoint does not contain the expected two finite optimizer learning rates")
    best_checkpoint = (None if fixed_budget else
        torch.load(source_run / "checkpoints/best.pt", map_location="cpu", weights_only=True))
    if best_checkpoint is not None and (best_checkpoint.get("version") != CHECKPOINT_VERSION
            or best_checkpoint.get("signature") != signature
            or best_checkpoint.get("provenance") != provenance
            or best_checkpoint.get("step", target_steps + 1) > checkpoint["step"]):
        raise ValueError("Source best.pt does not match the completed source run")
    return {"checkpoint": checkpoint, "best_checkpoint": best_checkpoint, "run": source_run,
            "run_doc": run_doc, "completion": completion, "signature": signature,
            "checkpoint_sha256": file_sha256(checkpoint_path),
            "best_checkpoint_sha256": None if fixed_budget else file_sha256(source_run / "checkpoints/best.pt"),
            "start_lrs": start_lrs, "fixed_budget_extension": fixed_budget}


def validate_extension_config(config, source, target_steps):
    """Permit only a cumulative step extension and its explicit LR hold phase."""
    expected = copy.deepcopy(source["run_doc"]["provenance"]["config"])
    expected["steps"] = target_steps
    expected["lr_schedule"] = {"kind": "constant_checkpoint_lr",
                               "start_step": source["checkpoint"]["step"],
                               "start_lrs": source["start_lrs"]}
    expected.setdefault("_help", {})["steps"] = (
        f"从已完成的{source['checkpoint']['step']}步 last.pt 延续，累计目标{target_steps}步；"
        "续训阶段保持checkpoint中的最低学习率，不重启升高。")
    # An explicitly requested retention cadence only adds complete checkpoint
    # files; it cannot change optimizer, loss, data, or the learning-rate phase.
    if "candidate_save_every" in config:
        expected["candidate_save_every"] = config["candidate_save_every"]
    if config != expected:
        raise ValueError("Continuation may change only total steps, checkpoint retention and the explicit hold-at-checkpoint-LR schedule")


def validate_config(config):
    for key in ("steps", "batch_size", "validation_every", "validation_stride", "save_every", "log_every", "cpu_threads"):
        if type(config.get(key)) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    candidate_every = config.get("candidate_save_every", 0)
    if type(candidate_every) is not int or candidate_every < 0:
        raise ValueError("candidate_save_every must be a nonnegative integer (0 disables retention)")
    workers = config.get("num_workers")
    if type(workers) is not int or not 0 <= workers <= 8:
        raise ValueError("num_workers must be an integer in [0,8]")
    if workers and "pack_path" not in config:
        raise ValueError("Historical three-view exact resume requires num_workers=0")
    if "pack_path" in config:
        fields = config["model"]
        from tasks.data_schema import schema_for
        layout = schema_for(config.get('task_binding', {}))
        if (fields["state_dim"], fields["action_dim"], fields["num_cameras"], fields["chunk_size"]) != (layout.state_dim, layout.action_dim, 1, 30):
            raise ValueError("Current baseline requires one camera, declared S16/A14 or single Push-T S9/A7 and K30")
        if any(key in config for key in ("dataset", "data_preparation", "sequence_data")):
            raise ValueError("Safe Stitch configuration cannot contain legacy data-processing options")
        image_size = config.get("image_size")
        if (not isinstance(image_size, list) or len(image_size) != 2
                or any(type(x) is not int or not 32 <= x <= 2048 for x in image_size)):
            raise ValueError("image_size must be [width,height], integer pixels in [32,2048]")
    if config.get("precision") not in ("bf16", "fp32"):
        raise ValueError("precision must be bf16 or fp32")
    if type(config.get("seed")) is not int or not 0 <= config["seed"] < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    if not 0 <= config["warmup_steps"] < config["steps"]:
        raise ValueError("warmup_steps must be nonnegative and less than steps")
    for key in ("learning_rate", "backbone_learning_rate", "weight_decay"):
        if type(config[key]) not in (int, float) or not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"{key} must be positive and finite")
    clip = config.get("gradient_clip_norm")
    if clip is not None and (type(clip) not in (int, float) or not math.isfinite(clip) or clip <= 0):
        raise ValueError("gradient_clip_norm must be null or positive and finite")
    if config.get("lr_scheduler", "cosine") not in ("constant", "cosine"):
        raise ValueError("lr_scheduler must be constant or cosine")
    if config.get("lr_scheduler") == "constant" and config["warmup_steps"]:
        raise ValueError("Official constant learning rate requires warmup_steps=0")
    if not 0 <= config["minimum_lr_fraction"] <= 1:
        raise ValueError("minimum_lr_fraction must be in [0,1]")
    lr_schedule = config.get("lr_schedule")
    if lr_schedule is not None:
        if not isinstance(lr_schedule, dict) or lr_schedule.get("kind") != "constant_checkpoint_lr":
            raise ValueError("lr_schedule.kind must be constant_checkpoint_lr")
        if type(lr_schedule.get("start_step")) is not int or not 0 < lr_schedule["start_step"] < config["steps"]:
            raise ValueError("lr_schedule.start_step must be a positive step below the target budget")
        start_lrs = lr_schedule.get("start_lrs")
        if (not isinstance(start_lrs, list) or len(start_lrs) != 2
                or any(type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0 for lr in start_lrs)):
            raise ValueError("lr_schedule.start_lrs must contain the two positive checkpoint learning rates")
    if config.get("allow_exploratory") is not True:
        raise ValueError("This run requires the explicit exploratory-data setting authorized by the user")


def json_file_hash(value):
    """Hash the exact UTF-8 bytes written by json_write, including the newline."""
    return hashlib.sha256((json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")).hexdigest()


def official_source_hashes():
    """Freeze only the small vendored sources, not data caches or libraries."""
    folder = Path(__file__).with_name("official")
    return {path.relative_to(Path(__file__).parent).as_posix(): file_sha256(path)
            for path in sorted(folder.rglob("*"))
            if path.is_file() and (path.suffix in (".py", ".json") or path.name.startswith("LICENSE"))}


def snapshot_sources(output):
    files = [Path(__file__), Path(__file__).with_name("act_model.py"),
             Path(__file__).with_name("pack_data.py"), Path(__file__).with_name("data.py"),
             Path(__file__).with_name("engine.py")]
    files.append(ROOT / "training/protocol.py")
    from training.vision.config import source_paths
    files.extend(source_paths('act'))
    files.extend(Path(__file__).parent / name for name in official_source_hashes())
    for path in files:
        target = Path(output) / "source_snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)


def reconcile_resume_logs(output, step):
    """Preserve abandoned post-checkpoint logs outside the active metric stream."""
    output = Path(output)
    metric_path = output / "metrics.jsonl"
    kept, abandoned = [], []
    if metric_path.is_file():
        for line in metric_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                (kept if json.loads(line)["step"] <= step else abandoned).append(line)
    completion = output / "completion.json"
    if abandoned or completion.exists():
        history = output / "resume_history" / f"from_step{step}_{datetime.now():%Y%m%d_%H%M%S_%f}"
        history.mkdir(parents=True, exist_ok=False)
        if abandoned:
            (history / "uncommitted_metrics.jsonl").write_text("\n".join(abandoned)+"\n", encoding="utf-8", newline="\n")
            temporary = metric_path.with_suffix(".writing")
            temporary.write_text("\n".join(kept)+("\n" if kept else ""), encoding="utf-8", newline="\n")
            os.replace(temporary, metric_path)
        if completion.exists():
            os.replace(completion, history / "previous_completion.json")


def prepare_safe_data(config, count=None, resume=None):
    """Verify the explicit candidate; CURRENT is discovery information only."""
    from dataset.common.training_pack import verify
    from training.act.pack_data import prepare_pack, restore_binding
    pack = resolve_path(config["pack_path"])
    config["pack_path"] = str(pack)
    expected = config.get("pack_manifest_sha256")
    actual = file_sha256(pack / "manifest.json")
    if expected is not None and expected != actual:
        raise ValueError("Explicit Pack manifest SHA differs from training configuration")
    pointer = ROOT / "outputs/dataset/TRAINING_PACK_CURRENT.json"
    if pointer.is_file():
        navigation = json.loads(pointer.read_text(encoding="utf-8"))
        print(f"Dataset navigation CURRENT: {navigation.get('path', navigation.get('selected_version'))}", flush=True)
    print(f"Verifying explicit Safe Stitch Pack: {pack}\nmanifest SHA256: {actual}", flush=True)
    if resume:
        frozen = Path(resume).resolve().parent.parent / "pack_binding.json"
        binding = restore_binding(json.loads(frozen.read_text(encoding="utf-8")))
        if Path(binding["pack_path"]) != pack:
            raise ValueError("Resume cannot change the frozen Pack path")
        keys = binding["train_keys"] if count is not None else None
        if count is not None and len(keys) != count:
            raise ValueError("Resume engineering subset differs")
    else:
        checked = verify(pack, check_hashes=not fixed_last(config))
        split = checked["manifest"]["split"]
        keys = None
        if count is not None:
            if type(count) is not int or not 1 <= count <= 2:
                raise ValueError("Single-view engineering overfit permits only 1 or 2 episodes")
            keys = config.get("overfit_episode_keys", split["train"][:count])
            if len(keys) != count or len(set(keys)) != count or not set(keys) <= set(split["train"]):
                raise ValueError("Engineering subset must contain N distinct frozen train episode keys")
        binding = prepare_pack(pack, selected_train_keys=keys, chunk_size=config["model"]["chunk_size"],
                               checked=checked, image_size=config["image_size"],
                               check_hashes=not fixed_last(config))
    if (list(binding["image_size"]) != config["image_size"]
            or binding["chunk_size"] != config["model"]["chunk_size"]):
        raise ValueError("Resume image size or chunk size differs from frozen binding")
    return pack, binding, keys


def run(config, variant="baseline", output=None, resume=None, smoke=False, stop_after=None,
        overfit_episodes=None, continue_from=None, extension_source=None, allow_budget_extension=False):
    config = json.loads(json.dumps(config))
    if resume is None and continue_from is None and not (smoke or overfit_episodes is not None):
        config.setdefault("experiment_protocol", PROTOCOL)
    if allow_budget_extension and continue_from is None:
        raise ValueError("Budget extension requires --continue-from and a separate output run")
    if continue_from is not None and fixed_last(config) and not allow_budget_extension:
        raise ValueError("Fixed-budget continuation requires explicit --allow-budget-extension")
    if variant not in EXPERIMENTS:
        raise ValueError(f"本轮只提供 ACT baseline 和 ACT + gesture，收到：{variant}")
    if resume is not None and continue_from is not None:
        raise ValueError("Use either exact --resume or new-run --continue-from, not both")
    if resume is not None:
        header = torch.load(resume, map_location="cpu", weights_only=True, mmap=True)
        if header.get("version") != CHECKPOINT_VERSION:
            raise ValueError("Legacy local ACT checkpoint cannot resume into the official-core network; start a new run")
        del header
    if continue_from is not None:
        if resume is not None or smoke or overfit_episodes is not None:
            raise ValueError("Checkpoint extension is only supported for a full-data single-view ACT run")
        extension_source = extension_source or load_extension_source(continue_from, config.get("steps"),
                                               allow_budget_extension=allow_budget_extension)
        if variant != extension_source["run_doc"]["provenance"]["variant"]:
            raise ValueError("Continuation cannot change the source ACT variant")
        validate_extension_config(config, extension_source, config.get("steps"))
    is_overfit = overfit_episodes is not None
    safe_stitch = "pack_path" in config
    if not safe_stitch or not config.get('pack_path'):
        raise ValueError('Explicit --pack pointing to the official Safe Stitch Training Pack is required')
    from tasks.artifacts import check_artifact, check_training_pack
    artifact_check = check_training_pack if fixed_last(config) else check_artifact
    artifact = artifact_check(resolve_path(config['pack_path']), config['task_id'],
                              engineering=bool(config.get('engineering_only', False)))
    if artifact['engineering_only'] and not (smoke or is_overfit):
        raise ValueError('Engineering Pack cannot start formal training')
    from common.layout import equivalent_binding
    if not equivalent_binding(artifact['task_binding'], config['task_binding']):
        raise ValueError('Training/task binding mismatch')
    if is_overfit and smoke:
        raise ValueError("--overfit-episodes and --smoke-test are mutually exclusive")
    if is_overfit and (type(config.get("steps")) is not int or not 1 <= config["steps"] <= 3000):
        raise ValueError("Overfit diagnostics require an explicit step budget from 1 to 3000")
    if smoke:
        config.update(steps=3, warmup_steps=0, validation_every=3, save_every=3, log_every=1)
    validate_config(config)
    if stop_after is not None and stop_after < 1:
        raise ValueError("stop_after must be positive")
    binding = None
    pack, binding, keys = prepare_safe_data(config, overfit_episodes, resume or continue_from)
    validate_training_data(config, binding, engineering=smoke or is_overfit)
    sequence_provenance = None
    if is_overfit and output is not None:
        if (ROOT / ".local/checks").resolve() not in resolve_path(output).parents:
            raise ValueError("Overfit diagnostic output must be inside .local/checks")
    torch.set_num_threads(config["cpu_threads"])
    seed_everything(config["seed"])
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Select D:/Conda/envs/paperA_train/python.exe in VS Code")
    device = torch.device("cuda")
    if config["precision"] == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 unavailable; explicitly use fp32 rather than silently changing experiment settings")

    from training.vision.config import validate_experiment, provenance as vision_provenance, verify_provenance as verify_vision
    validate_experiment(config)
    model_fields = dict(config["model"])
    weights = resolve_path(model_fields["backbone_weights"]) if model_fields.get("backbone_weights") else None
    restoring_vision = model_fields.get("vision") is not None and (resume is not None or extension_source is not None)
    if weights is not None and not weights.is_file() and not restoring_vision:
        raise FileNotFoundError(f"Pretrained visual weights missing; run setup first: {weights}")
    model_fields.update(variant=variant, backbone_weights=str(weights) if weights else None)
    model_config = ACTConfig(**model_fields)
    visual_record = None
    if model_config.vision is not None:
        if restoring_vision:
            prior = (json.loads((Path(resume).resolve().parent.parent / "run.json").read_text(encoding="utf-8"))["provenance"]
                     if resume else extension_source["run_doc"]["provenance"])
            visual_record = prior["vision_provenance"]
            verify_vision(visual_record, model_config.vision, "act")
        else:
            visual_record = vision_provenance(model_config.vision, weights, "act")
    provenance = {"pack": str(pack), "pack_manifest_sha256": file_sha256(pack / "manifest.json"),
        "split_sha256": json_file_hash(binding["split"]) if binding else file_sha256(pack / "split.json"),
        "stats_sha256": json_file_hash(binding["stats"]) if binding else file_sha256(pack / "stats.json"),
        "pretrained_weights_sha256": (visual_record["pretrained_weights_sha256"] if visual_record else
                                      file_sha256(weights) if weights else None),
        "model_source_sha256": file_sha256(Path(__file__).with_name("act_model.py")),
        "reader_source_sha256": file_sha256(Path(__file__).with_name("pack_data.py" if binding else "data.py")),
        "trainer_source_sha256": file_sha256(Path(__file__)),
        "engine_source_sha256": file_sha256(Path(__file__).with_name("engine.py")),
        "model_implementation": IMPLEMENTATION,
        "official_sources_sha256": official_source_hashes(),
        "task_id": config["task_id"], "task_binding": config["task_binding"],
        "config": config, "variant": variant, "model": asdict(model_config),
        "exploratory": True, "human_quality_review": "pending", "offline_only": True,
        "action_alignment": "next_control_tick_at_30hz_anchors_v1",
        "sequence_data": sequence_provenance, "engineering_overfit": is_overfit,
        "overfit_episode_keys": keys,
        "validation_scope": "overfit_reconstruction" if is_overfit else ("none_all_train" if fixed_last(config) else "heldout_sessions")}
    if visual_record is not None:
        provenance["vision_provenance"] = visual_record
    if binding:
        provenance.update(data_contract=binding["version"], pack_binding=dict(binding),
                          sequence_contract=binding["sequence_contract"], cameras=binding["cameras"],
                          action_alignment=binding["action_alignment"],
                          normalizer_source_sha256=file_sha256(Path(__file__).with_name("data.py")),
                          pack_reader_source_sha256=file_sha256(ROOT / "dataset/task3/training_pack.py"))
    if resume:
        resume_run_doc = json.loads((Path(resume).resolve().parent.parent / "run.json").read_text(encoding="utf-8"))
        prior_lineage = resume_run_doc.get("provenance", {}).get("continued_from")
        if prior_lineage is not None:
            provenance["continued_from"] = prior_lineage
    if extension_source is not None:
        provenance["continued_from"] = {
            "run": str(extension_source["run"]),
            "checkpoint": str(Path(continue_from).resolve()),
            "checkpoint_sha256": extension_source["checkpoint_sha256"],
            "best_checkpoint_sha256": extension_source["best_checkpoint_sha256"],
            "parent_signature": extension_source["signature"],
            "parent_step": extension_source["checkpoint"]["step"],
            "parent_best_prior_action_l1": (None if extension_source.get("fixed_budget_extension") else
                                           extension_source["checkpoint"]["best_prior_action_l1"]),
            "optimizer_learning_rates": extension_source["start_lrs"],
            "extension_lr_policy": "hold checkpoint learning rates through the cumulative target",
        }
        if extension_source.get("fixed_budget_extension"):
            provenance["continued_from"]["experiment_role"] = "explicit_budget_extension_not_original_baseline"
    if resume:
        from training.act.source_compatibility import compatible_resume_provenance
        provenance = compatible_resume_provenance(provenance, resume_run_doc["provenance"])
    signature = canonical_hash(provenance)
    if safe_stitch and resume and Path(resume).name != "last.pt":
        raise ValueError("Resume current baseline from checkpoints/last.pt; best.pt is for inference, not an in-place training rollback")
    checkpoint = (load_checkpoint(resume, signature) if resume else
                  extension_source["checkpoint"] if extension_source is not None else None)
    if resume:
        output = Path(resume).resolve().parent.parent
        if not (output / "run.json").is_file():
            raise ValueError("Resume checkpoint must remain in its run/checkpoints directory")
        if binding:
            frozen_run = json.loads((output / "run.json").read_text(encoding="utf-8"))
            if frozen_run.get("signature") != signature or frozen_run.get("provenance") != provenance:
                raise ValueError("Resume run metadata differs from the complete checkpoint")
            for filename, value in (("stats.json", binding["stats"]), ("split.json", binding["split"]),
                                    ("pack_binding.json", binding), ("config.json", config)):
                if file_sha256(output / filename) != json_file_hash(value):
                    raise ValueError(f"Resume frozen file changed: {filename}")
            best_path = output / "checkpoints/best.pt"
            if best_path.exists():
                best_checkpoint = load_checkpoint(best_path, signature)
                if best_checkpoint["step"] > checkpoint["step"]:
                    raise ValueError("best.pt is newer than last.pt: interrupted checkpoint pair requires explicit recovery, not silent rollback")
                del best_checkpoint
        if is_overfit and (ROOT / ".local/checks").resolve() not in output.parents:
            raise ValueError("Overfit diagnostic resume must remain inside .local/checks")
    else:
        root = (ROOT / ".local/checks/papera-overfit" if is_overfit else
                ROOT / ".local/checks/papera-training-20261016" if smoke else resolve_path(config["output_root"]))
        if output is not None:
            output = resolve_path(output)
        elif extension_source is not None:
            output = root / (f"{variant}_continued_from{extension_source['checkpoint']['step']}"
                             f"_to{config['steps']}_seed{config['seed']}_{datetime.now():%Y%m%d_%H%M%S_%f}")
        else:
            output = root / (
                f"{'overfit_' if is_overfit else 'smoke_' if smoke else ''}{variant}_seed{config['seed']}_{datetime.now():%Y%m%d_%H%M%S_%f}")
        if output.exists():
            raise ValueError("New run output already exists; use --resume or a new run directory")
        if extension_source is not None and output == extension_source["run"]:
            raise ValueError("A continuation must use a new output directory; the completed source run is immutable")
    from training.act.pack_data import SafeStitchDataset
    train = SafeStitchDataset(binding, split="train", chunk_size=model_config.chunk_size)
    heldout = None
    writer = None
    try:
        if is_overfit or not fixed_last(config):
            heldout = SafeStitchDataset(binding, split="train" if is_overfit else "val",
                                       chunk_size=model_config.chunk_size, stride=config["validation_stride"])
        if variant == 'gesture':
            from dataset.common.training_pack import read_episode
            usable = sum(int(read_episode(pack,key,checked=binding.checked,include_evidence=False)['arrays']['category_mask'].sum())
                         for key in binding['train_keys']) if hasattr(binding,'checked') else None
            if usable == 0: raise ValueError('Gesture experiment requires valid auxiliary labels in the training split')
        model = ACTPolicy(model_config, load_pretrained=not restoring_vision).to(device)
        backbone_ids = {id(p) for p in model.backbone.parameters()}
        optimizer = torch.optim.AdamW([
            {"params": [p for p in model.parameters() if p.requires_grad and id(p) not in backbone_ids], "lr": config["learning_rate"]},
            {"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": config["backbone_learning_rate"]}],
            weight_decay=config["weight_decay"])
        sampler = StatefulBatchSampler(len(train), config["batch_size"], config["seed"], prefetch_safe=safe_stitch)
        loader_generator = torch.Generator().manual_seed(config["seed"] + 1)
        worker_options = {"num_workers": config["num_workers"]}
        if config["num_workers"]:
            worker_options.update(multiprocessing_context="spawn", prefetch_factor=2, persistent_workers=True)
        train_loader = DataLoader(train, batch_sampler=sampler, pin_memory=True,
                                  generator=loader_generator, **worker_options)
        val_loader = (DataLoader(heldout, batch_size=config["batch_size"], shuffle=False,
                                num_workers=0, pin_memory=True, generator=loader_generator) if heldout is not None else None)
        step, best = 0, math.inf
        resume_loader_generator = None
        resume_elapsed = 0.0
        if resume:
            model.load_state_dict(checkpoint["model"], strict=True)
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda tick: lr_multiplier(tick, config))
            optimizer.load_state_dict(checkpoint["optimizer"]); scheduler.load_state_dict(checkpoint["scheduler"])
            sampler.load_state_dict(checkpoint["sampler"])
            if "loader_generator" in checkpoint:
                resume_loader_generator = checkpoint["loader_generator"]
            step, best = checkpoint["step"], checkpoint["best_prior_action_l1"]
            resume_elapsed = checkpoint_elapsed(checkpoint, output)
            restore_rng(checkpoint["rng"])
            if binding:
                reconcile_resume_logs(output, step)
            # Keep frozen run/checkpoint signatures intact; record actual code
            # used for this restoration separately, including reviewed migrations.
            from training.act.source_compatibility import verify_training_sources
            with (output / "resume_sources.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"step": step, **verify_training_sources(provenance)}) + "\n")
        elif extension_source is not None:
            model.load_state_dict(checkpoint["model"], strict=True)
            optimizer.load_state_dict(checkpoint["optimizer"])
            for group, expected_lr in zip(optimizer.param_groups, config["lr_schedule"]["start_lrs"]):
                if not math.isclose(float(group["lr"]), float(expected_lr), rel_tol=1e-9, abs_tol=1e-15):
                    raise ValueError("Continuation LR config does not match the source optimizer state")
                group["initial_lr"] = float(expected_lr)
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda tick: lr_multiplier(tick, config))
            sampler.load_state_dict(checkpoint["sampler"])
            if "loader_generator" in checkpoint:
                resume_loader_generator = checkpoint["loader_generator"]
            step, best = checkpoint["step"], checkpoint["best_prior_action_l1"]
            restore_rng(checkpoint["rng"])
        else:
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda tick: lr_multiplier(tick, config))
        if resume:
            checkpoint = None
        elif extension_source is not None:
            del extension_source["checkpoint"]
            checkpoint = None
        if not resume:
            output.mkdir(parents=True, exist_ok=False)
            (output / "checkpoints").mkdir()
            runtime = {"python": sys.version, "executable": sys.executable, "torch": str(torch.__version__),
                "model_implementation": IMPLEMENTATION,
                "official_commit": json.loads((Path(__file__).with_name("official") / "SOURCE.json").read_text(encoding="utf-8"))["commit"],
                "cuda_runtime": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
                "train_windows": len(train), "validation_windows": (len(heldout) if heldout is not None else 0),
                "parameters": sum(p.numel() for p in model.parameters()), "engineering_smoke": smoke,
                "engineering_overfit": is_overfit, "overfit_episode_keys": keys,
                "validation_scope": provenance["validation_scope"],
                "precision": config["precision"], "num_workers": config["num_workers"],
                "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
                "cudnn_deterministic": torch.backends.cudnn.deterministic,
                "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32}
            if extension_source is not None:
                runtime.update(continued_from=str(extension_source["run"]),
                               continued_checkpoint=str(Path(continue_from).resolve()),
                               continued_checkpoint_sha256=extension_source["checkpoint_sha256"],
                               starting_step=step, starting_learning_rates=extension_source["start_lrs"])
            try:
                runtime["git_commit"] = subprocess.check_output([r"C:\Program Files\Git\cmd\git.exe", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
            except (OSError, subprocess.CalledProcessError):
                runtime["git_commit"] = None
            json_write(output / "run.json", {"signature": signature, "provenance": provenance, "runtime": runtime})
            snapshot_sources(output)
            if binding:
                json_write(output / "pack_binding.json", binding)
                json_write(output / "stats.json", binding["stats"])
                json_write(output / "split.json", binding["split"])
                json_write(output / "config.json", config)
            if extension_source is not None:
                source_metrics = extension_source["run"] / "metrics.jsonl"
                if source_metrics.is_file():
                    shutil.copy2(source_metrics, output / "metrics.jsonl")
                source_tensorboard = extension_source["run"] / "tensorboard"
                if source_tensorboard.is_dir():
                    shutil.copytree(source_tensorboard, output / "tensorboard", dirs_exist_ok=True)
                if extension_source["best_checkpoint"] is not None:
                    best_payload = dict(extension_source["best_checkpoint"])
                    best_payload.update(signature=signature, provenance=provenance)
                    atomic_checkpoint(output / "checkpoints" / "best.pt", best_payload)
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(output / "tensorboard"), purge_step=step if (resume or extension_source is not None) else None)
        print(f"{variant} | train windows={len(train)}, validation={(len(heldout) if heldout is not None else 0)} | output={output}", flush=True)
        steps_per_epoch = math.ceil(len(train) / config["batch_size"])
        print(f"累计训练预算：{config['steps']} 次参数更新；每轮约 {steps_per_epoch} 步，"
              f"预算约 {config['steps'] / steps_per_epoch:.2f} 轮。"
              + ("使用全部示范和固定预算 Last；不进行验证选点。" if fixed_last(config) else "历史验证选点协议。"), flush=True)
        if extension_source is not None:
            print(f"从 step {step} 的 last.pt 延续到 {config['steps']}；续训保持 checkpoint 学习率："
                  f"head={optimizer.param_groups[0]['lr']:.3g}, backbone={optimizer.param_groups[1]['lr']:.3g}。", flush=True)
        print("Exploratory data; human quality remains pending. Offline loss is not task success rate.", flush=True)
        if is_overfit:
            print(f"Engineering overfit: {len(keys)} training episodes; validation reuses these same episodes. "
                  "This is reconstruction evidence, not generalization or formal evaluation.", flush=True)
        model.train(); iterator = iter(train_loader); started = time.perf_counter(); starting_step = step
        elapsed_offset = (extension_source["completion"].get("elapsed_s", 0.0)
                          if extension_source is not None else resume_elapsed)
        if resume_loader_generator is not None:
            # Reopening an iterator consumes a worker base-seed. There are no
            # stochastic transforms; retain the saved generator stream for
            # subsequent validation/loader checkpoints, just as uninterrupted.
            loader_generator.set_state(resume_loader_generator.cpu())

        def save(name):
            payload = {"version": CHECKPOINT_VERSION, "signature": signature, "provenance": provenance,
                "step": step, "best_prior_action_l1": best, "model": model.state_dict(),
                "elapsed_s": elapsed_offset + time.perf_counter() - started,
                "executing_trainer_sha256": file_sha256(Path(__file__)),
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "sampler": sampler.state_dict(), "rng": rng_state(), "engineering_smoke": smoke,
                "loader_generator": loader_generator.get_state(),
                "engineering_overfit": is_overfit,
                "deployable": False, "closed_loop_verified": False}
            atomic_checkpoint(output / "checkpoints" / name, payload)

        if extension_source is not None:
            save("last.pt")
            del extension_source["best_checkpoint"]

        def after_step(updated_step, losses, norm):
            nonlocal step, best
            step = updated_step
            sampler.mark_consumed()
            validation_metrics = None
            if step % config["log_every"] == 0 or step == 1:
                record = {"step": step, "epoch": sampler.state_dict()["epoch"], "event": "train",
                    **{k: float(v.detach().cpu()) for k, v in losses.items()},
                    "gradient_norm": float(norm), "lr": optimizer.param_groups[0]["lr"],
                    "elapsed_s": elapsed_offset + time.perf_counter() - started}
                with (output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, allow_nan=False) + "\n")
                for key, value in record.items():
                    if isinstance(value, (int, float)):
                        writer.add_scalar("train/" + key, value, step)
                print(f"step {step}/{config['steps']} loss={record['total']:.5f} action={record['action']:.5f} "
                      f"KL={record['kl']:.5f} elapsed={record['elapsed_s']:.1f}s", flush=True)
            if val_loader is not None and (step % config["validation_every"] == 0 or step == config["steps"]):
                metrics = validate(model, val_loader, train.normalizer, device, config["precision"],
                                   max_batches=2 if smoke else None)
                metrics.update(step=step, event="validation", smoke_subset=smoke,
                               validation_scope=provenance["validation_scope"],
                               engineering_overfit=is_overfit)
                validation_metrics = metrics
                with (output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(metrics, allow_nan=False) + "\n")
                for key, value in metrics.items():
                    if isinstance(value, (int, float)) and value is not None:
                        writer.add_scalar("validation/" + key, value, step)
                print(f"validation prior L1={metrics['prior_action_l1']:.5f}, XYZ={metrics['xyz_error_mm']:.3f}mm", flush=True)
                horizon_text = ", ".join(
                    f"h{h}={metrics[f'h{h}_xyz_error_mm']:.2f}mm "
                    f"(n={metrics[f'h{h}_valid_samples']})"
                    for h in (0, 4, 9, 29) if metrics.get(f"h{h}_xyz_error_mm") is not None)
                print(f"prior horizon XYZ: {horizon_text}", flush=True)
                if not fixed_last(config) and metrics["prior_action_l1"] < best:
                    best = metrics["prior_action_l1"]; save("best.pt")
            if step % config["save_every"] == 0 or step == config["steps"] or candidate_due(config, step):
                save("last.pt")
            retain_candidate(output, save, config, step, signature, validation_metrics)
            if stop_after is not None and step - starting_step >= stop_after:
                save("last.pt"); return False

        try:
            step = run_loop(model, train_loader, optimizer, scheduler, device=device,
                config=config, variant=variant, start_step=step, iterator=iterator,
                after_step=after_step)
        except KeyboardInterrupt:
            # A mid-step interrupt may have consumed a batch; only completed
            # scheduled checkpoints are exact-resume points. Do not overwrite
            # them with partially executed optimizer/sampler state.
            print("Interrupted. Resume the latest completed checkpoint; an unfinished step is not saved.", flush=True)
            return output
        torch.cuda.synchronize()
        json_write(output / "completion.json", {"step": step, "target_steps": config["steps"],
            "completed": step == config["steps"], "elapsed_s": elapsed_offset + time.perf_counter() - started,
            "engineering_smoke": smoke, "best_prior_action_l1": best if math.isfinite(best) else None,
            "engineering_overfit": is_overfit, "overfit_episode_keys": keys,
            "validation_scope": provenance["validation_scope"],
            "experiment_protocol": protocol_record(config) if fixed_last(config) else None,
            "final_checkpoint": "checkpoints/last.pt" if fixed_last(config) and step == config["steps"] else None,
            "continued_from_step": provenance.get("continued_from", {}).get("parent_step"),
            "peak_gpu_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "deployable": False, "human_quality_review": "pending"})
        return output
    finally:
        if writer:
            writer.close()
        train.close()
        if heldout is not None:
            heldout.close()


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--task")
    source.add_argument("--official-reference", type=Path,
                        help="Isolated official HDF5 comparison using the same local training engine")
    parser.add_argument("--reference-upstream", type=Path,
                        help="Existing pinned ACT checkout; reference mode only, never downloaded")
    parser.add_argument("--reference-epochs", type=int, default=2000,
                        help="Official reference budget; default 2000 epochs = 10000 updates")
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--config", type=Path,
                        help="Default: config/training_baseline.json; resume defaults to its frozen run config")
    parser.add_argument("--variant", choices=EXPERIMENTS, default="baseline",
                        help="唯一实验差别：是否启用训练期手势分类辅助损失")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--continue-from", type=Path,
                        help="从已完成run的last.pt派生新运行；配合--steps给出累计总步数")
    parser.add_argument("--allow-budget-extension", action="store_true",
                        help="显式允许全量Last的独立续训实验；保留原预算结果，不作为原Baseline替换")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--steps", type=int, help="最大参数更新次数；不是完整数据集遍历轮数")
    parser.add_argument("--candidate-save-every", type=int,
                        help="新运行/续训每N步保留完整候选权重，0关闭；精确resume沿用冻结配置")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--overfit-episodes", type=int, choices=(1, 2),
                        help="工程诊断：只拟合 N 条训练示范并在同一子集重建验证；须指定 --steps 1..3000")
    parser.add_argument("--stop-after", type=int, help="Engineering controlled checkpoint test; retain configured schedule")
    return parser


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    if args.official_reference is not None:
        if (any(value is not None for value in (args.pack, args.config, args.resume,
                args.continue_from, args.steps, args.overfit_episodes, args.stop_after,
                args.candidate_save_every)) or args.variant != "baseline"
                or args.seed not in (None, 0)):
            parser.error("Official reference fixes A's protocol; task/Pack/resume/Gesture overrides are not supported")
        if args.output is None:
            parser.error("Official reference requires an explicit new --output below .local/checks")
        from training.act.reference import run_reference
        output = run_reference(data=args.official_reference, upstream=args.reference_upstream,
                               output=args.output, epochs=2 if args.smoke_test else args.reference_epochs)
        print(f"Reference run files: {output}")
        return
    if args.reference_upstream is not None or args.reference_epochs != 2000:
        parser.error("--reference-upstream/--reference-epochs require --official-reference")
    if args.resume is not None and args.continue_from is not None:
        parser.error("--resume 与 --continue-from 不能同时使用")
    if args.allow_budget_extension and args.continue_from is None:
        parser.error("--allow-budget-extension 必须与 --continue-from 一起使用")
    extension_source = None
    if args.continue_from is not None:
        if args.config is not None:
            parser.error("--continue-from 自动读取来源run的冻结配置；不接受外部--config")
        if args.steps is None:
            parser.error("--continue-from 必须指定累计目标，例如 --steps 50000")
        extension_source = load_extension_source(args.continue_from, args.steps,
                                                 allow_budget_extension=args.allow_budget_extension)
        config = copy.deepcopy(extension_source["run_doc"]["provenance"]["config"])
        config["steps"] = args.steps
        config["lr_schedule"] = {"kind": "constant_checkpoint_lr",
                                 "start_step": extension_source["checkpoint"]["step"],
                                 "start_lrs": extension_source["start_lrs"]}
        config.setdefault("_help", {})["steps"] = (
            f"从已完成的{extension_source['checkpoint']['step']}步 last.pt 延续，"
            f"累计目标{args.steps}步；续训阶段保持checkpoint中的最低学习率，不重启升高。")
        args.variant = extension_source["run_doc"]["provenance"]["variant"]
        if args.variant not in EXPERIMENTS:
            parser.error("只允许延续单视角ACT Baseline或Gesture")
    elif args.config is not None:
        config = json.loads(args.config.read_text(encoding="utf-8"))
    elif args.resume is not None:
        previous = json.loads((args.resume.resolve().parent.parent / "run.json").read_text(encoding="utf-8"))
        config = previous["provenance"]["config"]
        if previous["provenance"].get("engineering_overfit"):
            args.overfit_episodes = len(previous["provenance"]["overfit_episode_keys"])
        args.variant = previous["provenance"]["variant"]
        args.smoke_test = previous["runtime"].get("engineering_smoke", False)
    else:
        config = json.loads((ROOT / "config/training_baseline.json").read_text(encoding="utf-8"))
    if args.candidate_save_every is not None:
        if args.resume is not None:
            parser.error("--resume 沿用冻结候选保存配置；不要传 --candidate-save-every")
        config["candidate_save_every"] = args.candidate_save_every
    from tasks.registry import get
    task = get(args.task)
    from training.vision.config import validate_experiment
    validate_experiment(config)
    if not args.resume and not args.continue_from:
        from tasks.stages import stage_adapter
        stage_adapter(task, 'training').configure_defaults(config, task, 'act')
    if args.resume or args.continue_from:
        from common.layout import equivalent_binding
        if fixed_last(config):
            from tasks.artifacts import check_training_pack
            frozen = check_training_pack(resolve_path(config['pack_path']), task.id,
                                         bool(config.get('engineering_only', False)))
            matches = config.get('task_binding') == frozen['task_binding']
        else:
            matches = equivalent_binding(config.get('task_binding'), task.binding())
        if config.get('task_id') != task.id or not matches:
            raise ValueError('Resume task or sources differ from frozen training configuration')
        if args.pack and args.pack.resolve() != resolve_path(config['pack_path']):
            raise ValueError('Resume cannot switch Pack')
    else:
        if args.pack is None: parser.error('--pack must be explicit; CURRENT is navigation only')
        root = (f"outputs/training/{task.id}/act/{config['experiment_id']}"
                if config.get("experiment_id") else f"outputs/training/{task.id}/{args.variant}")
        config.update(task_id=task.id, task_binding=task.binding(), pack_path=str(args.pack.resolve()),
                      output_root=root)
        manifest=json.loads((args.pack/'manifest.json').read_text(encoding='utf-8'))
        config['engineering_only']=bool(manifest.get('engineering_only', False))
        config['pack_manifest_sha256']=file_sha256(args.pack/'manifest.json')
        if fixed_last(config):
            from tasks.artifacts import check_training_pack
            frozen = check_training_pack(args.pack, task.id, config['engineering_only'])
            config['runtime_task_binding'] = config['task_binding']
            config['task_binding'] = frozen['task_binding']
    if args.seed is not None:
        config["seed"] = args.seed
    if args.steps is not None:
        if args.resume is not None:
            parser.error("--resume 保持原冻结步数；如需增加总步数，请改用--continue-from")
        config["steps"] = args.steps
    if args.overfit_episodes is not None and args.steps is None and args.resume is None:
        parser.error("--overfit-episodes requires --steps (1..3000)")
    output = run(config, args.variant, args.output, args.resume, args.smoke_test, args.stop_after,
                 overfit_episodes=args.overfit_episodes, continue_from=args.continue_from,
                 extension_source=extension_source, allow_budget_extension=args.allow_budget_extension)
    print(f"Run files: {output}")


if __name__ == "__main__":
    main()
