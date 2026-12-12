"""Single-checkpoint inference from the anonymous ACL release."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
import hashlib
import json
import math
import torch

from .sat import LABELS as SAT_LABELS, classify_trace
from .model import PairKey, CrossEncoderTernaryLinker, load_trainable_state_dict
from .labels import LABELS
from .inventory import linker_pair_space

MICRO_BATCH_SIZE = 16
MAX_PAIRS_PER_BATCH = 128


@dataclass(frozen=True)
class Checkpoint:
    path: Path
    schema: str
    encoder: Path
    training_config: Mapping[str, Any]


def sha256_value(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def pair_space(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[list[str], list[PairKey], list[PairKey], str]:
    surfaces = sorted(
        {
            str(value)
            for row in rows
            for value in (row["premise"], row["hypothesis"])
        }
    )
    surface_to_index = {value: index for index, value in enumerate(surfaces)}
    example_keys = [
        (
            surface_to_index[str(row["premise"])],
            surface_to_index[str(row["hypothesis"])],
        )
        for row in rows
    ]
    pair_keys = sorted(set(example_keys))
    pair_text = [
        [surfaces[source_index], surfaces[target_index]]
        for source_index, target_index in pair_keys
    ]
    return surfaces, pair_keys, example_keys, sha256_value(pair_text)


def _batch_indices(
    specs: Sequence[Sequence[Mapping[str, Any]]],
) -> Iterable[tuple[int, int]]:
    cursor = 0
    while cursor < len(specs):
        end = cursor
        pair_count = 0
        while end < len(specs) and end - cursor < MICRO_BATCH_SIZE:
            current = sum(
                len(target["source_surface_indices"])
                for target in specs[end]
            )
            if end > cursor and pair_count + current > MAX_PAIRS_PER_BATCH:
                break
            pair_count += current
            end += 1
        if end == cursor:
            end += 1
        yield cursor, end
        cursor = end


def _load_model(
    surfaces: Sequence[str],
    pair_keys: Sequence[tuple[int, int]],
    *,
    checkpoint_path: Path,
    expected_schema: str,
    encoder_directory: Path,
    maximum_length: int,
    device: torch.device,
    classifier_dropout: float = 0.1,
) -> tuple[CrossEncoderTernaryLinker, Mapping[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if str(checkpoint.get("schema")) != str(expected_schema):
        raise RuntimeError("checkpoint schema differs from the retained contract")
    model = CrossEncoderTernaryLinker(
        surfaces,
        pair_keys,
        encoder_directory=encoder_directory,
        max_length=int(maximum_length),
        classifier_dropout=float(classifier_dropout),
    ).to(device)
    load_trainable_state_dict(model, checkpoint["trainable_state"])
    model.eval()
    return model, checkpoint


def _base_row(row: Mapping[str, Any], prediction: str) -> dict[str, Any]:
    return {
        "id": row["id"],
        "row_number": row["row_number"],
        "premise": row["premise"],
        "hypothesis": row["hypothesis"],
        "gold": row["label"],
        "prediction": prediction,
        "correct": prediction == row["label"],
        "invalid": prediction == "invalid",
    }


def _evaluate_direct(
    task: str, seed: int, device: torch.device, *, checkpoint, rows
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    surfaces, pair_keys, example_keys, pair_digest = pair_space(rows)
    selected = checkpoint
    config = selected.training_config
    model, checkpoint = _load_model(
        surfaces,
        pair_keys,
        checkpoint_path=selected.path,
        encoder_directory=selected.encoder,
        expected_schema=selected.schema,
        maximum_length=int(config["maximum_length"]),
        classifier_dropout=float(config["classifier_dropout"]),
        device=device,
    )
    predictions: list[str] = []
    batch_size = int(config["evaluation_batch_size"])
    with torch.no_grad():
        for start in range(0, len(example_keys), batch_size):
            logits = model._pair_logits(example_keys[start : start + batch_size])
            predictions.extend(
                LABELS[int(index)] for index in logits.argmax(dim=-1).cpu()
            )
            completed = min(len(rows), start + batch_size)
            if completed == len(rows) or completed % 512 < batch_size:
                print(f"[direct:{task}:seed{seed}] {completed}/{len(rows)}", flush=True)
    output = [_base_row(row, prediction) for row, prediction in zip(rows, predictions)]
    audit = {
        "checkpoint_schema": checkpoint.get("schema"),
        "pair_space_sha256": pair_digest,
        "surface_count": len(surfaces),
        "unique_ordered_pairs": len(pair_keys),
        "maximum_tokens": int(config["maximum_length"]),
    }
    del model, checkpoint
    return output, audit


def _choice_vectors(
    task: str,
    system: str,
    seed: int,
    examples: Sequence[Mapping[str, Any]],
    device: torch.device,
    *, checkpoint,
) -> tuple[list[tuple[int, ...]], dict[str, Any]]:
    surfaces, pair_keys, specs = linker_pair_space(examples)
    selected = checkpoint
    config = selected.training_config
    model, checkpoint = _load_model(
        surfaces,
        pair_keys,
        checkpoint_path=selected.path,
        encoder_directory=selected.encoder,
        expected_schema=selected.schema,
        maximum_length=int(config["maximum_length"]),
        classifier_dropout=float(config["classifier_dropout"]),
        device=device,
    )
    vectors: list[tuple[int, ...]] = []
    ties = 0
    with torch.no_grad():
        for start, end in _batch_indices(specs):
            local_batch = model.local_log_probabilities(specs[start:end])
            for local in local_batch:
                vector = []
                for values in local:
                    raw = values.detach().float().cpu().tolist()
                    choice = max(
                        range(len(raw)), key=lambda index: (raw[index], -index)
                    )
                    maximum = raw[choice]
                    ties += int(
                        sum(
                            math.isclose(
                                value,
                                maximum,
                                rel_tol=0.0,
                                abs_tol=1.0e-12,
                            )
                            for value in raw
                        )
                        > 1
                    )
                    vector.append(choice)
                vectors.append(tuple(vector))
            if end == len(examples) or end % 500 < end - start:
                print(
                    f"[{system}:{task}:seed{seed}] {end}/{len(examples)}",
                    flush=True,
                )
    audit = {
        "checkpoint_schema": checkpoint.get("schema"),
        "surface_count": len(surfaces),
        "unique_ordered_pairs": len(pair_keys),
        "maximum_pair_tokens": int(config["maximum_length"]),
        "local_argmax_ties": ties,
    }
    del model, checkpoint
    return vectors, audit


def _evaluate_atom_system(
    task: str, system: str, seed: int, device: torch.device, *,
    checkpoint, rows, prepared,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    examples, invalid, trace_audit = prepared
    vectors, model_audit = _choice_vectors(
        task, system, seed, examples, device, checkpoint=checkpoint
    )
    if len(vectors) != len(examples):
        raise RuntimeError("linker vector cardinality drift")
    output: list[dict[str, Any] | None] = [None] * len(rows)
    for index, reason in invalid.items():
        row = rows[index]
        output[index] = {
            **_base_row(row, "invalid"),
            "invalid_stage": reason["stage"],
            "invalid_reason": reason["reason"],
            "choices": [],
            "sat_calls": 0,
        }

    sat_calls = 0
    selected_relations: Counter[str] = Counter()
    for example, vector in zip(examples, vectors):
        row = example["row"]
        index = int(example["row_index"])
        label_index, current_calls = classify_trace(
            example["trace"], example["targets"], vector
        )
        prediction = SAT_LABELS[int(label_index)]
        relations = [
            target["choices"][choice]["relation"]
            for target, choice in zip(example["targets"], vector)
        ]
        selected_relations.update(relations)
        sat_calls += int(current_calls)
        output[index] = {
            **_base_row(row, prediction),
            "invalid_stage": "sat" if prediction == "invalid" else None,
            "invalid_reason": (
                "Exact-SAT returned invalid"
                if prediction == "invalid"
                else None
            ),
            "choices": list(vector),
            "selected_relations": relations,
            "sat_calls": int(current_calls),
        }
    if any(row is None for row in output):
        raise RuntimeError("evaluation output alignment failure")
    output_rows = [dict(row) for row in output if row is not None]
    return output_rows, {
        "model": model_audit,
        "trace": trace_audit,
        "single_world": {
            "valid_logical_worlds": len(examples),
            "sat_calls": sat_calls,
            "selected_relations": dict(selected_relations),
            "strict_invalid_rows": sum(
                int(row["invalid"]) for row in output_rows
            ),
        },
    }
