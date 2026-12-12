"""Candidate inventories from the anonymous ACL release."""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from chapter3 import amr_translator as translator
from .model import PairKey
from . import representation as trace_builder

CNF_CLAUSE_LIMIT = 50_000
CNF_ESTIMATE_CAP = CNF_CLAUSE_LIMIT + 1


class RepresentationError(ValueError):
    pass


def _bounded_sum(values: Sequence[int], cap: int) -> int:
    total = 0
    for value in values:
        total += int(value)
        if total >= cap:
            return cap
    return total


def _bounded_product(values: Sequence[int], cap: int) -> int:
    total = 1
    for value in values:
        total *= int(value)
        if total >= cap:
            return cap
    return total


def _cnf_counts(
    node: Mapping[str, Any], cap: int = CNF_ESTIMATE_CAP
) -> tuple[int, int]:
    operation = str(node.get("op", ""))
    if operation == "atom":
        return 1, 1
    if operation == "true":
        return 0, 1
    if operation == "false":
        return 1, 0
    if operation == "not":
        positive, negative = _cnf_counts(node["arg"], cap)
        return negative, positive
    if operation in {"and", "or"}:
        children = [_cnf_counts(value, cap) for value in node.get("args", [])]
        positives = [value[0] for value in children]
        negatives = [value[1] for value in children]
        if operation == "and":
            return (
                _bounded_sum(positives, cap),
                _bounded_product(negatives, cap),
            )
        return (
            _bounded_product(positives, cap),
            _bounded_sum(negatives, cap),
        )
    if operation == "implies":
        antecedent_positive, antecedent_negative = _cnf_counts(
            node["antecedent"], cap
        )
        consequent_positive, consequent_negative = _cnf_counts(
            node["consequent"], cap
        )
        return (
            _bounded_product(
                (antecedent_negative, consequent_positive), cap
            ),
            _bounded_sum(
                (antecedent_positive, consequent_negative), cap
            ),
        )
    raise ValueError(f"unsupported formula operator: {operation!r}")


def _frame_cnf_estimate(frame: Mapping[str, Any]) -> int:
    formula = frame.get("formula_ast")
    if not isinstance(formula, Mapping):
        raise ValueError("release frame lacks formula_ast")
    return int(_cnf_counts(formula)[0])


def _latent_trace(
    source_frame: Mapping[str, Any],
    target_frame: Mapping[str, Any],
) -> Any:
    trace = trace_builder.build_source_target_trace(
        source_logic=source_frame,
        target_logic=target_frame,
        frame_validator=translator.validate_frame,
    )
    if not trace.trace_complete or trace.degenerate:
        return trace
    exact_target_ids = {
        str(link.target_atom_id) for link in trace.exact_match_links
    }
    links = []
    for target_index, target in enumerate(trace.target_atoms):
        target_id = str(target["sym"])
        if target_id in exact_target_ids:
            continue
        for source_index, source in enumerate(trace.source_atoms):
            for relation, code in (
                ("entailment", "ent"),
                ("contradiction", "con"),
            ):
                links.append(
                    trace_builder.RNLICandidateLink(
                        link_id=(
                            f"latent::{target_index}::{source_index}::{code}::"
                            f"{target_id}::{source['sym']}"
                        ),
                        source_atom_id=str(source["sym"]),
                        target_atom_id=target_id,
                        source_text=str(source["text"]),
                        target_text=str(target["resolved"]),
                        relation_type=relation,
                    )
                )
    trace.rnli_candidate_links = links
    return trace


def _target_inventory(trace: Any) -> tuple[list[dict[str, Any]], int]:
    by_target = {target_id: [] for target_id in trace_builder.unmatched_target_atom_ids(trace)}
    for link in trace.rnli_candidate_links:
        by_target[link.target_atom_id].append(link)
    targets: list[dict[str, Any]] = []
    for target_id in sorted(by_target):
        choices = [{'link_id': None, 'relation': 'no-link'}]
        # Preserve source symbol ordering (including x10 before x2) and Con/Ent ties.
        ordered = sorted(by_target[target_id], key=lambda link: (
            str(link.target_atom_id), str(link.source_atom_id),
            str(link.relation_type), str(link.link_id)))
        for link in ordered:
            if link.relation_type not in ('entailment', 'contradiction'):
                raise ValueError('Candidate relation must be Ent or Con')
            choices.append(dict(link_id=str(link.link_id), source_text=str(link.source_text),
                                relation='ent' if link.relation_type == 'entailment' else 'con'))
        target_atom = next(
            atom
            for atom in trace.target_atoms
            if str(atom["sym"]) == str(target_id)
        )
        if not choices or choices[0] != {
            "link_id": None,
            "relation": "no-link",
        }:
            raise RuntimeError("target inventory lacks leading no-link")
        for index in range(1, len(choices), 2):
            if index + 1 >= len(choices):
                raise RuntimeError("unpaired target relation choices")
            contradiction, entailment = choices[index : index + 2]
            if (
                contradiction["relation"],
                entailment["relation"],
            ) != ("con", "ent") or contradiction["source_text"] != entailment[
                "source_text"
            ]:
                raise RuntimeError("target relation/source order drift")
        targets.append(
            {
                "target_atom_id": str(target_id),
                "target_text": str(target_atom["resolved"]),
                "choices": choices,
            }
        )
    return targets, math.prod(len(target["choices"]) for target in targets)


def build_linker_examples(
    rows, frames,
) -> tuple[list[dict[str, Any]], dict[int, dict[str, str]], dict[str, Any]]:
    """Build the legal link inventories used by both atom-level systems."""

    valid: list[dict[str, Any]] = []
    invalid: dict[int, dict[str, str]] = {}
    estimates: dict[str, int] = {}
    guarded = 0
    compatible_pairs = 0
    target_count = 0
    exact_targets = 0
    for index, row in enumerate(rows):
        premise = str(row["premise"])
        hypothesis = str(row["hypothesis"])
        source_frame, source_error = frames[premise]
        target_frame, target_error = frames[hypothesis]
        try:
            if source_error or source_frame is None:
                raise RepresentationError(f"premise formula: {source_error}")
            if target_error or target_frame is None:
                raise RepresentationError(f"hypothesis formula: {target_error}")
            source_clauses = estimates.setdefault(
                premise, _frame_cnf_estimate(source_frame)
            )
            target_clauses = estimates.setdefault(
                hypothesis, _frame_cnf_estimate(target_frame)
            )
            if (
                source_clauses > CNF_CLAUSE_LIMIT
                or target_clauses > CNF_CLAUSE_LIMIT
            ):
                guarded += 1
                invalid[index] = {
                    "stage": "cnf_clause_preflight",
                    "reason": (
                        f"source={source_clauses},target={target_clauses},"
                        f"limit={CNF_CLAUSE_LIMIT}"
                    ),
                }
                continue
            trace = _latent_trace(
                source_frame,
                target_frame,
            )
            if not trace.trace_complete or trace.degenerate:
                invalid[index] = {
                    "stage": "trace",
                    "reason": (
                        f"{trace.early_return_stage}:"
                        f"{trace.early_return_reason}"
                    ),
                }
                continue
            targets, theoretical_worlds = _target_inventory(trace)
            pairs = len(trace.rnli_candidate_links) // 2
            exact = len(
                {str(link.target_atom_id) for link in trace.exact_match_links}
            )
            compatible_pairs += pairs
            target_count += len(targets)
            exact_targets += exact
            valid.append(
                {
                    "row": row,
                    "row_index": index,
                    "trace": trace,
                    "targets": targets,
                    "theoretical_worlds": theoretical_worlds,
                    "compatible_pairs": pairs,
                    "exact_targets": exact,
                }
            )
        except RepresentationError as exception:
            invalid[index] = {
                "stage": "formula_or_trace",
                "reason": f"RuntimeError: {exception}",
            }
    audit = {
        "rows": len(rows),
        "valid_traces": len(valid),
        "invalid_traces": len(invalid),
        "cnf_guarded": guarded,
        "compatible_pairs": compatible_pairs,
        "targets": target_count,
        "exact_targets": exact_targets,
    }
    return valid, invalid, audit


def linker_pair_space(
    examples: Sequence[Mapping[str, Any]],
) -> tuple[list[str], list[PairKey], list[list[dict[str, Any]]]]:
    surface_order: dict[str, None] = {}
    for example in examples:
        for target in example["targets"]:
            surface_order.setdefault(str(target["target_text"]), None)
            for index in range(1, len(target["choices"]), 2):
                surface_order.setdefault(
                    str(target["choices"][index]["source_text"]), None
                )
    surfaces = list(surface_order)
    surface_to_index = {
        surface: index for index, surface in enumerate(surfaces)
    }
    specs_by_example: list[list[dict[str, Any]]] = []
    pair_order: dict[PairKey, None] = {}
    for example in examples:
        specs = []
        for target in example["targets"]:
            source_indices = [
                surface_to_index[str(target["choices"][index]["source_text"])]
                for index in range(1, len(target["choices"]), 2)
            ]
            target_index = surface_to_index[str(target["target_text"])]
            specs.append(
                {
                    "target_surface_index": target_index,
                    "source_surface_indices": source_indices,
                }
            )
            for source_index in source_indices:
                pair_order.setdefault((source_index, target_index), None)
        specs_by_example.append(specs)
    return surfaces, list(pair_order), specs_by_example
