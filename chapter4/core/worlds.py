"""Build and evaluate the fixed Uniform-PWAL state used in the paper."""

# Paper map: builds Definition 4 link inventories, Definition 9 local outcome
# spaces, and finite-K Monte Carlo streams; worlds are scored by Definitions
# 5--7 through ``core.solver``.

from __future__ import annotations

import hashlib
import math
import random
import struct
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from . import solver


WORLD_MASS = "uniform"


class AuthorityFailure(RuntimeError):
    """Fail closed on an invalid state, cache, or inventory."""


def _distribution_audit(distribution: Any) -> Dict[str, Any]:
    # Definition 9 assigns equal probability to each target link and no-link.
    choices = list(distribution.choices)
    if not choices:
        raise AuthorityFailure("EMPTY_LOCAL_OUTCOME_SPACE")
    probabilities = [float(choice.q) for choice in choices]
    expected = 1.0 / len(choices)
    if any(
        not math.isclose(
            value, expected, rel_tol=0.0, abs_tol=1e-12
        )
        for value in probabilities
    ):
        raise AuthorityFailure("NON_UNIFORM_LOCAL_WORLD_MASS")
    empty = [choice for choice in choices if choice.link_id is None]
    if len(empty) != 1:
        raise AuthorityFailure("NO_LINK_NOT_EXACTLY_ONCE")
    return {
        "target_atom_id": str(distribution.target_atom_id),
        "choice_count": len(choices),
        "relation_count": len(choices) - 1,
        "choice_link_ids": [choice.link_id for choice in choices],
        "q": probabilities,
        "empty_probability": expected,
    }


def build_state(
    pairwise_example: Mapping[str, Any],
    task: str,
    hop: int,
    topology: str,
    config: Mapping[str, Any],
    nli_fn: Any,
    frame_validator: Any,
) -> Dict[str, Any]:
    """Build one alpha- and seed-independent Uniform-PWAL state."""

    # Definitions 2 and 4: construct each candidate's source--target trace and
    # complete compatible atom-link inventory before drawing any world.
    cfg = solver.validate_fixed_config(config, variant="full")
    components = pairwise_example.get("components")
    if not isinstance(components, Mapping):
        raise AuthorityFailure("PAIRWISE_COMPONENTS_MISSING")
    prepared: Dict[str, List[List[Dict[str, Any]]]] = {
        "A": [],
        "B": [],
    }
    trace_count = 0
    distribution_count = 0
    no_link_choice_count = 0
    zero_relation_target_count = 0
    for candidate in ("A", "B"):
        candidate_groups = components.get(candidate)
        if not isinstance(candidate_groups, Sequence):
            raise AuthorityFailure(
                "PAIRWISE_CANDIDATE_GROUPS_MISSING:{}".format(candidate)
            )
        for group_index, group in enumerate(candidate_groups):
            prepared_group: List[Dict[str, Any]] = []
            for segment_index, segment in enumerate(group):
                source_logic = segment["source_logic"]
                target_logic = segment["target_logic"]
                context = segment["source_texts"]
                target_value = segment["target_text"]
                trace = solver.build_source_target_trace(
                    source_logic=source_logic,
                    target_logic=target_logic,
                    source_texts=context,
                    target_text=target_value,
                    nli_fn=nli_fn,
                    frame_validator=frame_validator,
                )
                target_ids = tuple(
                    sorted(
                        str(value)
                        for value in solver.unmatched_target_atom_ids(trace)
                    )
                )
                distributions = (
                    # Definition 9: one local alternative space per unmatched
                    # target; exact matches are already fixed in the trace.
                    solver.build_per_target_categorical_distributions(
                        trace.rnli_candidate_links,
                        config,
                        target_atom_ids=target_ids,
                    )
                )
                if set(distributions) != set(target_ids):
                    raise AuthorityFailure(
                        "UNMATCHED_TARGET_DISTRIBUTION_MISMATCH"
                    )
                audits = [
                    _distribution_audit(distributions[key])
                    for key in sorted(distributions)
                ]
                distribution_count += len(audits)
                no_link_choice_count += len(audits)
                zero_relation_target_count += sum(
                    item["relation_count"] == 0 for item in audits
                )
                source_seed_value = context
                source_seed_texts = (
                    list(source_seed_value)
                    if isinstance(source_seed_value, (list, tuple))
                    else [source_seed_value]
                )
                prepared_group.append(
                    {
                        "trace": trace,
                        "distributions": distributions,
                        "distribution_audit": audits,
                        "source_seed_texts": source_seed_texts,
                        "target_value": target_value,
                        "role": segment.get("role", ""),
                        "group_index": group_index,
                        "segment_index": segment_index,
                    }
                )
                trace_count += 1
            prepared[candidate].append(prepared_group)
    candidate_inventory = {
        candidate: [
            {
                "candidate_link_ids": [
                    link.link_id
                    for link in segment[
                        "trace"
                    ].rnli_candidate_links
                ],
                "exact_links": [
                    [link.source_atom_id, link.target_atom_id]
                    for link in segment["trace"].exact_match_links
                ],
            }
            for group in prepared[candidate]
            for segment in group
        ]
        for candidate in ("A", "B")
    }
    inventory_payload = solver.normalize_seed_text(
        candidate_inventory
    ).encode("utf-8")
    inventory_digest = hashlib.sha256(inventory_payload).hexdigest()
    invalid = any(
        not segment["trace"].trace_complete
        or segment["trace"].degenerate
        for candidate in ("A", "B")
        for group in prepared[candidate]
        for segment in group
    )
    return {
        "prepared": prepared,
        "candidate_inventory": candidate_inventory,
        "candidate_inventory_sha256": inventory_digest,
        "candidate_link_count": sum(
            len(segment["candidate_link_ids"])
            for candidate in candidate_inventory.values()
            for segment in candidate
        ),
        "exact_link_count": sum(
            len(segment["exact_links"])
            for candidate in candidate_inventory.values()
            for segment in candidate
        ),
        "trace_count": trace_count,
        "categorical_distribution_count": distribution_count,
        "no_link_choice_count": no_link_choice_count,
        "zero_relation_target_count": zero_relation_target_count,
        "invalid": invalid,
        "cfg": cfg,
        "config": dict(config),
        "config_seed": solver.sampling_seed_key(config),
        "task": task,
        "hop": int(hop),
        "topology": topology,
        "split": str(pairwise_example.get("split", "")),
        "task_id": str(pairwise_example.get("task_id", task)),
        "example_id": pairwise_example.get(
            "example_id", pairwise_example.get("id", "")
        ),
        "world_mass": WORLD_MASS,
    }


def sample_world_components(
    state: Mapping[str, Any],
    global_seed: int,
    k: int,
    alpha: float,
    solve=solver.solve_world_from_trace,
) -> Dict[str, List[Tuple[float, float]]]:
    """Draw the deterministic world stream used by nested K prefixes."""

    # Definition 9's i.i.d. Monte Carlo worlds use stable per-segment seeds so
    # K={10,20,50,100,200} are prefixes of one shared stream.
    if state.get("invalid"):
        raise AuthorityFailure("FORMAL_SAMPLING_STATE_INVALID")
    if state.get("world_mass") != WORLD_MASS:
        raise AuthorityFailure("SAMPLING_STATE_NOT_UNIFORM")
    seeded: Dict[
        str, List[List[Tuple[Mapping[str, Any], int]]]
    ] = {"A": [], "B": []}
    for candidate in ("A", "B"):
        for group in state["prepared"][candidate]:
            seeded_group: List[
                Tuple[Mapping[str, Any], int]
            ] = []
            for segment in group:
                segment_seed = solver.stable_seed_int(
                    int(global_seed),
                    state["task"],
                    state["split"],
                    state["task_id"],
                    state["example_id"],
                    int(state["hop"]),
                    state["topology"],
                    state["config_seed"],
                    segment["source_seed_texts"],
                    segment["target_value"],
                    segment["role"],
                )
                seeded_group.append((segment, segment_seed))
            seeded[candidate].append(seeded_group)
    output: Dict[str, List[Tuple[float, float]]] = {
        "A": [],
        "B": [],
    }
    for world_id in range(int(k)):
        for candidate in ("A", "B"):
            total_slope = 0.0
            total_satisfaction = 0.0
            for group in seeded[candidate]:
                segment_results = []
                for segment, segment_seed in group:
                    rng = random.Random(
                        solver.stable_seed_int(
                            segment_seed, "world", world_id
                        )
                    )
                    active = solver.sample_categorical_world(
                        segment["distributions"], rng
                    )
                    result = solve(
                        segment["trace"],
                        active,
                        world_id=world_id,
                    )
                    segment_results.append(result)
                group_world = solver.combine_segment_worlds(
                    segment_results, float(alpha), world_id
                )
                if (
                    group_world.invalid
                    or math.isnan(group_world.rho)
                ):
                    raise AuthorityFailure("INVALID_SAMPLED_WORLD")
                total_slope += float(
                    group_world.logical_tension
                ) / float(group_world.effective_max_tension)
                total_satisfaction += float(
                    group_world.satisfaction_ratio
                )
            output[candidate].append(
                (total_slope, total_satisfaction)
            )
    return output


def evaluate_components(
    components: Mapping[str, Sequence[Sequence[float]]],
    alpha: float,
    k: int,
) -> Dict[str, Any]:
    # Definition 9: average the first K world resistances for each candidate,
    # then apply the pipeline's lower-score/tie decision rule.
    a_rho = [
        float(alpha) * float(item[0]) - float(item[1])
        for item in components["A"][: int(k)]
    ]
    b_rho = [
        float(alpha) * float(item[0]) - float(item[1])
        for item in components["B"][: int(k)]
    ]
    if len(a_rho) != int(k) or len(b_rho) != int(k):
        raise AuthorityFailure("SHORT_WORLD_COMPONENT_STREAM")
    expected_a = sum(a_rho) / int(k)
    expected_b = sum(b_rho) / int(k)
    pred = solver.pairwise_prediction(expected_a, expected_b)
    wins_a = sum(
        left < right for left, right in zip(a_rho, b_rho)
    )
    wins_b = sum(
        right < left for left, right in zip(a_rho, b_rho)
    )
    ties = int(k) - wins_a - wins_b
    return {
        "pred": pred,
        "expected_rho_a": expected_a,
        "expected_rho_b": expected_b,
        "rho_margin_b_minus_a": expected_b - expected_a,
        "absolute_resistance_margin": abs(expected_b - expected_a),
        "p_A_win": wins_a / int(k),
        "p_B_win": wins_b / int(k),
        "p_tie": ties / int(k),
        "is_tie": int(pred == 3),
        "is_invalid": 0,
    }


def component_bits_equal(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    k: int,
) -> bool:
    for candidate in ("A", "B"):
        values_left = left.get(candidate, [])
        values_right = right.get(candidate, [])
        if len(values_left) < k or len(values_right) < k:
            return False
        for item_left, item_right in zip(
            values_left[:k], values_right[:k]
        ):
            if struct.pack(
                "<dd", float(item_left[0]), float(item_left[1])
            ) != struct.pack(
                "<dd", float(item_right[0]), float(item_right[1])
            ):
                return False
    return True


def inventory_hash(state: Mapping[str, Any]) -> str:
    return str(state.get("candidate_inventory_sha256", ""))


__all__ = [
    "AuthorityFailure",
    "build_state",
    "component_bits_equal",
    "evaluate_components",
    "inventory_hash",
    "sample_world_components",
]
