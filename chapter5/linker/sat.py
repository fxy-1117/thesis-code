"""Deterministic Exact-SAT classification for one atom-link world."""

from typing import Any, Dict, List, Mapping, Sequence, Tuple

from pysat.solvers import Solver

LABELS: Tuple[str, ...] = ("ent", "con", "neu", "invalid")
LABEL_TO_INDEX = {label: index for index, label in enumerate(LABELS)}


def _literal(symbol_to_int: Dict[str, int], symbol: str) -> int:
    raw_symbol = str(symbol)
    negative = raw_symbol.startswith("~")
    base = raw_symbol.lstrip("~")
    if base not in symbol_to_int:
        symbol_to_int[base] = len(symbol_to_int) + 1
    value = int(symbol_to_int[base])
    return -value if negative else value


def _selected_link_ids(
    targets: Sequence[Mapping[str, Any]], vector: Sequence[int]
) -> Tuple[str, ...]:
    if len(targets) != len(vector):
        raise ValueError("SAT world choice vector/target count mismatch")
    active: List[str] = []
    for target, raw_index in zip(targets, vector):
        choices = list(target["choices"])
        index = int(raw_index)
        if index not in range(len(choices)):
            raise ValueError("SAT world choice lies outside legal inventory")
        link_id = choices[index].get("link_id")
        if link_id is not None:
            active.append(str(link_id))
    if len(active) != len(set(active)):
        raise RuntimeError("SAT world contains duplicate active link IDs")
    return tuple(sorted(active))


def _base_clauses(
    trace: Any,
    targets: Sequence[Mapping[str, Any]],
    vector: Sequence[int],
) -> List[List[int]]:
    if not bool(trace.trace_complete) or bool(trace.degenerate):
        raise RuntimeError("SAT classifier received an incomplete trace")
    clauses = [list(map(int, clause)) for clause in trace.source_clauses]
    symbol_to_int = {
        str(symbol): int(value) for symbol, value in trace.symbol_to_int.items()
    }

    for link in trace.exact_match_links:
        source_lit = _literal(symbol_to_int, str(link.source_atom_id))
        target_lit = _literal(symbol_to_int, str(link.target_atom_id))
        clauses.append([-source_lit, target_lit])
        clauses.append([source_lit, -target_lit])

    active = set(_selected_link_ids(targets, vector))
    candidates = {
        str(link.link_id): link for link in trace.rnli_candidate_links
    }
    unknown = active.difference(candidates)
    if unknown:
        raise RuntimeError(f"SAT world contains unknown learned links: {sorted(unknown)}")
    for link_id in sorted(active):
        link = candidates[link_id]
        source_lit = _literal(symbol_to_int, str(link.source_atom_id))
        target_lit = _literal(symbol_to_int, str(link.target_atom_id))
        if str(link.relation_type) == "entailment":
            clauses.append([-source_lit, target_lit])
        elif str(link.relation_type) == "contradiction":
            clauses.append([-source_lit, -target_lit])
        else:
            raise RuntimeError(
                f"active learned SAT link has invalid relation: {link.relation_type}"
            )
    return clauses


def classify_trace(
    trace: Any,
    targets: Sequence[Mapping[str, Any]],
    vector: Sequence[int],
) -> Tuple[int, int]:
    """Return ``(label_index, SAT calls)`` for one exact world.

    ``B_w`` is checked first.  If consistent, ``B_w & Phi_T`` distinguishes
    contradiction.  Entailment of the full target CNF is then checked clause
    by clause using assumptions that falsify the whole clause.  This is
    equivalent to checking ``B_w & not Phi_T`` without incorrectly negating
    the target CNF one clause at a time.
    """

    base = _base_clauses(trace, targets, vector)
    target = [list(map(int, clause)) for clause in trace.target_clauses]
    return classify_clauses(base, target)


def classify_clauses(base, target):
    """Classify a CNF world and target, returning label index and SAT calls."""
    calls = 0
    with Solver(name="g3", bootstrap_with=base) as base_solver:
        calls += 1
        if not base_solver.solve():
            return LABEL_TO_INDEX["invalid"], calls

        with Solver(name="g3", bootstrap_with=[*base, *target]) as target_solver:
            calls += 1
            if not target_solver.solve():
                return LABEL_TO_INDEX["con"], calls

        entailed = True
        for clause in target:
            calls += 1
            if base_solver.solve(assumptions=[-int(literal) for literal in clause]):
                entailed = False
                break
        return (
            LABEL_TO_INDEX["ent"] if entailed else LABEL_TO_INDEX["neu"],
            calls,
        )
