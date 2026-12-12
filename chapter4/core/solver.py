"""Authoritative single-file Uniform-PWAL solver.

This module contains the complete readable MaxSAT, link-inventory, categorical
world, and pairwise expected-resistance implementation used by the paper.
All semantics-affecting choices are fixed. Named analyses may vary K and seed
or isolate the resistance coefficient, no-link outcome, and negative guard;
the main comparison uses the reported score unchanged.
"""

# Paper implementation map:
# - Definitions 2--4: source/target traces and exact/NLI-derived atom links.
# - Definitions 5--7: weighted clauses, base/forced Partial MaxSAT, target
#   witness, and logical resistance.
# - Definitions 8--9: Top-Link and PWAL categorical worlds/Monte Carlo.
# - Pipeline overview: lower resistance wins; equality within 1e-12 is a tie.

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from decimal import Decimal
from functools import lru_cache
import hashlib
import math
import random
import re
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from pysat.examples.rc2 import RC2
from pysat.formula import WCNF
from sympy import Symbol, false, sympify, true
from sympy.logic.boolalg import And, Not, Or, to_cnf

from chapter3 import amr_translator as _translator


TOPOLOGY = "CHAIN_FW"
WORLD_MASS = "uniform"
EXACT_MATCH_MODE = "all"
CANDIDATE_RETRIEVAL_MODE = "all_pairs"
PAIRWISE_TIE_ATOL = 1e-12
NO_LINK_SEMANTICS = "explicit_uniform_category"
PREDICTION_INVALID = 0
PREDICTION_A = 1
PREDICTION_B = 2
PREDICTION_TIE = 3
EXPERIMENT_VARIANTS = (
    "full",
    "without_no_link",
    "without_negative_guard",
)
INVALID_RAW_TENSION = 99999.0
INVALID_RAW_CAPACITY = 1.0

class SolverInputError(ValueError):
    """Raised when a cached logical representation is structurally invalid."""

@dataclass(frozen=True)
class RNLICandidateLink:
    link_id: str
    source_atom_id: str
    target_atom_id: str
    source_text: str
    target_text: str
    relation_type: str
    nli_confidence_p: float
    nli_confidence_raw: float
    bge_similarity: float
    source_prompt: str
    target_prompt: str
    selected_in_bnli: bool = False

@dataclass(frozen=True)
class ExactMatchLink:
    source_atom_id: str
    target_atom_id: str
    source_text: str
    target_text: str

@dataclass
class SegmentTrace:
    source_atoms: List[Dict[str, Any]]
    target_atoms: List[Dict[str, Any]]
    source_clauses: List[List[int]]
    target_clauses: List[List[int]]
    rnli_candidate_links: List[RNLICandidateLink]
    exact_match_links: List[ExactMatchLink]
    source_texts: List[str]
    target_text: str
    context_input: Any
    degenerate: bool
    trace_complete: bool
    early_return_reason: Optional[str]
    early_return_stage: Optional[str]
    symbol_to_int: Dict[str, int] = field(default_factory=dict)
    atom_scores_100: Dict[str, float] = field(default_factory=dict)

@dataclass(frozen=True)
class CategoricalChoice:
    link_id: Optional[str]
    q: float
    raw: float
    p: float = 0.0
    relation_type: str = 'no-link'

@dataclass(frozen=True)
class TargetDistribution:
    target_atom_id: str
    choices: List[CategoricalChoice]
    eligible_link_ids: Tuple[str, ...]

@dataclass(frozen=True)
class WorldResult:
    world_id: int
    active_link_ids: Tuple[str, ...]
    logical_tension: float
    effective_max_tension: float
    satisfied_target_clause_count: int
    target_clause_count: int
    satisfaction_ratio: float
    world_label: Optional[str] = None
    degenerate: bool = False
    invalid: bool = False
    early_return_reason: Optional[str] = None
    early_return_stage: Optional[str] = None

def _normalize_p(value: Any) -> float:
    p = float(value)
    if not math.isfinite(p):
        raise ValueError(f'probability must be finite, got {value!r}')
    if p > 1.0:
        p /= 100.0
    return max(0.0, min(1.0, p))

@lru_cache(maxsize=1024)
def _floor_weight(p: float) -> int:
    # Apply Definition 4.2 to the recorded decimal confidence, not its binary expansion.
    numerator, denominator = Decimal(str(p)).as_integer_ratio()
    return max(1, 100 * numerator // denominator)


def _weight_from_probability(link: RNLICandidateLink) -> int:
    """Return the fixed confidence-derived integer WCNF weight."""
    return _floor_weight(_normalize_p(link.nli_confidence_p))

# Pipeline overview: compare the two candidate scores only after each candidate
# has independently received its Top-Link or PWAL resistance score.
def pairwise_prediction(
    score_a: float,
    score_b: float,
    *,
    tie_atol: float = PAIRWISE_TIE_ATOL,
) -> int:
    """Return the lower-resistance candidate, tying within the fixed tolerance."""

    left = float(score_a)
    right = float(score_b)
    tolerance = float(tie_atol)
    if not math.isfinite(left) or not math.isfinite(right):
        raise ValueError("pairwise scores must be finite")
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tie_atol must be a finite non-negative value")
    if abs(left - right) <= tolerance:
        return PREDICTION_TIE
    return PREDICTION_A if left < right else PREDICTION_B


class _SymbolTable:

    def __init__(self) -> None:
        self.symbol_to_int: Dict[str, int] = {}
        self.next_int_id = 1

    def lit(self, sym_name: str) -> int:
        is_neg = str(sym_name).startswith('~')
        raw_name = str(sym_name).lstrip('~')
        if raw_name not in self.symbol_to_int:
            self.symbol_to_int[raw_name] = self.next_int_id
            self.next_int_id += 1
        return -self.symbol_to_int[raw_name] if is_neg else self.symbol_to_int[raw_name]

# Definitions 1--2 require the fixed SymPy CNF conversion.  The returned list
# retains clause occurrences because witness counting is clause-based.
def _formula_to_clauses(formula: str, locals_map: Mapping[str, Symbol], symbols: _SymbolTable) -> List[List[int]]:
    try:
        expr = sympify(str(formula or 'True'), locals=dict(locals_map))
    except Exception as exc:
        raise SolverInputError(f'Could not parse formula {formula!r}: {exc}') from exc
    if expr is True or expr == true:
        return []
    if expr is False or expr == false:
        return [[]]
    allowed_symbols = set(locals_map.values())
    unknown_symbols = sorted((str(symbol) for symbol in expr.free_symbols - allowed_symbols), key=str)
    if unknown_symbols:
        raise SolverInputError(f"formula contains variables without atoms: {', '.join(unknown_symbols)}.")
    try:
        cnf = to_cnf(expr, simplify=False)
    except Exception as exc:
        raise SolverInputError(f'Could not convert formula to CNF: {exc}') from exc
    if cnf == true:
        return []
    if cnf == false:
        return [[]]
    clauses = []
    cnf_args = cnf.args if cnf.func is And else (cnf,)
    for arg in cnf_args:
        if arg == true:
            continue
        if arg == false:
            clauses.append([])
            continue
        sub_args = arg.args if arg.func is Or else (arg,)
        clause = []
        tautology = False
        for lit in sub_args:
            if lit == true:
                tautology = True
                break
            if lit == false:
                continue
            if isinstance(lit, Symbol):
                signed_lit = symbols.lit(str(lit))
            elif lit.func is Not and len(lit.args) == 1 and isinstance(lit.args[0], Symbol):
                signed_lit = -symbols.lit(str(lit.args[0]))
            else:
                raise SolverInputError(f'Unsupported literal in CNF: {lit!r}.')
            if -signed_lit in clause:
                tautology = True
                break
            if signed_lit not in clause:
                clause.append(signed_lit)
        if not tautology:
            clauses.append(clause)
    return clauses

def _deduplicate_atoms_by_symbol(atoms: Sequence[Dict[str, Any]], *, side: str) -> List[Dict[str, Any]]:
    deduped: List[Dict[str, Any]] = []
    seen_text: Dict[str, str] = {}
    for atom in atoms:
        sym_name = str(atom.get('sym', ''))
        text_val = str(atom.get('resolved', atom.get('text', atom.get('raw', ''))))
        previous_text = seen_text.get(sym_name)
        if previous_text is None:
            seen_text[sym_name] = text_val
            deduped.append(atom)
        elif previous_text != text_val:
            raise SolverInputError(f'{side} symbol {sym_name!r} has conflicting verbalizations: {previous_text!r} vs {text_val!r}.')
    return deduped

# Definition 9: each unmatched target atom has one local categorical space
# containing every non-neutral link plus the explicit no-link outcome.
def build_per_target_categorical_distributions(
    rnli_candidate_links: Sequence[RNLICandidateLink],
    config: Mapping[str, Any],
    *,
    target_atom_ids: Optional[Iterable[str]] = None,
) -> Dict[str, TargetDistribution]:
    """Build one uniform no-link/link choice set for every unmatched target."""

    validate_fixed_config(config, variant=str(config.get("variant", "full")))
    no_link_enabled = config.get("no_link_enabled") is True
    by_target: Dict[str, List[RNLICandidateLink]] = defaultdict(list)
    for link in rnli_candidate_links:
        if link.relation_type not in ('entailment', 'contradiction'):
            raise ValueError(f'RNLI active candidate must be non-neutral, got {link.relation_type!r}')
        by_target[link.target_atom_id].append(link)
    out: Dict[str, TargetDistribution] = {}
    target_ids = set(by_target)
    if target_atom_ids is not None and no_link_enabled:
        target_ids.update((str(target_atom_id) for target_atom_id in target_atom_ids))
    for target_atom_id in sorted(target_ids):
        links = by_target[target_atom_id]
        eligible = sorted(
            links,
            key=lambda link: (
                str(link.target_atom_id),
                str(link.source_atom_id),
                str(link.relation_type),
                str(link.link_id),
            ),
        )
        candidate_raw = [1.0 for _ in eligible]
        no_link_raw = 1.0 if no_link_enabled else 0.0
        denom = no_link_raw + sum(candidate_raw)
        if denom <= 0.0:
            raise ValueError(f'target {target_atom_id!r} has no positive categorical mass')
        choices: List[CategoricalChoice] = []
        if no_link_enabled:
            choices.append(CategoricalChoice(link_id=None, q=no_link_raw / denom, raw=no_link_raw))
        for i, link in enumerate(eligible):
            choices.append(CategoricalChoice(link_id=link.link_id, q=candidate_raw[i] / denom, raw=candidate_raw[i], p=0.0, relation_type=link.relation_type))
        assert abs(sum((choice.q for choice in choices)) - 1.0) <= 1e-08
        assert all((choice.q >= -1e-12 for choice in choices))
        out[target_atom_id] = TargetDistribution(target_atom_id=target_atom_id, choices=choices, eligible_link_ids=tuple((link.link_id for link in eligible)))
    return out

def unmatched_target_atom_ids(trace: SegmentTrace) -> Tuple[str, ...]:
    exact_targets = {str(link.target_atom_id) for link in trace.exact_match_links}
    return tuple(sorted((str(atom['sym']) for atom in trace.target_atoms if 'sym' in atom and str(atom['sym']) not in exact_targets)))

# Definition 9: target-wise choices are sampled independently, while the
# resulting active links are evaluated jointly with the fixed formulae.
def sample_categorical_world(distributions: Mapping[str, TargetDistribution], rng: random.Random) -> Tuple[str, ...]:
    """Sample one active RNLI link per target at most."""
    active: List[str] = []
    seen_targets = set()
    for target_atom_id in sorted(distributions):
        dist = distributions[target_atom_id]
        if target_atom_id in seen_targets:
            raise AssertionError(f'duplicate target distribution: {target_atom_id}')
        seen_targets.add(target_atom_id)
        if len(dist.choices) == 1 and dist.choices[0].link_id is None and (abs(dist.choices[0].q - 1.0) <= 1e-12):
            chosen = dist.choices[0]
        else:
            draw = rng.random()
            acc = 0.0
            chosen = dist.choices[0]
            for choice in dist.choices:
                acc += choice.q
                if draw <= acc:
                    chosen = choice
                    break
        if chosen.link_id is not None:
            if chosen.link_id not in dist.eligible_link_ids:
                raise AssertionError(f'sampled link outside eligible RNLI set: {chosen.link_id}')
            active.append(chosen.link_id)
    if len(active) != len(set(active)):
        raise AssertionError('sampled duplicate active RNLI link')
    return tuple(sorted(active))

def _model_lit_true(model: Optional[List[int]], lit: int) -> bool:
    var_id = abs(lit)
    if model is None or var_id <= 0 or var_id > len(model):
        return False
    assigned = model[var_id - 1]
    return assigned > 0 if lit > 0 else assigned < 0

# Definition 5: exact matches contribute both implication directions at the
# fixed maximum weight and are active in every world.
def _add_exact_match_clauses(wcnf_base: WCNF, wcnf_forced: WCNF, trace: SegmentTrace, lit: Callable[[str], int]) -> Tuple[float, List[Tuple[List[int], int]]]:
    max_soft = 0.0
    semantic: List[Tuple[List[int], int]] = []
    for link in trace.exact_match_links:
        p_lit = lit(link.source_atom_id)
        h_lit = lit(link.target_atom_id)
        wcnf_base.append([-p_lit, h_lit], weight=100)
        wcnf_forced.append([-p_lit, h_lit], weight=100)
        wcnf_base.append([p_lit, -h_lit], weight=100)
        wcnf_forced.append([p_lit, -h_lit], weight=100)
        semantic.append(([-p_lit, h_lit], 100))
        semantic.append(([p_lit, -h_lit], 100))
        max_soft += 100.0
    return (max_soft, semantic)

# Definition 5: an active entailment or contradiction link contributes its
# confidence-weighted semantic clause to both MaxSAT instances.
def _add_active_rnli_clauses(
    wcnf_base: WCNF,
    wcnf_forced: WCNF,
    trace: SegmentTrace,
    active_link_ids: Iterable[str],
    lit: Callable[[str], int],
) -> Tuple[float, List[Tuple[List[int], int]]]:
    active = set(active_link_ids)
    by_id = {link.link_id: link for link in trace.rnli_candidate_links}
    unknown = sorted(active - set(by_id))
    if unknown:
        raise KeyError(f'active links must be RNLI candidates only: {unknown}')
    max_soft = 0.0
    semantic: List[Tuple[List[int], int]] = []
    for link in trace.rnli_candidate_links:
        if link.link_id not in active:
            continue
        p_lit = lit(link.source_atom_id)
        h_lit = lit(link.target_atom_id)
        weight = _weight_from_probability(link)
        if link.relation_type == 'entailment':
            wcnf_base.append([-p_lit, h_lit], weight=weight)
            wcnf_forced.append([-p_lit, h_lit], weight=weight)
            semantic.append(([-p_lit, h_lit], weight))
        elif link.relation_type == 'contradiction':
            wcnf_base.append([-p_lit, -h_lit], weight=weight)
            wcnf_forced.append([-p_lit, -h_lit], weight=weight)
            semantic.append(([-p_lit, -h_lit], weight))
        else:
            raise ValueError(f'active RNLI link must be entailment/contradiction, got {link.relation_type!r}')
        max_soft += float(weight)
    return (max_soft, semantic)

def solve_world_from_trace(
    segment_trace: SegmentTrace,
    active_link_ids: Iterable[str],
    world_id: int = 0,
    *,
    negative_guard: bool = True,
) -> WorldResult:
    """Directly build and solve a WCNF world from a completed SegmentTrace."""
    active_link_ids = tuple(sorted(active_link_ids))
    if not segment_trace.trace_complete or segment_trace.degenerate:
        return WorldResult(world_id=world_id, active_link_ids=tuple(sorted(active_link_ids)), logical_tension=INVALID_RAW_TENSION, effective_max_tension=INVALID_RAW_CAPACITY, satisfied_target_clause_count=0, target_clause_count=max(1, len(segment_trace.target_clauses)), satisfaction_ratio=0.0, degenerate=True, invalid=True, early_return_reason=segment_trace.early_return_reason, early_return_stage=segment_trace.early_return_stage)
    symbol_to_int = dict(segment_trace.symbol_to_int)

    def lit(sym_name: str) -> int:
        raw = str(sym_name).lstrip('~')
        if raw not in symbol_to_int:
            symbol_to_int[raw] = len(symbol_to_int) + 1
        value = symbol_to_int[raw]
        return -value if str(sym_name).startswith('~') else value
    # Definition 6: source clauses are hard in both instances; target clauses
    # are hard only in the forced instance.
    wcnf_base = WCNF()
    wcnf_forced = WCNF()
    for clause in segment_trace.source_clauses:
        wcnf_base.append(list(clause), weight=None)
        wcnf_forced.append(list(clause), weight=None)
    for clause in segment_trace.target_clauses:
        wcnf_forced.append(list(clause), weight=None)
    # Definition 6: unit-weight target inertia belongs to optimization but is
    # deliberately excluded from the semantic-cost difference below.
    for atom in segment_trace.target_atoms:
        h_lit = lit(atom['sym'])
        wcnf_base.append([-h_lit], weight=1)
        wcnf_forced.append([-h_lit], weight=1)
    exact_max, exact_semantic = _add_exact_match_clauses(wcnf_base, wcnf_forced, segment_trace, lit)
    rnli_max, rnli_semantic = _add_active_rnli_clauses(
        wcnf_base, wcnf_forced, segment_trace, active_link_ids, lit
    )
    max_soft_tension = exact_max + rnli_max
    semantic_soft_clauses = exact_semantic + rnli_semantic
    # Definition 6: solve the base and target-forced Partial MaxSAT instances
    # separately, using the solver's returned optimum assignment in each.
    with RC2(wcnf_base) as rc2_base:
        model_base = rc2_base.compute()
        if model_base is None:
            return WorldResult(world_id=world_id, active_link_ids=tuple(sorted(active_link_ids)), logical_tension=INVALID_RAW_TENSION, effective_max_tension=INVALID_RAW_CAPACITY, satisfied_target_clause_count=0, target_clause_count=max(1, len(segment_trace.target_clauses)), satisfaction_ratio=0.0, degenerate=True, invalid=True, early_return_reason='base_unsat', early_return_stage='rc2_base')
    with RC2(wcnf_forced) as rc2_forced:
        model_forced = rc2_forced.compute()
        if model_forced is None:
            return WorldResult(world_id=world_id, active_link_ids=tuple(sorted(active_link_ids)), logical_tension=INVALID_RAW_TENSION, effective_max_tension=INVALID_RAW_CAPACITY, satisfied_target_clause_count=0, target_clause_count=max(1, len(segment_trace.target_clauses)), satisfaction_ratio=0.0, degenerate=True, invalid=True, early_return_reason='forced_unsat', early_return_stage='rc2_forced')
    model_forced_set = set(model_forced)

    # Definition 6, SemCost: sum violated semantic clause occurrences only.
    # Inertia is intentionally absent, matching the paper's worked example.
    def semantic_penalty(model_set: set) -> float:
        return float(sum((weight for clause, weight in semantic_soft_clauses if not any((literal in model_set for literal in clause)))))
    tension = semantic_penalty(model_forced_set) - semantic_penalty(set(model_base))
    model_base_set = set(model_base)
    supported_target_literals = set()

    def record_supported_literal(target_lit: int) -> None:
        supported_target_literals.add(int(target_lit))
    active_ids = set(active_link_ids)
    for link in segment_trace.exact_match_links:
        p_lit = lit(link.source_atom_id)
        h_lit = lit(link.target_atom_id)
        if p_lit in model_base_set:
            record_supported_literal(h_lit)
        elif -p_lit in model_base_set:
            record_supported_literal(-h_lit)
    for link in segment_trace.rnli_candidate_links:
        if link.link_id not in active_ids:
            continue
        p_lit = lit(link.source_atom_id)
        h_lit = lit(link.target_atom_id)
        if link.relation_type == 'entailment' and p_lit in model_base_set:
            record_supported_literal(h_lit)
        elif link.relation_type == 'contradiction' and p_lit in model_base_set:
            record_supported_literal(-h_lit)
    # Definition 7: witness is measured on target-clause occurrences in the
    # base optimum; the negative guard admits only link-supported negatives.
    satisfied = 0
    total = len(segment_trace.target_clauses) if segment_trace.target_clauses else 1
    for clause in segment_trace.target_clauses:
        is_satisfied = False
        for clause_lit in clause:
            if clause_lit > 0 and _model_lit_true(model_base, clause_lit):
                is_satisfied = True
            elif clause_lit < 0 and _model_lit_true(model_base, clause_lit):
                if not negative_guard or clause_lit in supported_target_literals:
                    is_satisfied = True
            if is_satisfied:
                break
        if is_satisfied:
            satisfied += 1
    fallback_max = len({atom['sym'] for atom in segment_trace.target_atoms}) * 100.0
    # Definition 7: normalize semantic cost by active-link capacity, falling
    # back to target-atom capacity when a world has no semantic link weight.
    effective_max = max_soft_tension if max_soft_tension > 0 else fallback_max
    ratio = satisfied / total
    return WorldResult(world_id=world_id, active_link_ids=tuple(sorted(active_link_ids)), logical_tension=float(tension), effective_max_tension=float(effective_max), satisfied_target_clause_count=int(satisfied), target_clause_count=int(total), satisfaction_ratio=float(ratio), degenerate=False, invalid=False)


ATOM_LINK_POLARITY_MODE = "unsigned-base-atom"
EXACT_MATCH_POLICY = "normalized-base-surface-text"
NLI_PROMPT_MODE = "atom_only"
EVENT_FRAGMENT_KINDS = frozenset({"event-role-fact", "scope-residual-fact"})
_X_VAR_RE = re.compile(r"\bx[1-9]\d*\b")
_ARITY_BY_KIND = {
    "unary": 1,
    "dyadic": 2,
    "triple": 3,
    "opaque": 2,
}


NLIFunction = Callable[[str, str], Sequence[Any]]
FrameValidator = Callable[[Mapping[str, Any]], Any]


def _as_frames(value: Any, *, side: str) -> List[Mapping[str, Any]]:
    """Flatten the cache loader's mapping/list nesting without conversion."""

    if isinstance(value, Mapping):
        return [value]
    if isinstance(value, (list, tuple)):
        output: List[Mapping[str, Any]] = []
        for item in value:
            output.extend(_as_frames(item, side=side))
        return output
    raise SolverInputError(
        f"{side} must contain release-translator frame mapping(s), got "
        f"{type(value).__name__}."
    )


def _formula_atom_ids(node: Mapping[str, Any]) -> set[str]:
    op = str(node.get("op", ""))
    if op in {"true", "false"}:
        return set()
    if op == "atom":
        return {str(node.get("id", ""))}
    if op == "not":
        arg = node.get("arg")
        if not isinstance(arg, Mapping):
            raise SolverInputError("formula 'not' node must contain a mapping arg")
        return _formula_atom_ids(arg)
    if op in {"and", "or"}:
        args = node.get("args")
        if not isinstance(args, list):
            raise SolverInputError(f"formula {op!r} node must contain an args list")
        out: set[str] = set()
        for arg in args:
            if not isinstance(arg, Mapping):
                raise SolverInputError(f"formula {op!r} argument must be a mapping")
            out.update(_formula_atom_ids(arg))
        return out
    if op == "implies":
        antecedent = node.get("antecedent")
        consequent = node.get("consequent")
        if not isinstance(antecedent, Mapping) or not isinstance(consequent, Mapping):
            raise SolverInputError("formula 'implies' requires mapping operands")
        return _formula_atom_ids(antecedent) | _formula_atom_ids(consequent)
    raise SolverInputError(f"unsupported release-translator formula operator: {op!r}")


def _formula_ast_to_string(node: Mapping[str, Any]) -> str:
    """Compile a validated release-translator AST to a SymPy-safe expression."""

    op = str(node.get("op", ""))
    if op == "true":
        return "True"
    if op == "false":
        return "False"
    if op == "atom":
        return str(node["id"])
    if op == "not":
        return f"~({_formula_ast_to_string(node['arg'])})"
    if op in {"and", "or"}:
        args = [_formula_ast_to_string(arg) for arg in node.get("args", [])]
        if not args:
            return "True" if op == "and" else "False"
        joiner = " & " if op == "and" else " | "
        return "(" + joiner.join(f"({arg})" for arg in args) + ")"
    if op == "implies":
        left = _formula_ast_to_string(node["antecedent"])
        right = _formula_ast_to_string(node["consequent"])
        return f"(~({left}) | ({right}))"
    raise SolverInputError(f"unsupported release-translator formula operator: {op!r}")


def _validate_frame_contract(
    frame: Mapping[str, Any],
    validator: FrameValidator,
) -> None:
    """Fail closed on stale/malformed frames without invoking a translator."""

    try:
        validator(frame)
    except Exception as exc:
        raise SolverInputError(
            "invalid release-translator frame: {}".format(exc)
        ) from exc
    atoms = frame.get("atoms")
    formula_ast = frame.get("formula_ast")

    ids: List[str] = []
    for index, atom in enumerate(atoms, start=1):
        atom_id = str(atom.get("id", ""))
        if _X_VAR_RE.fullmatch(atom_id) is None:
            raise SolverInputError(f"release-translator atom id must use xN notation: {atom_id!r}")
        ids.append(atom_id)
    if len(ids) != len(set(ids)):
        raise SolverInputError("release-translator frame contains duplicate atom ids")
    referenced = _formula_atom_ids(formula_ast)
    hidden = sorted(referenced - set(ids))
    unreachable = sorted(set(ids) - referenced)
    if hidden:
        raise SolverInputError(
            "release-translator formula references variables without atoms: " + ", ".join(hidden)
        )
    if unreachable:
        raise SolverInputError(
            "release-translator atoms are absent from the formula: " + ", ".join(unreachable)
        )


# Definition 2 input assembly: adapt one translator atom to the solver's edge
# record without changing its identity, surface, or Boolean occurrence.
def _edge_from_atom(
    atom: Mapping[str, Any],
    *,
    symbol_name: str,
    renamed_id: str,
    context: str,
    target_side: bool,
) -> Dict[str, Any]:
    base_surface = str(atom["verbalization"]).strip()
    expression = atom["expression"]
    atom_kind = str(expression["kind"])
    edge: Dict[str, Any] = {
        "sym": symbol_name,
        "frame_atom_id": str(atom["id"]),
        "renamed_id": renamed_id,
        "canonical_key": _translator.canonical_atom_key(expression),
        # The release translator deliberately restores surface exactness; canonical_key is
        # provenance only and must not silently change the baseline.
        "structured_exact": False,
        "exact_match_policy": EXACT_MATCH_POLICY,
        "base_surface_text": base_surface,
        "neural_surface_text": base_surface,
        "neural_link_eligible": True,
        # The release translator links unsigned positive base atoms. Negative occurrences are
        # represented only by `not(atom)` in formula_ast.
        "literal_sign": 1,
        "atom_link_polarity_mode": ATOM_LINK_POLARITY_MODE,
        "occurrence_polarity": "positive",
        "atom_kind": atom_kind,
        "event_fragment": False,
        "event_fragment_namespace": "",
        "fragment_role": "",
        "event_anchor_sha256": "",
        "event_group_sha256": "",
        "event_projection_id": "",
        "event_anchor_collision": False,
        "scope_qualified": False,
        "commitment": "",
        "scope_depth": 0,
        "scope_shape": (),
        "content_kind": "",
        "content_polarity": "",
        "content_scope_polarity": "",
        "arity": _ARITY_BY_KIND[atom_kind],
        "join_signature": str(expression.get("join_signature", "")),
        "surface_template_id": "",
        "audit_surface_text": base_surface,
    }
    if target_side:
        edge.update({"resolved": base_surface, "raw": base_surface})
    else:
        edge.update({"text": base_surface, "ctx": str(context)})
    return edge


# Definition 2: merge listed source statements by conjunction, preserving
# statement order and occurrence provenance before target links are built.
def _merge_reference_frames(
    logic_input: Any,
    context_input: Any,
    prefix: str,
    symbols: Any,
    *,
    target_side: bool,
    validator: FrameValidator,
) -> Tuple[List[Dict[str, Any]], List[List[int]]]:
    frames = _as_frames(logic_input, side="target" if target_side else "source")
    raw_contexts = (
        [str(item) for item in context_input]
        if isinstance(context_input, (list, tuple))
        else [str(context_input)]
    )
    if target_side:
        contexts = [""] * len(frames)
    elif len(raw_contexts) == len(frames):
        contexts = raw_contexts
    elif len(raw_contexts) == 1:
        contexts = raw_contexts * len(frames)
    else:
        # This matches the deterministic AMR fragment fallback: every fragment
        # sees the full source statement sequence, never a Python list repr.
        contexts = [" ".join(raw_contexts)] * len(frames)

    edges: List[Dict[str, Any]] = []
    clauses: List[List[int]] = []
    next_index = 0
    compiled: List[Tuple[str, Dict[str, Any]]] = []
    for frame, context in zip(frames, contexts):
        _validate_frame_contract(frame, validator)
        rename: Dict[str, str] = {}
        local_symbols: Dict[str, Any] = {}
        for atom in frame.get("atoms", []):
            next_index += 1
            renamed_id = f"x{next_index}"
            rename[str(atom["id"])] = renamed_id
            symbol_name = f"{prefix}_{renamed_id}"
            local_symbols[renamed_id] = Symbol(symbol_name)
            edge = _edge_from_atom(
                atom,
                symbol_name=symbol_name,
                renamed_id=renamed_id,
                context=context,
                target_side=target_side,
            )
            edges.append(edge)
            symbols.lit(symbol_name)

        raw_formula = _formula_ast_to_string(frame["formula_ast"])
        renamed_formula = _X_VAR_RE.sub(lambda match: rename[match.group(0)], raw_formula)
        compiled.append((renamed_formula, local_symbols))

    for formula, local_symbols in compiled:
        clauses.extend(_formula_to_clauses(formula, local_symbols, symbols))
    return _deduplicate_atoms_by_symbol(
        edges, side="target" if target_side else "source"
    ), clauses


def _edges_are_link_compatible(
    source_edge: Mapping[str, Any],
    target_edge: Mapping[str, Any],
) -> bool:
    """Enforce the translator's fail-closed atom-link namespace checks.

    Release-translator role frames normally use only unscoped base atoms, but the
    complete checks prevent hand-built/stale edge metadata from escaping into
    the ordinary atom namespace.
    """

    source_kind = str(source_edge.get("atom_kind", "")).strip()
    target_kind = str(target_edge.get("atom_kind", "")).strip()
    source_kind_is_fragment = source_kind in EVENT_FRAGMENT_KINDS
    target_kind_is_fragment = target_kind in EVENT_FRAGMENT_KINDS
    source_fragment = bool(source_edge.get("event_fragment", False))
    target_fragment = bool(target_edge.get("event_fragment", False))
    if source_fragment != source_kind_is_fragment:
        return False
    if target_fragment != target_kind_is_fragment:
        return False
    if source_fragment != target_fragment:
        return False
    if source_fragment:
        source_namespace = str(source_edge.get("event_fragment_namespace", "")).strip()
        target_namespace = str(target_edge.get("event_fragment_namespace", "")).strip()
        if source_namespace != source_kind or target_namespace != target_kind:
            return False
        required = (
            "event_fragment_namespace",
            "fragment_role",
            "event_anchor_sha256",
            "event_group_sha256",
            "event_projection_id",
        )
        if any(
            not str(source_edge.get(field, "")).strip()
            or not str(target_edge.get(field, "")).strip()
            for field in required
        ):
            return False
        if source_edge.get("event_anchor_collision") or target_edge.get("event_anchor_collision"):
            return False
        for field in ("event_fragment_namespace", "fragment_role", "event_anchor_sha256"):
            if source_edge.get(field) != target_edge.get(field):
                return False
        return not source_edge.get("scope_qualified") and not target_edge.get("scope_qualified")

    source_scoped = bool(source_edge.get("scope_qualified", False))
    target_scoped = bool(target_edge.get("scope_qualified", False))
    if source_scoped != target_scoped:
        return False
    if source_scoped:
        source_commitment = str(source_edge.get("commitment", "")).strip()
        target_commitment = str(target_edge.get("commitment", "")).strip()
        if source_commitment and target_commitment and source_commitment != target_commitment:
            return False
        for field in (
            "content_kind",
            "content_polarity",
            "content_scope_polarity",
            "scope_depth",
            "scope_shape",
        ):
            if source_edge.get(field) != target_edge.get(field):
                return False
    return True


def _edges_are_exact_match(
    source_edge: Mapping[str, Any],
    target_edge: Mapping[str, Any],
) -> bool:
    """Return the fixed surface-verbalization exact relation.

    Canonical keys, provenance, role-template fallbacks, and neural-link
    eligibility are audit metadata only and never gate exact equality.
    """

    source_surface = _translator.normalize_exact_match_surface(
        source_edge.get("base_surface_text", source_edge.get("text", ""))
    )
    target_surface = _translator.normalize_exact_match_surface(
        target_edge.get("base_surface_text", target_edge.get("resolved", ""))
    )
    return bool(source_surface and source_surface == target_surface)


def _invalid_trace(
    *,
    reason: str,
    stage: str,
    h_text: str,
    context_input: Any,
    source_atoms: Optional[List[Dict[str, Any]]] = None,
    target_atoms: Optional[List[Dict[str, Any]]] = None,
    source_clauses: Optional[List[List[int]]] = None,
    target_clauses: Optional[List[List[int]]] = None,
    links: Optional[List[Any]] = None,
    exact_links: Optional[List[Any]] = None,
    symbol_to_int: Optional[Dict[str, int]] = None,
) -> SegmentTrace:
    source_atoms = source_atoms or []
    return SegmentTrace(
        source_atoms=source_atoms,
        target_atoms=target_atoms or [],
        source_clauses=source_clauses or [],
        target_clauses=target_clauses or [],
        rnli_candidate_links=links or [],
        exact_match_links=exact_links or [],
        source_texts=[str(atom.get("text", "")) for atom in source_atoms],
        target_text=str(h_text),
        context_input=context_input,
        degenerate=True,
        trace_complete=False,
        early_return_reason=reason,
        early_return_stage=stage,
        symbol_to_int=symbol_to_int or {},
        atom_scores_100={},
    )


def _build_segment_trace_impl(
    *,
    amr_p_logic: Any,
    amr_h_logic: Any,
    context_input: Any = "",
    h_text: str = "",
    nli_fn: NLIFunction,
    frame_validator: FrameValidator,
) -> SegmentTrace:
    """Build the all-pairs, all-exact trace from release-translator frames."""

    # Definition 2: assemble fixed source and target formulae before any
    # uncertain cross-formula link is selected.
    source_logic = amr_p_logic
    target_logic = amr_h_logic
    validator = frame_validator
    symbols = _SymbolTable()
    try:
        source_atoms, source_clauses = _merge_reference_frames(
            source_logic,
            context_input,
            "A_P",
            symbols,
            target_side=False,
            validator=validator,
        )
    except Exception as exc:
        return _invalid_trace(
            reason=repr(exc), stage="premise_parse", h_text=h_text,
            context_input=context_input,
        )
    try:
        target_atoms, target_clauses = _merge_reference_frames(
            target_logic,
            [""],
            "A_H",
            symbols,
            target_side=True,
            validator=validator,
        )
    except Exception as exc:
        return _invalid_trace(
            reason=repr(exc), stage="hypothesis_parse", h_text=h_text,
            context_input=context_input, source_atoms=source_atoms,
            source_clauses=source_clauses,
            symbol_to_int=dict(symbols.symbol_to_int),
        )
    if not source_atoms or not source_clauses:
        return _invalid_trace(
            reason="degenerate_premise", stage="premise_parse", h_text=h_text,
            context_input=context_input, source_atoms=source_atoms,
            target_atoms=target_atoms, source_clauses=source_clauses,
            target_clauses=target_clauses,
            symbol_to_int=dict(symbols.symbol_to_int),
        )
    if not target_atoms or not target_clauses:
        return _invalid_trace(
            reason="degenerate_hypothesis", stage="hypothesis_parse", h_text=h_text,
            context_input=context_input, source_atoms=source_atoms,
            target_atoms=target_atoms, source_clauses=source_clauses,
            target_clauses=target_clauses,
            symbol_to_int=dict(symbols.symbol_to_int),
        )

    rnli_links: List[RNLICandidateLink] = []
    exact_links: List[ExactMatchLink] = []
    atom_scores: Dict[str, float] = {str(atom["sym"]): 0.0 for atom in target_atoms}

    def fail(reason: str) -> SegmentTrace:
        trace = _invalid_trace(
            reason=reason, stage="linking", h_text=h_text,
            context_input=context_input, source_atoms=source_atoms,
            target_atoms=target_atoms, source_clauses=source_clauses,
            target_clauses=target_clauses, links=rnli_links,
            exact_links=exact_links,
            symbol_to_int=dict(symbols.symbol_to_int),
        )
        trace.atom_scores_100 = dict(atom_scores)
        return trace

    # Definition 4: exact surface matches take precedence; otherwise query NLI
    # for every compatible source--target atom pair and discard neutral links.
    for target_index, target_edge in enumerate(target_atoms):
        target_display = str(target_edge.get("resolved", "")).strip()
        if not target_display:
            return fail(f"empty_target_surface:{target_edge.get('sym')}")

        exact_sources: List[Mapping[str, Any]] = []
        for source_edge in source_atoms:
            source_display = str(source_edge.get("text", "")).strip()
            if not source_display:
                return fail(f"empty_source_surface:{source_edge.get('sym')}")
            if _edges_are_exact_match(source_edge, target_edge):
                exact_sources.append(source_edge)
        if exact_sources:
            for exact_source in exact_sources:
                exact_links.append(
                    ExactMatchLink(
                        source_atom_id=str(exact_source["sym"]),
                        target_atom_id=str(target_edge["sym"]),
                        source_text=str(exact_source["text"]),
                        target_text=target_display,
                    )
                )
            atom_scores[str(target_edge["sym"])] = 100.0
            continue

        # Exact matching is independent of neural-link eligibility; this gate
        # applies only to NLI.
        if not bool(target_edge.get("neural_link_eligible", False)):
            continue
        target_neural = str(target_edge.get("neural_surface_text", "")).strip()

        for source_index, source_edge in enumerate(source_atoms):
            if not bool(source_edge.get("neural_link_eligible", False)):
                continue
            if not _edges_are_link_compatible(source_edge, target_edge):
                continue
            source_neural = str(source_edge.get("neural_surface_text", "")).strip()
            # The formal all-pairs protocol never calls a similarity model.
            similarity = 0.0
            source_prompt, target_prompt = source_neural, target_neural
            try:
                answer = nli_fn(source_prompt, target_prompt)
                label = str(answer[0]).strip().lower()
                probability = float(answer[1])
            except KeyError:
                raise  # A missing frozen score is an incomplete cache, not an Invalid prediction.
            except Exception as exc:
                return fail(
                    f"nli_failed:{source_edge.get('sym')}:"
                    f"{target_edge.get('sym')}:{exc!r}"
                )
            if not math.isfinite(probability) or probability < 0.0 or probability > 100.0:
                return fail(f"invalid_nli_confidence:{probability!r}")
            if label == "neutral":
                continue
            if label not in {"entailment", "contradiction"}:
                return fail(f"unsupported_nli_label:{label!r}")
            p01 = _normalize_p(probability)
            target_sym = str(target_edge["sym"])
            source_sym = str(source_edge["sym"])
            rnli_links.append(
                RNLICandidateLink(
                    link_id=(
                        f"nli::{target_index}::{source_index}::"
                        f"{target_sym}::{source_sym}"
                    ),
                    source_atom_id=source_sym,
                    target_atom_id=target_sym,
                    source_text=str(source_edge["text"]),
                    target_text=target_display,
                    relation_type=label,
                    nli_confidence_p=p01,
                    nli_confidence_raw=probability,
                    bge_similarity=similarity,
                    source_prompt=source_prompt,
                    target_prompt=target_prompt,
                    selected_in_bnli=False,
                )
            )
            atom_scores[target_sym] = max(
                atom_scores[target_sym],
                probability if probability > 1.0 else p01 * 100.0,
            )

    return SegmentTrace(
        source_atoms=source_atoms,
        target_atoms=target_atoms,
        source_clauses=source_clauses,
        target_clauses=target_clauses,
        rnli_candidate_links=rnli_links,
        exact_match_links=exact_links,
        source_texts=[str(atom.get("text", "")) for atom in source_atoms],
        target_text=str(h_text),
        context_input=context_input,
        degenerate=False,
        trace_complete=True,
        early_return_reason=None,
        early_return_stage=None,
        symbol_to_int=dict(symbols.symbol_to_int),
        atom_scores_100=atom_scores,
    )


@dataclass(frozen=True)
class RhoWorldResult:
    world_id: int
    active_link_ids: Tuple[str, ...]
    logical_tension: float
    effective_max_tension: float
    satisfied_target_clause_count: int
    target_clause_count: int
    satisfaction_ratio: float
    rho: float
    degenerate: bool = False
    invalid: bool = False


# Definition 7: resistance is alpha times normalized semantic conflict minus
# the target-clause witness ratio.
def rho_from_world(world: Any, alpha: float) -> float:
    if (
        bool(getattr(world, "invalid", False))
        or bool(getattr(world, "degenerate", False))
        or float(getattr(world, "logical_tension", INVALID_RAW_TENSION)) == INVALID_RAW_TENSION
        or float(getattr(world, "effective_max_tension", 0.0)) <= 0.0
        or int(getattr(world, "target_clause_count", 0)) <= 0
    ):
        return float("nan")
    normalized_tension = float(world.logical_tension) / float(world.effective_max_tension)
    satisfaction = (
        int(world.satisfied_target_clause_count) / int(world.target_clause_count)
    )
    return float(alpha) * normalized_tension - satisfaction


# Definitions 6--7: pool raw semantic cost/capacity and target-clause counts
# across segments, normalize once, then form the candidate-world resistance
# used by Definitions 8--9.
def combine_segment_worlds(
    segment_worlds: Sequence[WorldResult],
    alpha: float,
    world_id: int,
) -> RhoWorldResult:
    if not segment_worlds:
        return RhoWorldResult(
            world_id=world_id,
            active_link_ids=(),
            logical_tension=INVALID_RAW_TENSION,
            effective_max_tension=INVALID_RAW_CAPACITY,
            satisfied_target_clause_count=0,
            target_clause_count=1,
            satisfaction_ratio=0.0,
            rho=float("nan"),
            degenerate=True,
            invalid=True,
        )
    tension = sum(float(world.logical_tension) for world in segment_worlds)
    capacity = sum(float(world.effective_max_tension) for world in segment_worlds)
    satisfied = sum(int(world.satisfied_target_clause_count) for world in segment_worlds)
    total = sum(int(world.target_clause_count) for world in segment_worlds)
    degenerate = any(world.degenerate for world in segment_worlds)
    invalid = any(world.invalid for world in segment_worlds)
    provisional = RhoWorldResult(
        world_id=world_id,
        active_link_ids=tuple(
            sorted(link for world in segment_worlds for link in world.active_link_ids)
        ),
        logical_tension=tension,
        effective_max_tension=capacity,
        satisfied_target_clause_count=satisfied,
        target_clause_count=total,
        satisfaction_ratio=(satisfied / total) if total else 0.0,
        rho=0.0,
        degenerate=degenerate,
        invalid=invalid,
    )
    return RhoWorldResult(
        **{**provisional.__dict__, "rho": rho_from_world(provisional, alpha)}
    )


def normalize_seed_text(value: Any) -> str:
    if isinstance(value, Mapping):
        return "{" + ",".join(
            f"{normalize_seed_text(key)}:{normalize_seed_text(item)}"
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        ) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(normalize_seed_text(item) for item in value) + "]"
    return " ".join(str(value).split()).strip().lower()


def stable_seed_int(*parts: Any) -> int:
    payload = "|||".join(normalize_seed_text(part) for part in parts)
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16], 16)


def sampling_seed_key(config: Mapping[str, Any]) -> str:
    # Keep the archived pairwise PWAL sampling identity byte-for-byte.  The
    # formal switches are normally fixed by _validate_formal_config.  The
    # explicit no-link and negative-guard ablations deliberately keep this
    # same seed identity so that their worlds use common random numbers with
    # the formal configuration; only the ablated semantics change.
    validate_fixed_config(config, variant=str(config.get("variant", "full")))
    payload = {
        "top_k": 0,
        "cat_top_m": 999,
        "no_link_prior": 1.0,
        "ent_prior": 1.0,
        "con_prior": 1.0,
        "temperature": 1.0,
        "p_clip": 1e-6,
        "active_weight_mode": "prob_weight",
        "sim_power": 0,
        "candidate_retrieval_mode": CANDIDATE_RETRIEVAL_MODE,
        "world_mass": WORLD_MASS,
    }
    return normalize_seed_text(payload)


def _config_alpha(config: Mapping[str, Any]) -> float:
    value = config.get("alpha", 1.0)
    alpha = float(value)
    if not math.isfinite(alpha):
        raise ValueError(f"alpha must be finite, got {value!r}")
    return alpha


def _variant_flags(variant: str) -> Tuple[bool, bool]:
    normalized = str(variant).strip().lower()
    if normalized not in EXPERIMENT_VARIANTS:
        raise ValueError("variant must be one of %r" % (EXPERIMENT_VARIANTS,))
    return normalized != "without_no_link", normalized != "without_negative_guard"


def run_pairwise(
    pairwise_example: Mapping[str, Any],
    task: str,
    hop: int,
    config: Mapping[str, Any],
    num_samples: int,
    seed: int,
    *,
    nli_fn: NLIFunction,
    frame_validator: FrameValidator,
) -> Dict[str, Any]:
    """Run pairwise PWAL over pre-constructed source--target components.

    ``components['A']`` and ``components['B']`` are lists of groups; each group
    is a list of segment mappings.  A segment supplies ``source_logic``,
    ``target_logic``, ``source_texts`` and ``target_text``. Rho is first
    pooled over segments in a group, then summed over a candidate's groups.
    """

    # Definitions 2 and 4: translate the two candidate-specific component
    # collections into fixed traces and local link inventories once.
    sample_count = int(num_samples)
    if sample_count <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples!r}")
    topology = TOPOLOGY
    validate_fixed_config(config, variant=str(config.get("variant", "full")))
    alpha = _config_alpha(config)
    deterministic_alpha = float(config.get("deterministic_alpha", alpha))
    if not math.isfinite(deterministic_alpha):
        raise ValueError(
            f"deterministic_alpha must be finite, got {deterministic_alpha!r}"
        )
    components = pairwise_example.get("components")
    if not isinstance(components, Mapping):
        raise SolverInputError("pairwise_example must contain a components mapping")
    for candidate in ("A", "B"):
        if candidate not in components or not isinstance(components[candidate], list):
            raise SolverInputError(f"components[{candidate!r}] must be a list of groups")

    example_id = pairwise_example.get("example_id", pairwise_example.get("id", ""))
    split = pairwise_example.get("split", "")
    task_id = pairwise_example.get("task_id", task)
    config_seed = sampling_seed_key(config)
    prepared: Dict[str, List[List[Dict[str, Any]]]] = {"A": [], "B": []}
    trace_count = 0

    for candidate in ("A", "B"):
        for group_index, group in enumerate(components[candidate]):
            if not isinstance(group, list) or not group:
                raise SolverInputError(
                    f"components[{candidate!r}][{group_index}] must be a non-empty segment list"
                )
            prepared_group: List[Dict[str, Any]] = []
            for segment in group:
                if not isinstance(segment, Mapping):
                    raise SolverInputError("pairwise segment must be a mapping")
                source_logic = segment["source_logic"]
                target_logic = segment["target_logic"]
                context = segment["source_texts"]
                # BW/Markov components may intentionally carry a list here.
                # Keep that structured value for the stable seed; converting
                # it to a Python-list repr would change archived world streams.
                target_value = segment["target_text"]
                trace = _build_segment_trace_impl(
                    amr_p_logic=source_logic,
                    amr_h_logic=target_logic,
                    context_input=context,
                    h_text=target_value,
                    nli_fn=nli_fn,
                    frame_validator=frame_validator,
                )
                distributions = build_per_target_categorical_distributions(
                    trace.rnli_candidate_links,
                    config,
                    target_atom_ids=unmatched_target_atom_ids(trace),
                )
                source_seed_value = context
                source_seed_texts = (
                    list(source_seed_value)
                    if isinstance(source_seed_value, (list, tuple))
                    else [source_seed_value]
                )
                segment_seed = stable_seed_int(
                    seed,
                    task,
                    split,
                    task_id,
                    example_id,
                    int(hop),
                    topology,
                    config_seed,
                    source_seed_texts,
                    target_value,
                    segment.get("role", ""),
                )
                prepared_group.append(
                    {
                        "trace": trace,
                        "distributions": distributions,
                        "segment_seed": segment_seed,
                    }
                )
                trace_count += 1
            prepared[candidate].append(prepared_group)

    candidate_inventory = {
        candidate: [
            {
                "candidate_link_ids": [
                    link.link_id for link in segment["trace"].rnli_candidate_links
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
    categorical_distribution_count = 0
    categorical_choice_count = 0
    no_link_choice_count = 0
    for candidate in ("A", "B"):
        for group in prepared[candidate]:
            for segment in group:
                distributions = segment["distributions"]
                categorical_distribution_count += len(distributions)
                for distribution in distributions.values():
                    categorical_choice_count += len(distribution.choices)
                    no_link_choice_count += sum(
                        choice.link_id is None for choice in distribution.choices
                    )
    inventory_payload = normalize_seed_text(candidate_inventory).encode("utf-8")
    candidate_inventory_sha256 = hashlib.sha256(inventory_payload).hexdigest()
    invalid_pair = any(
        not segment["trace"].trace_complete or segment["trace"].degenerate
        for candidate in ("A", "B")
        for group in prepared[candidate]
        for segment in group
    )

    # Definition 8: Top-Link uses the same completed
    # traces and MaxSAT world solver as PWAL, but activates exactly the
    # highest-confidence non-neutral link for each target atom.  Keeping this
    # calculation here guarantees that the deterministic baseline and PWAL
    # cannot silently diverge in translation, exact matching, or weighting.
    top_link_components: Dict[str, Tuple[float, float]] = {}
    top_link_invalid = bool(invalid_pair)
    if not top_link_invalid:
        for candidate in ("A", "B"):
            candidate_slope = 0.0
            candidate_satisfaction = 0.0
            for group in prepared[candidate]:
                segment_results: List[WorldResult] = []
                for segment in group:
                    trace = segment["trace"]
                    active = select_top_link_world(trace.rnli_candidate_links)
                    segment_results.append(
                        solve_world_from_trace(
                            trace,
                            active,
                            world_id=0,
                            negative_guard=config.get("negative_guard") is True,
                        )
                    )
                group_world = combine_segment_worlds(
                    segment_results, deterministic_alpha, world_id=0
                )
                if group_world.invalid or math.isnan(group_world.rho):
                    top_link_invalid = True
                    break
                candidate_slope += (
                    float(group_world.logical_tension)
                    / float(group_world.effective_max_tension)
                )
                candidate_satisfaction += float(group_world.satisfaction_ratio)
            if top_link_invalid:
                break
            top_link_components[candidate] = (
                candidate_slope,
                candidate_satisfaction,
            )

    candidate_world_components: Dict[str, List[Tuple[float, float]]] = {
        "A": [],
        "B": [],
    }
    # Definition 9: draw K possible worlds, solve each with Definitions 5--7,
    # and retain the two resistance components for finite-K marginalization.
    if not invalid_pair:
        for world_id in range(sample_count):
            for candidate in ("A", "B"):
                total_slope = 0.0
                total_satisfaction = 0.0
                for group in prepared[candidate]:
                    segment_results: List[WorldResult] = []
                    for segment in group:
                        rng = random.Random(
                            stable_seed_int(segment["segment_seed"], "world", world_id)
                        )
                        active = sample_categorical_world(segment["distributions"], rng)
                        result = solve_world_from_trace(
                            segment["trace"],
                            active,
                            world_id=world_id,
                            negative_guard=config.get("negative_guard") is True,
                        )
                        segment_results.append(result)
                    group_world = combine_segment_worlds(segment_results, alpha, world_id)
                    if group_world.invalid or math.isnan(group_world.rho):
                        invalid_pair = True
                        break
                    total_slope += (
                        float(group_world.logical_tension)
                        / float(group_world.effective_max_tension)
                    )
                    total_satisfaction += float(group_world.satisfaction_ratio)
                if invalid_pair:
                    break
                candidate_world_components[candidate].append(
                    (total_slope, total_satisfaction)
                )
            if invalid_pair:
                break

    result = {
        "topology": topology,
        "invalid": bool(invalid_pair),
        "top_link_invalid": bool(top_link_invalid),
        "candidate_retrieval_mode": CANDIDATE_RETRIEVAL_MODE,
        "exact_match_mode": EXACT_MATCH_MODE,
        "candidate_inventory_sha256": candidate_inventory_sha256,
        "candidate_inventory": candidate_inventory,
        "trace_count": trace_count,
        "no_link_enabled": config.get("no_link_enabled") is True,
        "negative_guard_enabled": config.get("negative_guard") is True,
        "categorical_distribution_count": categorical_distribution_count,
        "categorical_choice_count": categorical_choice_count,
        "no_link_choice_count": no_link_choice_count,
        "world_components": candidate_world_components,
        "top_link_components": top_link_components,
        "world_mass": WORLD_MASS,
        "pairwise_tie_atol": PAIRWISE_TIE_ATOL,
    }
    return result

class SolverProtocolError(RuntimeError):
    """Raised when a result departs from the fixed paper protocol."""


def validate_fixed_config(
    config: Mapping[str, Any], *, variant: str = "full"
) -> Mapping[str, Any]:
    """Validate an existing mapping against the immutable paper protocol.

    This compatibility boundary is used by exact enumeration and diagnostic
    code that stores a config alongside a prepared state.  It accepts no new
    semantic choice: any departure from Uniform/all-pairs/all-exact/no-gate
    or from the declared component variant fails closed.
    """

    if not isinstance(config, Mapping):
        raise SolverProtocolError("Stored config must be a mapping")
    normalized = str(variant).strip().lower()
    no_link_enabled, negative_guard = _variant_flags(normalized)
    expected = {
        "world_mass": WORLD_MASS,
        "candidate_retrieval_mode": CANDIDATE_RETRIEVAL_MODE,
        "exact_match_mode": EXACT_MATCH_MODE,
        "use_sim_gate": False,
        "no_link_enabled": no_link_enabled,
        "negative_guard": negative_guard,
        "use_neg_guard": negative_guard,
        "nli_prompt_mode": NLI_PROMPT_MODE,
        "no_link_semantics": NO_LINK_SEMANTICS,
        "pairwise_tie_atol": PAIRWISE_TIE_ATOL,
        "variant": normalized,
    }
    mismatches = {
        key: {"expected": value, "actual": config.get(key)}
        for key, value in expected.items()
        if config.get(key) != value
    }
    for name in ("alpha", "deterministic_alpha"):
        try:
            finite = math.isfinite(float(config.get(name)))
        except (TypeError, ValueError):
            finite = False
        if not finite:
            mismatches[name] = {"expected": "finite float", "actual": config.get(name)}
    if mismatches:
        raise SolverProtocolError("Stored config violates fixed protocol: %r" % mismatches)
    return config


def fixed_config(
    *,
    alpha: float = 1.0,
    variant: str = "full",
) -> Dict[str, Any]:
    """Return a fresh config for one declared experiment variant."""

    normalized = str(variant).strip().lower()
    if normalized not in EXPERIMENT_VARIANTS:
        raise ValueError("variant must be one of %r" % (EXPERIMENT_VARIANTS,))
    no_link_enabled, negative_guard = _variant_flags(normalized)
    config: Dict[str, Any] = {
        "world_mass": WORLD_MASS,
        "no_link_enabled": no_link_enabled,
        "negative_guard": negative_guard,
        "nli_prompt_mode": NLI_PROMPT_MODE,
        "use_sim_gate": False,
        "candidate_retrieval_mode": CANDIDATE_RETRIEVAL_MODE,
        "exact_match_mode": EXACT_MATCH_MODE,
        "use_neg_guard": negative_guard,
        "no_link_semantics": NO_LINK_SEMANTICS,
        "pairwise_tie_atol": PAIRWISE_TIE_ATOL,
        "variant": normalized,
        "alpha": float(alpha),
        "deterministic_alpha": float(alpha),
    }
    validate_fixed_config(config, variant=normalized)
    return config


def build_source_target_trace(
    *,
    source_logic: Any,
    target_logic: Any,
    source_texts: Any = "",
    target_text: Any = "",
    nli_fn: Callable[[str, str], Any],
    frame_validator: Callable[[Mapping[str, Any]], Any],
) -> Any:
    """Build a trace using the source--target terminology used in the paper."""

    return _build_segment_trace_impl(
        amr_p_logic=source_logic,
        amr_h_logic=target_logic,
        context_input=source_texts,
        h_text=target_text,
        nli_fn=nli_fn,
        frame_validator=frame_validator,
    )


# Definition 8: select one non-neutral link per unmatched target by normalized
# confidence, resolving equal confidences with the fixed source order.
def select_top_link_world(rnli_candidate_links: Any) -> Any:
    """Select one highest normalized-confidence link per target.

    A strict comparison preserves stable source order on equal confidence.
    The normalized probability is the canonical quantity; raw cache scores
    may validly be stored either on the unit or percentage scale.
    """

    best_by_target: Dict[str, Any] = {}
    for link in rnli_candidate_links:
        if link.relation_type not in ("entailment", "contradiction"):
            raise ValueError(
                "Top-Link candidate must be non-neutral, got {!r}".format(
                    link.relation_type
                )
            )
        confidence = float(link.nli_confidence_p)
        if not math.isfinite(confidence) or not (0.0 <= confidence <= 1.0):
            raise SolverProtocolError(
                "Normalized NLI confidence must be finite and in [0,1]"
            )
        current = best_by_target.get(link.target_atom_id)
        if current is None or confidence > float(current.nli_confidence_p):
            best_by_target[link.target_atom_id] = link
    return tuple(sorted(link.link_id for link in best_by_target.values()))


__all__ = [
    "CANDIDATE_RETRIEVAL_MODE",
    "EXACT_MATCH_MODE",
    "EXACT_MATCH_POLICY",
    "EXPERIMENT_VARIANTS",
    "NLI_PROMPT_MODE",
    "NO_LINK_SEMANTICS",
    "PAIRWISE_TIE_ATOL",
    "PREDICTION_A",
    "PREDICTION_B",
    "PREDICTION_INVALID",
    "PREDICTION_TIE",
    "SolverProtocolError",
    "TOPOLOGY",
    "WORLD_MASS",
    "build_per_target_categorical_distributions",
    "build_source_target_trace",
    "combine_segment_worlds",
    "fixed_config",
    "pairwise_prediction",
    "rho_from_world",
    "run_pairwise",
    "normalize_seed_text",
    "sample_categorical_world",
    "sampling_seed_key",
    "select_top_link_world",
    "solve_world_from_trace",
    "stable_seed_int",
    "unmatched_target_atom_ids",
    "validate_fixed_config",
]
