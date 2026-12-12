"""Formula, atom and exact-link traces for the Learned Linker and Transfer."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from sympy import Symbol, false, sympify, true
from sympy.logic.boolalg import And, Not, Or, to_cnf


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
    degenerate: bool
    trace_complete: bool
    early_return_reason: Optional[str]
    early_return_stage: Optional[str]
    symbol_to_int: Dict[str, int] = field(default_factory=dict)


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

def _formula_to_clauses(formula: str, locals_map: Mapping[str, Symbol], symbols: _SymbolTable) -> List[List[int]]:
    try:
        expr = sympify(str(formula or 'True'), locals=dict(locals_map))
    except (ValueError, TypeError) as exc:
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
    except (ValueError, TypeError) as exc:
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


def unmatched_target_atom_ids(trace: SegmentTrace) -> Tuple[str, ...]:
    exact_targets = {str(link.target_atom_id) for link in trace.exact_match_links}
    return tuple(sorted((str(atom['sym']) for atom in trace.target_atoms if 'sym' in atom and str(atom['sym']) not in exact_targets)))


_X_VAR_RE = re.compile(r"\bx[1-9]\d*\b")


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
    except ValueError as exc:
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


def _edge_from_atom(atom, *, symbol_name, target_side):
    surface = str(atom["verbalization"])
    edge = {"sym": symbol_name, "base_surface_text": surface}
    edge.update({"resolved": surface} if target_side else {"text": surface})
    return edge


def _merge_reference_frames(
    logic_input: Any,
    prefix: str,
    symbols: Any,
    *,
    target_side: bool,
    validator: FrameValidator,
) -> Tuple[List[Dict[str, Any]], List[List[int]]]:
    frames = _as_frames(logic_input, side="target" if target_side else "source")
    edges: List[Dict[str, Any]] = []
    clauses: List[List[int]] = []
    next_index = 0
    compiled: List[Tuple[str, Dict[str, Any]]] = []
    for frame in frames:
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


def _edges_are_exact_match(
    source_edge: Mapping[str, Any],
    target_edge: Mapping[str, Any],
) -> bool:
    """Compare verbalizations already normalized by the translator."""

    source_surface = source_edge["base_surface_text"]
    target_surface = target_edge["base_surface_text"]
    return bool(source_surface and source_surface == target_surface)


def _invalid_trace(
    *,
    reason: str,
    stage: str,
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
        degenerate=True,
        trace_complete=False,
        early_return_reason=reason,
        early_return_stage=stage,
        symbol_to_int=symbol_to_int or {},
    )


def build_source_target_trace(
    *,
    source_logic: Any,
    target_logic: Any,
    frame_validator: FrameValidator,
) -> SegmentTrace:
    """Compile source/target formulae and all exact surface links."""
    validator = frame_validator
    symbols = _SymbolTable()
    try:
        source_atoms, source_clauses = _merge_reference_frames(
            source_logic,
            "A_P",
            symbols,
            target_side=False,
            validator=validator,
        )
    except SolverInputError as exc:
        return _invalid_trace(
            reason=repr(exc), stage="premise_parse",
        )
    try:
        target_atoms, target_clauses = _merge_reference_frames(
            target_logic,
            "A_H",
            symbols,
            target_side=True,
            validator=validator,
        )
    except SolverInputError as exc:
        return _invalid_trace(
            reason=repr(exc), stage="hypothesis_parse",
            source_atoms=source_atoms,
            source_clauses=source_clauses,
            symbol_to_int=dict(symbols.symbol_to_int),
        )
    if not source_atoms or not source_clauses:
        return _invalid_trace(
            reason="degenerate_premise", stage="premise_parse",
            source_atoms=source_atoms,
            target_atoms=target_atoms, source_clauses=source_clauses,
            target_clauses=target_clauses,
            symbol_to_int=dict(symbols.symbol_to_int),
        )
    if not target_atoms or not target_clauses:
        return _invalid_trace(
            reason="degenerate_hypothesis", stage="hypothesis_parse",
            source_atoms=source_atoms,
            target_atoms=target_atoms, source_clauses=source_clauses,
            target_clauses=target_clauses,
            symbol_to_int=dict(symbols.symbol_to_int),
        )

    rnli_links: List[RNLICandidateLink] = []
    exact_links: List[ExactMatchLink] = []

    def fail(reason: str) -> SegmentTrace:
        return _invalid_trace(
            reason=reason, stage="linking",
            source_atoms=source_atoms,
            target_atoms=target_atoms, source_clauses=source_clauses,
            target_clauses=target_clauses, links=rnli_links,
            exact_links=exact_links,
            symbol_to_int=dict(symbols.symbol_to_int),
        )

    for target_edge in target_atoms:
        target_display = str(target_edge.get("resolved", ""))
        if not target_display:
            return fail(f"empty_target_surface:{target_edge.get('sym')}")

        exact_sources: List[Mapping[str, Any]] = []
        for source_edge in source_atoms:
            source_display = str(source_edge.get("text", ""))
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
            continue

    return SegmentTrace(
        source_atoms=source_atoms,
        target_atoms=target_atoms,
        source_clauses=source_clauses,
        target_clauses=target_clauses,
        rnli_candidate_links=rnli_links,
        exact_match_links=exact_links,
        degenerate=False,
        trace_complete=True,
        early_return_reason=None,
        early_return_stage=None,
        symbol_to_int=dict(symbols.symbol_to_int),
    )
