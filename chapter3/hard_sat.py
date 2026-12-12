"""Chapter 3 pairwise hard-SAT inference with statement-local atom IDs."""
from pysat.solvers import Glucose3, Minisat22
from sympy import And, Or, Not, Implies, Symbol, true, false
from sympy.logic.boolalg import to_cnf

from .amr_translator import translate
from .amr_translator.primitives import AMRTripleConversionError


def leaves(node):
    op = node["op"]
    if op == "atom":
        yield node["id"]
    elif op == "not":
        yield from leaves(node["arg"])
    elif op in ("and", "or"):
        for child in node["args"]:
            yield from leaves(child)
    elif op == "implies":
        yield from leaves(node["antecedent"])
        yield from leaves(node["consequent"])
    else:
        raise ValueError(op)


def ordered_atoms(frame):
    by_id = {a["id"]: a for a in frame["atoms"]}
    return [by_id[i] for i in dict.fromkeys(leaves(frame["formula_ast"]))]


def expression(node, symbols):
    op = node["op"]
    if op == "atom":
        return symbols[node["id"]]
    if op == "not":
        return Not(expression(node["arg"], symbols))
    if op in ("and", "or"):
        return {"and": And, "or": Or}[op](*(expression(c, symbols) for c in node["args"]))
    if op == "implies":
        return Implies(expression(node["antecedent"], symbols), expression(node["consequent"], symbols))
    raise ValueError(op)


def cnf(expr):
    value = to_cnf(expr, simplify=False)
    if value == true:
        return []
    if value == false:
        return [[]]
    output = []
    for clause in And.make_args(value):
        row = []
        for literal in Or.make_args(clause):
            negative = literal.func is Not
            atom = literal.args[0] if negative else literal
            if not isinstance(atom, Symbol):
                raise ValueError("Nonliteral CNF entry")
            row.append((-1 if negative else 1) * int(str(atom)[1:]))
        output.append(row)
    return output


def assemble_pair(premise, hypothesis):
    forms, surfaces = [], []
    offset = 0
    for frame in (premise, hypothesis):
        ordered = ordered_atoms(frame)
        ids = {a["id"]: Symbol("x%d" % i) for i, a in enumerate(ordered, offset + 1)}
        if len(ids) != len(frame["atoms"]):
            raise ValueError("Frame atoms and formula atom IDs disagree")
        surfaces.append({i: a["verbalization"] for i, a in enumerate(ordered, offset + 1)})
        forms.append(expression(frame["formula_ast"], ids))
        offset += len(ids)
    p, h = forms
    return dict(sources=surfaces[0], targets=surfaces[1], source_cnf=cnf(p),
                target_cnf=cnf(h), premise=str(p), claim=str(h))


def join_statements(frames):
    """Conjoin a nonempty sequence of frames, keeping occurrence-local IDs distinct."""
    if not frames:
        raise ValueError("Expected at least one statement")
    if any(f is None for f in frames):
        return None
    if len(frames) == 1:
        return frames[0]

    def prefix_ast(node, prefix):
        if node["op"] == "atom":
            return dict(node, id=prefix + node["id"])
        return {k: (prefix_ast(v, prefix) if isinstance(v, dict) else
                    [prefix_ast(c, prefix) for c in v] if isinstance(v, list) else v)
                for k, v in node.items()}

    atoms, nodes = [], []
    for i, frame in enumerate(frames):
        prefix = "p%d:" % i
        nodes.append(prefix_ast(frame["formula_ast"], prefix))
        atoms.extend(dict(a, id=prefix + a["id"]) for a in frame["atoms"])
    return dict(atoms=atoms, formula_ast=dict(op="and", args=nodes))


def choose_sources(case, score):
    choices = []
    for target, text in case["targets"].items():
        best_source, best_score = 0, 0.0
        for source, surface in case["sources"].items():
            value = 1.0 if surface == text else max(-1.0, min(1.0, score(surface, text)))
            if value > best_score:
                best_source, best_score = int(source), value
        choices.append(dict(target=int(target), source=best_source, score=best_score,
                            source_text=case["sources"].get(best_source, ""), target_text=text))
    return choices


def clauses_for(options, tm, tc):
    output = []
    for o in options:
        s, t = int(o["source"]), int(o["target"])
        if not s or o["score"] < tm:
            continue
        negative = o["label"] == "contradiction" and o["confidence"] >= tc
        output.append([-s, -t] if negative else [-s, t])
        if not negative:
            output.append([s, -t])
    return output


def classify(base, target, verify=False):
    with Glucose3(bootstrap_with=base) as solver:
        base_ok = solver.solve()
        if not base_ok:
            result = "Invalid"
        else:
            with Glucose3(bootstrap_with=base + target) as other:
                consistent = other.solve()
            if not consistent:
                result = "Con"
            else:
                counterexample = any(solver.solve(assumptions=[-v for v in c]) for c in target)
                result = "Neu" if counterexample else "Ent"
    if verify:
        # Fresh clause queries in a second SAT engine avoid expanding a long negated CNF.
        with Minisat22(bootstrap_with=base) as check:
            valid = check.solve()
        with Minisat22(bootstrap_with=base + target) as check:
            yes = check.solve()
        no = False
        for clause in target:
            with Minisat22(bootstrap_with=base + [[-v] for v in clause]) as check:
                if check.solve():
                    no = True
                    break
        expected = "Invalid" if not valid else "Con" if not yes else "Ent" if not no else "Neu"
        assert result == expected, (result, expected)
    return result


def prepare_case(premise, hypothesis, cosine, nli):
    """cosine is symmetric; nli(source_text, target_text) is directional."""
    if premise is None or hypothesis is None:
        return None
    case = assemble_pair(premise, hypothesis)
    options = choose_sources(case, lambda a, b: cosine(*sorted((a, b))))
    for o in options:
        o["label"], o["confidence"] = nli(o["source_text"], o["target_text"]) if o["source"] else ("none", 0.)
    return dict(source_cnf=case["source_cnf"], target_cnf=case["target_cnf"], options=options)


def case_label(case, tm, tc, verify=False, memo=None):
    """A supplied memo belongs to this case only, and caches equal link clauses across thresholds."""
    if case is None:
        return "Invalid"
    links = clauses_for(case["options"], tm, tc)
    if memo is None:
        return classify(case["source_cnf"] + links, case["target_cnf"], verify)
    key = tuple(map(tuple, links))
    if key not in memo:
        memo[key] = classify(case["source_cnf"] + links, case["target_cnf"], verify)
    return memo[key]


def predict_frames(premise, hypothesis, cosine, nli, tm, tc, verify=False):
    return case_label(prepare_case(premise, hypothesis, cosine, nli), tm, tc, verify).lower()


def decision(a, b):
    """Select the sole entailed candidate. An invalid candidate invalidates the pair."""
    a, b = a.capitalize(), b.capitalize()
    if a not in ("Ent", "Con", "Neu", "Invalid") or b not in ("Ent", "Con", "Neu", "Invalid"):
        raise ValueError("Unknown Hard-SAT label: %s, %s" % (a, b))
    if "Invalid" in (a, b):
        return "Invalid"
    if (a == "Ent") == (b == "Ent"):
        return "Tie"
    return "A" if a == "Ent" else "B"


def predict_amrs(premise_amr, hypothesis_amr, cosine, nli, tm, tc):
    try:
        p, h = translate(premise_amr), translate(hypothesis_amr)
    except AMRTripleConversionError:
        return "invalid"
    return predict_frames(p, h, cosine, nli, tm, tc)
