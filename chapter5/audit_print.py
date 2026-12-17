"""Compare diagnostic tables and displayed traces with the current LaTeX source."""
import re

from .audit import FIG_ID, ISSUES, LABELS, SEEDS, SYSTEMS, TASKS, check, digest, percent

NAMES = {"SNLI": "snli", "MNLI-m": "mnlim", "MNLI-mm": "mnlimm", "SICK": "sick"}


def table(body, key):
    label = r"\label{acl:tab:" + key + "}"
    check(body.count(label) == 1, label)
    before = body.split(label)[0]
    return before[before.rindex(r"\begin{tabular}"):].split(r"\end{tabular}", 1)[0]


def cells(line):
    return [x.strip() for x in line.strip().rstrip("\\").split("&")]


def numbers(cell, values):
    tokens = re.findall(r"-?\d+(?:\.\d+)?", cell)
    check(len(tokens) == len(values), (cell, values))
    for tok, value in zip(tokens, values):
        tol = .5 * 10**-len(tok.split(".")[1]) + 1e-12 if "." in tok else 0
        check(abs(float(tok) - value) <= tol, (cell, values))


def check_tables(body, errors, families, metrics):
    rel = None
    pending = {(r, f) for r in families for f in families[r]}
    totals = set()
    for line in table(body, "pair-composition").splitlines():
        if r"\multicolumn" in line:
            rel = next(r for r, title in zip(LABELS, ("Entailment", "Contradiction", "Neutral")) if title in line)
        elif rel and "&" in line:
            name, *data = cells(line)
            family = name.lower().replace(" ", "_")
            family = {"clock/date-time": "clock_time", "compatible_quantity": "quantity_compatible"}.get(family, family)
            if name == "Total":
                check(rel not in totals, name)
                totals.add(rel)
                expected = [sum(v.get(t, 0) for v in families[rel].values()) for t in TASKS]
            else:
                pending.remove((rel, family))
                expected = [families[rel][family].get(t, 0) for t in TASKS]
            check(list(map(int, data)) == expected, name)
    check(not pending and totals == set(LABELS), "Incomplete family table")

    for per_seed, key in ((False, "atom-relation-probes"), (True, "per-seed-atom-relations")):
        seen = set()
        task = method = None
        for line in table(body, key).splitlines():
            if "&" not in line:
                continue
            r = cells(line)
            if r[0] in NAMES:
                task = NAMES[r[0]]
            if not task:
                continue
            if r[1]:
                method = {"Transfer": "transfer", "Sentence-NLI Transfer": "transfer",
                          "Linker": "learned", "Learned Linker": "learned"}[r[1]]
            if per_seed:
                m = {"Acc.": 0, "M-F1": 1}[r[2]]
                data = r[3:]
                expected = [[metrics[task][method]["per_seed"][str(s)][m]] for s in SEEDS]
            else:
                m, data, expected = None, r[2:], metrics[task][method]["mean_sd"]
            check((task, method, m) not in seen and len(data) == len(expected), key)
            seen.add((task, method, m))
            for cell, v in zip(data, expected):
                numbers(cell, v)
        check(len(seen) == len(TASKS) * len(SYSTEMS) * (2 if per_seed else 1), key)

    seen = set()
    for line in table(body, "error-issues").splitlines():
        r = cells(line)
        t = {**NAMES, "Pooled": "all"}.get(r[0])
        if t:
            c = errors[t]
            check(t not in seen and len(r) == 5, t)
            seen.add(t)
            for k, cell in zip(ISSUES, r[1:]):
                check(cell.replace(",", "") == "%d (%s)" % (c[k], percent(c[k], c["n"])), (t, k, cell))
    check(seen == set(errors), "Incomplete error table")
    return ["pair-composition", "atom-relation-probes", "per-seed-atom-relations", "error-issues"]


def compact_math(x):
    return re.sub(r"[\s{}()]", "", x)


def formula(ast, prefix):
    if ast["op"] == "atom":
        return prefix + "_" + ast["id"][1:]
    if ast["op"] == "not":
        return r"\neg" + formula(ast["arg"], prefix)
    check(ast["op"] == "and", "Unexpected case formula operator")
    return r"\land".join(formula(a, prefix) for a in ast["args"])


def check_text(block, c, figure=False):
    pattern = r"\x60\x60(.*?)''" if figure else r"\\emph\{(?:Premise|Hypothesis):\}\s*\x60\x60(.*?)''"
    sentences = re.findall(pattern, block, flags=re.S)
    check([digest(x) for x in sentences] == c["sentences"], c["id"] + " sentences")
    if figure:
        pairs = re.findall(r"\$([st])_(\d+)\$:\s*\\texttt\{([^}]+)\}", block)
    else:
        pairs = re.findall(r"^\$([st])_\{(\d+)\}\$\s*&\s*(.*?)\s*\\\\", block, flags=re.M)
    check(len(pairs) == len(c["atoms"]) and {s+i: digest(x) for s,i,x in pairs} == c["atoms"], c["id"] + " atom labels")
    for side, letter in (("P", "s"), ("H", "t")):
        pat = r"\\Phi_" + side + (r"=([^$]+)\$" if figure else r"\s*&=\s*([^\n]+?)[,.](?:\\\\)?\s*$")
        match = re.search(pat, block, flags=re.M)
        check(match and compact_math(match.group(1)) == compact_math(formula(c["formulae"][side], letter)),
              c["id"] + " " + side + " formula")


def check_cases(data, sample, body, private):
    examples, fig = data["errors"], data["figure"]
    check(len(examples) == len({x["sample_id"] for x in examples.values()}) == 8 and fig["id"] == FIG_ID, "Case inventory")
    blocks = {}
    if body is not None:
        marker = r"\\label\{acl:case:([^{}]+)\}"
        ids = re.findall(marker, body)
        check(len(ids) == len(examples) and set(ids) == set(examples), "Missing, duplicate or unknown case labels")
        pattern = r"\\paragraph\*\{[^\n]*\}\s*" + marker + r"(.*?)(?=\\paragraph\*|\\sub(?:sub)?section|\Z)"
        blocks = dict(re.findall(pattern, body, flags=re.S))
        check(set(blocks) == set(examples), "Each case label must follow its heading")
    for display, c in examples.items():
        r = sample[c["sample_id"]]
        check((r["example_id"], r["gold"], r["prediction"]) == (c["id"], c["gold"], c["prediction"]), display)
        expected = [[*g["actions"][g["choice"]], g["target"]] for g in r["groups"]]
        check(expected == c["links"], display + " links")
        if private:
            u = private["blind_units"][c["sample_id"]]
            check(c["sentences"] == [digest(u[side]) for side in ("premise", "hypothesis")], display)
        if body is None:
            continue
        block = blocks[display]
        check_text(block, c)
        m = re.search(r"reference/prediction:\s*(Ent|Con|Neu)/(Ent|Con|Neu)\.", block)
        check(m and [x.lower() for x in m.groups()] == [c["gold"], c["prediction"]], display)
        action = re.search(r"\\emph\{Selected actions?(?: and prediction)?:\}([^\n]+)", block)
        check(action, display + " action text")
        text = compact_math(action.group(1)).lower()
        printed = re.findall(r"(no-linkfor|ent(?:link)?|con(?:link)?)\$([^$]+)\$", text)
        shown = [(r.replace("no-linkfor", "no-link").replace("entlink", "ent").replace("conlink", "con"), f)
                 for r, f in printed]
        wanted = []
        for rel, source, target in expected:
            t = "t_" + target.split("x")[-1]
            s = "s_" + source.split("x")[-1] if source else None
            wanted.append((rel, {"no-link": t, "ent": str(s) + r"\to" + t,
                                 "con": r"\neg" + str(s) + r"\land" + t}[rel]))
        check(shown == wanted, display + " selected links")
        exact = re.findall(r"s_\{?(\d+)\}?\\leftrightarrow\s*t_\{?(\d+)\}?", block)
        check(set(exact) == {tuple(x[1:] for x in e) for e in c["exact"]}, display + " exact links")
    if private:
        check(digest(private["figure"]) == fig["private_digest"], "Figure records")
    if body is not None:
        label = r"\label{acl:fig:snli-interpretability}"
        check(body.count(label) == 1, label)
        block = body.split(label)[0].rsplit(r"\begin{figure}", 1)[-1]
        check_text(block, fig, True)
        arrows = [(r, "A_P_x"+s, "A_H_x"+t) for r,s,t in re.findall(
            r"\\draw\[(con|ent)link\]\s*\(map-p(\d+)\.east\)[^;]+?\(map-h(\d+)\.west\)", block, flags=re.S)]
        for seed in SEEDS:
            v = fig["seeds"][str(seed)]
            check(arrows == [tuple(l) for l in v["links"]] and
                  r"\hat y=\%s" % v["prediction"].capitalize() in block and
                  r"gold $\%s$" % fig["gold"].capitalize() in block, "Figure MAP / label")
    return examples
