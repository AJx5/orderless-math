"""An order-insensitive equation solver with exact arithmetic.

Input is a small declarative language, one statement per line:

    price_each = 4.50
    cost = 3 * price_each + 2.25
    change = 20 - cost
    ? change

Statements can come in any order, and either side of `=` may hold the unknown.
The solver:
  1. propagates: repeatedly solves any equation with exactly one unknown
     (linear in that unknown, or linear in its reciprocal);
  2. when stuck, collects every equation that is linear in the remaining
     unknowns and solves the system by Gaussian elimination over fractions;
  3. as a last resort, finds a root numerically for a single nonlinear unknown.

All arithmetic uses fractions.Fraction, so 0.1 + 0.2 really is 3/10.
Only numbers, names, + - * / ** and parentheses are accepted (no eval()).
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from fractions import Fraction

PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*%")


class SolveError(Exception):
    pass


@dataclass
class Equation:
    text: str
    lhs: ast.AST
    rhs: ast.AST
    names: frozenset


@dataclass
class Result:
    values: dict = field(default_factory=dict)
    answer_var: str | None = None
    answer: Fraction | None = None
    trace: list = field(default_factory=list)

    def answer_float(self):
        return None if self.answer is None else float(self.answer)


# ---------- parsing ----------

_ALLOWED = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name, ast.Load,
            ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd)


def _parse_expr(src: str) -> ast.AST:
    src = PERCENT.sub(r"(\1/100)", src.replace("^", "**").replace("$", "").replace(",", ""))
    try:
        tree = ast.parse(src.strip(), mode="eval")
    except SyntaxError as e:
        raise SolveError(f"cannot parse expression: {src!r}") from e
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED):
            raise SolveError(f"unsupported syntax {type(node).__name__} in {src!r}")
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            raise SolveError(f"non-numeric constant in {src!r}")
    return tree.body


def _names(node) -> frozenset:
    return frozenset(n.id for n in ast.walk(node) if isinstance(n, ast.Name))


def parse(program: str) -> tuple[list[Equation], str | None]:
    eqs, answer = [], None
    for raw in program.splitlines():
        line = raw.split("#", 1)[0].strip().rstrip(";").strip()
        if not line or line.startswith("```"):
            continue
        if line.startswith("?"):
            answer = line[1:].strip()
            continue
        if line.lower().startswith("answer"):
            answer = line.split(":", 1)[-1].split("=", 1)[-1].strip()
            continue
        if line.count("=") != 1 or any(op in line for op in ("==", "<=", ">=", "!=")):
            raise SolveError(f"each statement needs exactly one '=': {line!r}")
        left, right = line.split("=")
        lhs, rhs = _parse_expr(left), _parse_expr(right)
        eqs.append(Equation(line, lhs, rhs, _names(lhs) | _names(rhs)))
    if answer is not None and not re.fullmatch(r"[A-Za-z_]\w*", answer):
        # "? length * width" asks for an expression: solve for a synthetic variable
        expr = _parse_expr(answer)
        eqs.append(Equation(f"answer = {answer}", ast.Name("answer_", ast.Load()), expr,
                            frozenset({"answer_"}) | _names(expr)))
        answer = "answer_"
    return eqs, answer


# ---------- evaluation ----------

def _ev(node, env):
    if isinstance(node, ast.Constant):
        return Fraction(str(node.value)) if isinstance(node.value, float) else Fraction(node.value)
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.UnaryOp):
        v = _ev(node.operand, env)
        return -v if isinstance(node.op, ast.USub) else v
    a, b = _ev(node.left, env), _ev(node.right, env)
    op = node.op
    if isinstance(op, ast.Add):
        return a + b
    if isinstance(op, ast.Sub):
        return a - b
    if isinstance(op, ast.Mult):
        return a * b
    if isinstance(op, ast.Div):
        if b == 0:
            raise ZeroDivisionError
        return a / b
    if b.denominator == 1 and abs(b) <= 64:
        if a == 0 and b < 0:
            raise ZeroDivisionError
        return a ** int(b)
    return Fraction(float(a) ** float(b))  # fractional power: exactness is lost, rarely needed


def residual(eq: Equation, env) -> Fraction:
    return _ev(eq.lhs, env) - _ev(eq.rhs, env)


# ---------- solving ----------

def _solve_single(eq: Equation, var: str, env) -> Fraction | None:
    """Solve eq for var if it is linear in var or in 1/var."""
    def f(x):
        return residual(eq, {**env, var: x})

    for transform, back in ((lambda x: x, lambda y: y), (lambda y: 1 / y, lambda y: 1 / y)):
        try:
            p = [f(transform(Fraction(k))) for k in (1, 2, 3)]
        except ZeroDivisionError:
            continue
        if p[2] - p[1] == p[1] - p[0] and p[1] != p[0]:
            slope = p[1] - p[0]
            y = 1 - p[0] / slope
            try:
                x = back(y)
                if f(x) == 0:
                    return x
            except ZeroDivisionError:
                continue
    return None


def _solve_numeric(eq: Equation, var: str, env) -> Fraction | None:
    """Secant search from several starts; result rounded to a simple fraction."""
    def f(x):
        return float(residual(eq, {**env, var: Fraction(x)}))

    for x0, x1 in ((1.0, 2.0), (10.0, 20.0), (0.5, 0.25), (100.0, 200.0), (-1.0, -2.0)):
        try:
            f0, f1 = f(x0), f(x1)
            for _ in range(200):
                if f1 == f0:
                    break
                x0, x1 = x1, x1 - f1 * (x1 - x0) / (f1 - f0)
                f0, f1 = f1, f(x1)
                if abs(f1) < 1e-12:
                    guess = Fraction(x1).limit_denominator(10 ** 6)
                    return guess if abs(f(float(guess))) < 1e-9 else Fraction(x1)
        except (ZeroDivisionError, OverflowError, ValueError):
            continue
    return None


def _linear_system(eqs, unknowns, env):
    """Gaussian elimination on equations that are affine in the unknowns."""
    rows = []
    for eq in eqs:
        vs = [v for v in unknowns if v in eq.names]
        if not vs:
            continue
        try:
            zero = {**env, **{v: Fraction(0) for v in unknowns}}
            c0 = residual(eq, zero)
            coefs = {v: residual(eq, {**zero, v: Fraction(1)}) - c0 for v in vs}
            probe = {**zero, **{v: Fraction(i + 2, 3) for i, v in enumerate(vs)}}
            if residual(eq, probe) != c0 + sum(coefs[v] * probe[v] for v in vs):
                continue  # not affine
        except ZeroDivisionError:
            continue
        rows.append(([coefs.get(v, Fraction(0)) for v in unknowns], -c0, eq.text))
    if not rows:
        return {}
    m = [r[0] + [r[1]] for r in rows]
    cols = len(unknowns)
    pivots, r = [], 0
    for c in range(cols):
        piv = next((i for i in range(r, len(m)) if m[i][c] != 0), None)
        if piv is None:
            continue
        m[r], m[piv] = m[piv], m[r]
        m[r] = [x / m[r][c] for x in m[r]]
        for i in range(len(m)):
            if i != r and m[i][c] != 0:
                k = m[i][c]
                m[i] = [a - k * b for a, b in zip(m[i], m[r])]
        pivots.append(c)
        r += 1
    solved = {}
    for i, c in enumerate(pivots):
        if all(m[i][j] == 0 for j in range(cols) if j != c):
            solved[unknowns[c]] = m[i][-1]
    return solved


def solve(program: str) -> Result:
    eqs, answer_var = parse(program)
    if not eqs:
        raise SolveError("no equations")
    res = Result(answer_var=answer_var)
    env = res.values
    pending = list(eqs)
    while pending:
        progress = False
        for eq in list(pending):
            unknown = [v for v in eq.names if v not in env]
            if len(unknown) == 0:
                pending.remove(eq)
                try:
                    if residual(eq, env) != 0:
                        raise SolveError(f"contradiction: {eq.text!r} is off by {float(residual(eq, env)):g}")
                except ZeroDivisionError as e:
                    raise SolveError(f"division by zero in {eq.text!r}") from e
                progress = True
            elif len(unknown) == 1:
                v = unknown[0]
                x = _solve_single(eq, v, env)
                if x is not None:
                    env[v] = x
                    res.trace.append(f"{v} = {_fmt(x)}   from  {eq.text}")
                    pending.remove(eq)
                    progress = True
        if progress:
            continue
        unknowns = sorted({v for eq in pending for v in eq.names if v not in env})
        solved = _linear_system(pending, unknowns, env)
        if solved:
            for v, x in solved.items():
                env[v] = x
                res.trace.append(f"{v} = {_fmt(x)}   from  linear system of {len(pending)} equations")
            continue
        for eq in pending:
            unknown = [v for v in eq.names if v not in env]
            if len(unknown) == 1:
                x = _solve_numeric(eq, unknown[0], env)
                if x is not None:
                    env[unknown[0]] = x
                    res.trace.append(f"{unknown[0]} = {_fmt(x)}   numerically from  {eq.text}")
                    break
        else:
            if answer_var in env:
                break
            raise SolveError("underdetermined or unsolvable: stuck on " + "; ".join(e.text for e in pending))
    if answer_var is None:
        raise SolveError("no '? variable' line saying what to answer")
    else:
        if answer_var not in env:
            raise SolveError(f"answer variable {answer_var!r} was never determined")
        res.answer = env[answer_var]
    return res


def _fmt(x: Fraction) -> str:
    return str(x.numerator) if x.denominator == 1 else f"{float(x):g} ({x})"
