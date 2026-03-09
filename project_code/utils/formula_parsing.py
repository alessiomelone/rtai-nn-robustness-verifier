from dataclasses import dataclass
from typing import Union

from lark import Lark, Transformer, v_args

# DO NOT CHANGE THIS FILE
# This file contains the grammar and parser for the DL2 formulas used in the specifications.
# It actually supports a richer set than what we use in the project (e.g., Lp norms), but that's fine.
# There should not be a need to modify this file for the project tasks.


QF_INFIX = r"""
start: formula

// ---------- Boolean formulas ----------
?formula: equivalence

?equivalence: implication
            | implication IFF equivalence          -> iff

?implication: disjunction
            | disjunction IMPLIES implication      -> impl

?disjunction: conjunction
            | disjunction (OR|DBAR) conjunction    -> or_   // accept "|" or "||" as boolean OR

?conjunction: negation
            | conjunction AND negation             -> and_

?negation: atom_formula
         | NOT negation                            -> not_
         | "(" formula ")"

?atom_formula: comparison
             | TRUE                                -> true
             | FALSE                               -> false

comparison: expr CMP expr                          -> cmp

// ---------- Arithmetic expressions ----------
?expr: sum

?sum: product
    | sum "+" product                              -> add
    | sum "-" product                              -> sub

?product: unary
        | product "*" unary                        -> mul
        | product "/" unary                        -> div

?unary: "-" unary                                  -> neg
      | "+" unary                                  -> pos
      | atom

?atom: FLOAT                                       -> float
     | VAR slice*                                  -> var
     | ABS expr ABS                                -> abs              // |x|
     | "(" expr ")"
     // minimal implicit mul "4.5x" (+ optional slices)
     | FLOAT VAR slice*                            -> floatvar
     // ---------- Lp norms ----------
     | DBAR expr DBAR normp_sub?                   -> normp            // ||x||_p
     | NORMP "(" expr "," pval ")"                 -> normp_call       // normp(x,p)

// ---------- slices (explicit variants to avoid label syntax) ----------
slice: "[" SINT ":" SINT "]"                       -> slice_both
     | "[" ":" SINT "]"                            -> slice_right
     | "[" SINT ":" "]"                            -> slice_left
     | "[" ":" "]"                                 -> slice_empty
     | "[" SINT "]"                                -> slice_single

// ---------- p subscript & values ----------
normp_sub: "_" pval
pval     : FLOAT                                   -> pnum
         | INF                                     -> pinf
         | UINF                                    -> pinf

// ---------- Tokens ----------
TRUE: /true|True|⊤/
FALSE: /false|False|⊥/

// order matters: put multi-char ops before single-char
CMP: "<=" | ">=" | "!=" | "≤" | "≥" | "=" | "<" | ">"

NOT: "¬" | "~" | "!"
AND: "∧" | "&&" | "&"

// IMPORTANT: separate single '|' (OR) from double '||' (DBAR)
OR:  "∨" | "|"
DBAR: "||"

IMPLIES: "→" | "->" | "=>"
IFF: "↔" | "<->" | "<=>"

// Give the keyword tokens a higher priority so they win over VAR
NORMP.2: /normp|NormP|NORMP/
INF.2: /inf|Inf|INF/
UINF: "∞"

VAR: /[A-Za-z_][A-Za-z0-9_]*/
SINT: /-?\d+/
FLOAT: /-?\d+(\.\d+)?/

ABS: "|"

%import common.WS
%ignore WS
%ignore /#[^\n]*/   // line comments
"""


# ---------------- AST ----------------
@dataclass(frozen=True)
class Var:
    name: str

    # Overload + - * / for easier construction of expressions
    def __add__(self, other):
        return Add(self, other)

    def __sub__(self, other):
        return Sub(self, other)

    def __mul__(self, other):
        return Mul(self, other)

    def __truediv__(self, other):
        return Div(self, other)


@dataclass(frozen=True)
class Float:
    value: float


@dataclass(frozen=True)
class Abs:
    inner: "AExpr"


@dataclass(frozen=True)
class Add:
    left: "AExpr"
    right: "AExpr"


@dataclass(frozen=True)
class Sub:
    left: "AExpr"
    right: "AExpr"


@dataclass(frozen=True)
class Mul:
    left: "AExpr"
    right: "AExpr"


@dataclass(frozen=True)
class Div:
    left: "AExpr"
    right: "AExpr"


@dataclass(frozen=True)
class Neg:
    inner: "AExpr"


@dataclass(frozen=True)
class Pos:
    inner: "AExpr"


@dataclass(frozen=True)
class NormP:
    inner: "AExpr"
    p: Union[int, float]


AExpr = Union[Float, Var, Abs, Add, Sub, Mul, Div, Neg, Pos, NormP]


@dataclass(frozen=True)
class True_:
    pass


@dataclass(frozen=True)
class False_:
    pass


@dataclass(frozen=True)
class Not:
    phi: "Formula"


@dataclass(frozen=True)
class And:
    left: "Formula"
    right: "Formula"


@dataclass(frozen=True)
class Or:
    left: "Formula"
    right: "Formula"


@dataclass(frozen=True)
class Impl:
    left: "Formula"
    right: "Formula"


@dataclass(frozen=True)
class Iff:
    left: "Formula"
    right: "Formula"


@dataclass(frozen=True)
class Cmp:
    op: str
    left: AExpr
    right: AExpr


Formula = Union[True_, False_, Not, And, Or, Impl, Iff, Cmp]


# ---------------- Transformer ----------------
@v_args(inline=True)
class T(Transformer):
    # arithmetic leaves

    def normp_sub(self, *children):
        if not children:
            raise ValueError("normp_sub: missing subscript")
        return children[-1]

    def pnum(self, t):
        return float(t)

    def pinf(self, _t):
        # treat "||·||_inf" as Abs(·) — not a NormP
        return "inf"

    def float(self, t):
        return Float(float(t))

    # Build the literal slice strings
    def slice_both(self, a, b):
        return f"[{a}:{b}]"

    def slice_right(self, b):
        return f"[:{b}]"

    def slice_left(self, a):
        return f"[{a}:]"

    def slice_empty(self):
        return "[:]"

    def slice_single(self, a):
        i = int(str(a))
        return f"[{i}:{i+1}]"

    def var(self, t, *slices):
        name = str(t) + "".join(map(str, slices))
        return Var(name)

    def abs(self, _1, x, _2):
        return Abs(x)

    def normp(self, _open, x, _close, sub=None):
        p = 2.0 if sub is None else sub
        if p == "inf":
            return Abs(x)
        if p <= 0:
            raise ValueError("Lp norm requires p > 0")
        return NormP(x, p)

    def normp_call(self, _kw, x, p):
        if p == "inf":
            return Abs(x)
        if not isinstance(p, (int, float)) or p <= 0:
            raise ValueError("normp(expr, p): p must be a positive number")
        return NormP(x, float(p))

    # arithmetic ops
    def add(self, a, b):
        return Add(a, b)

    def sub(self, a, b):
        return Sub(a, b)

    def mul(self, a, b):
        return Mul(a, b)

    def div(self, a, b):
        return Div(a, b)

    def neg(self, x):
        return Neg(x)

    def pos(self, x):
        return Pos(x)

    # implicit "4.5x" (with optional slices)
    def floatvar(self, i, v, *slices):
        name = str(v) + "".join(map(str, slices))
        return Mul(Float(float(i)), Var(name))

    # booleans / logic
    def true(self):
        return True_()

    def false(self):
        return False_()

    def not_(self, _op, p):
        return Not(p)

    def and_(self, a, _op, b):
        return And(a, b)

    def or_(self, a, _op, b):
        return Or(a, b)

    def impl(self, a, _op, b):
        return Impl(a, b)

    def iff(self, a, _op, b):
        return Iff(a, b)

    def cmp(self, a, op, b):
        if op == "≤":
            op = "<="
        elif op == "≥":
            op = ">="
        return Cmp(str(op), a, b)


parser = Lark(
    QF_INFIX,
    start="start",
    parser="lalr",
    lexer="contextual",
    propagate_positions=True,
)


def parse(src: str) -> Formula:
    parsed = T().transform(parser.parse(src))
    try:
        from lark.tree import Tree  # type: ignore
    except ImportError:  # pragma: no cover
        Tree = None  # type: ignore
    if Tree is not None and isinstance(parsed, Tree):
        if getattr(parsed, "children", None):
            return parsed.children[0]
    return parsed
