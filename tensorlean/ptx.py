"""Minimal PTX parser: turns nvcc-generated PTX into a list of instructions per kernel.

Only the subset that nvcc emits for the kernels in this repo is supported; anything
unknown raises ``UnsupportedPTX`` so the verifier never silently skips semantics.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


class UnsupportedPTX(Exception):
    pass


@dataclass
class Operand:
    kind: str            # reg | imm | fimm | special | sym | mem | vec | label
    text: str
    base: "Operand | None" = None   # for mem
    offset: int = 0                  # for mem
    elems: list = field(default_factory=list)  # for vec
    value: object = None             # parsed immediate

    def __repr__(self):
        return self.text


@dataclass
class Instr:
    idx: int
    op: str               # full opcode, e.g. "ld.global.v4.f32"
    parts: list           # opcode split on '.'
    operands: list
    pred: str | None = None
    pred_neg: bool = False
    line: int = 0
    text: str = ""

    @property
    def base(self):
        return self.parts[0]

    def has(self, *mods):
        return any(m in self.parts[1:] for m in mods)


@dataclass
class Param:
    name: str
    ptx_type: str         # u64, u32, f32, ...
    index: int


@dataclass
class Kernel:
    name: str
    params: list
    instrs: list
    labels: dict          # label -> instr index
    shared: dict          # symbol -> size in bytes
    reg_types: dict       # register prefix -> type (e.g. "%r" -> "b32")

    def param(self, name_or_idx):
        for p in self.params:
            if p.name == name_or_idx or p.index == name_or_idx:
                return p
        raise KeyError(name_or_idx)


_ENTRY = re.compile(r"\.entry\s+([\w$]+)\s*\(")
_PARAM = re.compile(r"\.param\s+\.(\w+)\s+([\w$]+)")
_REG = re.compile(r"\.reg\s+\.(\w+)\s+(%\w+?)<(\d+)>")
_SHARED = re.compile(r"\.shared\s+(?:\.align\s+\d+\s+)?\.(\w+)\s+([\w$]+)(?:\[(\d+)\])?")
_LABEL = re.compile(r"^([\w$]+):$")
_TYPE_BYTES = {"b8": 1, "u8": 1, "s8": 1, "b16": 2, "u16": 2, "s16": 2, "f16": 2, "bf16": 2,
               "b32": 4, "u32": 4, "s32": 4, "f32": 4, "b64": 8, "u64": 8, "s64": 8, "f64": 8}


def type_bytes(t: str) -> int:
    return _TYPE_BYTES[t]


def _split_operands(s: str):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def _parse_imm(t: str):
    if re.fullmatch(r"0[fF][0-9a-fA-F]{8}", t):
        return Operand("fimm", t, value=int(t[2:], 16))
    if re.fullmatch(r"0[dD][0-9a-fA-F]{16}", t):
        return Operand("fimm", t, value=int(t[2:], 16))
    if re.fullmatch(r"-?0[xX][0-9a-fA-F]+U?", t):
        return Operand("imm", t, value=int(t.rstrip("U"), 16))
    if re.fullmatch(r"-?\d+U?", t):
        return Operand("imm", t, value=int(t.rstrip("U")))
    return None


def parse_operand(t: str) -> Operand:
    t = t.strip()
    if t.startswith("{"):
        elems = [parse_operand(e) for e in _split_operands(t[1:-1])]
        return Operand("vec", t, elems=elems)
    if t.startswith("["):
        inner = t[1:-1].strip()
        m = re.fullmatch(r"([%\w$.]+)\s*(?:\+\s*(-?\d+))?", inner)
        if not m:
            imm = _parse_imm(inner)
            if imm is not None:
                return Operand("mem", t, base=imm)
            raise UnsupportedPTX(f"address {t}")
        return Operand("mem", t, base=parse_operand(m.group(1)), offset=int(m.group(2) or 0))
    imm = _parse_imm(t)
    if imm is not None:
        return imm
    if t.startswith("%"):
        if re.fullmatch(r"%(tid|ntid|ctaid|nctaid)\.[xyz]", t) or t in ("%laneid", "%warpid"):
            return Operand("special", t)
        return Operand("reg", t)
    if t.startswith("$"):
        return Operand("label", t)
    return Operand("sym", t)


def parse(text: str) -> dict:
    """Return {kernel_name: Kernel}."""
    kernels = {}
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        m = _ENTRY.search(lines[i])
        if not m:
            i += 1
            continue
        name = m.group(1)
        params = []
        i += 1
        while not lines[i].strip().startswith(")"):
            pm = _PARAM.search(lines[i])
            if pm:
                params.append(Param(pm.group(2), pm.group(1), len(params)))
            i += 1
        while lines[i].strip() != "{":
            i += 1
        i += 1
        depth = 1
        instrs, labels, shared, reg_types = [], {}, {}, {}
        while depth > 0:
            raw = lines[i]
            s = raw.split("//")[0].strip()
            i += 1
            if not s:
                continue
            if s == "{":
                depth += 1
                continue
            if s == "}":
                depth -= 1
                continue
            lm = _LABEL.match(s)
            if lm:
                labels[lm.group(1)] = len(instrs)
                continue
            if s.startswith(".reg"):
                rm = _REG.search(s)
                if rm:
                    reg_types[rm.group(2)] = rm.group(1)
                continue
            if s.startswith(".shared"):
                sm = _SHARED.search(s)
                elem = type_bytes(sm.group(1))
                shared[sm.group(2)] = elem * int(sm.group(3) or 1)
                continue
            if s.startswith(".pragma") or s.startswith(".loc") or s.startswith(".local"):
                if s.startswith(".local"):
                    raise UnsupportedPTX("local memory (stack) is not modelled")
                continue
            s = s.rstrip(";").strip()
            pred, neg = None, False
            if s.startswith("@"):
                ptok, s = s.split(None, 1)
                neg = ptok.startswith("@!")
                pred = ptok[2:] if neg else ptok[1:]
            parts = s.split(None, 1)
            op = parts[0]
            ops = [parse_operand(o) for o in _split_operands(parts[1])] if len(parts) > 1 else []
            instrs.append(Instr(len(instrs), op, op.split("."), ops, pred, neg, i, raw.strip()))
        kernels[name] = Kernel(name, params, instrs, labels, shared, reg_types)
    return kernels
