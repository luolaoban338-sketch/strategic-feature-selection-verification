"""Produce Lean propositions from rational Python branch prices."""

from fractions import Fraction as F
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from strategic_rc.joint_oracle import _price


def generate():
    laws = (
        ((-3, 1), (1, 0)),
        ((-1, 1), (1, F(1, 2))),
        ((-4, 0, 1), (1, F(2, 3), F(1, 4))),
        ((-9, -1), (1, F(1, 5))),
        ((0, 1), (F(2, 3), F(1, 3))),
        ((-1, 1), (0, 0)),
        ((-2, F(1, 3)), (F(4, 5), F(3, 7))),
        ((-7, 1), (1, F(1, 5))),
    )

    def vector(values):
        return "![" + ", ".join(f"({v})" for v in values) + "]"

    items = [
        "import Price",
        "open Certification.Price",
        "namespace Certification.Cases",
    ]
    for i, (z, r) in enumerate(laws):
        z, r = tuple(map(F, z)), tuple(map(F, r))
        for clip in (False, True):
            b = F(0) if i == 6 else F(1, 2)
            w, a = _price(z, r, b, clip)
            args = f"{str(clip).lower()} ({b}) ({w}) ({a}) {vector(z)} {vector(r)}"
            items += [
                f"theorem sample_{i}_{int(clip)} : certificate {args} = true := by decide +kernel"
            ]
    return "\n\n".join(items + ["end Certification.Cases"]) + "\n"


if __name__ == "__main__":
    print(generate(), end="")
