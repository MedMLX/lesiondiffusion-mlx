"""Z3 SMT-LIB invariant proofs for VQ shapes, sampling schedules, and slab VQ tiling."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

PROOF_DIR = Path(__file__).parent
PROOFS = (
    PROOF_DIR / "vq_shapes.smt2",
    PROOF_DIR / "sampling_schedule.smt2",
    PROOF_DIR / "slab_vq.smt2",
)


@pytest.mark.parametrize("proof", PROOFS, ids=[path.name for path in PROOFS])
def test_z3_proof_unsat(proof: Path) -> None:
    """Verify every negated invariant in the SMT-LIB script is unsatisfiable."""
    z3 = shutil.which("z3")
    if z3 is None:
        pytest.skip("z3 binary not available on PATH")
    result = subprocess.run(
        [z3, "-T:15", "-smt2", str(proof)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    assert lines, f"{proof.name} produced no check-sat output"
    assert all(line == "unsat" for line in lines), f"{proof.name} output: {lines}"
