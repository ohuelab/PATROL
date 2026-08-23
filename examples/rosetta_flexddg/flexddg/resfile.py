"""Build a Rosetta resfile from a list of mutation strings."""
from __future__ import annotations

import re
from pathlib import Path


def create_mutation_resfile(
    mutations: list[str],
    chain: str,
    output_dir: Path,
    structure_offset: int = 0,
) -> tuple[Path, Path]:
    """Write nataa_mutations.resfile + chains_to_move.txt.

    ``mutations`` items are like ``"W99A"`` (1-indexed wildtype heavy seq).
    ``structure_offset`` is subtracted to map sequence position → PDB residue
    number; defaults to 0 for Kabat/Chothia-aligned PDBs.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    resfile_path = output_dir / "nataa_mutations.resfile"
    chains_path = output_dir / "chains_to_move.txt"

    lines = ["NATAA", "start"]
    for m in mutations:
        match = re.match(r"([A-Z])(\d+)([A-Z])", m)
        if not match:
            raise ValueError(f"Cannot parse mutation string: {m!r}")
        _wt, resnum, mut = match.groups()
        pdb_resnum = int(resnum) - structure_offset
        lines.append(f"{pdb_resnum} {chain} PIKAA {mut}")

    resfile_path.write_text("\n".join(lines) + "\n")
    chains_path.write_text(chain + "\n")
    return resfile_path, chains_path
