#!/usr/bin/env python
"""CSV-file oracle worker that scores affinities with Rosetta FlexddG.

Polls ``--queue-dir`` for ``request_NNN.tsv`` files written by
``patrol.oracle.csv_oracle.CSVFileOracle``. For each request, runs Rosetta
FlexddG against pre-computed backrub structures and writes a matching
``result_NNN.tsv``.

Usage:
    export ROSETTA_BIN=/path/to/rosetta_scripts.linuxgccrelease

    python run_flexddg_csv_client.py \
        --queue-dir /path/to/results/.../oracle_queue \
        --rosetta-bin "$ROSETTA_BIN" \
        --pdb-id 1N8Z \
        --backrub-dir examples/1N8Z/data/backrub_1N8Z \
        --mutation-xml examples/rosetta_flexddg/xml/flex_ddG-mutation_step.xml
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

# Make examples/rosetta_flexddg/ importable regardless of CWD.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from flexddg.ddg_parser import parse_case_ddg  # noqa: E402
from flexddg.resfile import create_mutation_resfile  # noqa: E402
from flexddg.runner import RosettaFlexddgRunner  # noqa: E402

logger = logging.getLogger(__name__)


def _run_one(
    rosetta_bin: str,
    mutation_xml: str,
    backrub_dir: str,
    nstruct: int,
    neighbor_distance: float,
    min_tolerance: float,
    min_max_iter: int,
    min_abs_score_convergence_threshold: float,
    tmpdir: str,
    pdb_id: str,
    resfile_path: str,
    chain: str,
    output_dir: str,
    struct_num: int,
) -> tuple[int, bool]:
    runner = RosettaFlexddgRunner(
        rosetta_bin=rosetta_bin,
        mutation_xml=Path(mutation_xml),
        backrub_dir=Path(backrub_dir),
        nstruct=nstruct,
        neighbor_distance=neighbor_distance,
        min_tolerance=min_tolerance,
        min_max_iter=min_max_iter,
        min_abs_score_convergence_threshold=min_abs_score_convergence_threshold,
        tmpdir=tmpdir,
    )
    ok = runner.run_mutation_step(
        pdb_id=pdb_id,
        resfile_path=Path(resfile_path),
        chain=chain,
        output_dir=Path(output_dir),
        struct_num=struct_num,
    )
    return struct_num, ok


def process_request(
    request_path: Path,
    args,
) -> None:
    cycle_id = request_path.stem.split("_", 1)[1]
    result_path = request_path.parent / f"result_{cycle_id}.tsv"
    if result_path.exists():
        logger.info("result already exists, skipping: %s", result_path)
        return

    df = pd.read_csv(request_path, sep="\t")
    if "seq_id" not in df.columns:
        raise ValueError(f"{request_path}: missing 'seq_id' column")

    work_dir = request_path.parent / f"work_{cycle_id}"
    work_dir.mkdir(parents=True, exist_ok=True)

    tasks: list = []
    seq_jobs = []
    for _, row in df.iterrows():
        seq_id = str(row["seq_id"])
        muts_str = str(row.get("mutations") or "")
        mutations = [m for m in muts_str.split(";") if m.strip()]
        seq_dir = work_dir / seq_id

        if not mutations:
            seq_jobs.append((seq_id, seq_dir, None, True))
            continue

        resfile_path, _ = create_mutation_resfile(
            mutations=mutations,
            chain=args.chain,
            output_dir=seq_dir / "input",
            structure_offset=args.structure_offset,
        )
        seq_jobs.append((seq_id, seq_dir, resfile_path, False))
        for s in range(1, args.nstruct + 1):
            tasks.append((seq_id, seq_dir, resfile_path, s))

    logger.info("[%s] dispatching %d Rosetta jobs over %d sequences",
                cycle_id, len(tasks), len(seq_jobs))

    if tasks:
        import multiprocessing
        with ProcessPoolExecutor(
            max_workers=args.max_workers,
            mp_context=multiprocessing.get_context("spawn"),
        ) as executor:
            futs = []
            for seq_id, seq_dir, resfile_path, struct_num in tasks:
                futs.append(executor.submit(
                    _run_one,
                    args.rosetta_bin,
                    str(args.mutation_xml),
                    str(args.backrub_dir),
                    args.nstruct,
                    args.neighbor_distance,
                    args.min_tolerance,
                    args.min_max_iter,
                    args.min_abs_score_convergence_threshold,
                    args.tmpdir,
                    args.pdb_id,
                    str(resfile_path),
                    args.chain,
                    str(seq_dir),
                    struct_num,
                ))
            for fut in as_completed(futs):
                fut.result()

    rows: list[dict] = []
    for seq_id, seq_dir, _, is_wt in seq_jobs:
        if is_wt:
            ddg = 0.0
        else:
            ddg = parse_case_ddg(
                output_dir=seq_dir, case_name=seq_id, nstruct=args.nstruct,
            )
        rows.append({"seq_id": seq_id, "ddg_wt": ddg})

    out_df = pd.DataFrame(rows)
    tmp = result_path.with_suffix(".tsv.tmp")
    out_df.to_csv(tmp, sep="\t", index=False)
    tmp.replace(result_path)
    logger.info("[%s] wrote %s (%d rows)", cycle_id, result_path.name, len(rows))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Watch a queue dir and serve PATROL FlexddG requests.",
    )
    parser.add_argument("--queue-dir", required=True, type=Path,
                        help="Directory PATROL writes request_NNN.tsv into")
    parser.add_argument("--rosetta-bin", required=True,
                        help="Path to rosetta_scripts.linuxgccrelease")
    parser.add_argument("--pdb-id", required=True,
                        help="PDB identifier (used for log messages only)")
    parser.add_argument("--backrub-dir", required=True, type=Path,
                        help="Directory holding precomputed backrub ensemble (01/.., 02/..)")
    parser.add_argument("--mutation-xml", default="examples/rosetta_flexddg/xml/flex_ddG-mutation_step.xml",
                        type=Path)
    parser.add_argument("--chain", default="H")
    parser.add_argument("--structure-offset", type=int, default=0)
    parser.add_argument("--nstruct", type=int, default=1)
    parser.add_argument("--neighbor-distance", type=float, default=12.0)
    parser.add_argument("--min-tolerance", type=float, default=1e-6)
    parser.add_argument("--min-max-iter", type=int, default=5000)
    parser.add_argument("--min-abs-score-convergence-threshold", type=float, default=1.0)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--poll-interval", type=float, default=5.0)
    parser.add_argument("--tmpdir", default="")
    parser.add_argument("--once", action="store_true",
                        help="Process all current requests then exit (no polling)")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    args.queue_dir.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()

    while True:
        for req in sorted(args.queue_dir.glob("request_*.tsv")):
            if req.name in seen:
                continue
            seen.add(req.name)
            try:
                process_request(req, args)
            except Exception as e:
                logger.exception("error handling %s: %s", req, e)

        if args.once:
            return
        time.sleep(args.poll_interval)


if __name__ == "__main__":
    main()
