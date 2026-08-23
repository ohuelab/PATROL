# Rosetta FlexddG oracle

A reference implementation of the PATROL CSV-file oracle protocol that scores
ΔΔG with Rosetta FlexddG (Barlow et al. 2018). PATROL itself never imports
Rosetta; this example is what plugs the two together.

## Prerequisites

- Rosetta installed locally; `rosetta_scripts` reachable as
  `$ROSETTA_BIN` (e.g. `rosetta_scripts.linuxgccrelease`).
- A PDB whose heavy-chain ID is **H** and light-chain ID is **L**.
- The PATROL Python environment (`uv sync` from the repo root).

## End-to-end recipe (1N8Z)

1. **Generate the backrub ensemble once per target.**

   ```bash
   export ROSETTA_BIN=/path/to/rosetta_scripts.linuxgccrelease
   uv run python examples/rosetta_flexddg/prepare_backrub.py \
       --pdb examples/1N8Z/data/1N8Z.pdb \
       --out examples/1N8Z/data/backrub_1N8Z \
       --rosetta-bin "$ROSETTA_BIN" \
       --nstruct 10
   ```

   This writes `examples/1N8Z/data/backrub_1N8Z/{01..10}/{wt_minimized_3.pdb,*_0001_last.pdb}`.
   (5–20 minutes per replicate per CPU; the script parallelises across
   `--max-workers`.)

2. **Start PATROL** (terminal 1):

   ```bash
   uv run python run.py examples/1N8Z/config_greedy_hv.yaml
   ```

   PATROL writes `request_<cycle>.tsv` into
   `results/1N8Z_greedy_hv/oracle_queue/` and blocks.

3. **Start the affinity worker** (terminal 2):

   ```bash
   uv run python examples/rosetta_flexddg/run_flexddg_csv_client.py \
       --queue-dir results/1N8Z_greedy_hv/oracle_queue \
       --rosetta-bin "$ROSETTA_BIN" \
       --pdb-id 1N8Z \
       --backrub-dir examples/1N8Z/data/backrub_1N8Z \
       --mutation-xml examples/rosetta_flexddg/xml/flex_ddG-mutation_step.xml \
       --nstruct 1 --max-workers 8
   ```

   The worker polls the queue, runs Rosetta FlexddG against the cached backrub
   ensemble, and atomically drops `result_<cycle>.tsv` back into the queue.

## Wire format

Both files are TSV. PATROL writes the request, the worker writes the result.

### request_<cycle>.tsv

```
seq_id    cdrh3_seq    full_heavy_seq    light_seq    mutations    variants
abcd1234  WTPDYITAMDF  EVQ...            DIQ...       W99A;G100D
```

`mutations` is a `;`-separated list of mutation strings (e.g. `"W99A;G100D"`).
A wildtype row has an empty `mutations` cell and is conventionally assigned
ΔΔG = 0.0. `variants` is `;`-separated for multi-target setups (single-target
runs leave it empty).

### result_<cycle>.tsv

```
seq_id    ddg_wt
abcd1234  -1.42
```

For each variant `var` declared in the request, the worker writes a column
`ddg_<var>` (or `ddg_wt` for the unnamed single-target case). Every `seq_id`
present in the request must be present in the result; PATROL raises a
`ValueError` otherwise.

The result file MUST be written atomically — use the `.tsv.tmp` + `os.rename`
pattern shown in `run_flexddg_csv_client.py` so PATROL never reads a
half-written file.

## Plugging in a different oracle

Anything that follows the wire format above works as a drop-in. Examples:

- **FoldX BuildModel + AnalyseComplex** — write a worker that consumes
  `request_<cycle>.tsv`, builds a mutant PDB with FoldX, runs interface
  analysis, and writes `result_<cycle>.tsv`.
- **AlphaFold-Multimer iPTM** — fold each mutant complex, take negative iPTM
  as the ΔΔG proxy.
- **Wet-lab queue** — drop the request file into a shared filesystem the lab
  monitors; the wet-lab side fills in the result file when the assay returns.

PATROL only requires that the result file eventually appears.
