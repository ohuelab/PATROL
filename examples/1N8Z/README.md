# 1N8Z worked example

The canonical PATROL example: optimising the CDR-H3 of an anti-VEGF Fab
(PDB 1N8Z, Avastin-like) with two recipes.

| Config | Generator | Surrogate | Acquisition | Oracle |
|--------|-----------|-----------|-------------|--------|
| `config_mock.yaml`        | naive          | GPR(BLOSUM)  | tchebycheff_greedy | mock |
| `config_tchebycheff.yaml` | AbLang2 + REINFORCE | GPR(AbLang2) | tchebycheff_greedy | csv  |

## Smoke test (no Rosetta required)

```bash
uv run python run.py examples/1N8Z/config_mock.yaml
```

Three cycles complete in well under a minute. Outputs land in
`results/1N8Z_mock/cycle_*.tsv`.

## Full run with Rosetta FlexddG

`config_tchebycheff.yaml` uses the CSV-file oracle: PATROL writes a per-cycle
request file to `oracle_queue/`, then blocks until a result file is dropped.
Run a worker that consumes those requests in another terminal — the bundled
`examples/rosetta_flexddg/run_flexddg_csv_client.py` is a minimal client that
shells out to Rosetta FlexddG (see `examples/rosetta_flexddg/README.md`).

```bash
# Terminal 1: optimizer
uv run python run.py examples/1N8Z/config_tchebycheff.yaml

# Terminal 2: affinity worker (after preparing the backrub ensemble — see
# examples/rosetta_flexddg/README.md)
export ROSETTA_BIN=/path/to/rosetta_scripts.linuxgccrelease
uv run python examples/rosetta_flexddg/run_flexddg_csv_client.py \
    --queue-dir results/1N8Z_tchebycheff/oracle_queue \
    --rosetta-bin "$ROSETTA_BIN" \
    --pdb-id 1N8Z \
    --backrub-dir examples/1N8Z/data/backrub_1N8Z \
    --mutation-xml examples/rosetta_flexddg/xml/flex_ddG-mutation_step.xml
```

For any other oracle (FoldX, AlphaFold-Multimer iPTM, wet-lab queue, …) write
your own worker that follows the same request/result CSV protocol — see
`patrol/oracle/csv_oracle.py` for the wire format.
