# Engineering stress by molecular group

[Project setup](../../README.md#workspace) · [Parent guide](../README.md)

[process_lammpstrj_eng_stress.py](process_lammpstrj_eng_stress.py) sums per-atom stresses separately for PEG and CD and combines them into the system response. For x loading, the engineering volume is `Ly(0) × Lz(0) × Lx(t)`. Each atomic stress sum is divided by this volume and multiplied by 0.101325 to obtain MPa.

## Run on a 100-chain trajectory

Use the dump and log produced by [the tensile input](../../2_tensile/README.md). Pass the filename and number of chains explicitly because the program defaults to a 50-chain example. Matplotlib is needed for the stress–strain plot.

```bash
cd "$RUN/tensile"
python3 "$POST/eng_stress_calculate/process_lammpstrj_eng_stress.py" \
  --dump "$TRAJ" --axis x --num-chains 100 --molecules-per-chain 107 \
  --interaction-source log --log log.lammps \
  --output interaction_component_eng_stress_from_lammpstrj.csv
```

Use `--no-ss-plot` to skip the PNG or `--target-timestep 100000 --target-component total` to also export per-molecule stress at that saved step. The supplied dump includes the xx tensor components only.

## Read the output

The default CSV contains 401 frames. `Strain` is dimensionless. The [extension workflow](../chain_structure/epsilon_lc/README.md) expects this exact CSV name in the tensile directory.

| Column | Interpretation |
| --- | --- |
| `PRG_eng_stress` | Total engineering stress, Fig. 3a Case 1 |
| `CD_eng_stress` | Ring contribution, Fig. 3b |
| `PEG_eng_stress` | Chain contribution, Figs. 3b and 8 |
| `PEG_PEG_pair_eng_MPa`, `PEG_CD_pair_eng_MPa`, `CD_CD_pair_eng_MPa` | Pair interaction stresses read from the log at matching steps |

Check that the PEG and CD contributions sum to the total within rounding. For Fig. 3c divide each contribution by the total at nonzero strains. The reference table sets the initial ring and chain fractions to 1 and 0 explicitly. Use the log for global pair tallies. The dump option is intended for diagnostics.
