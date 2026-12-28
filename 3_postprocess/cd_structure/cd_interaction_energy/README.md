# PEG and CD interaction energies and forces

[Project setup](../../../README.md#workspace) · [Parent guide](../README.md)

[analyze_group_group_interactions.py](analyze_group_group_interactions.py) parses the group/group thermodynamic columns produced by [the tensile input](../../../2_tensile/README.md). A log containing the `v_gg_*` energy and force columns is sufficient. A coordinate trajectory alone cannot supply these columns to this reader.

```bash
cd "$RUN/tensile"
mkdir -p group_group
python3 "$POST/cd_structure/cd_interaction_energy/analyze_group_group_interactions.py" \
  --log log.lammps --output-prefix group_group/group_group
```

- `group_group/group_group_interactions.csv` contains one row per logged step and separates PEG–PEG, PEG–CD and CD–CD interactions into `pair`, `ksp` and `total` components. Energy is in kcal/mol and force in kcal/(mol·Å).
- `group_group/group_group_summary.csv` summarizes the interaction series. Matplotlib produces energy and force plots. Add `--no-plots` for CSVs only.

## Reproduce the Fig. 6b energy series

Use `pair_CD_CD_E_kcalmol`. The input selects intermolecular real-space pairs and excludes the reciprocal-space contribution from this column. For example, the reference initial value is −757030.97 kcal/mol. Divide by 100,000 to obtain −7.5703097 in the figure's units.

The reference log has 4,001 samples at 50-step intervals. For comparison with coordination or stress, select `Step` values from 0 to 200000 in steps of 500. This yields the same 401 states as the trajectory.
