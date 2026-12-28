# Conformational straightness Sconf

[Project setup](../../../README.md#workspace) · [Parent guide](../README.md)

Fig. 8a uses the ratio `S = Re / Lc`. Here `Re` is the three-dimensional end-to-end distance and `Lc` is the sum of the lengths of consecutive backbone segments. Both use continuous coordinates across periodic boundaries.

Run the [PEG extractor](../README.md#extract-and-measure-the-backbone) first. If you already produced `chain_structure_from_extracted/chain_metrics.csv` with the x-axis setting, read that table directly. The analyzer is identical in `p2_l`, `s_conf` and `epsilon_lc`.

To run [analyze_peg_chain_structure.py](analyze_peg_chain_structure.py) on the extracted files, keep the wildcard quoted so that Python expands it.

```bash
cd "$RUN/tensile"
python3 "$POST/chain_structure/s_conf/analyze_peg_chain_structure.py" \
  'peg_chain_coords_from_lammpstrj/*.data' --axis x
```

Use `chain_structure_from_extracted/chain_metrics.csv` for each chain's `Re`, `Lc` (Å) and `S` (dimensionless). The frame average is `mean_S` in `frame_summary.csv` in the same directory.

The ratio lies between 0 and 1, with 1 indicating a straight backbone. `S_parallel` uses the end-to-end projection on the chosen axis. Changing `--axis` changes the projected columns but leaves `S` unchanged.

[calculate_statistics.py](calculate_statistics.py) is shared across all four chain metrics. Follow the [joint statistics instructions](../README.md#joint-statistics) after completing both the Rg and extension workflows.
