# Segment orientation P₂,L

[Project setup](../../../README.md#workspace) · [Parent guide](../README.md)

Fig. 7b uses the orientation of consecutive PEG backbone segments relative to the loading axis. For each segment of length ℓ, the code computes `(3 cos²θ − 1) / 2`. It then averages the values within each chain using ℓ as the weight.

Run the [PEG extractor](../README.md#extract-and-measure-the-backbone) first. If you already produced `chain_structure_from_extracted/chain_metrics.csv` with the x-axis setting, read that table directly. The analyzer is identical in `p2_l`, `s_conf` and `epsilon_lc`.

To run [analyze_peg_chain_structure.py](analyze_peg_chain_structure.py) on the extracted files, keep the wildcard quoted so that Python expands it.

```bash
cd "$RUN/tensile"
python3 "$POST/chain_structure/p2_l/analyze_peg_chain_structure.py" \
  'peg_chain_coords_from_lammpstrj/*.data' --axis x
```

Use `--axis y` or `--axis z` for a different loading direction. For a quick input check, add `--max-frames 1 --out-dir preview_orientation` so the test leaves the full results intact.

| Output under `chain_structure_from_extracted/` | Column |
| --- | --- |
| `chain_metrics.csv` | `P2_weighted` for each chain and timestep |
| `frame_summary.csv` | `mean_P2_weighted` across chains |

Values range from −0.5 for perpendicular segments to 1 for aligned segments. The separate `P2` column gives all segments equal weight.

[calculate_statistics.py](calculate_statistics.py) is shared across all four chain metrics. Follow the [joint statistics instructions](../README.md#joint-statistics) after completing both the Rg and extension workflows.
