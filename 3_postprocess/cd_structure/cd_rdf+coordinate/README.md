# CD radial distribution and coordination

[Project setup](../../../README.md#workspace) · [Parent guide](../README.md)

[analyze_cd_center_rdf.py](analyze_cd_center_rdf.py) computes periodic center-to-center distances, the radial distribution function g(r) and cumulative neighbor counts. Install NumPy and SciPy, plus Matplotlib for plots. Prepare the [CD center files](../README.md#extract-coordinates), including the undeformed frame.

```bash
cd "$RUN/tensile"
python3 "$POST/cd_structure/cd_rdf+coordinate/analyze_cd_center_rdf.py" \
  --center-pattern 'cd_centers_from_lammpstrj/cd_centers_*.data' \
  --dr 0.25 --rmax 80 --selected-strains 0,0.5,1,1.5,2 --outdir cd_center_rdf
```

Keep the pattern quoted. Distances are in Å. The maximum radius must fit within half the shortest box edge at every analyzed frame. Add `--no-plots` to skip PNG files.

## Strain and cutoff

With no usable `interaction_wise_thermo_from_log.csv`, the script uses `timestep × 10⁻⁵`, which matches this tensile schedule. For a different schedule, supply `--thermo-csv PATH` with columns `Step` and `v_strain`. Missing exact steps are mapped to the nearest available step.

The default cutoff is the first minimum in the earliest frame's g(r). It stays fixed across frames. Use `--coord-cut 22.125` to reproduce the reference cutoff explicitly.

| File in `cd_center_rdf/` | Quantity |
| --- | --- |
| `cd_cd_rdf_by_frame.csv` | Fig. 5c uses `r` and `g_r`, with 320 bins at the specified resolution |
| `cd_cd_coordination_by_frame.csv` | Fig. 6a uses `coordination_first_minimum`, also stored as `coordination`. The first-peak count is a separate diagnostic |

For relative coordination, divide the series by its frame-0 value. The reference initial mean is approximately 13.989 neighbors.
