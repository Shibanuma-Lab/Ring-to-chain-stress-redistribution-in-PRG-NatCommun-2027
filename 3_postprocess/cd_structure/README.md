# Cyclodextrin structure

[Project setup](../../README.md#workspace) · [Parent guide](../README.md)

Choose the inputs you need. The [voxel distribution](cd_cdf+CV/README.md) and [RDF](cd_rdf+coordinate/README.md) branches use CD centers. [Rendering](../visualization/README.md) also needs CD normals. [Interaction energy](cd_interaction_energy/README.md) reads the log directly and can skip both extractions.

## Extract coordinates

Use NumPy and the trajectory from the [tensile stage](../../2_tensile/README.md). Each command scans the dump, so run the second only if you need orientations.

```bash
cd "$RUN/tensile"
python3 "$POST/cd_structure/extract_cd_centers_from_lammpstrj.py" "$TRAJ" --workers 1
python3 "$POST/cd_structure/extract_cd_normal_vectors_from_lammpstrj.py" "$TRAJ" --workers 1
```

| Program | Directory | Calculation |
| --- | --- | --- |
| [Center extractor](extract_cd_centers_from_lammpstrj.py) | `cd_centers_from_lammpstrj/` | Correct periodic crossings within each CD and average its atomic coordinates |
| [Normal extractor](extract_cd_normal_vectors_from_lammpstrj.py) | `cd_normal_vectors_from_lammpstrj/` | Sort each ring by atom ID, take positions 9, 47 and 85, then form the unit normal from minimum-image displacement vectors |

For this model, each file should have 10,600 CD records plus metadata. The default numbering gives 106 consecutive rings per chain. Preserve it for the renderer. The normal definition assumes the original atom ordering within a ring.

For a single snapshot, append `--frame-index 180` or `--timestep 90000` to each command for strain 0.9. Use the same selection for PEG extraction. For the voxel and RDF analyses include frame 0 to define the reference box and cutoff. Avoid combining outputs from different trajectories in one folder.
