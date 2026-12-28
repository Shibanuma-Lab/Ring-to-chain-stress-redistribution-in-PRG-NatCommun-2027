# Whole-cell visualization

[Project setup](../../README.md#workspace) · [Parent guide](../README.md)

[visualize_extracted_model.py](visualize_extracted_model.py) draws PEG backbones as tubes, end groups as spheres and CD rings as hollow tapered solids. It uses NumPy, PyVista, VTK and Pillow. Off-screen rendering requires a working graphics backend.

## Prepare one frame

Run the [PEG extractor](../chain_structure/README.md) and both [CD extractors](../cd_structure/README.md). Keep the default sequential IDs, directory names and filenames. If you only need frame 0, the following commands extract that single state. Skip this block if you already have all three sets.

```bash
cd "$RUN/tensile"
python3 "$POST/chain_structure/extract_peg_chain_coords_from_lammpstrj.py" "$TRAJ" --frame-index 0 --workers 1
python3 "$POST/cd_structure/extract_cd_centers_from_lammpstrj.py" "$TRAJ" --frame-index 0
python3 "$POST/cd_structure/extract_cd_normal_vectors_from_lammpstrj.py" "$TRAJ" --frame-index 0
```

## Render a snapshot

Pass the three directories explicitly because the default paths are relative to the renderer's location. The renderer verifies that the frame and timestep match in all three files, even when you hide a component.

```bash
cd "$RUN/tensile"
python3 "$POST/visualization/visualize_extracted_model.py" \
  --frame-index 0 --view z --auto-camera-fit \
  --chain-dir peg_chain_coords_from_lammpstrj \
  --center-dir cd_centers_from_lammpstrj \
  --normal-dir cd_normal_vectors_from_lammpstrj \
  --output model_visualization/frame0.png
```

The output directory contains the PNG and a matching JSON file with rendering metadata. Use a distinct output name for each view. The default image is 3840 × 2160. For a quick preview, append `--max-chains 1 --width 640 --height 360 --chain-sides 8 --cd-sides 12 --anti-aliasing none`.

| Option | Effect |
| --- | --- |
| `--frame-index 180` or `--timestep 90000` | Select strain 0.9 in the reference run. Use one selector and prepare the matching files first |
| `--view x`, `y`, `z` or `iso` | Choose the camera direction. Parallel projection is enabled by default |
| `--cd-opacity 0.6` | Make rings translucent |
| `--no-show-cds` or `--no-show-chains` | Hide one component |
| `--pbc-mode wrapped` or `continuous` | Display the periodic cell or continuous chains |
| `--camera-scale VALUE` | Use one scale across snapshots. Omit `--auto-camera-fit` when setting a fixed scale |

On a headless machine with EGL support, try `export VTK_DEFAULT_OPENGL_WINDOW=vtkEGLRenderWindow` before launching Python. For an interactive window on a desktop, add `--interactive`.

The renderer works on extracted frames. Automatic selection and tracking of dense and sparse subregions are outside this directory's scope.
