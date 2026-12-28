# Simulated X-ray diffraction

[Project setup](../../README.md#workspace) · [Parent guide](../README.md)

[simulated_xrd_summary_long.py](simulated_xrd_summary_long.py) computes isotropic and directional scattering curves from a LAMMPS data file. The example uses the equilibrated model for Fig. 2a. Only NumPy and the Python standard library are required.

## Compute the scattering curve

Place the [annealed structure](../../1_anneal/README.md) in `$RUN/tensile`. This calculation can run before deformation. The script reads a structure with atom types, coordinates and orthogonal box bounds.

```bash
cd "$RUN/tensile"
python3 "$POST/simulated_xrd/simulated_xrd_summary_long.py" Step10-final.data
```

The output `xrd_1d_kernel_test_Step10-final.dat` contains `q` (Å⁻¹), `d` (Å), `I_iso`, `I_parallel` and `I_perp`. The default configuration uses a 256³ FFT grid, a centered cube with the shortest box edge, and 328 q bins spanning 0.3656–2.005 Å⁻¹. Check the atom-type mapping in `CONFIG` before applying the script to another model.

## Normalize the isotropic curve

The DAT file contains raw intensities. For the simulated points in Fig. 2a, convert q to nm⁻¹ and divide the intensity by its integral on that converted grid. This separate step writes a two-column CSV and preserves the DAT file.

```bash
cd "$RUN/tensile"
python3 - <<'PY'
import numpy as np

data = np.loadtxt("xrd_1d_kernel_test_Step10-final.dat")
q = 10.0 * data[:, 0]
intensity = data[:, 2]
integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
area = integrate(intensity, q)
if not (np.all(np.diff(q) > 0) and np.isfinite(area) and area > 0):
    raise ValueError("Check q ordering and the intensity integral")
normalized = intensity / area
np.testing.assert_allclose(integrate(normalized, q), 1.0)
np.savetxt("xrd_isotropic_normalized.csv", np.column_stack((q, normalized)),
           delimiter=",", header="q_nm_inverse,I_iso_normalized_nm", comments="")
PY
```

The result has unit area over the sampled q range. The experimental comparison curve is a separate input to the figure.
