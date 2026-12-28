"""Per-strain chain distributions; preserve all source records unchanged."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
BASE = OUT.parents[1]
SPECS = [
    ('Rg', 'tensile_results/rg_feasibility/rg_chain_values.csv', 'Rg_full_mass_A', 'chain_id', 'angstrom'),
    ('P2_L', 'chain_structure_from_extracted/chain_metrics.csv', 'P2_weighted', 'mol_id', 'dimensionless'),
    ('S_conf', 'chain_structure_from_extracted/chain_metrics.csv', 'S', 'mol_id', 'dimensionless'),
    ('epsilon_Lc', 'tensile_results/backbone_path_feasibility/chain_relative_backbone_path.csv', 'epsilon_Lc', 'chain_id', 'dimensionless'),
]
combined = []
checks = {}
for metric, source, column, chain_column, unit in SPECS:
    raw = pd.read_csv(BASE / source)
    assert len(raw) == 40100
    assert not raw.duplicated(['timestep', chain_column]).any()
    assert np.isfinite(raw[column]).all()
    assert np.array_equal(np.sort(raw.timestep.unique()), np.arange(0, 200001, 500))
    rows = []
    for step, group in raw.groupby('timestep', sort=True):
        assert np.array_equal(np.sort(group[chain_column]), np.arange(1, 101))
        strain = step / 100000
        if 'engineering_strain' in group:
            assert np.allclose(group.engineering_strain, strain, atol=1e-12)
        values = group[column].to_numpy()
        mean, sd = float(values.mean()), float(values.std(ddof=1))
        p5, p10, p90, p95 = np.quantile(values, [.05, .10, .90, .95], method='linear')
        # Independent check of the interpolation convention using sorted ranks.
        ordered = sorted(values)
        for q, observed in zip([.05, .10, .90, .95], [p5, p10, p90, p95]):
            rank = 99 * q
            lo = int(np.floor(rank))
            expected = ordered[lo] + (rank - lo) * (ordered[lo + 1] - ordered[lo])
            assert np.isclose(observed, expected, rtol=1e-13, atol=1e-13)
        assert values.min() <= p5 <= p10 <= p90 <= p95 <= values.max()
        rows.append(dict(timestep=int(step), engineering_strain=strain, n_chains=100,
                         mean=mean, sd_sample=sd, mean_minus_sd=mean-sd, mean_plus_sd=mean+sd,
                         minimum=float(values.min()), maximum=float(values.max()),
                         p05=float(p5), p95=float(p95), p10=float(p10), p90=float(p90)))
    result = pd.DataFrame(rows)
    common = result.copy()
    common.insert(0, 'parameter', metric)
    common.insert(1, 'unit', unit)
    combined.append(common)
    if metric == 'epsilon_Lc':
        assert result.loc[0, 'mean':'p90'].eq(0).all()
        for name in list(result.columns[3:]):
            result[name + '_percent'] = result[name] * 100
    result.to_csv(OUT / f'{metric}_statistics.csv', index=False, float_format='%.15g')
    checks[metric] = dict(source=source, source_column=column, unit=unit, n_rows=len(raw), n_strain_points=len(result), n_chains_per_point=100)

all_results = pd.concat(combined, ignore_index=True)
all_results.to_csv(OUT / 'all_parameters_statistics.csv', index=False, float_format='%.15g')
# Reconcile with previously delivered mean and sample SD results.
for metric, source, mean_column, sd_column in [
    ('Rg', 'tensile_results/rg_feasibility/rg_strain_summary.csv', 'Rg_full_mass_A_mean', 'Rg_full_mass_A_std_sample'),
    ('epsilon_Lc', 'tensile_results/backbone_path_feasibility/strain_summary.csv', 'epsilon_Lc_mean', 'epsilon_Lc_std_sample'),
]:
    reference = pd.read_csv(BASE / source)
    merged = all_results[all_results.parameter.eq(metric)].merge(reference, on='timestep', validate='one_to_one')
    assert np.allclose(merged['mean'], merged[mean_column], rtol=1e-10, atol=1e-10)
    assert np.allclose(merged.sd_sample, merged[sd_column], rtol=1e-10, atol=1e-10)
    checks[metric]['previous_mean_sd_agree'] = True
(OUT / 'validation.json').write_text(json.dumps(checks, indent=2) + '\n')
print('Completed: four parameter CSVs and one combined CSV; 401 strain points, 100 chains each.')
