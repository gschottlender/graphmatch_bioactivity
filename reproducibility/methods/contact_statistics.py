"""Published analysis functions adapted from contact_statistics.py."""
import hashlib
import math
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

def rng_for(seed, *parts):
    text = '|'.join([str(seed), *map(str, parts)])
    return np.random.default_rng(int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], 'big'))


def holm(p_values, family_size=None):
    """Holm correction. NA remains NA but consumes a planned hypothesis slot."""
    values = np.asarray(p_values, dtype=float)
    finite = np.isfinite(values)
    if np.any((values[finite] < 0) | (values[finite] > 1)):
        raise ValueError('Invalid p-value')
    m = len(values) if family_size is None else family_size
    if m < len(values):
        raise ValueError('Family size smaller than the planned tests')
    padded = np.r_[np.where(finite, values, 1.), np.ones(m-len(values))]
    order = np.argsort(padded, kind='stable')
    corrected = np.minimum(1., np.maximum.accumulate(padded[order]*np.arange(m, 0, -1)))
    result = np.empty(m)
    result[order] = corrected
    result = result[:len(values)]
    result[~finite] = np.nan
    return result


def block_summaries(differences, groups):
    values, groups = np.asarray(differences, float), np.asarray(groups, str)
    if values.ndim != 1 or groups.shape != values.shape or not np.isfinite(values).all():
        raise ValueError('Invalid paired differences/groups')
    identifiers, inverse = np.unique(groups, return_inverse=True)
    sums = np.bincount(inverse, weights=values, minlength=len(identifiers))
    sizes = np.bincount(inverse, minlength=len(identifiers))
    return sums, sizes


def sign_flip_test(contributions, rng, resamples=199999, exact_max=16, tolerance=1e-12):
    """Two-sided |sum| sign-flip test; equal-ligand mean has same ordering.

    Exactness refers to enumerating the specified sign-invariant null, not to
    proving that null assumptions hold in these nonrandomized observations.
    """
    contributions = np.asarray(contributions, dtype=float)
    if contributions.ndim != 1 or not np.isfinite(contributions).all():
        raise ValueError('Contributions must be a finite vector')
    original_n = len(contributions)
    nonzero = contributions[np.abs(contributions) > tolerance]
    effective = len(nonzero)
    threshold = abs(float(contributions.sum()))
    numeric_tolerance = max(tolerance, np.finfo(float).eps*100*float(np.abs(contributions).sum()))
    if original_n == 0:
        return {'p': np.nan, 'draws': 0, 'extremes': 0, 'mode': 'no_data',
                'effective_blocks': 0, 'mc_se': np.nan, 'resolution': np.nan}
    if threshold <= numeric_tolerance or effective == 0:
        return {'p': 1., 'draws': 1, 'extremes': 1, 'mode': 'zero_statistic',
                'effective_blocks': effective, 'mc_se': 0., 'resolution': 1.}
    exact = effective <= exact_max
    draws = 2**effective if exact else resamples
    extreme = 0
    for start in range(0, draws, 2048):
        batch = min(2048, draws-start)
        if exact:
            codes = np.arange(start, start+batch, dtype=np.uint64)[:, None]
            signs = ((codes >> np.arange(effective, dtype=np.uint64)) & 1).astype(np.int8)*2-1
        else:
            signs = rng.integers(0, 2, size=(batch, effective), dtype=np.int8)*2-1
        statistics = np.abs(np.sum(signs*nonzero, axis=1))
        extreme += int(np.count_nonzero(statistics >= threshold-numeric_tolerance))
    p = extreme/draws if exact else (extreme+1)/(draws+1)
    return {'p': p, 'draws': draws, 'extremes': extreme,
            'mode': 'exact' if exact else 'monte_carlo', 'effective_blocks': effective,
            'mc_se': 0. if exact else math.sqrt(p*(1-p)/(draws+1)),
            'resolution': 1/draws if exact else 1/(draws+1)}


def scaffold_key(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError('Invalid frozen molecule; not silently excluded')
    scaffold = MurckoScaffold.GetScaffoldForMol(molecule)
    text = Chem.MolToSmiles(scaffold, canonical=True, isomericSmiles=False)
    return text or '__ACYCLIC__', scaffold.GetNumHeavyAtoms()
