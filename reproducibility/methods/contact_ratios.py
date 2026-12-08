"""Published analysis functions adapted from 12_comparar_cocientes_contactos.py."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDConfig
from rdkit.Chem import ChemicalFeatures
from scipy.optimize import linear_sum_assignment
from . import contact_statistics as stats

KINDS = ("hbond", "pi_stacking", "hydrophobic", "ionic")
CONTROL_COLUMNS = ["anchor_id", "positive_atoms", "negative_atoms"]
SEED, PERMUTATIONS, BOOTSTRAPS, EXACT_MAX = 20261113, 199999, 19999, 16

def divide(hh, ll):
    hh, ll = np.broadcast_arrays(np.asarray(hh, dtype=float), np.asarray(ll, dtype=float))
    ratio = np.where(hh > 0, np.inf, np.nan)
    return np.divide(hh, ll, out=ratio, where=ll > 0)


def ratio_interval(blocks, rng):
    if len(blocks) < 2:
        return np.nan, np.nan, np.nan
    estimates = []
    for start in range(0, BOOTSTRAPS, 2048):
        draw = rng.integers(0, len(blocks), size=(min(2048, BOOTSTRAPS - start), len(blocks)))
        hh, ll = blocks[draw].sum(axis=1).T
        estimates.append(divide(hh, ll))
    estimates = np.concatenate(estimates)
    undefined = np.isnan(estimates)
    fraction = undefined.mean()
    if fraction > .025:
        return np.nan, np.nan, fraction
    low, high = np.quantile(estimates[~undefined], [.025, .975], method='inverted_cdf')
    return low, high, fraction


def summarize(counts):
    rows = []
    for (family, protein, name, kind), group in counts.groupby(['family', 'protein', 'name', 'kind'], sort=True):
        group = group.sort_values('anchor_id')
        means = group[['positive', 'negative']].mean()
        blocks = group.groupby('scaffold_id')[['positive', 'negative']].sum().to_numpy()
        sizes = group.groupby('scaffold_id').size().to_numpy()
        difference_sums, _ = stats.block_summaries(group.difference, group.scaffold_id)
        seed_key = ('counts', protein, kind, 'scaffold')
        test = stats.sign_flip_test(difference_sums, stats.rng_for(SEED, *seed_key, 'sign'), PERMUTATIONS, EXACT_MAX)
        low, high, undefined = ratio_interval(blocks, stats.rng_for(SEED, *seed_key, 'ratio_bootstrap'))
        rows.append(dict(family=family, protein=protein, name=name, kind=kind,
                         n_ligands=len(group), n_fragment_pairs=group.matched_fragment_pairs.sum(),
                         n_scaffolds=len(sizes), n_informative_scaffolds=test['effective_blocks'],
                         n_hh_contact_ligands=group.positive.gt(0).sum(), n_ll_contact_ligands=group.negative.gt(0).sum(),
                         mean_hh=means.positive, mean_ll=means.negative, hh_over_ll=float(divide(means.positive, means.negative)),
                         ratio_ci95_low=low, ratio_ci95_high=high, bootstrap_undefined_fraction=undefined,
                         p_scaffold=test['p'], permutation_mode=test['mode']))
    result = pd.DataFrame(rows)
    if len(result) != counts.protein.nunique() * len(KINDS):
        raise ValueError('Missing target/contact comparisons')
    result['p_holm'] = stats.holm(result.p_scaffold, family_size=len(result))
    return result


def match_labeled_fragments(fragments, molecules, factory, *, column, high, low):
    """Match prelabelled regions with the calipers and costs of the frozen contact analysis."""
    rows = []
    limits = np.array([2, 1, 1, 2])
    weights = np.array([10, 5, 5, 1])
    selected = fragments[fragments[column].isin([high, low])].drop_duplicates(
        ["anchor_id", column, "atoms_json"]
    )
    for anchor, frame in selected.groupby("anchor_id"):
        hh = frame[frame[column].eq(high)]
        ll = frame[frame[column].eq(low)]
        if hh.empty or ll.empty:
            continue
        features = {"Donor": set(), "Acceptor": set()}
        for feature in factory.GetFeaturesForMol(molecules[anchor]):
            atoms = features.get(feature.GetFamily())
            if atoms is not None:
                atoms.update(feature.GetAtomIds())

        covariates = []
        for group in (hh, ll):
            atom_sets = group.atoms_json.map(lambda text: set(json.loads(text)))
            covariates.append(np.column_stack([
                group.atom_count,
                atom_sets.map(lambda atoms: len(atoms & features["Donor"])),
                atom_sets.map(lambda atoms: len(atoms & features["Acceptor"])),
                group.boundary_bonds,
            ]))
        delta = abs(covariates[0][:, None, :] - covariates[1][None, :, :])
        allowed = (delta <= limits).all(axis=2)
        cost = np.where(allowed, (delta * weights).sum(axis=2), 1e9)
        left, right = linear_sum_assignment(cost)
        rows.extend((anchor, hh.atoms_json.iloc[a], ll.atoms_json.iloc[b])
                    for a, b in zip(left, right) if allowed[a, b])
    return pd.DataFrame(rows, columns=CONTROL_COLUMNS)

def assign_rings_by_coverage(rings, hh_atoms, ll_atoms, *, audit=None):
    """Finish each touched ring. Break ties by including the ring in both groups."""
    hh_rings, ll_rings = [], []
    for index, ring in enumerate(rings):
        hh_coverage = len(hh_atoms.intersection(ring))
        ll_coverage = len(ll_atoms.intersection(ring))
        if not (hh_coverage or ll_coverage):
            continue
        if hh_coverage >= ll_coverage:
            hh_rings.append(index)
        if ll_coverage >= hh_coverage:
            ll_rings.append(index)
        if audit is not None:
            audit["touched_rings"] += 1
            if hh_coverage and ll_coverage:
                audit["shared_rings"] += 1
                if hh_coverage > ll_coverage:
                    audit["shared_majority_hh"] += 1
                elif ll_coverage > hh_coverage:
                    audit["shared_majority_ll"] += 1
                else:
                    audit["shared_tie"] += 1
    return hh_rings, ll_rings

def fragment_events(record, atoms, rings, allowed_rings):
    atoms = set(atoms)
    touched = [set(rings[i]) for i in allowed_rings if atoms.intersection(rings[i])]
    counts = []
    for mapping in record['atom_mappings']:
        events = {kind: set() for kind in KINDS}
        for contact in record['contacts']:
            categories = set(contact["interaction_details"])
            raw_pi_flags = {"FF", "OF", "FT", "OT", "ET", "FE", "OE", "EF"}
            pi_contact = contact["interaction_type"] == "plane-plane" and bool(categories & raw_pi_flags)
            names = tuple(sorted(set(contact['ligand_atoms'])))
            mapped = {mapping[name] for name in names}
            contact_type = contact['interaction_type']
            key = (contact_type, names, json.dumps(contact['end'], sort_keys=True))
            if atoms & mapped:
                for kind in ('hbond', 'ionic'):
                    if kind in categories:
                        events[kind].add(key)
                if contact_type == 'atom-atom' and 'hydrophobic' in categories:
                    events['hydrophobic'].add(key)
            if pi_contact and any(ring <= mapped for ring in touched):
                events['pi_stacking'].add(key)
        counts.append([len(events[kind]) for kind in KINDS])
    return dict(zip(KINDS, np.mean(counts, axis=0)))

def collect_target_counts(target, fragments, records, factory, ranking):
    molecules = {row: Chem.MolFromSmiles(records[row]["parent_smiles"])
                 for row in fragments.anchor_id.unique()}
    score_column = "attention_rank" if ranking == "attention" else "joint_rank"
    if ranking == "mean_rank":
        fragments = fragments.assign(joint_rank=(fragments.attention_rank + fragments.occlusion_rank) / 2)
    if ranking != "occlusion":
        grouped = fragments.groupby("anchor_id")[score_column]
        lo = grouped.transform("quantile", q=.25)
        hi = grouped.transform("quantile", q=.75)
        high = (lo < hi) & fragments[score_column].ge(hi)
        low = (lo < hi) & fragments[score_column].le(lo)
        fragments = fragments.assign(group=np.select([high, low], ["high", "low"], "other"))
    else:
        grouped = fragments.groupby("anchor_id").occlusion_rank
        lo, hi = grouped.transform("quantile", q=.25), grouped.transform("quantile", q=.75)
        high = (lo < hi) & fragments.occlusion_rank.ge(hi) & fragments.median_signed_delta_per_atom.gt(1e-12)
        low = (lo < hi) & fragments.occlusion_rank.le(lo)
        fragments = fragments.assign(group=np.select([high, low], ["high", "low"], "other"))
    controls = match_labeled_fragments(fragments, molecules, factory, column="group", high="high", low="low")
    rows = []
    for anchor, paired in controls.groupby("anchor_id"):
        mol = molecules[anchor]
        record = records[anchor]
        rings = sorted({tuple(sorted(ring)) for ring in Chem.GetSymmSSSR(mol)
                        if all(mol.GetAtomWithIdx(atom).GetIsAromatic() for atom in ring)})
        atoms_hrf = paired.positive_atoms.map(json.loads).tolist()
        atoms_lrf = paired.negative_atoms.map(json.loads).tolist()
        rings_hrf, rings_lrf = assign_rings_by_coverage(
            rings, set().union(*atoms_hrf), set().union(*atoms_lrf)
        )
        left = [fragment_events(record, atoms, rings, rings_hrf) for atoms in atoms_hrf]
        right = [fragment_events(record, atoms, rings, rings_lrf) for atoms in atoms_lrf]
        scaffold, _ = stats.scaffold_key(record["canonical_smiles"])
        for kind in KINDS:
            positive = np.mean([event[kind] for event in left])
            negative = np.mean([event[kind] for event in right])
            rows.append(dict(family=target.family, protein=target.protein, name=target.name,
                             anchor_id=anchor, kind=kind, scaffold_id=scaffold,
                             positive=positive, negative=negative, difference=positive-negative,
                             matched_fragment_pairs=len(paired)))
    return pd.DataFrame(rows)


def reconstruct_counts(artifacts, ranking):
    panel = pd.read_csv(artifacts.file("contacts/panel.tsv"), sep="\t")
    factory = ChemicalFeatures.BuildFeatureFactory(str(Path(RDConfig.RDDataDir) / "BaseFeatures.fdef"))
    frames = []
    for target in panel.itertuples(index=False):
        folder = f"contacts/inputs/{target.family}/{target.protein}"
        rank_file = "occlusion.parquet" if ranking == "occlusion" else "joint.parquet"
        records = {row["molecule_id"]: row for row in
                   json.loads(artifacts.file(f"{folder}/contact_records.json").read_text())}
        fragments = pd.read_parquet(artifacts.file(f"{folder}/{rank_file}"))
        frames.append(collect_target_counts(target, fragments, records, factory, ranking))
    return pd.concat(frames, ignore_index=True)
