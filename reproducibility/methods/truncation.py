"""Published analysis functions adapted from 08_evaluar_cores_oclusion.py."""
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import numpy as np
import pandas as pd
from rdkit import Chem
from scipy.special import expit
import torch
from torch.nn.utils.rnn import pad_sequence
from torch_geometric.data import Batch
from graphmatch_bioactivity.chemistry import smiles_to_graph
from graphmatch_bioactivity.interpretation import atom_environment, prune_graph
from graphmatch_bioactivity.metrics import binary_metrics

METHODS = ("half", "fragments")
EPS = 1e-6

@dataclass
class Molecule:
    graph: object
    heavy: tuple
    hydrogen_attachments: tuple
    neighbors: tuple
    candidates: tuple

    @classmethod
    def parse(cls, smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError("A stored test SMILES could not be parsed")
        graph = smiles_to_graph(smiles)
        heavy = tuple(a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() != 1)
        heavy_set = set(heavy)
        attachments = tuple(
            (a.GetIdx(), tuple(n.GetIdx() for n in a.GetNeighbors()))
            for a in mol.GetAtoms() if a.GetAtomicNum() == 1
        )
        neighbors = tuple(tuple(n.GetIdx() for n in a.GetNeighbors()) for a in mol.GetAtoms())
        candidates = {
            tuple(i for i in atom_environment(mol, center, 2)[0] if i in heavy_set)
            for center in heavy
        }
        # Deletion of an entire graph has no score. Record only evaluable probes.
        candidates.discard(heavy)
        return cls(graph, heavy, attachments, neighbors, tuple(sorted(candidates)))

    def with_hydrogens(self, heavy_atoms):
        atoms = set(heavy_atoms)
        return tuple(sorted(atoms | {i for i, neighbors in self.hydrogen_attachments
                                     if any(j in atoms for j in neighbors)}))

    def geometry(self, atoms):
        atoms = set(atoms)
        boundary = sum(j not in atoms for i in atoms for j in self.neighbors[i])
        pending = set(atoms)
        components = 0
        while pending:
            components += 1
            frontier = [pending.pop()]
            while frontier:
                connected = pending.intersection(self.neighbors[frontier.pop()])
                pending.difference_update(connected)
                frontier.extend(connected)
        return components, boundary


class FrozenScorer:
    """Cache each induced graph's encoder states; comparison still depends on both graphs."""

    def __init__(self, models, device, batch_size):
        self.models = models
        self.device = device
        self.batch_size = batch_size
        self.molecules = {}
        self.encoded = OrderedDict()

    def molecule(self, smiles):
        if smiles not in self.molecules:
            self.molecules[smiles] = Molecule.parse(smiles)
        return self.molecules[smiles]

    def graph(self, key):
        smiles, removed = key
        graph = self.molecule(smiles).graph
        return prune_graph(graph, removed) if removed else graph

    def keep(self, smiles, atoms):
        mol = self.molecule(smiles)
        retained = set(mol.with_hydrogens(atoms))
        return (smiles, tuple(i for i in range(len(mol.neighbors)) if i not in retained))

    @torch.inference_mode()
    def score(self, pairs):
        logits = np.empty((len(pairs), len(self.models)), dtype=np.float32)
        for start in range(0, len(pairs), self.batch_size):
            chunk = pairs[start:start + self.batch_size]
            keys = list(dict.fromkeys(key for pair in chunk for key in pair))
            missing = [key for key in keys if key not in self.encoded]
            if missing:
                # Bound graph batches even when both sides introduce new masks.
                for offset in range(0, len(missing), self.batch_size):
                    current = missing[offset:offset + self.batch_size]
                    graphs = [self.graph(key) for key in current]
                    if any(graph is None for graph in graphs):
                        raise ValueError("Empty induced graph")
                    sizes = [len(g.x) for g in graphs]
                    batch = Batch.from_data_list(graphs).to(self.device)
                    states = [m.model.encoder(batch)[0].cpu().split(sizes) for m in self.models]
                    self.encoded.update(zip(current, zip(*states)))
            for key in keys:
                self.encoded.move_to_end(key)
            for index, model in enumerate(self.models):
                inputs = []
                for side in (0, 1):
                    states = [self.encoded[pair[side]][index] for pair in chunk]
                    dense = pad_sequence(states, batch_first=True).to(self.device)
                    sizes = torch.tensor([len(s) for s in states], device=self.device)
                    mask = torch.arange(dense.shape[1], device=self.device)[None, :] < sizes[:, None]
                    inputs.extend((dense, mask))
                features, _ = model.model._compare(*inputs)
                logits[start:start + len(chunk), index] = model.model.head(features).flatten().cpu().numpy()
            while len(self.encoded) > 12000:
                self.encoded.popitem(last=False)
        if not np.isfinite(logits).all():
            raise ValueError("Nonfinite model logits")
        return logits


def choose_masks(mol, support):
    if len(mol.heavy) < 2 or not len(support) or max(support) <= EPS:
        return None
    ranking = sorted(zip(mol.candidates, support), key=lambda x: (-x[1], x[0]))
    best = ranking[0][1]
    chosen = set()
    n_fragments = 0
    for fragment, effect in ranking:
        if effect < 0.5 * best or effect <= EPS:
            break
        if chosen.intersection(fragment):
            continue
        chosen.update(fragment)
        n_fragments += 1
        if n_fragments == 3:
            break
    # Overlapping probes contribute their maximum observed support per atom.
    importance = dict.fromkeys(mol.heavy, -np.inf)
    for fragment, effect in ranking:
        for atom in fragment:
            importance[atom] = max(importance[atom], effect)
    half = sorted(mol.heavy, key=lambda i: (-importance[i], i))[: (len(mol.heavy) + 1) // 2]
    return {"half": tuple(sorted(half)), "fragments": tuple(sorted(chosen))}, n_fragments


def random_core(mol, observed, rng, draws=12):
    """Match the heavy-atom budget exactly and prefer similar graph geometry."""
    size = len(observed)
    if size == len(mol.heavy):
        return observed
    n_components, boundary = mol.geometry(observed)
    heavy_set = set(mol.heavy)
    best = observed
    best_distance = (float("inf"), float("inf"))
    for attempt in range(draws):
        if n_components == 1 and attempt % 2 == 0:
            selected = {int(rng.choice(mol.heavy))}
            while len(selected) < size:
                frontier = sorted({n for i in selected for n in mol.neighbors[i]} & (heavy_set - selected))
                selected.add(int(rng.choice(frontier if frontier else sorted(heavy_set - selected))))
        else:
            selected = set(map(int, rng.choice(mol.heavy, size=size, replace=False)))
        candidate = tuple(sorted(selected))
        if candidate == observed:
            continue
        nc, nb = mol.geometry(candidate)
        distance = (abs(nc - n_components), abs(nb - boundary))
        if distance < best_distance:
            best, best_distance = candidate, distance
        if distance == (0, 0):
            break
    return best


def predict_chunk(rows, scorer, threshold, controls):
    # The caller supplies only molecular structures, original scores and IDs.
    paired = list(zip(rows.canonical_smiles_1, rows.canonical_smiles_2))
    base_keys = [((a, ()), (b, ())) for a, b in paired]
    baselines = scorer.score(base_keys)
    errors = np.abs(expit(baselines).mean(1) - rows.score.to_numpy())
    if len(errors) and errors.max() > 5e-4:
        raise ValueError(f"Frozen checkpoint disagrees with stored scores (max error {errors.max():.6g})")
    probes = []
    locations = []
    for (a, b), base in zip(paired, base_keys):
        slices = []
        for side, smiles in enumerate((a, b)):
            molecule = scorer.molecule(smiles)
            start = len(probes)
            for atoms in molecule.candidates:
                key = (smiles, molecule.with_hydrogens(atoms))
                probes.append((key, base[1]) if side == 0 else (base[0], key))
            slices.append(slice(start, len(probes)))
        locations.append(slices)
    occluded = scorer.score(probes)
    records, jobs, destinations = [], [], []
    for index, ((a, b), slices, pid, score) in enumerate(zip(paired, locations, rows.pair_id, rows.score)):
        direction = 1 if score >= threshold else -1
        record = {"pair_id": pid, "score_base": score, "base_reproduction_error": float(errors[index])}
        selections = []
        for smiles, loc in zip((a, b), slices):
            mol = scorer.molecule(smiles)
            support = direction * (baselines[index] - occluded[loc]).mean(axis=1)
            support /= np.asarray([len(fragment) for fragment in mol.candidates], dtype=float)
            selections.append(choose_masks(mol, support))
        fallback = any(item is None for item in selections)
        record["fallback"] = fallback
        record["base_positive"] = direction == 1
        record["fragments_a"] = selections[0][1] if not fallback else 0
        record["fragments_b"] = selections[1][1] if not fallback else 0
        for method in METHODS:
            column = f"score_{method}"
            masks = []
            for side, (tag, smiles) in enumerate(zip(("a", "b"), (a, b))):
                mol = scorer.molecule(smiles)
                mask = mol.heavy if fallback else selections[side][0][method]
                masks.append(mask)
                record[f"{method}_atoms_{tag}"] = list(mask)
                record[f"{method}_retained_{tag}"] = len(mask) / len(mol.heavy) if mol.heavy else 1.0
                record[f"{method}_components_{tag}"] = mol.geometry(mask)[0]
            if fallback:
                record[column] = score
            else:
                jobs.append(tuple(scorer.keep(smiles, mask) for smiles, mask in zip((a, b), masks)))
                destinations.append((record, column))
            for replicate in range(controls):
                control_col = f"{column}_random_{replicate}"
                record[f"{control_col}_same_core"] = False
                if fallback:
                    record[control_col] = score
                    continue
                seed = int.from_bytes(hashlib.sha256(f"{pid}|{method}|{replicate}".encode()).digest()[:8], "big")
                rng = np.random.default_rng(seed)
                random_masks = [random_core(scorer.molecule(s), m, rng) for s, m in zip((a, b), masks)]
                record[f"{control_col}_same_core"] = random_masks == masks
                jobs.append(tuple(scorer.keep(smiles, mask) for smiles, mask in zip((a, b), random_masks)))
                destinations.append((record, control_col))
        records.append(record)
    for (record, column), score in zip(destinations, expit(scorer.score(jobs)).mean(1)):
        record[column] = float(score)
    return pd.DataFrame(records)


def metrics_for(table, threshold, condition, controls):
    labels = table.label.to_numpy()
    base = table.score_base.to_numpy()
    rows = []
    for column in ["score_base", *(f"score_{m}" for m in METHODS),
                   *(f"score_{m}_random_{i}" for m in METHODS for i in range(controls))]:
        scores = table[column].to_numpy()
        metrics = binary_metrics(labels, scores, threshold)
        top = np.argsort(-scores)[: int(np.ceil(len(labels) * .02))]
        rows.append(dict(
            condition=condition, variant=column.removeprefix("score_"),
            positives_top_2pct=int(labels[top].sum()),
            recovery_top_2pct=float(labels[top].sum() / labels.sum()),
            decision_agreement=float(np.mean((base >= threshold) == (scores >= threshold))),
            **metrics,
        ))
    return pd.DataFrame(rows)
