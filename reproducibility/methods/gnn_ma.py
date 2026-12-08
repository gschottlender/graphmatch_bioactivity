"""GNN-MA with the published features and attention restricted to real bonds."""

from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem

from upstream_model import GraphMatchingNetwork


ELEMENTS = ("C", "O", "N", "H", "S", "P", "F", "Cl", "Br", "I")
BONDS = (Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC)


class Graph(NamedTuple):
    nodes: torch.Tensor
    edges: torch.Tensor
    adjacent: torch.Tensor
    atom_mask: torch.Tensor
    bond_mask: torch.Tensor


def encode(smiles):
    """Reproduce the original edge_no_sidechain encoder on a saved SMILES."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("A benchmark molecule could not be encoded")
    nodes, attributes, adjacent = [], [], []
    for atom in mol.GetAtoms():
        symbol = atom.GetSymbol()
        nodes.append([symbol == value for value in ELEMENTS] + [
            symbol not in ELEMENTS, 0, atom.GetIsAromatic(), atom.IsInRing(),
        ])
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        attr = [bond.GetBondType() == kind for kind in BONDS] + [
            bond.GetIsAromatic(), bond.IsInRing(),
        ]
        adjacent.extend([(i, j), (j, i)])
        attributes.extend([attr, attr])
    return (np.asarray(nodes, dtype=np.float32), np.asarray(attributes, dtype=np.float32).reshape(-1, 6),
            np.asarray(adjacent, dtype=np.int64).reshape(-1, 2))


class GraphCache:
    """Keep one packed graph per ligand and pad only the graphs in a given batch."""

    def __init__(self, structures, device):
        self.device = device
        self.ids = {smiles: idx for idx, smiles in enumerate(structures)}
        nodes, edges, adjacent = zip(*(encode(smiles) for smiles in self.ids))
        self.n_atoms = np.array([len(values) for values in nodes], dtype=np.int64)
        self.n_bonds = np.array([len(values) for values in edges], dtype=np.int64)
        self.atom_offsets = np.cumsum(self.n_atoms) - self.n_atoms
        self.bond_offsets = np.cumsum(self.n_bonds) - self.n_bonds
        self.nodes = torch.from_numpy(np.concatenate(nodes)).to(device)
        self.edges = torch.from_numpy(np.concatenate((*edges, np.zeros((1, 6), np.float32)))).to(device)
        self.adjacent = torch.from_numpy(np.concatenate((*adjacent, np.zeros((1, 2), np.int64)))).to(device)

    def _locations(self, ids, counts, offsets, padding_index):
        lengths = counts[ids]
        column = np.arange(max(int(lengths.max()), 1))
        mask = column < lengths[:, None]
        locations = np.where(mask, offsets[ids, None] + column, padding_index)
        return torch.from_numpy(locations).to(self.device), torch.from_numpy(mask).to(self.device)

    def batch(self, ids):
        node_locations, atom_mask = self._locations(ids, self.n_atoms, self.atom_offsets, 0)
        edge_locations, bond_mask = self._locations(ids, self.n_bonds, self.bond_offsets, len(self.edges) - 1)
        nodes = self.nodes[node_locations] * atom_mask.unsqueeze(-1)
        return Graph(nodes, self.edges[edge_locations], self.adjacent[edge_locations], atom_mask, bond_mask)


def gather(values, indices):
    return values.gather(1, indices[..., None].expand(-1, -1, values.size(-1)))


def sum_at(values, indices, mask, n_atoms):
    masked = values * mask[..., None]
    return values.new_zeros((values.size(0), n_atoms, values.size(-1))).scatter_add_(
        1, indices[..., None].expand_as(values), masked
    )


def intra(layer, nodes, edges, src, dst, edge_mask):
    node_sum = sum_at(gather(nodes, dst), src, edge_mask, nodes.size(1))
    edge_sum = sum_at(edges, src, edge_mask, nodes.size(1))
    nodes = layer.dropout(F.relu(F.relu(layer.lin_node(node_sum)) + F.relu(layer.lin_edge(edge_sum))))
    edge_input = torch.cat((gather(nodes, src), gather(nodes, dst), F.relu(layer.lin_edge(edges))), dim=-1)
    edges = layer.dropout(F.relu(layer.lin_edge_update(edge_input))) * edge_mask[..., None]
    return nodes, edges


def edge_attention(module, edges_a, edges_b, keys):
    # For a bondless partner, the original all-masked softmax returns a uniform
    # mean of value projections of zeros. One zero-padded key gives that value.
    keys = keys | (~keys.any(dim=1, keepdim=True) & (torch.arange(keys.size(1), device=keys.device) == 0))
    q, k, v = module.q(edges_a).unsqueeze(1), module.k(edges_b).unsqueeze(1), module.v(edges_b).unsqueeze(1)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=keys[:, None, None, :]).squeeze(1)


class BondwiseGNNMA(GraphMatchingNetwork):
    """The original parameters and readout, with non-bonds omitted from edge computation."""

    def forward(self, a, b):
        h1, h2, e1, e2 = a.nodes, b.nodes, a.edges, b.edges
        a_src, a_dst = a.adjacent.unbind(dim=-1)
        b_src, b_dst = b.adjacent.unbind(dim=-1)
        for layer in self.layers:
            h1, e1 = intra(layer, h1, e1, a_src, a_dst, a.bond_mask)
            h2, e2 = intra(layer, h2, e2, b_src, b_dst, b.bond_mask)
            cross_h1 = self.cross_node(h1, h2, mask_B=b.atom_mask)
            cross_h2 = self.cross_node(h2, h1, mask_B=a.atom_mask)
            cross_e1 = edge_attention(self.cross_edge, e1, e2, b.bond_mask)
            cross_e2 = edge_attention(self.cross_edge, e2, e1, a.bond_mask)
            agg1 = sum_at(cross_e1, a_src, a.bond_mask, h1.size(1)) + sum_at(
                cross_e1, a_dst, a.bond_mask, h1.size(1)
            )
            agg2 = sum_at(cross_e2, b_src, b.bond_mask, h2.size(1)) + sum_at(
                cross_e2, b_dst, b.bond_mask, h2.size(1)
            )
            h1 = h1 + cross_h1 + F.relu(self.edge2node.lin(agg1))
            h2 = h2 + cross_h2 + F.relu(self.edge2node.lin(agg2))
        g1 = (h1 * a.atom_mask[..., None]).sum(dim=1) / a.atom_mask.sum(dim=1, keepdim=True)
        g2 = (h2 * b.atom_mask[..., None]).sum(dim=1) / b.atom_mask.sum(dim=1, keepdim=True)
        return self.readout(torch.cat((g1, g2), dim=-1))
