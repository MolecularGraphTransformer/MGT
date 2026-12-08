import dgl
import torch
import random

from dgl import BaseTransform


class MaskAtom(BaseTransform):
    def __init__(self, num_atom_fea, mask_rate, node_feat_name):
        """
        Randomly masks atoms by replacing their node features with a zero vector. To avoid leaking the identity
        of masked atoms, the `fc_feats` (Z_i * Z_j / d) of every full-graph edge incident to a masked atom are
        zeroed as well. No other edge features are modified.
        :param num_atom_fea: length of the node feature vector
        :param mask_rate: fraction of atoms to be masked (at least one atom is always masked)
        :param node_feat_name: name of the node feature field in the graph
        """
        self.num_atom_fea = num_atom_fea
        self.node_feat_name = node_feat_name
        self.mask_rate = mask_rate

    def __call__(self, g, fg=None, masked_atom_indices=None):
        """
        :param g: DGL local graph; node features are masked in place
        :param fg: optional DGL full graph; `fc_feats` of edges touching a masked atom are zeroed in place
        :param masked_atom_indices: If None, then randomly samples (num_atoms * mask rate) number of atom indices,
            otherwise a list of atom idx that sets the atoms to be masked
            (for debugging only)
        :return: the masked graph and a node subgraph holding the original features of the masked atoms
        """

        if masked_atom_indices is None:
            # sample x distinct atoms to be masked, based on mask rate. But
            # will sample at least 1 atom
            num_atoms = g.num_nodes()
            sample_size = max(1, int(num_atoms * self.mask_rate))
            masked_atom_indices = random.sample(range(num_atoms), sample_size)

        nsg = dgl.node_subgraph(g, masked_atom_indices, relabel_nodes=True, store_ids=True)
        nodes = nsg.ndata.pop(self.node_feat_name)
        for id in masked_atom_indices:
            g.ndata[self.node_feat_name][id] = torch.zeros(self.num_atom_fea)
        nsg.ndata[self.node_feat_name] = nodes
        if fg is not None and 'fc_feats' in fg.edata:
            src, dst = fg.edges()
            masked = torch.zeros(fg.num_nodes(), dtype=torch.bool)
            masked[list(masked_atom_indices)] = True
            fg.edata['fc_feats'][masked[src] | masked[dst]] = 0
        return g, nsg

    def __repr__(self):
        return '{}(num_atom_fea={}, mask_rate={})'.format(self.__class__.__name__, self.num_atom_fea, self.mask_rate)