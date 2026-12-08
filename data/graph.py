import glob
import warnings
import os.path as osp

import dgl
import torch
import numpy as np
from pymatgen.core import Structure, Molecule

from utils.positional_encoding import laplacian_eigenspace_pe

# Bump whenever graph-construction code changes in a way not captured by graph_config.
GRAPH_FORMAT_VERSION = 2
SHELL_TOL = 1e-4  # Angstrom, tolerance for keeping the whole last neighbour shell
PE_TOL = 1e-8  # absolute tolerance for grouping Laplacian eigenvalues into eigenspaces


def graph_config(args) -> dict:
    """Collect the arguments that determine how a structure is turned into graphs."""
    return {
        'local_radius': args.local_radius,
        'max_nei_num': args.max_nei_num,
        'periodic': bool(args.periodic),
        'periodic_radius': args.periodic_radius if args.periodic else None,  # unused for molecules
        'num_pe_fea': args.num_pe_fea,
        'pe_type': 'lap_proj',
        'shell_tol': SHELL_TOL,
        'pe_tol': PE_TOL,
        'format_version': GRAPH_FORMAT_VERSION,
    }


def compute_bond_cosines(edges):
    """Compute bond angle cosines from bond displacement vectors."""
    # line graph edge: (a, b), (b, c)
    # `a -> b -> c`
    # use law of cosines to compute angles cosines
    # negate src bond so displacements are like `a <- b -> c`
    # cos(theta) = ba \dot bc / (||ba|| ||bc||)
    r1 = -edges.src["r"]
    r2 = edges.dst["r"]
    bond_cosine = torch.sum(r1 * r2, dim=1) / (
        torch.norm(r1, dim=1) * torch.norm(r2, dim=1)
    )
    bond_cosine = torch.clamp(bond_cosine, -1, 1)
    return {"angle_feats": bond_cosine.unsqueeze(1)}


def find_structure_file(raw_dir, file_id) -> str:
    """Resolve the structure file for an id (exact name or unique extension match) in the raw directory."""
    # Check if file exists and there are no duplicates
    if osp.exists(osp.join(raw_dir, file_id)):
        return osp.join(raw_dir, file_id)
    elif glob.glob(osp.join(raw_dir, f'{file_id}.*')):
        files = glob.glob(osp.join(raw_dir, f'{file_id}.*'))
        if len(files) > 1:
            raise ValueError(f'More than one file with the name {file_id} exists in the raw directory')
        return files[0]
    else:
        raise FileNotFoundError(f'No file with the name {file_id} exists in the raw directory')


def load_structure(path, periodic):
    """Load a structure from file, as a Molecule if it is not periodic."""
    return Structure.from_file(path) if periodic else Molecule.from_file(path)


def build_graphs(structure, cfg: dict, atom_init, file_id=None):
    """Build the local graph, line graph and fully connected graph of a structure (file_id is only used in warnings)."""
    periodic = cfg['periodic']
    radius = cfg['local_radius']

    # Get atom features
    atom_fea = np.vstack([atom_init.get_atom_fea(structure[i].specie.number) for i in range(len(structure))])
    atom_fea = torch.Tensor(atom_fea)

    nbr_idx, nbr_fea, nbr_disp, fc_idx, fc_coulomb = [], [], [], [], []
    max_nei = cfg['max_nei_num']
    num_short = 0  # atoms with fewer than max_nei neighbours within local_radius

    # Get edges
    for idx, atm in enumerate(structure):

        # Get Neighbours for the atom
        if periodic:
            nbr = structure.get_neighbors(atm, r=radius, include_index=True)

            a, b, c = structure.lattice.abc
            diag = (a ** 2 + b ** 2 + c ** 2) ** 0.5

            if diag > cfg['periodic_radius']:
                diag = cfg['periodic_radius']

            full_nbrs = structure.get_neighbors(atm, diag, include_index=True)
        else:
            nbr = structure.get_neighbors(atm, r=radius)
            full_nbrs = structure.get_neighbors(atm, r=np.inf)

        nbr = sorted(nbr, key=lambda x: x.nn_distance)
        if len(nbr) < max_nei:
            num_short += 1
        else:
            # Keep the whole shell of the max_nei-th neighbour (degree may exceed max_nei)
            d_max = nbr[max_nei - 1].nn_distance
            nbr = [x for x in nbr if x.nn_distance <= d_max + SHELL_TOL]

        # Compile local and global edges
        nbr_idx.extend((idx, x.index) for x in nbr)
        nbr_fea.extend(x.nn_distance for x in nbr)
        nbr_disp.extend(x.coords - atm.coords for x in nbr)

        fc_idx.extend((idx, x.index) for x in full_nbrs)
        distances = np.array([x.nn_distance for x in full_nbrs])
        charges = np.array([x.specie.Z * atm.specie.Z for x in full_nbrs])
        fc_coulomb.extend(charges / distances)

    if len(nbr_idx) == 0:
        raise ValueError(f'{file_id}: no neighbours found within local_radius={radius} for any atom, '
                         f'cannot build a graph. Consider increasing --local_radius.')
    if num_short > 0:
        warnings.warn(f'{file_id}: {num_short} of {len(structure)} atoms have fewer than {max_nei} neighbours '
                      f'within local_radius={radius}. If this happens frequently, consider increasing '
                      f'--local_radius.')

    edge_idx, edge_fea, fc_index, fc_fea, edge_disp = torch.LongTensor(np.array(nbr_idx)).t().contiguous(), \
                                                      torch.tensor(np.array(nbr_fea), dtype=torch.float32).unsqueeze(dim=1), \
                                                      torch.LongTensor(np.array(fc_idx)).t().contiguous(), \
                                                      torch.tensor(np.array(fc_coulomb), dtype=torch.float32).unsqueeze(dim=1), \
                                                      torch.tensor(np.array(nbr_disp), dtype=torch.float32)

    # Construct Local Graph
    G = dgl.graph(data=(edge_idx[0], edge_idx[1]), num_nodes=atom_fea.shape[0])
    G.ndata['node_feats'] = atom_fea
    G.edata['edge_feats'] = edge_fea
    G.edata['r'] = edge_disp
    # Get Positional Encodings
    G.ndata['pes'] = laplacian_eigenspace_pe(edge_idx[0].numpy(), edge_idx[1].numpy(), atom_fea.shape[0], cfg['num_pe_fea'], tol=PE_TOL)

    # Construct Full Graph
    FG = dgl.graph(data=(fc_index[0], fc_index[1]), num_nodes=atom_fea.shape[0])
    FG.edata['fc_feats'] = fc_fea

    # Construct Line Graph
    LG = G.line_graph(shared=True)
    LG.apply_edges(compute_bond_cosines)

    return G, LG, FG
