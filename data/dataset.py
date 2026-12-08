import csv
import hashlib
import json
import random
from typing import List, Tuple

import numpy as np
import os.path as osp

import dgl
import torch.utils.data
from dgl import load_graphs

from data.atom_features import AtomCustomJSONInitializer
from data.graph import graph_config, find_structure_file, load_structure, build_graphs

META_FILE = 'meta.json'


def atom_init_hash(path) -> str:
    """SHA-256 of the atom_init.json file contents."""
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def check_processed_meta(root, args):
    """Verify that root/processed was built with the graph settings requested in args."""
    proc_dir = osp.join(root, 'processed')
    meta_path = osp.join(proc_dir, META_FILE)
    hint = f'python -m data.preprocess --root {root} (same graph arguments)'
    if not osp.exists(meta_path):
        raise FileNotFoundError(f'No processed graphs found in {proc_dir}; run: {hint}')
    with open(meta_path) as f:
        cached = json.load(f)
    requested = dict(graph_config(args))
    atom_init_file = osp.join(root, 'atom_init.json')
    if osp.exists(atom_init_file):
        requested['atom_init_sha256'] = atom_init_hash(atom_init_file)
    diffs = [f'{k}: cached={cached.get(k)!r} vs requested={requested.get(k)!r}'
             for k in sorted(set(cached) | set(requested)) if cached.get(k) != requested.get(k)]
    if diffs:
        raise ValueError(f'Processed graphs in {proc_dir} do not match the requested graph settings:\n  '
                         + '\n  '.join(diffs)
                         + f'\nRe-run preprocessing with --overwrite (python -m data.preprocess --root {root} --overwrite ...) '
                           'or change the arguments to match the cached ones.')
    return cached


class StructureDataset(torch.utils.data.Dataset):
    ''' Dataset for Molecular Graph Representations '''

    def __init__(self, args, process: bool = False, random_seed: int = 123, transform=None):

        self.root = args.root
        self.random_seed = random_seed
        self.transform = transform

        self.process = process
        if self.process:
            self.cfg = graph_config(args)
            self.raw_dir = osp.join(self.root, 'raw')

            atom_init_file = osp.join(self.root, 'atom_init.json')
            assert osp.exists(atom_init_file), 'atom_init.json file does not exist!'
            self.cai = AtomCustomJSONInitializer(atom_init_file)
        else:
            self.proc_dir = osp.join(self.root, 'processed')
            check_processed_meta(self.root, args)

        id_prop_file = osp.join(self.root, 'id_prop.csv')
        assert osp.exists(id_prop_file), 'id_prop.csv file does not exist'
        with open(id_prop_file) as f:
            reader = csv.reader(f)
            self.id_prop_data = [row for row in reader]

    def __len__(self):
        return len(self.id_prop_data)

    def shuffle(self):
        random.seed(self.random_seed)
        random.shuffle(self.id_prop_data)
        return

    def __getitem__(self, idx):
        cif_id = self.id_prop_data[idx][0]

        if self.process:
            structure_path = find_structure_file(self.raw_dir, cif_id)
            structure = load_structure(structure_path, self.cfg['periodic'])
            g, lg, fg = build_graphs(structure, self.cfg, self.cai, file_id=cif_id)
        else:
            path = osp.join(self.proc_dir, f'{cif_id}.bin')
            if not osp.exists(path):
                raise FileNotFoundError(f'Processed graph {path} not found; run: '
                                        f'python -m data.preprocess --root {self.root} (same graph arguments)')
            g, lg, fg = load_graphs(path)[0]

        if self.transform:
            g = self.transform(g, fg)

        props = [float(x) for x in self.id_prop_data[idx][1:]]
        if props:
            props = np.array(props)
            return g, lg, fg, torch.tensor(props, dtype=torch.float32), cif_id
        else:
            return g, lg, fg, cif_id

    @staticmethod
    def collate_run(samples: List[Tuple[dgl.DGLGraph, dgl.DGLGraph, dgl.DGLGraph, str]]):
        # Samples are (g, lg, fg, id) without targets or (g, lg, fg, labels, id) with targets
        graphs, line_graphs, full_graphs = (list(x) for x in zip(*[s[:3] for s in samples]))
        ids = [s[-1] for s in samples]
        batched_graph = dgl.batch(graphs)
        batched_line_graph = dgl.batch(line_graphs)
        batched_full_graph = dgl.batch(full_graphs)
        return batched_graph, batched_line_graph, batched_full_graph, ids

    @staticmethod
    def collate_tt(samples: List[Tuple[dgl.DGLGraph, dgl.DGLGraph, dgl.DGLGraph, torch.Tensor, str]]):
        graphs, line_graphs, full_graphs, labels, ids = map(list, zip(*samples))
        batched_graph = dgl.batch(graphs)
        batched_line_graph = dgl.batch(line_graphs)
        batched_full_graph = dgl.batch(full_graphs)
        if len(labels[0].size()) > 0:
            return batched_graph, batched_line_graph, batched_full_graph, torch.stack(labels), ids
        else:
            return batched_graph, batched_line_graph, batched_full_graph, torch.tensor(labels), ids

    @staticmethod
    def collate_pre(samples: List[Tuple[Tuple, dgl.DGLGraph, dgl.DGLGraph, str]]):
        # Samples may or may not carry labels: (g, lg, fg, id) or (g, lg, fg, labels, id)
        graphs, line_graphs, full_graphs = (list(x) for x in zip(*[s[:3] for s in samples]))
        ids = [s[-1] for s in samples]
        graphs, nodes_sub = map(list, zip(*graphs))
        cum_n = 0
        for i, g in enumerate(graphs):
            nodes_sub[i].ndata[dgl.NID] = nodes_sub[i].ndata[dgl.NID] + cum_n
            cum_n += g.num_nodes()
        batched_graph = dgl.batch(graphs)
        batched_nodes = dgl.batch(nodes_sub)
        batched_line_graph = dgl.batch(line_graphs)
        batched_full_graph = dgl.batch(full_graphs)
        return (batched_graph, batched_nodes), batched_line_graph, batched_full_graph, ids
