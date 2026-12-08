"""Pre-compute and cache the graphs of a dataset: python -m data.preprocess --root R [graph args]."""
import argparse
import csv
import json
import multiprocessing as mp
import os
import os.path as osp
import time
import warnings

import dgl

from arguments import add_data_args
from data.atom_features import AtomCustomJSONInitializer
from data.dataset import META_FILE, atom_init_hash
from data.graph import graph_config, find_structure_file, load_structure, build_graphs

_STATE = {}


def _init_worker(root, cfg):
    _STATE['root'] = root
    _STATE['cfg'] = cfg
    _STATE['cai'] = AtomCustomJSONInitializer(osp.join(root, 'atom_init.json'))


def _process_one(file_id):
    root, cfg = _STATE['root'], _STATE['cfg']
    path = find_structure_file(osp.join(root, 'raw'), file_id)
    structure = load_structure(path, cfg['periodic'])
    graphs = build_graphs(structure, cfg, _STATE['cai'], file_id=file_id)
    out = osp.join(root, 'processed', f'{file_id}.bin')
    dgl.save_graphs(out + '.tmp', list(graphs))
    os.replace(out + '.tmp', out)  # atomic: a partial file never looks like a cached graph
    return file_id


def read_ids(root):
    with open(osp.join(root, 'id_prop.csv')) as f:
        return [row[0] for row in csv.reader(f) if row]


def build_cache(root, cfg, workers=1, overwrite=False):
    """Build root/processed/{id}.bin for every id in id_prop.csv and write meta.json when all succeed."""
    atom_init_file = osp.join(root, 'atom_init.json')
    if not osp.exists(atom_init_file):
        raise FileNotFoundError(f'atom_init.json file does not exist in {root}')
    meta = dict(cfg, atom_init_sha256=atom_init_hash(atom_init_file))
    proc_dir = osp.join(root, 'processed')
    meta_path = osp.join(proc_dir, META_FILE)

    skip_existing = False
    if osp.exists(meta_path) and not overwrite:
        with open(meta_path) as f:
            cached = json.load(f)
        diffs = [f'{k}: cached={cached.get(k)!r} vs requested={meta.get(k)!r}'
                 for k in sorted(set(cached) | set(meta)) if cached.get(k) != meta.get(k)]
        if diffs:
            raise ValueError(f'Existing cache in {proc_dir} was built with different settings:\n  '
                             + '\n  '.join(diffs) + '\nUse --overwrite to rebuild everything.')
        skip_existing = True

    os.makedirs(proc_dir, exist_ok=True)
    if overwrite and osp.exists(meta_path):
        os.remove(meta_path)  # cache is invalid until the rebuild completes

    ids = read_ids(root)
    if len(set(ids)) != len(ids):
        warnings.warn(f'id_prop.csv in {root} contains {len(ids) - len(set(ids))} duplicate id(s); each is built once')
    ids = list(dict.fromkeys(ids))
    todo = [i for i in ids if not (skip_existing and osp.exists(osp.join(proc_dir, f'{i}.bin')))]
    print(f'{len(ids)} structures, {len(ids) - len(todo)} already cached, {len(todo)} to build')

    start = time.time()
    if todo:
        if workers > 1:
            with mp.Pool(workers, initializer=_init_worker, initargs=(root, cfg)) as pool:
                it = pool.imap_unordered(_process_one, todo)
                for n, _ in enumerate(it, 1):
                    if n % 100 == 0:
                        print(f'  {n}/{len(todo)} done')
        else:
            _init_worker(root, cfg)
            for n, file_id in enumerate(todo, 1):
                _process_one(file_id)
                if n % 100 == 0:
                    print(f'  {n}/{len(todo)} done')
    print(f'Built {len(todo)} graphs in {time.time() - start:.1f}s')

    tmp = meta_path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(meta, f, indent=2, sort_keys=True)
    os.replace(tmp, meta_path)
    return meta


def main(argv=None):
    parser = argparse.ArgumentParser(description='Pre-compute graphs for a dataset')
    parser.add_argument('--root', type=str, required=True, help='dataset directory (id_prop.csv, atom_init.json, raw/)')
    add_data_args(parser)
    parser.add_argument('--workers', type=int, default=1, help='number of worker processes (default: 1)')
    parser.add_argument('--overwrite', action='store_true', help='rebuild all graphs even if a cache exists')
    args = parser.parse_args(argv)
    args.periodic = bool(args.periodic)
    try:
        build_cache(args.root, graph_config(args), workers=args.workers, overwrite=args.overwrite)
    except (ValueError, FileNotFoundError) as e:
        parser.error(str(e))


if __name__ == '__main__':
    main()
