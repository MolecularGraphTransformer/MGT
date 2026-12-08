import os
import pathlib
import argparse
import os.path as osp

DESCRIPTIONS = {
    'train': 'Implementation of Training strategy for the Molecular Graph Transformer',
    'pretrain': 'Implementation of Pre-Training strategy for the Molecular Graph Transformer',
    'test': 'Implementation of Testing strategy for the Molecular Graph Transformer',
    'run': 'Implementation of Inference strategy for the Molecular Graph Transformer',
}
SAVE_SUBDIRS = {'train': 'train', 'pretrain': 'pre-train', 'test': 'test', 'run': 'run'}
SAVE_DIR_HELP = {'train': 'training logs', 'pretrain': 'pre-training logs', 'test': 'test results', 'run': 'predictions'}


def add_fabric_args(parser, n_devices):
    group = parser.add_argument_group('Fabric Arguments')
    group.add_argument('--n_devices', type=int, default=n_devices, help=f'number of gpus/cpus to use on each node (default: {n_devices})')
    group.add_argument('--n_nodes', type=int, default=1, help='number of nodes/computers on which the model is being trained (default: 1)')
    group.add_argument('--accelerator', type=str, default='cuda', choices=['cpu', 'gpu', 'mps', 'cuda', 'tpu'],
                       help='device type on which the training is happening [cpu, gpu, mps (apple M1/M2 only), cuda (NVIDIA GPUs only), tpu] (default: cuda)')


def add_path_args(parser, mode):
    group = parser.add_argument_group('Save and Load Arguments')
    group.add_argument('--root', type=str, help='root directory of the dataset (required)', required=True)
    group.add_argument('--model_path', type=str, help='directory in which models/checkpoints are saved or loaded from (required)', required=True)
    group.add_argument('--run_name', type=str, default=None, help='name of run for logging purposes')
    group.add_argument('--save_dir', type=str, default=None, help=f'directory for {SAVE_DIR_HELP[mode]} (default: ./output/{SAVE_SUBDIRS[mode]})')
    if mode == 'train':
        group.add_argument('--pretrain_model', type=str, default='pretrain.ckpt', help='name of the pretrained model to load when --load_model 1')
        group.add_argument('--final_model', type=str, default='end_model.ckpt', help='name with which to save the model')
        group.add_argument('--lowest_model', type=str, default='lowest.ckpt', help='name with which to save the model with the best performance')
        group.add_argument('--load_model', type=int, default=0, choices=[0, 1, 2], help='model loading (0: train from scratch, 1: load the pretrained model [name given by --pretrain_model], 2: resume from the lowest-error checkpoint [name given by --lowest_model])')
    elif mode == 'pretrain':
        group.add_argument('--pretrain_model', type=str, default='pretrain.ckpt', help='name with which to save the pretrained model')
        group.add_argument('--load_model', type=int, default=0, choices=[0, 1], help='model loading (0: pre-train from scratch, 1: resume from the checkpoint of epoch --begin_epoch)')
        group.add_argument('--n_ckpt', type=int, default=10, help='save a checkpoint of the model every n_ckpt epochs (default: 10)')
    else:
        group.add_argument('--model_name', type=str, default='lowest.ckpt', help='name of the model to load')
    if mode != 'pretrain':
        group.add_argument('--out_names', nargs='+', type=str, default=None, help='names of the outputs [for logging purposes only]')


def add_training_args(parser, mode):
    group = parser.add_argument_group('Training Arguments')
    group.add_argument('--seed', type=int, default=123, help='random seed for reproducibility (default: 123)')
    if mode in ('train', 'pretrain'):
        group.add_argument('--n_cum', type=int, default=8, help='number of batches over which gradients are accumulated before each optimizer step (default: 8)')
        group.add_argument('--batch_size', type=int, default=2, help='batch size for training (default: 2)')
        group.add_argument('--train_split', type=float, default=0.8, help='fraction of the dataset to be used for training (default: 0.8)')
        group.add_argument('--val_split', type=float, default=0.2, help='fraction of the dataset to be used for validation (default: 0.2)')
        group.add_argument('--epochs', type=int, default=100, help='number of epochs to train for (default: 100)')
        group.add_argument('--begin_epoch', type=int, default=1, help='epoch to start (or resume) training from (default: 1)')
        group.add_argument('--lr', type=float, default=0.0001, help='learning rate (default: 0.0001)')
        group.add_argument('--decay', type=float, default=1e-5, help='weight decay for the optimizers (default: 1e-5)')
    if mode == 'train':
        group.add_argument('--loss_weights', nargs='+', type=str, default=None,
                           help="per-target weights for the MSE training loss: 'auto' = 1/variance of each target on the training split (normalised to mean 1), "
                                "or one positive value per target (default: all 1)")
    if mode == 'pretrain':
        group.add_argument('--mask_rate', type=float, default=0.2, help='fraction of atoms to mask (0-1) (default: 0.2)')


def add_data_args(parser):
    group = parser.add_argument_group('Data and Graph Arguments')
    group.add_argument('--process', type=int, default=1, choices=[0, 1], help='1: build graphs on the fly; 0: load cached graphs from <root>/processed (create with: python -m data.preprocess --root <root>) (default: 1)')
    group.add_argument('--max_nei_num', type=int, default=12, help='maximum number of nearest neighbours per atom; all neighbours tied (within 1e-4 A) with the last one are kept (default: 12)')
    group.add_argument('--local_radius', type=int, default=8, help='cutoff radius (A) used to form the local graph (default: 8)')
    group.add_argument('--periodic', type=int, default=1, choices=[0, 1], help='1: structures are periodic; 0: non-periodic (default: 1)')
    group.add_argument('--periodic_radius', type=int, default=12, help='cutoff radius (A) used to form the fully connected graph (default: 12)')
    group.add_argument('--num_pe_fea', type=int, default=10, help='number of Laplacian eigenspace-projection positional features (default: 10)')


def add_model_args(parser):
    group = parser.add_argument_group('Model Arguments')
    group.add_argument('--num_atom_fea', type=int, default=90, help='length of feature vector for atoms (default: 90)')
    group.add_argument('--num_edge_fea', type=int, default=1, help='input feature width of the edges in the local graph, before RBF expansion (default: 1; the built-in graph construction produces width 1, other values only for custom graph features)')
    group.add_argument('--num_angle_fea', type=int, default=1, help='input feature width of the edges in the line graph, before RBF expansion (default: 1; the built-in graph construction produces width 1, other values only for custom graph features)')
    group.add_argument('--num_clmb_fea', type=int, default=1, help='input feature width of the edges in the fully connected graph (default: 1; the built-in graph construction produces width 1, other values only for custom graph features)')
    group.add_argument('--num_edge_bins', type=int, default=80, help='number of bins for RBF expansion of edges in local graph (default: 80)')
    group.add_argument('--num_angle_bins', type=int, default=40, help='number of bins for RBF expansion of edges in line graph (default: 40)')
    group.add_argument('--num_clmb_bins', type=int, default=120, help='number of bins for RBF expansion of edges in fully connected graph (default: 120)')
    group.add_argument('--embedding_dims', type=int, default=128, help='dimension of the intermediate edge/angle/fully-connected embedding layers (default: 128)')
    group.add_argument('--hidden_dims', type=int, default=512, help='dimensions of each hidden layer (default: 512)')
    group.add_argument('--out_dims', type=int, default=3, help='length of output vector of the network (default: 3)')
    group.add_argument('--num_layers', type=int, default=1, help='number of encoders in the network (default: 1)')
    group.add_argument('--n_mha', type=int, default=1, help='number of attention layers in each encoder (default: 1)')
    group.add_argument('--n_alignn', type=int, default=3, help='number of ALIGNN layers in each encoder (default: 3)')
    group.add_argument('--n_gnn', type=int, default=3, help='number of edge-gated graph convolutions in each encoder (default: 3)')
    group.add_argument('--n_heads', type=int, default=4, help='number of attention heads (default: 4)')


def get_parser(mode: str) -> argparse.ArgumentParser:
    """Build the argument parser for one of the modes: 'train', 'pretrain', 'test' or 'run'."""
    if mode not in DESCRIPTIONS:
        raise ValueError(f"Unknown mode '{mode}', expected one of {list(DESCRIPTIONS)}")
    parser = argparse.ArgumentParser(description=DESCRIPTIONS[mode])
    add_fabric_args(parser, n_devices=8 if mode in ('train', 'pretrain') else 1)
    add_path_args(parser, mode)
    add_training_args(parser, mode)
    add_data_args(parser)
    add_model_args(parser)
    return parser


def parse_loss_weights(values, out_dims):
    """Validate --loss_weights: ['auto'] or out_dims positive floats. Returns 'auto' or a list of floats."""
    if len(values) == 1 and values[0] == 'auto':
        return 'auto'
    try:
        weights = [float(v) for v in values]
    except ValueError:
        raise SystemExit(f"error: --loss_weights must be 'auto' or {out_dims} positive numbers, got {values}")
    if len(weights) != out_dims:
        raise SystemExit(f'error: --loss_weights expects {out_dims} values (one per target), got {len(weights)}')
    if not all(w > 0 and w == w and w != float('inf') for w in weights):
        raise SystemExit('error: --loss_weights values must be positive and finite')
    return weights


def parse_args(mode: str, argv=None):
    """Parse the command line for the given mode and apply the post-processing shared by all entry points."""
    args = get_parser(mode).parse_args(argv)

    if mode != 'pretrain':
        if args.out_names is None:
            args.out_names = []
            for i in range(args.out_dims):
                args.out_names.append(str(i + 1))
        assert len(args.out_names) == args.out_dims, 'number of outputs and output names not the same'
    if mode == 'train' and args.loss_weights is not None:
        args.loss_weights = parse_loss_weights(args.loss_weights, args.out_dims)
    args.periodic = bool(args.periodic)
    args.process = bool(args.process)

    if args.save_dir is None:
        args.save_dir = osp.join(os.getcwd(), 'output', SAVE_SUBDIRS[mode])
        if not osp.exists(args.save_dir):
            directory = pathlib.Path(args.save_dir)
            directory.mkdir(parents=True, exist_ok=True)

    if args.run_name is None:
        args.run_name = f'{args.num_layers}_{args.n_mha}_{args.n_alignn}_{args.n_gnn}'

    return args
