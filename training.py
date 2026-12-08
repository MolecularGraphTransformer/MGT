import os
import time

import numpy as np
import os.path as osp

from arguments import parse_args
from model.transformer import multiheaded
from model.alignn import EdgeGatedGraphConv
from model.graphformer import Graphformer, encoder
from data.dataset import StructureDataset

import torch
import torch.nn as nn
from lightning.fabric import Fabric
from torch.utils.data import DataLoader
from lightning.fabric.loggers import CSVLogger
from lightning.fabric.strategies import FSDPStrategy


def train(args, model, loader, optimizer, criterion, fabric):
    model.train()
    optimizer.zero_grad()
    epoch_loss = torch.zeros(2, device=fabric.device)

    for iteration, (g, lg, fg, target, _) in enumerate(loader):

        is_accumulating = not ((iteration + 1) % args.n_cum == 0 or (iteration + 1) == len(loader))

        with fabric.no_backward_sync(model, enabled=is_accumulating):
            output, _, _, _, _ = model(g, lg, fg)
            loss = criterion(output, target) / args.n_cum
            fabric.backward(loss)

        if not is_accumulating:
            optimizer.step()
            optimizer.zero_grad()

        # Save Loss
        n = target.size(0)
        epoch_loss[0] += loss.item() * args.n_cum * n
        epoch_loss[1] += n

    fabric.all_reduce(epoch_loss, reduce_op='sum')
    epoch_loss = epoch_loss[0] / epoch_loss[1]
    fabric.print('Epoch loss: %.4f' % epoch_loss)
    return model, optimizer, epoch_loss


def weighted_mse(weights):
    """MSE training loss with a per-target weight; equals nn.MSELoss when all weights are 1."""
    def criterion(output, target):
        return (weights * ((output - target) ** 2).mean(dim=0)).mean()
    return criterion


def check_splits(args, dataset, training_data, validation_data):
    for name, split in (('training', training_data), ('validation', validation_data)):
        if len(split) == 0:
            raise ValueError(f'{name} split is empty: {len(dataset)} structures with train_split={args.train_split}, '
                             f'val_split={args.val_split}; use a larger dataset or adjust --train_split/--val_split')


def get_loss_weights(args, training_data, dataset, fabric):
    """Per-target loss weights as a tensor of shape (out_dims,): ones, user values, or 1/variance normalised to mean 1."""
    rows = [dataset.id_prop_data[i][1:] for i in training_data.indices]
    num_targets = len(rows[0])
    if num_targets != args.out_dims:
        raise ValueError(f'targets in id_prop.csv have {num_targets} columns but --out_dims is {args.out_dims}')
    if args.loss_weights is None:
        weights = np.ones(args.out_dims)
    elif args.loss_weights == 'auto':
        targets = np.array(rows, dtype=np.float64)
        variances = np.var(targets, axis=0, ddof=0)
        if np.any(variances == 0):
            raise ValueError(f'Cannot compute automatic loss weights: zero variance for targets {np.flatnonzero(variances == 0).tolist()} on the training split')
        weights = 1.0 / variances
        weights = weights / weights.mean()
    else:
        weights = np.array(args.loss_weights, dtype=np.float64)
    fabric.print(f'Loss weights: {[round(float(w), 6) for w in weights]}')
    return torch.tensor(weights, dtype=torch.float32, device=fabric.device)


def validate(args, model, loader, criterion, fabric, weights):
    model.eval()
    epoch_error = torch.zeros(2, device=fabric.device)
    epoch_indiv_error = torch.zeros(args.out_dims + 1, device=fabric.device)  # per-target L1 sums, last entry is the sample count

    for g, lg, fg, target, _ in loader:
        with torch.no_grad():
            output, _, _, _, _ = model(g, lg, fg)

        # Get overall loss and error
        n = target.size(0)
        error = criterion(output, target)
        epoch_error[0] += error.item() * n
        epoch_error[1] += n

        # Get individual errors (summed over samples)
        epoch_indiv_error[:-1] += (output - target).abs().sum(dim=0)
        epoch_indiv_error[-1] += n

    fabric.all_reduce(epoch_error, reduce_op='sum')
    epoch_error = epoch_error[0] / epoch_error[1]
    fabric.all_reduce(epoch_indiv_error, reduce_op='sum')
    epoch_indiv_error = epoch_indiv_error[:-1] / epoch_indiv_error[-1]

    # Model selection metric: mean over targets of sqrt(w_k) * L1_k (equals the overall L1 when all weights are 1)
    selection_error = (weights.sqrt() * epoch_indiv_error).mean()

    error_str = 'Validation error: %.4f | Selection error: %.4f' % (epoch_error, selection_error)
    if args.out_dims > 1:
        for i in range(args.out_dims):
            error_str += str(f' | {args.out_names[i]} Error: {epoch_indiv_error[i]}')
    fabric.print(error_str)
    return epoch_error, epoch_indiv_error, selection_error


def main(args):

    if not osp.exists(args.model_path):
        os.makedirs(args.model_path)

    # ------------------------------------- FABRIC SETUP -------------------------------------
    logger = CSVLogger(
        root_dir=args.save_dir,
        name=args.run_name,
        flush_logs_every_n_steps=1
    )
    policy = {encoder, EdgeGatedGraphConv, multiheaded}
    fsdp_strategy = FSDPStrategy(auto_wrap_policy=policy, activation_checkpointing_policy=policy, state_dict_type='full')
    if args.accelerator == 'cpu' or args.accelerator == 'mps':
        fabric = Fabric(accelerator=args.accelerator, devices=args.n_devices, num_nodes=args.n_nodes, loggers=logger)
    elif args.accelerator == 'gpu' or args.accelerator == 'cuda':
        fabric = Fabric(accelerator=args.accelerator, devices=args.n_devices, num_nodes=args.n_nodes, strategy=fsdp_strategy, loggers=logger)
    else:
        fabric = Fabric(accelerator='auto', devices=args.n_devices, num_nodes=args.n_nodes, loggers=logger)
    fabric.launch()
    fabric.seed_everything(args.seed)

    # ------------------------------------- DATASET SETUP -------------------------------------
    dataset = StructureDataset(args, process=args.process)
    training_data, validation_data = torch.utils.data.random_split(dataset, [args.train_split, args.val_split], generator=torch.Generator().manual_seed(args.seed))
    check_splits(args, dataset, training_data, validation_data)
    weights = get_loss_weights(args, training_data, dataset, fabric)
    training_loader = DataLoader(training_data, collate_fn=dataset.collate_tt, batch_size=args.batch_size, shuffle=True)
    validation_loader = DataLoader(validation_data, collate_fn=dataset.collate_tt, batch_size=args.batch_size, shuffle=False)
    training_loader, validation_loader = fabric.setup_dataloaders(training_loader), fabric.setup_dataloaders(validation_loader)

    # ------------------------------------- MODEL, OPTIMIZER AND LOSS/ERROR FUNCTION SETUP -------------------------------------
    model = Graphformer(args=args)
    model_parameters = filter(lambda p: p.requires_grad, model.parameters())
    num_params = sum(p.numel() for p in model_parameters)
    fabric.print(f'ARCHITECTURE: \n'
                 f'\tLayers - {args.num_layers} \n'
                 f'\tMHAs - {args.n_mha} \n'
                 f'\tALIGNNs - {args.n_alignn} \n'
                 f'\tGNNs - {args.n_gnn} \n'
                 f'\tParameters - {num_params}')

    if args.load_model == 1:
        raise NotImplementedError('Fine-tuning from a pre-trained checkpoint is not yet implemented')
        # model.freeze_train()

    model = fabric.setup_module(model)

    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.decay)
    optimizer = fabric.setup_optimizers(optimizer)

    if args.load_model == 1:
        pretrain_path = osp.join(args.model_path, args.pretrain_model)
        assert osp.exists(pretrain_path), f'No model save as {args.pretrain_model} exists in path {str(args.model_path)}'
        state_dicts = {'model': model}
        fabric.load(pretrain_path, state=state_dicts)
    elif args.load_model == 2:
        lowest_path = osp.join(args.model_path, args.lowest_model)
        assert osp.exists(lowest_path), f'No model save as {args.lowest_model} exists in path {str(args.model_path)}'
        state_dicts = {'model': model, 'optimizer': optimizer}
        fabric.load(lowest_path, state=state_dicts)

    train_loss = weighted_mse(weights)
    val_loss = nn.L1Loss()

    # -------------------------------- TRAINING AND VALIDATION --------------------------------
    fabric.print('-------------------- Training and Validation Started --------------------')
    lowest_error = 1000000
    per_epoch_times = []
    start_time = time.time()

    for epoch in range(args.begin_epoch, args.epochs + 1):
        # -------------------- TRAINING --------------------
        training_start_time = time.time()
        model, optimizer, epoch_loss = train(args, model, training_loader, optimizer, train_loss, fabric)
        fabric.print(f'Training time: {time.time() - training_start_time} seconds')

        # ------------------- VALIDATION -------------------
        validation_start_time = time.time()
        epoch_error, epoch_indiv_error, selection_error = validate(args, model, validation_loader, val_loss, fabric, weights)
        fabric.print(f'Validation time: {time.time() - validation_start_time} seconds')

        # ------------------- LOG RESULTS ------------------
        per_epoch_time = time.time() - training_start_time
        per_epoch_times.append(per_epoch_time)
        fabric.print('Completed Epoch %d of %d in %.2f s' % (epoch, args.epochs, per_epoch_time))

        results = {'Train Loss': epoch_loss, 'Validation Error': epoch_error, 'Selection Error': selection_error}
        if args.out_dims > 1:
            for i in range(args.out_dims):
                results[f'{args.out_names[i]} Error'] = epoch_indiv_error[i]
        fabric.log_dict(results, step=epoch)

        # ------------- SAVE LOWEST ERROR MODEL ------------
        if selection_error < lowest_error:
            lowest_error = selection_error
            state = {'model': model, 'optimizer': optimizer}
            fabric.save(osp.join(args.model_path, args.lowest_model), state)

        # ------------------- VISUALIZE -------------------
        if epoch % 10 == 0 or epoch == 1:
            model.eval()
            g, lg, fg, target, _ = next(iter(validation_loader))
            with torch.no_grad():
                output, _, _, _, _ = model(g, lg, fg)

    fabric.print(f'Average per epoch time: {np.mean(per_epoch_times)} seconds, Total {args.epochs} epochs time: {time.time() - start_time} seconds')
    fabric.print('-------------------- Training and Validation Finished --------------------')

    state = {'model': model, 'optimizer': optimizer}
    fabric.save(osp.join(args.model_path, args.final_model), state)


if __name__ == "__main__":
    args = parse_args('train')
    main(args)
