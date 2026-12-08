import os
import time

import dgl
import torch
import numpy as np
import os.path as osp
import torch.nn as nn
import torch.optim as optim

from arguments import parse_args
from model.transformer import multiheaded
from model.alignn import EdgeGatedGraphConv
from model.graphformer import Graphformer, encoder
from data.dataset import StructureDataset
from data.transforms import MaskAtom

from torch.nn import Linear
from lightning.fabric import Fabric
from torch.utils.data import DataLoader
from lightning.fabric.loggers import CSVLogger
from lightning.fabric.strategies import FSDPStrategy


def pre_train(args, loader, main_model, atom_model, main_optim, atom_optim, criterion, fabric: Fabric):
    main_model.train(), atom_model.train()
    main_optim.zero_grad(), atom_optim.zero_grad()
    epoch_loss = torch.zeros(2, device=fabric.device)

    for iteration, (graphs, lg, fg, _) in enumerate(loader):

        is_accumulating = not ((iteration + 1) % args.n_cum == 0 or (iteration + 1) == len(loader))

        g = graphs[0]
        nsg = graphs[1]
        node_idxs = nsg.ndata[dgl.NID].tolist()
        node_truths = nsg.ndata['node_feats']

        with fabric.no_backward_sync(main_model, enabled=is_accumulating), fabric.no_backward_sync(atom_model, enabled=is_accumulating):
            _, node_rep, _, _, _ = main_model(g, lg, fg)
            pred_node = atom_model(node_rep[node_idxs])
            loss = criterion(pred_node, node_truths) / args.n_cum
            fabric.backward(loss)

        if not is_accumulating:
            main_optim.step()
            main_optim.zero_grad()
            atom_optim.step()
            atom_optim.zero_grad()

        # Save Loss
        n = node_truths.size(0)
        epoch_loss[0] += loss.item() * args.n_cum * n
        epoch_loss[1] += n

    fabric.all_reduce(epoch_loss, reduce_op='sum')
    epoch_loss = epoch_loss[0] / epoch_loss[1]
    fabric.print('Epoch loss: %.4f' % epoch_loss)
    return main_model, atom_model, main_optim, atom_optim, epoch_loss


def validate(args, loader, main_model, atom_model, criterion, fabric):
    main_model.eval(), atom_model.eval()
    epoch_loss = torch.zeros(2, device=fabric.device)
    epoch_matches = torch.empty(0, device=fabric.device)

    for graphs, lg, fg, _ in loader:

        g = graphs[0]
        nsg = graphs[1]
        node_idxs = nsg.ndata[dgl.NID].tolist()
        node_truths = nsg.ndata['node_feats']

        with torch.no_grad():
            _, node_rep, _, _, _ = main_model(g, lg, fg)
            pred_node = atom_model(node_rep[node_idxs])
            loss = criterion(pred_node, node_truths)

        # Save Loss
        n = node_truths.size(0)
        epoch_loss[0] += loss.item() * n
        epoch_loss[1] += n

        # Get accuracy of current iteration
        pred_atoms = (torch.sigmoid(pred_node) > 0.5).float()
        correct_atoms = torch.all(pred_atoms == node_truths, dim=1)
        epoch_matches = torch.cat((epoch_matches, correct_atoms), dim=0)

    # Get overall accuracy accross all iterations
    accuracy = epoch_matches.to(torch.float32).mean()
    fabric.print(f'Validation accuracy: {accuracy}')

    # Get overall loss and return it
    fabric.all_reduce(epoch_loss, reduce_op='sum')
    epoch_loss = epoch_loss[0] / epoch_loss[1]
    return epoch_loss, accuracy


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
    data = StructureDataset(args, process=args.process, transform=MaskAtom(
        num_atom_fea=args.num_atom_fea, node_feat_name='node_feats', mask_rate=args.mask_rate
    ))
    training_data, validation_data = torch.utils.data.random_split(data, [args.train_split, args.val_split], generator=torch.Generator().manual_seed(args.seed))
    if len(training_data) == 0 or len(validation_data) == 0:
        raise ValueError(f'{"training" if len(training_data) == 0 else "validation"} split is empty: {len(data)} structures with '
                         f'train_split={args.train_split}, val_split={args.val_split}; use a larger dataset or adjust --train_split/--val_split')
    training_loader = DataLoader(training_data, collate_fn=data.collate_pre, batch_size=args.batch_size, shuffle=True)
    validation_loader = DataLoader(validation_data, collate_fn=data.collate_pre, batch_size=args.batch_size, shuffle=False)
    training_loader, validation_loader = fabric.setup_dataloaders(training_loader), fabric.setup_dataloaders(validation_loader)

    # ------------------------------------- MODEL, OPTIMIZER AND LOSS/ERROR FUNCTION SETUP -------------------------------------
    main_model = Graphformer(args=args)
    main_model.freeze_pretrain()
    atom_model = nn.Sequential(Linear(args.hidden_dims, args.num_atom_fea))
    main_model, atom_model = fabric.setup_module(main_model), fabric.setup_module(atom_model)

    main_optim = optim.Adam(filter(lambda p: p.requires_grad, main_model.parameters()), lr=args.lr, weight_decay=args.decay)
    atom_optim = optim.Adam(atom_model.parameters(), lr=args.lr, weight_decay=args.decay)
    main_optim, atom_optim = fabric.setup_optimizers(main_optim), fabric.setup_optimizers(atom_optim)

    if args.load_model == 1:
        # Check if there are model checkpoints
        pt_main_path = osp.join(args.model_path, f'mm_checkpoint.{args.begin_epoch}epochs.ckpt')
        pt_atom_path = osp.join(args.model_path, f'am_checkpoint.{args.begin_epoch}epochs.ckpt')
        assert osp.exists(pt_main_path) and osp.exists(pt_atom_path), f'No models checkpoint for epoch {args.begin_epoch} exist in path {str(args.model_path)}'
        # Load models
        main_state = {'model': main_model, 'optim_state': main_optim}
        fabric.load(pt_main_path, state=main_state)
        atom_state = {'node_model': atom_model, 'node_optim': atom_optim}
        fabric.load(pt_atom_path, state=atom_state)

    criterion = nn.BCEWithLogitsLoss()

    fabric.print('-------------------- Pre-Training Started --------------------', flush=True)
    lowest_error = np.inf
    per_epoch_times = []
    start_time = time.time()

    for epoch in range(args.begin_epoch, args.epochs + 1):
        # -------------------- TRAINING --------------------
        training_start_time = time.time()
        main_model, atom_model, main_optim, atom_optim, epoch_loss = pre_train(args, training_loader, main_model, atom_model, main_optim, atom_optim, criterion, fabric)
        fabric.print(f'Training time: {time.time() - training_start_time} seconds')

        # ------------------- VALIDATION -------------------
        validation_start_time = time.time()
        epoch_error, epoch_accuracy = validate(args, validation_loader, main_model, atom_model, criterion, fabric)
        fabric.print(f'Validation time: {time.time() - validation_start_time} seconds')

        # ------------------- LOG RESULTS ------------------
        per_epoch_time = time.time() - training_start_time
        fabric.print('Completed Epoch %d of %d in %.2f s' % (epoch, args.epochs, per_epoch_time), flush=True)
        per_epoch_times.append(per_epoch_time)

        fabric.log_dict({'Pre-Training Loss': epoch_loss, 'Pre-Training Error': epoch_error, 'Pre-Training Accuracy': epoch_accuracy},  step=epoch)

        # ----------------- CHECKPOINT MODEL ---------------
        if epoch % args.n_ckpt == 0:
            main_state = {'model': main_model, 'optim_state': main_optim}
            fabric.save(osp.join(args.model_path, f'mm_checkpoint.{epoch}epochs.ckpt'), main_state)
            atom_state = {'node_model': atom_model, 'node_optim': atom_optim}
            fabric.save(osp.join(args.model_path, f'am_checkpoint.{epoch}epochs.ckpt'), atom_state)

        # ------------- SAVE LOWEST ERROR MODEL ------------
        if epoch_error < lowest_error:
            lowest_error = epoch_error
            main_state = {'model': main_model, 'optim_state': main_optim}
            fabric.save(osp.join(args.model_path, args.pretrain_model), main_state)

    fabric.print(f'Average per epoch time: {np.mean(per_epoch_times)} seconds, Total {args.epochs} epochs time: {time.time() - start_time} seconds')
    fabric.print('-------------------- Pre-Training Finished --------------------')


if __name__ == "__main__":
    args = parse_args('pretrain')
    main(args)
