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
from dgl.dataloading import GraphDataLoader
from lightning.fabric.loggers import CSVLogger
from lightning.fabric.strategies import FSDPStrategy

def test(args, model, loader, criterion, fabric: Fabric):

    test_errors = []
    indiv_errors = []

    fabric.print('-------------------- Testing Started --------------------')
    model.eval()
    start_time = time.time()
    for g, lg, fg, target, ids in loader:

        # Get model's output
        with torch.no_grad():
            output, _, _, _, _ = model(g, lg, fg)

        # Get overall error
        test_error = criterion(output, target)
        test_errors.append(test_error.item())

        # Get per output error
        targets = torch.hsplit(target, int(target.shape[1]))
        outputs = torch.hsplit(output, int(output.shape[1]))
        individual_errors = [criterion(outputs[i], targets[i]) for i in range(len(outputs))]
        indiv_errors.append([error.item() for error in individual_errors])

        # Get predictions and truths as lists
        reals = target.squeeze(dim=0).tolist()
        preds = output.squeeze(dim=0).tolist()

        # save data to be logged
        test_data = {
            'id': ids[0]
        }
        for i in range(args.out_dims):
            test_data[f'prediction {args.out_names[i]}'] = preds[i]
            test_data[f'truth {args.out_names[i]}'] = reals[i]
        test_data['overall error'] = test_error.item()
        for i in range(args.out_dims):
            test_data[f'error {args.out_names[i]}'] = individual_errors[i].item()
        fabric.log_dict(test_data)
    end_time = time.time()
    fabric.print('-------------------- Testing Finished --------------------')

    fabric.print('Final Results')
    fabric.print(f'Time taken: {end_time - start_time} seconds')
    error = np.mean(test_errors)
    indiv_error = np.mean(indiv_errors, axis=0)
    fabric.print(f'Overall Error: {error}')
    for i in range(len(indiv_error)):
        fabric.print(f'{args.out_names[i]} Error: {indiv_error[i]}')


def main(args):

    logger = CSVLogger(
        root_dir=args.save_dir,
        name=args.run_name,
        flush_logs_every_n_steps=1
    )
    policy = {encoder, EdgeGatedGraphConv, multiheaded}
    fsdp_strategy = FSDPStrategy(auto_wrap_policy=policy, state_dict_type='full')
    if args.accelerator == 'cpu' or args.accelerator == 'mps':
        fabric = Fabric(accelerator=args.accelerator, devices=args.n_devices, num_nodes=args.n_nodes, loggers=logger)
    elif args.accelerator == 'gpu' or args.accelerator == 'cuda':
        fabric = Fabric(accelerator=args.accelerator, devices=args.n_devices, num_nodes=args.n_nodes, strategy=fsdp_strategy, loggers=logger)
    else:
        fabric = Fabric(accelerator='auto', devices=args.n_devices, num_nodes=args.n_nodes, loggers=logger)
    fabric.launch()
    fabric.seed_everything(args.seed)

    # ------------------------------------- DATASET SETUP -------------------------------------
    data = StructureDataset(args, process=args.process)
    testing_loader = GraphDataLoader(data, collate_fn=data.collate_tt, batch_size=1, shuffle=False)
    testing_loader = fabric.setup_dataloaders(testing_loader)

    # ------------------------------------- MODEL AND LOSS/ERROR FUNCTION SETUP -------------------------------------
    model = Graphformer(args=args)
    model = fabric.setup_module(model)

    saved_model = osp.join(args.model_path, args.model_name)
    assert osp.exists(saved_model), f'No model save as {args.model_name} exists in path {str(args.model_path)}'
    state_dicts = {'model': model}
    fabric.load(saved_model, state=state_dicts)

    criterion = nn.L1Loss()

    test(args, model, testing_loader, criterion, fabric)


if __name__ == "__main__":
    args = parse_args('test')
    main(args)
