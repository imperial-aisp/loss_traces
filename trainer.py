import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
import torch
from opacus import PrivacyEngine, GradSampleModule
from opacus.optimizers import DPOptimizer

from config import MODEL_DIR, STORAGE_DIR, LOCAL_DIR


class Trainer:
    def __init__(self, args, dataloaders, device):
        self.args = args
        self.trainloader, self.plainloader, self.testloader = dataloaders
        self.num_epochs = args.epochs
        self.device = device
        self.loss_func = torch.nn.CrossEntropyLoss()
        self.loss_func_sample = torch.nn.CrossEntropyLoss(reduction='none')
        
        # Store indices for FFCV compatibility
        self.trained_on_indices = None
        if hasattr(args, 'use_ffcv') and args.use_ffcv:
            # For FFCV, we need to track indices separately
            if hasattr(self.trainloader, 'trained_indices'):
                self.trained_on_indices = self.trainloader.trained_indices
            elif hasattr(self.trainloader, 'indices'):
                self.trained_on_indices = self.trainloader.indices
        else:
            # For regular PyTorch loaders
            if hasattr(self.trainloader, 'dataset') and hasattr(self.trainloader.dataset, 'indices'):
                self.trained_on_indices = self.trainloader.dataset.indices

    @staticmethod
    def get_optimizer(training_params, lr, momentum, weight_decay):
        optimizer = torch.optim.SGD(
            training_params,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=True
        )
        print(optimizer)
        return optimizer

    @staticmethod
    def get_training_params(model):
        num_params = 0
        num_training_params = 0
        training_params = []
        for p in model.parameters():
            num_params += p.numel()
            if p.requires_grad:
                training_params.append(p)
                num_training_params += p.numel()
        print(f'Training {num_training_params / (10 ** 6)}M parameters out of {num_params / (10 ** 6)}M')
        return training_params

    def get_all_losses(self, model, args):
        
        all_losses = []
        all_confs = []
        all_norms = []

        # if args.clip_norm or args.private or args.noise_multiplier:
        #     model.train()
        # else:
        model.eval()

        for batch in self.plainloader:
            # if hasattr(args, 'use_ffcv') and args.use_ffcv:
            #     inputs, targets = batch['image'], batch['label']
            # else:
            inputs, targets, _indices = batch
            
            self.optimizer.zero_grad()
            model.zero_grad()

            inputs, targets = inputs.to(self.device), targets.to(self.device)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                outputs = model(inputs).squeeze(-1).squeeze(-1)

            losses = self.loss_func_sample(outputs, targets)
            all_losses.extend(losses.tolist())

            pred_confs, _ = torch.max(outputs, dim=1)
            target_confs = outputs[torch.arange(outputs.shape[0]), targets]
            outputs[torch.arange(outputs.shape[0]), targets] = float('-inf')
            pred_confs, _ = torch.max(outputs, dim=1)
            m = target_confs - pred_confs
            all_confs.extend(m.tolist())

            
        #     if args.track_grad_norms or args.clip_norm:
        #         losses.mean().backward()
        #         batch_grads = [p.grad_sample.view(p.grad_sample.size(0), -1) for p in self.training_params]
        #         batch_norms = torch.cat(batch_grads, dim=1).norm(dim=1)
        #         all_norms.append(batch_norms)

        # if args.clip_norm or args.track_grad_norms:
        #     all_norms = torch.cat(all_norms, dim=0)
        #     if args.clip_norm:
        #         all_norms = all_norms.clamp(max=args.clip_norm)
        #     all_norms = all_norms.tolist()

        # if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        #     self.scheduler.step(losses.mean())
        # else:
        #     self.scheduler.step()
        model.train()
        return all_losses, all_confs, all_norms


    def train_epoch(self, model, epoch, computed_losses, computed_confidences, grad_norms, args):
        print(f'\n{args.exp_id}-Epoch: %d' % epoch)
        model.train()
        total = 0
        correct = 0
        t0 = time.time()

        # # collect init losses
        if (args.track_computed_loss or args.track_confidences or args.track_grad_norms) and epoch == 0:
            losses, confs, norms = self.get_all_losses(model, args)
            if args.track_computed_loss:
                computed_losses.append(losses)
            if args.track_confidences:
                computed_confidences.append(confs)
            if args.track_grad_norms:
                grad_norms.append(norms)

        for batch_idx, batch in enumerate(self.trainloader):
            # if hasattr(args, 'use_ffcv') and args.use_ffcv:
            #     inputs, targets = batch['image'], batch['label']
            #     indices = batch.get('index', None)  # Get indices if available
            # else:
            inputs, targets, indices = batch

            model.zero_grad()
            self.optimizer.zero_grad()
            
            if isinstance(self.optimizer, DPOptimizer):
                self.optimizer.expected_batch_size = inputs.shape[0]

            inputs, targets = inputs.to(self.device), targets.to(self.device)

            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                outputs = model(inputs).squeeze(-1).squeeze(-1)
            
            

            if args.track_free_loss or args.track_computed_loss:
                losses = self.loss_func_sample(outputs, targets)
                if args.track_free_loss and indices is not None:
                    self.free_train_losses.loc[indices.tolist(), epoch] = losses.tolist()

                losses.mean().backward()

            else:
                losses = self.loss_func(outputs, targets)
                losses.backward()

            # losses = self.loss_func_sample(outputs, targets)
            # if args.track_free_loss and indices is not None:
            #     self.free_train_losses.loc[indices.tolist(), epoch] = losses.tolist()

            # losses.mean().backward()
            self.optimizer.step()

            _, predicted = torch.max(outputs.data, 1)
            minibatch_correct = predicted.eq(targets.data).float().cpu()
            total += targets.size(0)
            correct += minibatch_correct.sum()

        if (args.track_computed_loss or args.track_confidences or args.track_grad_norms):
            losses, confs, norms = self.get_all_losses(model, args)
            if args.track_computed_loss:
                computed_losses.append(losses)
            if args.track_confidences:
                computed_confidences.append(confs)
            if args.track_grad_norms:
                grad_norms.append(norms)


        t1 = time.time()
        self.scheduler.step()
        acc = (100. * float(correct) / float(total)) if total > 0 else 0.0
        print('Time: %d s' % (t1 - t0), 'train acc:', acc, end=' ')
        return acc

    def train_test(self, model, args, model_id):
        self.training_params = self.get_training_params(model)
        if args.arch == 'vit-b-16':
            self.optimizer = torch.optim.Adam(self.training_params, lr=args.lr, weight_decay=args.weight_decay)
        else:
            self.optimizer = self.get_optimizer(self.training_params, args.lr, args.momentum, args.weight_decay)
        # self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, args.epochs)
        if args.scheduler == 'linear':
            self.scheduler = torch.optim.lr_scheduler.LinearLR(self.optimizer, start_factor=1, end_factor=1.0)
        elif args.scheduler == 'step':
            self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=25, gamma=0.1)
        elif args.scheduler == 'cosine':
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, args.epochs)
        elif args.scheduler == 'multistep':
            self.scheduler = torch.optim.lr_scheduler.MultiStepLR(self.optimizer, milestones=[60,120,160], gamma=0.2)
        else:
            raise ValueError(f"Scheduler {args.scheduler} not supported")

        if args.private:
            privacy_engine = PrivacyEngine()
            model, self.optimizer, self.trainloader = privacy_engine.make_private_with_epsilon(max_grad_norm=args.clip_norm, module=model,
                                                                                     optimizer=self.optimizer,
                                                                                     data_loader=self.trainloader,
                                                                                     target_epsilon=args.target_epsilon,
                                                                                     target_delta=args.target_delta,
                                                                                    #  grad_sample_mode="ghost",
                                                                                    #  criterion=self.loss_func,
                                                                                     epochs=args.epochs)

        elif args.clip_norm or args.noise_multiplier:
            privacy_engine = PrivacyEngine()
            model, self.optimizer, self.trainloader = privacy_engine.make_private(
                                                                                max_grad_norm=args.clip_norm if args.clip_norm else 0.0,
                                                                                module=model,
                                                                                optimizer=self.optimizer,
                                                                                data_loader=self.trainloader,
                                                                                # grad_sample_mode="ghost",
                                                                                # criterion=self.loss_func,
                                                                                noise_multiplier=args.noise_multiplier if args.noise_multiplier else 0.0
                                                                                )

        if args.track_grad_norms and not isinstance(model, GradSampleModule):
            model = GradSampleModule(model)

        # init loss stores
        computed_losses = []
        computed_confidences = []
        grad_norms = []

        # Get dataset size for loss tracking
        if hasattr(args, 'use_ffcv') and args.use_ffcv:
            # For FFCV, estimate dataset size from batch iterations
            dataset_size = len(self.trainloader) * args.batchsize
        else:
            dataset_size = len(self.trainloader.dataset)

        self.free_train_losses = pd.DataFrame(np.full((dataset_size, args.epochs), np.nan))
        self.free_train_confidences = pd.DataFrame(np.full((dataset_size, args.epochs), np.nan))

        num_training = dataset_size
        if hasattr(args, 'use_ffcv') and args.use_ffcv:
            num_test = len(self.testloader) * args.batchsize
        else:
            num_test = len(self.testloader.dataset)
        print('Training on: ', num_training, 'Testing on: ', num_test)

        steps_per_epoch = (num_training // args.batchsize)
        if (num_training % args.batchsize != 0):
            steps_per_epoch += 1

        print(f'-------- Training model {model_id} --------')
        print('\n==> Starting training')

        for epoch in range(args.epochs):
            train_acc = self.train_epoch(model, epoch, computed_losses, computed_confidences, grad_norms, args)
            test_acc = self.test(model, args)

            if args.checkpoint and (epoch + 1) % 5 == 0:
                save_model(model, args, self.trainloader, train_acc, test_acc, checkpoint=True, epoch=epoch, 
                          trainer_indices=self.trained_on_indices)

        if args.track_free_loss:
            save_free_loss(self.free_train_losses, args)

        if args.track_computed_loss:
            save_tracking_data(computed_losses, args)

        if args.track_confidences:
            save_tracking_data(computed_confidences, args, save_dir="confidences")

        if args.track_grad_norms:
            save_tracking_data(grad_norms, args, save_dir="grad_norms")

        save_model(model, args, self.trainloader, train_acc, test_acc, trainer_indices=self.trained_on_indices)

    def test(self, model, args):
        model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for batch in self.testloader:
                # if hasattr(args, 'use_ffcv') and args.use_ffcv:
                #     inputs, targets = batch['image'], batch['label']
                # else:
                inputs, targets, _indices = batch

                inputs, targets = inputs.to(self.device), targets.to(self.device)
                outputs = model(inputs).squeeze(-1).squeeze(-1)

                _, predicted = torch.max(outputs.data, 1)
                total += targets.size(0)
                correct_idx = predicted.eq(targets.data).cpu()
                correct += correct_idx.sum()

        acc = 100. * float(correct) / float(total)
        print(f'{self.args.exp_id}, test acc:', acc)
        return acc


def save_free_loss(train_loss, args):
    train_dir = os.path.join(STORAGE_DIR, 'free_train_losses')
    os.makedirs(train_dir, exist_ok=True)
    file = args.exp_id

    if args.dual:
        file += f'_dual_{args.dual}'
    file += '.pq'

    train_path = os.path.join(train_dir, file)
    train_loss.to_parquet(train_path)


def save_tracking_data(computed_losses, args, save_dir=None):
    if not save_dir:
        outdir = os.path.join(STORAGE_DIR, 'losses')
    else:
        outdir = os.path.join(STORAGE_DIR, save_dir)

    os.makedirs(outdir, exist_ok=True)

    file = args.exp_id
    if args.dual:
        file += f'_dual_{args.dual}'
    elif args.shadow_count:
        file += f'_shadow_{str(args.shadow_id)}'
    file += '.pq'

    fullpath = os.path.join(outdir, file)
    if os.path.exists(fullpath):
        print("'DUPLICATE' LOSS - OVERWRITING PREVIOUS", file=sys.stderr)

    print(fullpath)
    pd.DataFrame(computed_losses).transpose().to_parquet(fullpath)

def save_model(model, args, trainloader, train_acc, test_acc, checkpoint=False, epoch=None, trainer_indices=None):
    if args.shadow_count:
        save_name = 'shadow_' + str(args.shadow_id)
    elif args.dual:
        save_name = f'dual_{args.dual}'
    elif args.track_computed_loss or args.track_free_loss:
        save_name = 'target'
    else:
        save_name = 'model'

    model_state_dict = model.state_dict()

    # Get trained indices - handle both FFCV and regular PyTorch loaders
    if trainer_indices is not None:
        trained_indices = trainer_indices
    elif hasattr(trainloader, 'dataset') and hasattr(trainloader.dataset, 'indices'):
        trained_indices = trainloader.dataset.indices
    elif hasattr(trainloader, 'indices'):
        trained_indices = trainloader.indices
    else:
        # If we can't get indices, we'll store None
        trained_indices = None

    dic = {
        'model_state_dict': model_state_dict,
        'hyperparameters': vars(args),
        'trained_on_indices': trained_indices,
        'arch': args.arch,
        'seed': args.seed,
        'dataset': args.dataset,
        'train_acc': train_acc,
        'test_acc': test_acc
    }

    dir = os.path.join(MODEL_DIR, args.exp_id)

    if checkpoint:
        dir = os.path.join(dir, f'checkpoint_before_{epoch + 1}')
    print(dir)
    os.makedirs(dir, exist_ok=True)
    fullpath = os.path.join(dir, save_name)
    torch.save(dic, fullpath)
