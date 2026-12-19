import json
import numpy as np
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt
import os
from loguru import logger
from torch.utils.data import DataLoader, TensorDataset
from CQA.models.glm_saga.elasticnet import IndexedTensorDataset, IndexedDataset, glm_saga
from CQA.utils.utils import log_train
from CQA.utils.lfcbm_utils import get_targets_only
from CQA.utils.grad_loss import grad_decorrelation_loss
from CQA.config import LABELS
from CQA.datasets import get_dataset, GenericDataset
from CQA.datasets.utils import compute_imbalance
from CQA.utils.resnetcbm_utils import get_activations_and_targets
from CQA.utils.args_utils import save_args
from CQA.models.resnetcbm import RESNETCBM
from sklearn.svm import LinearSVC


def _clear_cached_fc_outs(backbone):
    for i in range(1, len(getattr(backbone, 'fc_layers', [])) + 1):
        attr = f'fc{i}_out'
        if hasattr(backbone, attr):
            delattr(backbone, attr)

def train(args):
    # Get only the number of concepts, take the smallest ds
    args.num_classes = len(LABELS[args.dataset.split('_')[0]])
    #data = get_dataset(args.dataset, split='val', transform=None)
    data = GenericDataset(args.dataset, split='val')
    args.val_size = data.total_samples
    args.num_c = data.n_concepts
    if args.num_c <= 1:
        logger.warning("Bottleneck size equal to 1. Setting the bottleneck size to 128 as default.")
        args.num_c = 128
    del data

    model_class = RESNETCBM(args)
    train_model = model_class.model
    logger.info(f"Model: {train_model}")
    for name, param in train_model.named_parameters():
        logger.debug(f"{name}: requires_grad={param.requires_grad}")
    #trained_model = PretrainedResNetModel(args)
    transform = model_class.get_transform(split = 'train')
    args.transform = str(transform)
    data = GenericDataset(args.dataset, split='train', transform=transform)
    #data = get_dataset(args.dataset, split='train', transform=transform)
    args.train_size = len(data)

    #normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     #std=[0.229, 0.224, 0.225])
    
    #sampler = torch.utils.data.BatchSampler(ImbalancedDatasetSampler(data,fr), batch_size=512, drop_last=True)
    train_loader = torch.utils.data.DataLoader(data, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_transform = model_class.get_transform(split = 'val')
    val_data = GenericDataset(args.dataset, split='val', transform=val_transform)
    #val_data = get_dataset(args.dataset, split='val', transform=val_transform)
    args.val_transform = str(val_transform)
    val_loader = torch.utils.data.DataLoader(val_data, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    loss_fn = torch.nn.BCEWithLogitsLoss(reduction='none')

    loss_s = []
    #fr = compute_imbalance(data)
    balancing_weight = args.balancing_weight
    if args.balanced:
        logger.debug("Balancing enabled, retrieving weights...")
        print(data.dataset)
        pos_weights = data.get_pos_weights()
        #loss_s.append(torch.nn.BCEWithLogitsLoss(pos_weight=torch.FloatTensor(pos_weights).cuda()))
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.FloatTensor(pos_weights).cuda())
    loss_fn_m = torch.nn.BCEWithLogitsLoss(reduction='mean')
    optimizer = torch.optim.Adam(train_model.parameters(), lr=args.lr)
    best_loss = 1000000
    patience = 0
    grad_lambda = float(getattr(args, 'grad_lambda', 0.0) or 0.0)
    grad_history = {
        "grad_lambda": grad_lambda,
        "train_epochs": [], "train_total_loss": [], "train_bce_loss": [], "train_grad_loss": [], "train_grad_overlap": [],
        "val_epochs": [], "val_total_loss": [], "val_bce_loss": [], "val_grad_loss": [], "val_grad_overlap": [],
        "best_epoch": 0,
    }
    if grad_lambda > 0:
        for module in train_model.backbone.modules():
            if isinstance(module, torch.nn.ReLU):
                module.inplace = False
        val_grad_subset = torch.utils.data.Subset(val_data, range(min(64, len(val_data))))
        grad_val_loader = torch.utils.data.DataLoader(
            val_grad_subset, batch_size=args.grad_batch_size, shuffle=False, num_workers=2, pin_memory=True
        )
    train_model.train()
    train_model.backbone.train()
    for e in range(args.n_epochs):
        train_loss = []
        train_bce_losses = []
        train_grad_losses = []
        for batch in tqdm(train_loader, desc=f'Epoch {e}'):
            imgs, concepts, labels = batch
            # Show the first image
            #plt.imshow(imgs[0].permute(1, 2, 0))
            #plt.show()
            imgs = imgs.to('cuda')
            concepts = concepts.to(device='cuda', dtype=torch.float32)
            # Outputs need to be pre-sigmoid
            outputs = train_model.backbone(imgs)
            
            #outputs = torch.nn.functional.sigmoid(outputs)
            #print(outputs)
            #print(outputs.shape)
            #print(concepts.shape)
            #print(concepts)
            optimizer.zero_grad()
            loss = loss_fn(outputs, concepts)
            loss_m = loss_fn_m(outputs, concepts)
            for i in range(len(loss_s)):
                loss_m += balancing_weight*loss_s[i](outputs, concepts)
            train_bce_val = float(loss_m.item())
            train_grad_val = 0.0
            if grad_lambda > 0:
                grad_imgs = imgs[:args.grad_batch_size]
                train_model.backbone.eval()
                try:
                    grad_loss = grad_decorrelation_loss(
                        images=grad_imgs,
                        backbone=train_model.backbone,
                        proj_layer=None,
                        grad_lambda=grad_lambda,
                        num_concepts_sample=args.grad_num_concepts,
                        positive_only=not args.grad_allow_negative,
                    )
                finally:
                    _clear_cached_fc_outs(train_model.backbone)
                    train_model.backbone.train()
                loss_m = loss_m + grad_loss
                train_grad_val = float(grad_loss.item())
            #print(loss)
            train_loss.append(loss_m.item())
            train_bce_losses.append(train_bce_val)
            train_grad_losses.append(train_grad_val)
            loss_m.backward()
            optimizer.step()
        train_loss = float(np.mean(train_loss))
        train_bce_mean = float(np.mean(train_bce_losses))
        train_grad_mean = float(np.mean(train_grad_losses))
        grad_history["train_epochs"].append(int(e))
        grad_history["train_total_loss"].append(train_loss)
        grad_history["train_bce_loss"].append(train_bce_mean)
        grad_history["train_grad_loss"].append(train_grad_mean)
        grad_history["train_grad_overlap"].append(train_grad_mean / grad_lambda if grad_lambda > 0 else 0.0)
        
        if e % args.val_interval == 0:
            val_loss = []
            with torch.no_grad():
                for batch in tqdm(val_loader, desc=f'Validation {e}'):
                    imgs, concepts, labels = batch
                    imgs = imgs.to('cuda')
                    concepts = concepts.to(device='cuda', dtype=torch.float32)
                    outputs = train_model.backbone(imgs)
                    loss = loss_fn_m(outputs, concepts)
                    val_loss.append(loss.item())
            val_bce_mean = float(np.mean(val_loss))
            val_loss = val_bce_mean
            val_grad_mean = 0.0
            val_ov_mean = 0.0
            if grad_lambda > 0:
                val_grad_losses = []
                train_model.backbone.eval()
                try:
                    for val_grad_imgs, _, _ in grad_val_loader:
                        val_grad_losses.append(
                            grad_decorrelation_loss(
                                images=val_grad_imgs.to(args.device),
                                backbone=train_model.backbone,
                                proj_layer=None,
                                grad_lambda=grad_lambda,
                                num_concepts_sample=None,
                                positive_only=not args.grad_allow_negative,
                                create_graph=False,
                            ).detach()
                        )
                finally:
                    _clear_cached_fc_outs(train_model.backbone)
                    train_model.backbone.train()
                val_grad_mean = float(torch.stack(val_grad_losses).mean().item())
                val_ov_mean = val_grad_mean / grad_lambda
                val_loss = val_bce_mean + val_grad_mean
                logger.info(
                    f"Epoch {e:3d} | train: total={train_loss:.4f} (bce={train_bce_mean:.4f}, grad={train_grad_mean:.4f}) "
                    f"| val: total={val_loss:.4f} (bce={val_bce_mean:.4f}, grad={val_grad_mean:.4f}, overlap={val_ov_mean:.4f})"
                )
            grad_history["val_epochs"].append(int(e))
            grad_history["val_total_loss"].append(float(val_loss))
            grad_history["val_bce_loss"].append(val_bce_mean)
            grad_history["val_grad_loss"].append(val_grad_mean)
            grad_history["val_grad_overlap"].append(val_ov_mean)
        
            if val_loss < best_loss:
                best_loss = val_loss
                torch.save(train_model.backbone.state_dict(), os.path.join(args.save_dir, f"best_backbone_{args.model}.pth"))
                patience = 0
                grad_history["best_epoch"] = int(e)
                logger.info(f"Best model in epoch {e}")
            if patience > args.patience:
                break
            patience += 1
            log_train(e, args, train_loss=train_loss, val_loss=val_loss)
        else:
            log_train(e, args, train_loss=train_loss)

    with open(os.path.join(args.save_dir, "grad_history.json"), "w") as f:
        json.dump(grad_history, f, indent=2)
    save_args(args)
    ''' #########################################
        ####        TRAIN LAST LAYER         ####
        #########################################
    '''
    # Load the best model
    model_class.model = train_model
    model_class.model.backbone.load_state_dict(torch.load(os.path.join(args.save_dir, f"best_backbone_{args.model}.pth"), weights_only=True))
    model_class.model.eval()

    train_activ_dict = get_activations_and_targets(model_class, args.dataset, 'train', args)
    val_activ_dict = get_activations_and_targets(model_class, args.dataset, 'val', args)
    test_activ_dict = get_activations_and_targets(model_class, args.dataset, 'test', args)
    train_targets = train_activ_dict['targets']
    val_targets = val_activ_dict['targets']
    test_targets = test_activ_dict['targets']
    
    with torch.no_grad():
        train_y = torch.LongTensor(train_targets)
        '''
        indexed_train_ds = IndexedTensorDataset(train_activ_dict['concepts'], train_y)
        '''
        indexed_train_ds = IndexedTensorDataset(train_activ_dict['concepts'], train_y)
        #indexed_train_ds = TensorDataset(train_activ_dict['concepts'], train_y)
        #weights = torch.tensor(data.get_label_weights()).repeat(len(indexed_train_ds),1)
        #indexed_train_ds = IndexedDataset(indexed_train_ds, sample_weight=weights)
        val_y = torch.LongTensor(val_targets)
        test_y = torch.LongTensor(test_targets)
        #print(val_activ_dict['concepts'].shape)
        #print(val_y.shape)
        val_ds = TensorDataset(val_activ_dict['concepts'],val_y)
        test_ds = TensorDataset(test_activ_dict['concepts'],test_y)


    indexed_train_loader = DataLoader(indexed_train_ds, batch_size=args.saga_batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.saga_batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.saga_batch_size, shuffle=False)

    classes = LABELS[args.dataset.split('_')[0]]
    linear = torch.nn.Linear(train_activ_dict['concepts'].shape[1],len(classes)).to(args.device)
    linear.weight.data.zero_()
    linear.bias.data.zero_()
    metadata = {}
    metadata['max_reg'] = {}
    metadata['max_reg']['nongrouped'] = args.lam

    if args.predictor == 'saga':
        # Solve the GLM path
        output_proj = glm_saga(linear, indexed_train_loader, args.glm_step_size, args.n_iters, args.glm_alpha, epsilon=1, k=1,
                        val_loader=val_loader, test_loader=test_loader, do_zero=False, metadata=metadata, n_ex=train_activ_dict['n_examples'], n_classes = len(classes))
                        #balancing_loss_weight = data.label_weights)
        
        W_g = output_proj['path'][0]['weight']
        b_g = output_proj['path'][0]['bias']
    elif args.predictor == 'svm':
        predictor = LinearSVC(C = args.c_svm, class_weight='balanced')
        predictor.fit(train_activ_dict['concepts'], train_y)
        train_acc = predictor.score(train_activ_dict['concepts'], train_y)
        test_acc = predictor.score(test_activ_dict['concepts'], test_y)
        logger.debug(f'Predictor accuracy train: {train_acc}, Test:{test_acc}')
        weights = torch.tensor(predictor.coef_)
        bias = torch.tensor(predictor.intercept_)
        _out,_in= weights.shape
        if _out == 1:
            _out = 2
            w_negative = -weights
            b_negative = -bias
            weights = torch.cat((w_negative,weights), dim=0)
            bias = torch.cat((b_negative,bias), dim=0)   
        W_g = weights
        b_g = bias 
        
    torch.save(W_g, os.path.join(args.save_dir, "W_g.pt"))
    torch.save(b_g, os.path.join(args.save_dir, "b_g.pt"))
    return args

def train_last_layer(args):
    ''' #########################################
        ####        TRAIN LAST LAYER         ####
        #########################################
    '''
    model_class = RESNETCBM(args)
    model_class.model.backbone.load_state_dict(torch.load(os.path.join(args.save_dir, f"best_backbone_{args.model}.pth"), weights_only=True))
    model_class.model.eval()

    train_activ_dict = get_activations_and_targets(model_class, args.dataset, 'train', args)
    val_activ_dict = get_activations_and_targets(model_class, args.dataset, 'val', args)
    test_activ_dict = get_activations_and_targets(model_class, args.dataset, 'test', args)
    train_targets = train_activ_dict['targets']
    val_targets = val_activ_dict['targets']
    test_targets = test_activ_dict['targets']
    
    with torch.no_grad():
        train_y = torch.LongTensor(train_targets)
        indexed_train_ds = IndexedTensorDataset(train_activ_dict['concepts'], train_y)
        
        val_y = torch.LongTensor(val_targets)
        test_y = torch.LongTensor(test_targets)
        #print(val_activ_dict['concepts'].shape)
        #print(val_y.shape)
        val_ds = TensorDataset(val_activ_dict['concepts'],val_y)
        test_ds = TensorDataset(test_activ_dict['concepts'],test_y)


    indexed_train_loader = DataLoader(indexed_train_ds, batch_size=args.saga_batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.saga_batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.saga_batch_size, shuffle=False)

    classes = LABELS[args.dataset.split('_')[0]]
    linear = torch.nn.Linear(train_activ_dict['concepts'].shape[1],len(classes)).to(args.device)
    linear.weight.data.zero_()
    linear.bias.data.zero_()
    metadata = {}
    metadata['max_reg'] = {}
    metadata['max_reg']['nongrouped'] = args.lam

    if args.predictor == 'svm':
        predictor = LinearSVC(C = 1, class_weight='balanced')
        predictor.fit(train_activ_dict['concepts'], train_y)
        train_acc = predictor.score(train_activ_dict['concepts'], train_y)
        test_acc = predictor.score(test_activ_dict['concepts'], test_y)
        logger.debug(f"Final layer accuracy train:{train_acc} and test: {test_acc}")
        weights = torch.tensor(predictor.coef_)
        bias = torch.tensor(predictor.intercept_)
        _out,_in= weights.shape
        if _out == 1:
            _out = 2
            w_negative = -weights
            b_negative = -bias
            weights = torch.cat((w_negative,weights), dim=0)
            bias = torch.cat((b_negative,bias), dim=0)
        W_g,b_g = weights,bias
        
    elif args.predictor == 'saga':
        # Solve the GLM path
        output_proj = glm_saga(linear, indexed_train_loader, args.glm_step_size, args.n_iters, args.glm_alpha, epsilon=1, k=1,
                        val_loader=val_loader, test_loader=test_loader, do_zero=False, metadata=metadata, n_ex=train_activ_dict['n_examples'], n_classes = len(classes))
        

        W_g = output_proj['path'][0]['weight']
        b_g = output_proj['path'][0]['bias']
    else:
        raise NotImplementedError()
            
    torch.save(W_g, os.path.join(args.save_dir, "W_g.pt"))
    torch.save(b_g, os.path.join(args.save_dir, "b_g.pt"))
    return args