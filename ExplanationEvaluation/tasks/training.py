import os
import torch
import numpy as np
from torch_geometric.data import Data, DataLoader
from tqdm import tqdm
from ExplanationEvaluation.datasets.dataset_loaders import load_dataset
from ExplanationEvaluation.models.model_selector import model_selector
from ExplanationEvaluation.models.PG_paper import GraphGCN as PG_GraphGCN

def create_data_list(graphs, features, labels, mask, edge_weight):
    """Converts numpy arrays to PyTorch tensors and encapsulates them into a list of `Data` objects."""
    indices = np.argwhere(mask).squeeze()
    return [Data(x=torch.tensor(features[i]),
                 edge_index=torch.tensor(graphs[i]),
                 y=torch.tensor(labels[i].argmax()),
                 edge_attr= edge_weight[i])
            for i in indices]

def evaluate(predictions, labels):
    """Calculates the accuracy between predictions and labels."""
    correct = predictions.argmax(dim=1) == labels
    return correct.float().mean().item()

def save_checkpoint(directory, checkpoint):
    """Stores checkpoint to a specified directory."""
    if not os.path.isdir(directory):
        os.makedirs(directory)
    torch.save(checkpoint, os.path.join(directory, f"model_{checkpoint['epoch'] if 'epoch' in checkpoint else 'best'}"))

def load_model_from_checkpoint(file_path, model, eval_mode=False):
    """Loads model weights from a file and optionally sets the model to evaluation mode."""
    checkpoint = torch.load(file_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    if eval_mode:
        model.eval()
    return model

def train_and_evaluate(_dataset, _model_type, args):
    """Trains and evaluates a model based on the specified dataset and model configuration."""
    graphs, features, labels, *masks = load_dataset(_dataset)
    datasets = [create_data_list(graphs, features, labels, mask) for mask in masks]
    loaders = [DataLoader(dataset, batch_size=args.batch_size if i == 0 else len(dataset), shuffle=i == 0)
               for i, dataset in enumerate(datasets)]

    model = model_selector(_model_type, _dataset, False)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = torch.nn.CrossEntropyLoss()

    best_val_acc, best_epoch = 0, -1
    for epoch in range(args.epochs):
        train_loss, train_acc = perform_training_epoch(model, loaders[0], optimizer, criterion, args.clip_max)
        val_acc = evaluate_model(model, loaders[1])
        print(f"Epoch: {epoch}, Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}, Train Loss: {train_loss:.4f}")

        if val_acc > best_val_acc:
            best_val_acc, best_epoch = val_acc, epoch
            save_checkpoint(f"./checkpoints/{_model_type}/{_dataset}", {'model_state_dict': model.state_dict(), 'epoch': epoch})

        if epoch - best_epoch > args.early_stopping:
            break

    best_model = load_model_from_checkpoint(f"./checkpoints/{_model_type}/{_dataset}/model_{best_epoch}", model, eval_mode=True)
    test_acc = evaluate_model(best_model, loaders[2])
    print(f"Final Results - Train Acc: {train_acc}, Val Acc: {best_val_acc}, Test Acc: {test_acc}")


def perform_training_epoch(model, loader, optimizer, criterion, clip_max):
    model.train()
    total_loss, total_correct = 0, 0
    for data in loader:
        optimizer.zero_grad()
        out = model(data.x, data.edge_index, data.batch)
        loss = criterion(out, data.y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_max)
        optimizer.step()
        total_correct += evaluate(out, data.y)
    return total_loss / len(loader), total_correct / len(loader.dataset)
        
def evaluate_model(model, loader):
    """Evaluates the model's performance on a DataLoader."""
    model.eval()
    total_correct = 0
    with torch.no_grad():
        for data in loader:
            out = model(data.x, data.edge_index, data.batch)
            total_correct += evaluate(out, data.y)
    accuracy = total_correct / len(loader.dataset)
    return accuracy

def store_checkpoint(paper, dataset, model, train_acc, val_acc, test_acc, epoch=-1):
    """
    Store the model weights at a predifined location.
    :param paper: str, the paper 
    :param dataset: str, the dataset
    :param model: the model who's parameters we whish to save
    :param train_acc: training accuracy obtained by the model
    :param val_acc: validation accuracy obtained by the model
    :param test_acc: test accuracy obtained by the model
    :param epoch: the current epoch of the training process
    :retunrs: None
    """
    save_dir = f"./checkpoints/{paper}/{dataset}"
    checkpoint = {'model_state_dict': model.state_dict(),
                  'train_acc': train_acc,
                  'val_acc': val_acc,
                  'test_acc': test_acc}
    if not os.path.isdir(save_dir):
        os.makedirs(save_dir)

    if epoch == -1:
        torch.save(checkpoint, os.path.join(save_dir, f"best_model"))
    else:
        torch.save(checkpoint, os.path.join(save_dir, f"model_{epoch}"))


def load_best_model(best_epoch, paper, dataset, model, eval_enabled):
    """
    Load the model parameters from a checkpoint into a model
    :param best_epoch: the epoch which obtained the best result. use -1 to chose the "best model"
    :param paper: str, the paper 
    :param dataset: str, the dataset
    :param model: the model who's parameters overide
    :param eval_enabled: wheater to activate evaluation mode on the model or not
    :return: model with pramaters taken from the checkpoint
    """
    if best_epoch == -1:
        checkpoint = torch.load(f"./checkpoints/{paper}/{dataset}/best_model")
    else:
        checkpoint = torch.load(f"./checkpoints/{paper}/{dataset}/model_{best_epoch}")
    model.load_state_dict(checkpoint['model_state_dict'])
    if eval_enabled: model.eval()

    return model


def train_graph(_dataset, _paper, args, top_ratio = 1.0, re_train = False, device= 'cpu'):
    """
    Train a explainer to explain graph classifications
    :param _dataset: the dataset we wish to use for training
    :param _paper: the paper we whish to follow, chose from "GNN" or "PG"
    :param args: a dict containing the relevant model arguements
    """
    
    graphs, features, labels, train_mask, val_mask, test_mask, edge_weight = load_dataset(_dataset, _paper, top_ratio, re_train = re_train) 

    # Create data lists
    train_set = create_data_list(graphs, features, labels, train_mask, edge_weight)
    val_set = create_data_list(graphs, features, labels, val_mask, edge_weight)
    test_set = create_data_list(graphs, features, labels, test_mask, edge_weight)

    # Load entire datasets at once
    train_loader = DataLoader(train_set, batch_size=len(train_set), shuffle=True,
                             num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=len(val_set), shuffle=False,
                           num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=len(test_set), shuffle=False,
                            num_workers=4, pin_memory=True)

    # Get the entire datasets as tensors
    train_data = next(iter(train_loader)).to(device, non_blocking=True)
    val_data = next(iter(val_loader)).to(device, non_blocking=True)
    test_data = next(iter(test_loader)).to(device, non_blocking=True)

    if _dataset == 'ba2':
        model = PG_GraphGCN(10, 2)
    else:
        model = PG_GraphGCN(14, 2)

    model = model.to(device)

     # Setup optimizer and loss function
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = torch.nn.CrossEntropyLoss()

    # Setup mixed precision training
    scaler = torch.cuda.amp.GradScaler()

    best_val_acc = 0.0
    best_epoch = 0

    # Training loop
    for epoch in tqdm(range(0, args.epochs)):
        model.train()

        # Forward pass on full training data
        with torch.cuda.amp.autocast():
            out = model(train_data.x, train_data.edge_index, train_data.batch, edge_weights=train_data.edge_attr)
            loss = criterion(out, train_data.y)

        # Backward pass with mixed precision
        optimizer.zero_grad(set_to_none=True)  # More efficient than zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_max)
        scaler.step(optimizer)
        scaler.update()

        # Evaluation
        model.eval()
        with torch.no_grad():
            # Train accuracy
            train_preds = model(train_data.x, train_data.edge_index, train_data.batch,
                               edge_weights=train_data.edge_attr).argmax(dim=1)
            train_acc = (train_preds == train_data.y).float().mean().item()

            # Validation accuracy
            val_out = model(val_data.x, val_data.edge_index, val_data.batch,
                           edge_weights=val_data.edge_attr)
            val_acc = evaluate(val_out, val_data.y)

            # Test accuracy
            test_out = model(test_data.x, test_data.edge_index, test_data.batch,
                            edge_weights=test_data.edge_attr)
            test_acc = evaluate(test_out, test_data.y)

        # Print progress
        if epoch % 100 == 0:
            print(f"Epoch {epoch}: Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}, Test Acc: {test_acc:.4f}")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            store_checkpoint(_paper, _dataset, model, train_acc, val_acc, test_acc, best_epoch)

        # Early stopping
        if epoch - best_epoch > args.early_stopping:
            break

    # Load best model
    model = load_best_model(best_epoch, _paper, _dataset, model, args.eval_enabled)

    # Final evaluation
    model.eval()
    with torch.no_grad():
        # Train accuracy
        train_preds = model(train_data.x, train_data.edge_index, train_data.batch,
                           edge_weights=train_data.edge_attr).argmax(dim=1)
        train_acc = (train_preds == train_data.y).float().mean().item()

        # Validation accuracy
        val_out = model(val_data.x, val_data.edge_index, val_data.batch,
                       edge_weights=val_data.edge_attr)
        val_acc = evaluate(val_out, val_data.y)

        # Test accuracy
        test_out = model(test_data.x, test_data.edge_index, test_data.batch,
                        edge_weights=test_data.edge_attr)
        test_acc = evaluate(test_out, test_data.y)

    # Save final model
    store_checkpoint(_paper, _dataset, model, train_acc, val_acc, test_acc)

    return model, (train_acc, val_acc, test_acc)

