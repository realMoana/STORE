import pickle as pkl
import numpy as np
import os
import torch
import math
import random
import scipy.stats as stats
from numpy.random.mtrand import RandomState
from torch import nn
from ExplanationEvaluation.datasets.utils import adj_to_edge_index
from ExplanationEvaluation.models.PG_paper import GraphGCN as PG_GraphGCN
from .utils_explanation import truncated_normal, extract_explanation_edges

def _create_explainer_input(pair, embeds):
    """
    Given the embeddign of the sample by the model that we wish to explain, this method construct the input to the mlp explainer model.
    Depending on if the task is to explain a graph or a sample, this is done by either concatenating two or three embeddings.
    :param pair: edge pair
    :param embeds: embedding of all nodes in the graph
    :return: concatenated embedding
    """
    rows = pair[0]
    cols = pair[1]
    row_embeds = embeds[rows]
    col_embeds = embeds[cols]
    input_expl = torch.cat([row_embeds, col_embeds], 1)
    return input_expl

def _sample_graph(sampling_weights):
    """
    Implementation of the reparamerization trick to obtain a sample graph while maintaining the posibility to backprop.
    :param sampling_weights: Weights provided by the mlp
    :param temperature: annealing temperature to make the procedure more deterministic
    :param bias: Bias on the weights to make samplign less deterministic
    :param training: If set to false, the samplign will be entirely deterministic
    :return: sample graph
    """
    graph = torch.sigmoid(sampling_weights)
    return graph
    
def load_graph_dataset(dataset, paper, top_ratio=1.0, alpha=0.001, del_mu=0.5,
                       re_train=True, shuffle=True, seed=42):
    dir_path = os.path.dirname(os.path.realpath(__file__))
    path = os.path.join(dir_path, 'pkls', "BA-2motif.pkl")
    with open(path, 'rb') as fin:
        adjs, features, labels = pkl.load(fin)

    if re_train:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        model = PG_GraphGCN(10, 2)
        model_path = f"./checkpoints/{paper}/{dataset}/best_model"
        checkpoint = torch.load(model_path)
        model.load_state_dict(checkpoint['model_state_dict']) 

        explainer_model = nn.Sequential(
            nn.Linear(model.embedding_size * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        explainer_model.load_state_dict(torch.load(dataset + '_explainer_model.pth'))
        explainer_model.eval()
        
        z = stats.norm.ppf(alpha) 
        sigma = abs(del_mu) / (np.sqrt(2) * abs(z)) 
        mu1 = np.random.uniform(low=2*sigma, high=1-del_mu-2*sigma)
        mu2 = mu1 + del_mu
        
        all_adjs, all_features, all_labels = adjs.copy(), features.copy(), labels.copy()
        graphs, _ = adj_to_edge_index(adjs)

        new_adjs, new_features, new_labels = [], [], []
        
        for n in range(adjs.shape[0]):
            n = int(n)
                
            feats = features[n].detach()
            graph = graphs[n].detach()
            all_one_edge_weights = torch.ones(graph.size(1))
            embeds = model.embedding(feats, graph, all_one_edge_weights).detach()

            # Sample possible explanation
            input_expl = _create_explainer_input(graph, embeds, n).unsqueeze(0)
            sampling_weights = explainer_model(input_expl)
            mask = _sample_graph(sampling_weights).squeeze()   
            
            n_pair1, n_pair2 = extract_explanation_edges(graph, mask, top_ratio)
            new_adj = adjs[n].copy()

            if n_pair1.size(1) > 0:
                y_vals = torch.tensor([truncated_normal(mu2, sigma, 0, 1) for _ in range(n_pair1.size(1))])
                new_adj[n_pair1[0], n_pair1[1]] = y_vals

            if n_pair2.size(1) > 0:
                x_vals = torch.tensor([truncated_normal(mu1, sigma, 0, 1) for _ in range(n_pair2.size(1))])
                new_adj[n_pair2[0], n_pair2[1]] = x_vals

            new_adjs.append(new_adj)
            new_features.append(feats.numpy())
            new_labels.append(labels[n].item())

        adjs = np.concatenate((all_adjs, np.array(new_adjs)), axis=0)
        features = np.concatenate((all_features, np.array(new_features)), axis=0)
        labels = np.concatenate((all_labels, np.array(new_labels)), axis=0)

    n_graphs = adjs.shape[0]
    indices = np.arange(n_graphs)
    if shuffle:
        prng = RandomState(seed)
        indices = prng.permutation(indices)

    adjs = adjs[indices]
    features = features[indices].astype('float32')
    labels = labels[indices]

    train_mask = np.zeros(n_graphs, dtype=bool)
    val_mask = np.zeros(n_graphs, dtype=bool)
    test_mask = np.zeros(n_graphs, dtype=bool)

    train_mask[:int(0.8 * n_graphs)] = True
    val_mask[int(0.8 * n_graphs):int(0.9 * n_graphs)] = True
    test_mask[int(0.9 * n_graphs):] = True

    edge_index, edge_weight = adj_to_edge_index(adjs)
    
    return edge_index, features, labels, train_mask, val_mask, test_mask, edge_weight


def load_dataset(_dataset, _paper, top_ratio = 1.0, fine_tune = False, re_train = True, shuffle=True):
    """High level function which loads the dataset
    by calling others spesifying in nodes or graphs.

    Keyword arguments:
    :param _dataset: Which dataset to load. Choose from "syn1", "syn2", "syn3", "syn4", "ba2" or "mutag"
    :param skip_preproccessing: Whether or not to convert the adjacency matrix to an edge matrix.
    :param shuffle: Should the returned dataset be shuffled or not.
    :returns: multiple np.arrays
    """
    return load_graph_dataset(_dataset, _paper, top_ratio, fine_tune, re_train, shuffle)
