import torch
from torch.nn import  Linear, ReLU
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.nn import global_mean_pool, global_max_pool


class GraphGCN(torch.nn.Module):
    """
    A graph clasification model for graphs decribed in https://arxiv.org/abs/2011.04573.
    This model consists of 3 stacked GCN layers followed by a linear layer.
    In between the GCN outputs and linear layers are pooling operations in both mean and max.
    """
    def __init__(self, num_features, num_classes,one_layer=False,only_max = False):
        super(GraphGCN, self).__init__()
        self.embedding_size = 20
        self.conv1 = GCNConv(num_features, 20)
        self.relu1 = ReLU()

        self.one_layer=one_layer
        if one_layer==False:
            self.conv2 = GCNConv(20, 20)
            self.relu2 = ReLU()
            self.conv3 = GCNConv(20, 20)
            self.relu3 = ReLU()
        self.only_max = only_max
        if only_max:
            self.lin = Linear(self.embedding_size, num_classes)
        else:
            self.lin = Linear(self.embedding_size * 2, num_classes)

    def forward(self, x, edge_index, batch=None, edge_weights=None, embedding = False,node_mask=None):
        if batch is None: # No batch given
            batch = torch.zeros(x.size(0), dtype=torch.long,device=x.device)
        embed = self.embedding(x, edge_index, edge_weights)
        if node_mask !=None:
            # node_mask need to be true and false
            embed = embed[node_mask]
            batch = batch[node_mask]

        if self.only_max:
            out1 = global_max_pool(embed, batch)
            input_lin = out1
        else:
            out1 = global_max_pool(embed, batch)
            out2 = global_mean_pool(embed, batch)
            input_lin = torch.cat([out1, out2], dim=-1)

        out = self.lin(input_lin)
        if embedding:
            return out,embed, input_lin
        else:
            return out

    def embedding(self, x, edge_index, edge_weights=None):
        if edge_weights is None:
            edge_weights = torch.ones(edge_index.size(1),device=x.device)

        out1 = self.conv1(x, edge_index, edge_weights)
        out1 = torch.nn.functional.normalize(out1, p=2, dim=1)  
        out1 = self.relu1(out1)

        if self.one_layer:
            return out1
        out2 = self.conv2(out1, edge_index, edge_weights)
        out2 = torch.nn.functional.normalize(out2, p=2, dim=1)  
        out2 = self.relu2(out2)

        out3 = self.conv3(out2, edge_index, edge_weights)
        out3 = torch.nn.functional.normalize(out3, p=2, dim=1)  
        out3 = self.relu3(out3)

        input_lin = out3

        return input_lin
