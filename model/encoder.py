
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (MessagePassing, global_add_pool, global_max_pool, global_mean_pool)
from torch_geometric.nn.inits import glorot, zeros
from torch_geometric.utils import softmax
from torch_scatter import scatter_add
from feature import get_atom_feature_dims, get_bond_feature_dims


class AtomEncoder(nn.Module):
    def __init__(self, emb_dim):
        super(AtomEncoder, self).__init__()
        self.emb_dim = emb_dim
        self.atom_embedding_list = nn.ModuleList()
        self.full_atom_feature_dims = get_atom_feature_dims()
        self.init_parameters()

    def init_parameters(self):
        for i, dim in enumerate(self.full_atom_feature_dims):
            emb = nn.Embedding(dim, self.emb_dim)
            nn.init.xavier_uniform_(emb.weight.data)
            self.atom_embedding_list.append(emb)

    def forward(self, x):
        x_embedding = 0
        for i in range(x.shape[1]):
            x_embedding += self.atom_embedding_list[i](x[:,i].long())
        return x_embedding


class BondEncoder(nn.Module):
    def __init__(self, emb_dim):
        super(BondEncoder, self).__init__()
        self.emb_dim = emb_dim
        self.bond_embedding_list = nn.ModuleList()
        self.full_bond_feature_dims = get_bond_feature_dims()
        self.init_parameters()

    def init_parameters(self):
        for i, dim in enumerate(self.full_bond_feature_dims):
            emb = nn.Embedding(dim, self.emb_dim)
            nn.init.xavier_uniform_(emb.weight.data)
            self.bond_embedding_list.append(emb)

    def forward(self, edge_attr):
        bond_embedding = 0
        for i in range(edge_attr.shape[1]):
            bond_embedding += self.bond_embedding_list[i](edge_attr[:,i].long())
        return bond_embedding


class GINConv(MessagePassing):
    def __init__(self, emb_dim, aggr="add"):
        super(GINConv, self).__init__()
        self.aggr = aggr
        self.mlp = nn.Sequential(nn.Linear(emb_dim, 2 * emb_dim),
                                 nn.ReLU(),
                                 nn.Linear(2 * emb_dim, emb_dim))

    def reset_parameters(self):
        
        def weight_reset(m):
            if isinstance(m, nn.Linear):
                m.reset_parameters()
        self.mlp.apply(weight_reset)

    def forward(self, x, edge_index, edge_attr=None):
        if edge_attr is not None:
            return self.propagate(edge_index, x=x, edge_attr=edge_attr)
        else:
             return self.propagate(edge_index, x=x)

    def message(self, x_j, edge_attr=None):
        if edge_attr is not None:
            return (x_j + edge_attr)#.relu()
        else:
            return x_j

    def update(self, aggr_out):
        return self.mlp(aggr_out)


class GCNConv(MessagePassing):
    def __init__(self, emb_dim, aggr="add"):
        super(GCNConv, self).__init__()
        self.aggr = aggr
        self.emb_dim = emb_dim
        self.linear = nn.Linear(emb_dim, emb_dim)


    def norm(self, edge_index, num_nodes, dtype):
        ### assuming that self-loops have been already added in edge_index
        edge_weight = torch.ones((edge_index.size(1),), dtype=dtype, device=edge_index.device)
        row, col = edge_index
        deg = scatter_add(edge_weight, row, dim=0, dim_size=num_nodes)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0

        return deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]

    def forward(self, x, edge_index, edge_attr):

        norm = self.norm(edge_index, x.size(0), x.dtype)

        x = self.linear(x)

        return self.propagate(edge_index, x=x, edge_attr=edge_attr, norm=norm)

    def message(self, x_j, edge_attr, norm):
        return norm.view(-1, 1) * (x_j + edge_attr)


class GATConv(MessagePassing):
    def __init__(self, emb_dim, heads=2, negative_slope=0.2, aggr="add"):
        super(GATConv, self).__init__(node_dim=0)
        self.aggr = aggr
        self.heads = heads
        self.negative_slope = negative_slope

        self.emb_dim = emb_dim // heads
        self.att = nn.Parameter(torch.Tensor(1, heads, 2 * self.emb_dim))

        self.bias = nn.Parameter(torch.Tensor(self.emb_dim))

        self.reset_parameters()

    def reset_parameters(self):
        glorot(self.att)
        zeros(self.bias)

    def forward(self, x, edge_index, edge_attr):

        # x = self.weight_linear(x)
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, edge_index, x_i, x_j, edge_attr):
        x_i = x_i.view(-1, self.heads, self.emb_dim)
        x_j = x_j.view(-1, self.heads, self.emb_dim)
        edge_attr = edge_attr.view(-1, self.heads, self.emb_dim)
        x_j += edge_attr

        alpha = (torch.cat([x_i, x_j], dim=-1) * self.att).sum(dim=-1)
        alpha = F.leaky_relu(alpha, self.negative_slope)
        print(edge_index)
        alpha = softmax(alpha, edge_index)

        return x_j * alpha.view(-1, self.heads, 1)
        
    def update(self, aggr_out):
        aggr_out = aggr_out.mean(dim=1)
        aggr_out += self.bias
        return aggr_out


class GraphSAGEConv(MessagePassing):
    def __init__(self, emb_dim, aggr="mean"):
        super(GraphSAGEConv, self).__init__()
        self.aggr = aggr

        self.emb_dim = emb_dim
        self.linear = nn.Linear(emb_dim, emb_dim)


    def forward(self, x, edge_index, edge_attr):
        x = self.linear(x)

        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_j, edge_attr):
        return x_j + edge_attr

    def update(self, aggr_out):
        return F.normalize(aggr_out, p=2, dim=-1)



class GNN(nn.Module):
    def __init__(self, num_layer, emb_dim, JK="last", drop_ratio=0., gnn_type="gin", graph_pooling="mean", need_pool=True):
        if num_layer < 2:
            raise ValueError("Number of GNN layers must be greater than 1.")

        super(GNN, self).__init__()
        self.drop_ratio = drop_ratio
        self.num_layer = num_layer
        self.JK = JK
        self.gnn_type = gnn_type

        self.node_encoder = AtomEncoder(emb_dim)
        self.bond_encoder = BondEncoder(emb_dim)

        # List of MLPs
        self.gnns = nn.ModuleList()
        for layer in range(num_layer):
            if gnn_type == "gin":
                self.gnns.append(GINConv(emb_dim, aggr="add"))
            elif gnn_type == "gcn":
                self.gnns.append(GCNConv(emb_dim))
            elif gnn_type == "gat":
                self.gnns.append(GATConv(emb_dim))
            elif gnn_type == "graphsage":
                self.gnns.append(GraphSAGEConv(emb_dim))

        # List of batchnorms
        self.batch_norms = nn.ModuleList()
        for layer in range(num_layer):
            self.batch_norms.append(nn.BatchNorm1d(emb_dim))

        # Different kind of graph pooling
        self.need_pool = need_pool
        if graph_pooling == "sum":
            self.pool = global_add_pool
        elif graph_pooling == "mean":
            self.pool = global_mean_pool
        elif graph_pooling == "max":
            self.pool = global_max_pool
        else:
            raise ValueError("Invalid graph pooling type.")
        
        self.compartment_encoder = nn.Embedding(4, emb_dim)
        self.compartment_linear = nn.ReLU()

    def reset_parameters(self):
        self.node_encoder.init_parameters()
        for layer in range(self.num_layer):
            self.gnns[layer].reset_parameters()
    

    def forward(self, data):
        x, edge_index, edge_attr, batch = data.x, data.adj, data.edge_attr, data.batch

        ### embedding
        x = self.node_encoder(x)   # [x_num, x_dim=9] -> [x_num, emb_dim]
        edge_attr = self.bond_encoder(edge_attr)   # [e_num, attr_dim=3] -> [e_num, emb_dim]

        ### graph conv
        h_list = [x]   # x [x_num, emb_dim]
        for layer in range(self.num_layer):
            h = self.gnns[layer](h_list[layer], edge_index.t())   # [x_num, emb_dim]
            h = self.batch_norms[layer](h)
            if layer == self.num_layer - 1:
                h = F.dropout(h, self.drop_ratio, training=self.training)   # remove relu for the last layer
            else:
                h = F.dropout(F.leaky_relu(h), self.drop_ratio, training=self.training)
            h_list.append(h)   # [self.num_layer+1, x_num, emb_dim]
            
        ### different implementations of Jk-concat
        if self.JK == "concat":
            node_representation = torch.cat(h_list, dim=1)
        elif self.JK == "last":
            node_representation = h_list[-1]
        elif self.JK == "max":
            h_list = [h.unsqueeze_(0) for h in h_list]
            node_representation = torch.max(torch.cat(h_list, dim=0), dim=0)[0]
        elif self.JK == "sum":
            h_list = [h.unsqueeze_(0) for h in h_list]
            node_representation = torch.sum(torch.cat(h_list, dim=0), dim=0)
        else:
            raise ValueError("not implemented.")
        
        ### pool
        if self.need_pool:
            graph_representation = self.pool(node_representation, batch)   # [x_num, emb_dim] -> [mol_num, emb_dim]
            return graph_representation
        else:
            return node_representation, batch

