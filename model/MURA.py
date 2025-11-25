
import torch
import torch.nn as nn
import torch_geometric.nn as gnn
from torch_scatter import scatter
from torch_geometric.nn import global_add_pool, global_mean_pool, global_max_pool

from utils import create_hyperedge_index
from model.encoder import GNN


class MURA(nn.Module):
    def __init__(self, pos_reaction_num, emb_dim, conv_dim, k, p, args):
        super(MURA, self).__init__()
        self.args = args

        self.linear_encoder = nn.Linear(pos_reaction_num, emb_dim)
        self.fp_encoder = nn.Linear(args.fp_dim, emb_dim)
        self.graph_encoder = GNN(
            num_layer=3,
            emb_dim=emb_dim,
            JK="last",
            drop_ratio=0.,
            gnn_type="gin",
            graph_pooling="mean",
            need_pool=False
        )

        if args.model_name in ["CHE", "CHEfp", "MURAbase"]:
            self.pool = global_add_pool
        elif args.model_name in ["MURA", "MURAloc"]:
            self.pool = global_max_pool
        
        self.compartment_embed = nn.Embedding(args.compartment_num, emb_dim)
        self.compartment_bn = nn.BatchNorm1d(emb_dim)
        self.compartment_linear = nn.ReLU()

        self.lin1 = nn.Linear(emb_dim, conv_dim)
        self.lin2 = nn.Sequential(
                    nn.Linear(conv_dim * 2, 64),
                    nn.LeakyReLU(),
                    nn.LayerNorm(64, eps=1e-6),
                    nn.Linear(64, 1)
                    )

        self.tanh = nn.Hardtanh()
        self.norm_emb = gnn.GraphNorm(emb_dim)
        self.dropout = nn.AlphaDropout(p)
        self.graph_conv = gnn.ChebConv(emb_dim, conv_dim, k)
        self.graph_linear = nn.Linear(emb_dim, conv_dim)
        self.max_pool = gnn.global_max_pool
        self.linear = nn.Linear(2 * conv_dim, 1)
        self.sigmoid = nn.Sigmoid()


    def forward(self, reaction, graph, compartment, pos_incidence_mat, incidence_matrix):   # pos_incidence_mat = [mol_num, reaction_num]

        all_atom_emb, all_atom_batch = self.graph_encoder(graph)   # [all_atom_num, emb_dim], [all_atom_num]
        if self.args.model_name in ["CHE"]:
            all_mol_emb = self.tanh(self.linear_encoder(pos_incidence_mat.float()))   # [all_mol_num, emb_dim]
        elif self.args.model_name in ["CHEfp"]:
            all_mol_emb = self.fp_encoder(graph.fp.to(torch.float))
        elif self.args.model_name in ["MURAbase", "MURA", "MURAloc"]:
            all_mol_emb = self.pool(all_atom_emb, all_atom_batch)   # [all_mol_num, emb_dim]
        if self.args.model_name in ["MURAloc"]:
            all_mol_compartment_emb = self.compartment_embed(compartment)
            all_mol_compartment_emb = self.compartment_linear(self.compartment_bn(all_mol_compartment_emb))
            all_mol_emb = all_mol_emb + all_mol_compartment_emb


        mol_emb, mol_batch2, atom_emb, atom_batch = self.partition(   # [mol_num, emb_dim], [2, mol_num], [atom_num, emb_dim], [atom_num]
            all_mol_emb, incidence_matrix, all_atom_emb, all_atom_batch)   # [all_mol_num, emb_dim], [all_mol_num, rea_num], [all_atom_num, emb_dim], [atom_num]
        edge_index, mol_batch = self.expansion(mol_batch2)   # [...], [mol_num] = [2, mol_num]

        mol_emb = self.dropout(self.norm_emb(mol_emb, mol_batch))
        mol_emb = self.graph_conv(mol_emb, edge_index)
        # mol_emb = self.graph_linear(mol_emb)
        mol_emb = self.tanh(mol_emb)


        if self.args.model_name in ["MURA", "MURAloc"]:
            mol_num = int(atom_batch.max().item() + 1)
            atom_emb = self.lin1(atom_emb)   # [atom_num, conv_dim] = [atom_num, emb_dim]
            atom_emb_with_mol_emb = torch.concat([atom_emb, mol_emb[atom_batch]], dim=1)   # [atom_num, conv_dim * 2]

            att = torch.exp(self.lin2(atom_emb_with_mol_emb))   # [atom_num, 1]
            s = scatter(att, atom_batch, dim=0, dim_size=mol_num, reduce='add')
            s = s[atom_batch]   # [atom_num, 1]
            att = att / s
            atom_emb = torch.matmul(att.unsqueeze(-1), atom_emb.unsqueeze(1))   # [atom_num, 1, conv_dim] = [atom_num, 1, 1] @ [atom_num, 1, conv_dim]
            
            out = scatter(atom_emb, atom_batch, dim=0, dim_size=mol_num, reduce='add')
            mol_emb = torch.flatten(out, start_dim=1) + mol_emb   # [mol_num, conv_dim]


        y_maxmin = self.max_pool(mol_emb, mol_batch) - self.min_pool(mol_emb, mol_batch)
        y_norm = self.norm_pool(mol_emb, mol_batch)
        y = torch.cat((y_maxmin, y_norm), dim=1)   # [rea_num, conv_dim * 2]
        result = self.sigmoid(self.linear(y))   # [rea_num]

        return result

    @staticmethod
    def norm_pool(x, batch):
        size = int(batch.max().item() + 1)
        counts = torch.unique(batch, sorted=True, return_counts=True)[1]
        return torch.sqrt(scatter(x ** 2, batch, dim=0, dim_size=size, reduce='sum') / counts.view(-1, 1))

    @staticmethod
    def min_pool(x, batch):
        size = int(batch.max().item() + 1)
        return scatter(x, batch, dim=0, dim_size=size, reduce='min')

    def expansion(self, hyperedge_index):
        node_set = hyperedge_index[0]
        index = hyperedge_index[1].int()
        edge_index = torch.empty((2, 0), dtype=torch.int64, device=self.args.device)
        batch = torch.empty(len(node_set), dtype=torch.int64, device=self.args.device)
        for i in range(index[-1] + 1):
            nodes = node_set[index == i]
            batch[nodes.long()] = i
            num_nodes = len(nodes)
            adj_matrix = torch.ones(num_nodes, num_nodes) - torch.eye(num_nodes)
            row, col = torch.where(adj_matrix)
            row, col = nodes[row], nodes[col]
            edge = torch.cat((row.view(1, -1), col.view(1, -1)), dim=0)
            edge_index = torch.cat((edge_index, edge), dim=1)
        return edge_index, batch

    @staticmethod
    def partition(all_mol_emb, incidence_matrix, all_atom_emb, all_atom_batch):
        ### mol
        # mol_batch2
        mol_batch2 = create_hyperedge_index(incidence_matrix)

        node_set, sort_index = torch.sort(mol_batch2[0])   # sorted by [0]
        mol_batch2[0] = torch.arange(0, len(mol_batch2[0]))
        mol_batch2[1] = mol_batch2[1][sort_index]
        index_set, sort_node = torch.sort(mol_batch2[1])   # sorted by [1]（sorted by reaction ID, used in expansion）
        mol_batch2[1] = index_set
        mol_batch2[0] = mol_batch2[0][sort_node]

        # mol_emb
        mol_emb = all_mol_emb[node_set.long(), :]

        ### atom
        # atom_emb
        atom_emb_list = [all_atom_emb[torch.where(all_atom_batch==node)] for node in node_set.long()]   # use the result of node_set sorted by [0]
        atom_emb = torch.cat((atom_emb_list), dim=0)

        # atom_batch(local)
        num = [len(a_emb) for a_emb in atom_emb_list]
        atom_batch = [torch.tensor([i]*num[i], device=atom_emb.device) for i in range(len(atom_emb_list))]
        atom_batch = torch.cat((atom_batch), dim=0)

        return mol_emb, mol_batch2, atom_emb, atom_batch




