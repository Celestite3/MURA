
import os
import numpy as np
import torch
import pickle
import copy
from tqdm import tqdm
import random
from rdkit import Chem
from rdkit.Chem import AllChem
from feature import mol_to_graph_data_obj
from torch_geometric.data import Batch, Data
from torch.utils.data import Dataset
from torch_sparse import SparseTensor


class ReactionDataset(Dataset):
    def __init__(self, args, usage):
        self.args = args
        self.usage = usage

        self.ent2id = {"": 0}
        self.id2graph = {0: Data(x=torch.zeros((1,9)), edge_index=torch.tensor([[],[]], dtype=torch.long), edge_attr=torch.tensor([]), fp=torch.zeros((1,args.fp_dim), dtype=torch.long))} 
        self.id2compartment = {0: 3}   # {"c": 0, "e": 1, "p": 2, "": 3}   # cytosol, extracellular space, periplasm

        if args.dataset_name == "bigg":
            data_list = self.read_data(os.path.join(self.args.dataset_dir, self.args.sub_dataset_dir))
            self.pos_train_list, self.pos_test_list = self.bigg_divide_data(data_list)
            self.neg_test_list = self.bigg_generate_neg(self.pos_test_list)
        elif args.dataset_name == "usptoS":
            data_list = self.read_data(os.path.join(self.args.dataset_dir, self.args.sub_dataset_dir))
            self.pos_train_list = data_list[:40008]   # data.txt is merged by train.txt and test.txt
            pos_test_list = data_list[40008:]
            self.test_list, self.product_num = self.uspto_generate_test(pos_test_list)
        elif args.dataset_name == "usptoL":
            if os.path.exists(os.path.join(self.args.dataset_dir, self.args.sub_dataset_dir, "data_list.pkl")):
                data_list = pickle.load(open(os.path.join(self.args.dataset_dir, self.args.sub_dataset_dir, "data_list.pkl"), 'rb'))
                self.ent2id = pickle.load(open(os.path.join(self.args.dataset_dir, self.args.sub_dataset_dir, "ent2id.pkl"), 'rb'))
                self.id2graph = pickle.load(open(os.path.join(self.args.dataset_dir, self.args.sub_dataset_dir, "id2graph.pkl"), 'rb'))
                self.id2compartment = pickle.load(open(os.path.join(self.args.dataset_dir, self.args.sub_dataset_dir, "id2compartment.pkl"), 'rb'))
            else:
                data_list = self.read_data(os.path.join(self.args.dataset_dir, self.args.sub_dataset_dir))
                pickle.dump(data_list, open(os.path.join(self.args.dataset_dir, self.args.sub_dataset_dir, "data_list.pkl"), 'wb'))
                pickle.dump(self.ent2id, open(os.path.join(self.args.dataset_dir, self.args.sub_dataset_dir, "ent2id.pkl"), 'wb'))
                pickle.dump(self.id2graph, open(os.path.join(self.args.dataset_dir, self.args.sub_dataset_dir, "id2graph.pkl"), 'wb'))
                pickle.dump(self.id2compartment, open(os.path.join(self.args.dataset_dir, self.args.sub_dataset_dir, "id2compartment.pkl"), 'wb'))
            self.pos_train_list = data_list[:476689]   # data.txt is merged by train.txt and test.txt
            self.test_list = data_list[476689:]
            self.product_num = 5

        if args.dataset_name == "bigg" or args.dataset_name == "usptoS":
            self.pos_incidence_mat = self.get_incidence_matrix(torch.stack(self.pos_train_list, dim=0), len(self.ent2id))
        elif args.dataset_name == "usptoL":
            self.pos_incidence_mat = torch.zeros((len(self.ent2id), 2))   # useless

    def __getitem__(self, index):
        if self.args.dataset_name == "bigg":
            if self.usage == "train":
                pos_reaction = torch.tensor(self.pos_train_list[index])
                return pos_reaction
            elif self.usage == "test":
                pos_reaction = torch.tensor(self.pos_test_list[index])
                neg_reaction = torch.tensor(self.neg_test_list[index])
                return pos_reaction, neg_reaction
            
        if self.args.dataset_name == "usptoS" or self.args.dataset_name == "usptoL":
            if self.usage == "train":
                pos_reaction = torch.tensor(self.pos_train_list[index])
                return pos_reaction
            elif self.usage == "test":
                reaction = torch.tensor(self.test_list[index])
                return reaction
            
    def __len__(self):
        if self.args.dataset_name == "bigg":
            if self.usage == "train":
                return len(self.pos_train_list)
            elif self.usage == "test":
                return len(self.pos_test_list)
        
        if self.args.dataset_name == "usptoS" or self.args.dataset_name == "usptoL":
            if self.usage == "train":
                return len(self.pos_train_list)
            elif self.usage == "test":
                return len(self.test_list)
    
    def read_data(self, path):
        data_list = []
        with open(os.path.join(path, "data.txt"), 'r') as f:
            data = f.readlines()
        for line in tqdm(data, desc="Read Data"):
            reaction_str = line.strip()
            reactant_str = reaction_str.split('>>')[0]
            product_srt = reaction_str.split('>>')[1]
            smiles_list = reactant_str.split('.') + product_srt.split('.')
            
            for smiles in smiles_list:
                if not smiles in self.ent2id:
                    self.ent2id[smiles] = len(self.ent2id)
                id = self.ent2id[smiles]

                if id not in self.id2graph:
                    raw_graph = Chem.MolFromSmiles(smiles.split("_")[0])
                    if raw_graph is not None:
                        pyg_graph = mol_to_graph_data_obj(raw_graph)
                        pyg_graph.fp = torch.tensor(AllChem.GetMorganFingerprintAsBitVect(raw_graph,2,nBits=self.args.fp_dim)).reshape(1,-1)
                    else:
                        pyg_graph = Data(x=torch.zeros((1,9)), edge_index=torch.tensor([[],[]], dtype=torch.long), edge_attr=torch.tensor([]))
                        pyg_graph.fp = torch.zeros((1,self.args.fp_dim), dtype=torch.long)
                    self.id2graph[id] = pyg_graph

                if id not in self.id2compartment:
                    compartment_dict = {"c": 0, "e": 1, "p": 2, "": 3}
                    self.id2compartment[id] = compartment_dict[smiles.split("_")[1]]

            reaction = torch.tensor([self.ent2id[smiles] for smiles in smiles_list], dtype=torch.int64)
            reaction_line = torch.zeros(self.args.max_length, dtype=torch.int64)
            reaction_line[0:reaction.shape[0]] = reaction
            data_list.append(reaction_line)
            
        return data_list

    def bigg_divide_data(self, data_list):
        pos_train_index = list(np.random.choice(len(data_list), int(len(data_list)*self.args.train_test_split_ratio), replace=False))
        pos_train_list = [data_list[i] for i in pos_train_index]

        pos_test_index = list(set([x for x in range(0, len(data_list))]) - set(pos_train_index))
        pos_test_list = [data_list[i] for i in pos_test_index]

        return pos_train_list, pos_test_list

    def uspto_generate_test(self, pos_test_list):
        if os.path.exists(os.path.join(self.args.dataset_dir, self.args.sub_dataset_dir, "test_reaction_list.pkl")):
            test_reaction_list = pickle.load(open(os.path.join(self.args.dataset_dir, self.args.sub_dataset_dir, "test_reaction_list.pkl"), 'rb'))
            test_mol_id_list = pickle.load(open(os.path.join(self.args.dataset_dir, self.args.sub_dataset_dir, "test_mol_id_list.pkl"), 'rb'))

        else:
            with open(os.path.join(self.args.dataset_dir, self.args.sub_dataset_dir, "test.txt"), 'r') as f:
                data = f.readlines()
            
            test_mol_id_list = []
            for line in data:
                reaction_str = line.strip()
                product_id = self.ent2id[reaction_str.split('>>')[1]]
                test_mol_id_list.append(product_id)
            test_mol_id_list = list(set(test_mol_id_list))   # len = 4865
            choice_product_num = self.args.choice_product_num

            test_reaction_list = []
            for pos_reaction in tqdm(pos_test_list, desc="Get Uspto Test Data"):
                product_index = torch.max(torch.where(pos_reaction != 0)[0]).item()
                product_id = pos_reaction[product_index].item()

                pos_reaction = pos_reaction.repeat(choice_product_num, 1)
                selected_id_list = random.sample(test_mol_id_list, choice_product_num)
                selected_id_list = list(set(selected_id_list) - set([product_id]))[0:choice_product_num-1]
                pos_reaction[1:, product_index] = torch.tensor(selected_id_list)
                test_reaction_list += pos_reaction.tolist()
            
            pickle.dump(test_reaction_list, open(os.path.join(self.args.dataset_dir, self.args.sub_dataset_dir, "test_reaction_list.pkl"), 'wb'))
            pickle.dump(test_mol_id_list, open(os.path.join(self.args.dataset_dir, self.args.sub_dataset_dir, "test_mol_id_list.pkl"), 'wb'))
        
        return test_reaction_list, self.args.choice_product_num

    ##############################################################################################################

    def bigg_generate_neg(self, pos_reaction):
        neg_reaction = copy.deepcopy(pos_reaction)
        for i in range(len(neg_reaction)):
            length = np.nonzero(neg_reaction[i]).shape[0]
            index = np.random.choice(length, int(length/2), replace=False)
            neg_reaction[i][index] = torch.randint(0, len(self.ent2id), size=(1, int(length/2)))
        return neg_reaction
        
    def uspto_generate_neg(self, pos_reaction):
        reaction = torch.repeat_interleave(pos_reaction, self.args.neg_num + 1, 0)
        for i in range(reaction.shape[0]):
            if i % (self.args.neg_num + 1) != 0:
                length = np.nonzero(reaction[i]).shape[0]
                index = np.random.choice(length, int(length/2), replace=False)
                reaction[i][index] = torch.randint(0, len(self.ent2id), size=(1, int(length/2)))
        return reaction

    def get_incidence_matrix(self, reaction, mol_num):
        row = reaction[:,:].flatten().long()
        col = [i for i in range(reaction.shape[0]) for _ in range(self.args.max_length)]
        incidence_mat = torch.zeros((mol_num, reaction.shape[0]), dtype=torch.float)
        incidence_mat[row, col] = torch.ones(len(row))   # row for mol, col for reaction
        return incidence_mat

    def collate(self, batch):
        if self.args.dataset_name == "bigg":
            if self.usage == "train":
                pos_reaction = torch.stack(batch, dim=0)
                neg_reaction = self.bigg_generate_neg(pos_reaction)
                reaction = torch.concat((pos_reaction, neg_reaction), dim=0)
                label = torch.concat((torch.ones(pos_reaction.shape[0]), torch.zeros(neg_reaction.shape[0])), dim=0)
            elif self.usage == "test":
                pos_reaction = torch.stack([batch[i][0] for i in range(len(batch))], dim=0)
                neg_reaction = torch.stack([batch[i][1] for i in range(len(batch))], dim=0)
                reaction = torch.concat((pos_reaction, neg_reaction), dim=0)
                label = torch.concat((torch.ones(pos_reaction.shape[0]), torch.zeros(neg_reaction.shape[0])), dim=0)

        elif self.args.dataset_name == "usptoS" or self.args.dataset_name == "usptoL":
            if self.usage == "train":
                pos_reaction = torch.stack(batch, dim=0)
                reaction = self.uspto_generate_neg(pos_reaction)
                label = torch.tensor(([1] + [0]*self.args.neg_num) * pos_reaction.shape[0])
            elif self.usage == "test":
                reaction = torch.stack(batch, dim=0)
                label = torch.zeros(reaction.shape[0])   # useless

        ### id local
        mol_id = list(set(torch.flatten(reaction).tolist()))

        graph_list = [self.id2graph[mid] for mid in mol_id]
        graph = Batch.from_data_list(graph_list)
        graph.adj = SparseTensor(row=graph.edge_index[0], col=graph.edge_index[1],value=torch.tensor([1.]*len(graph.edge_index[1])),sparse_sizes=(graph.x.shape[0], graph.x.shape[0]))   # adj用于可复现计算

        compartment = torch.tensor([self.id2compartment[mid] for mid in mol_id])

        pos_incidence_mat = self.pos_incidence_mat[mol_id]

        id2local_id = {k: v for k, v in zip(mol_id, [i for i in range(len(mol_id))])}
        mapping_func = np.vectorize(lambda x: id2local_id[x])
        local_reaction = torch.tensor(mapping_func(reaction))
        incidence_mat = self.get_incidence_matrix(local_reaction, len(mol_id))

        return reaction, label, graph, compartment, pos_incidence_mat, incidence_mat


    

