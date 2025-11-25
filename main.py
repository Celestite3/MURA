
import os
import random
import copy
import numpy as np
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from config import parse
from dataset import ReactionDataset
from model.MURA import MURA
from utils import hyperlink_score_loss, cross_entropy_loss


import warnings
warnings.filterwarnings("ignore")

seed=0
random.seed(seed)
os.environ['PYTHONHASHSEED'] =str(seed)
np.random.seed(seed)
np.random.RandomState(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.use_deterministic_algorithms(True)
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'

    
def train(model, optimizer, train_dataloader, test_dataloader, args):
    if args.dataset_name == "bigg":
        best_metric = {"AUCROC":0, "Acc":0, "Pre":0, "Rec":0, "F1":0, "Epoch":0}
    if args.dataset_name == "usptoS":
        best_metric = {"mrr":0, "mr":0, "h1":0, "h3":0, "h5":0, "h10":0, "h30":0, "h50":0, "h100":0, "h300":0, "h500":0, "Epoch":0}
    if args.dataset_name == "usptoL":
        best_metric = {"num":0, "Epoch":0}

    best_model_file = "none"
    best_optimizer_file = "none"

    for epoch_i in range(1, args.max_epoch + 1):
        
        # train model #####################################################
        model.train()
        loss_sum = 0
        pred_list = []
        label_list = []
        for batch in tqdm(train_dataloader, desc="Train"):
            reaction, label, graph, compartment, pos_incidence_mat, incidence_mat = batch

            reaction = reaction.to(args.device)
            label = label.to(args.device)
            graph = graph.to(args.device)
            compartment = compartment.to(args.device)
            pos_incidence_mat = pos_incidence_mat.to(args.device)
            incidence_mat = incidence_mat.to(args.device)

            y_pred = model(reaction, graph, compartment, pos_incidence_mat, incidence_mat)
            optimizer.zero_grad()
            if args.dataset_name == "bigg":
                loss = hyperlink_score_loss(y_pred, label)
            if args.dataset_name == "usptoS" or args.dataset_name == "usptoL":
                loss = cross_entropy_loss(y_pred, label, args)
            loss.backward()
            optimizer.step()

            loss_sum += loss.item()
            pred_list.append(y_pred.flatten().detach().to("cpu"))
            label_list.append(label.detach().to("cpu"))

        _ = calculate_aucroc(epoch_i, loss_sum, pred_list, label_list, args)
        
        # eval model #####################################################
        if epoch_i % args.eval_per_epoch == 0: 
            model.eval()
            pred_list = []
            label_list = []
            for batch in tqdm(test_dataloader, desc="Eval"):
                reaction, label, graph, compartment, pos_incidence_mat, incidence_mat = batch

                reaction = reaction.to(args.device)
                label = label.to(args.device)
                graph = graph.to(args.device)
                compartment = compartment.to(args.device)
                pos_incidence_mat = pos_incidence_mat.to(args.device)
                incidence_mat = incidence_mat.to(args.device)

                y_pred = model(reaction, graph, compartment, pos_incidence_mat, incidence_mat)
                pred_list.append(y_pred.flatten().detach().to("cpu"))
                label_list.append(label.detach().to("cpu"))
                
            if args.dataset_name == "bigg":
                current_metric = calculate_aucroc(epoch_i, 0, pred_list, label_list, args)
                if current_metric["AUCROC"] > best_metric["AUCROC"]:
                    best_metric = current_metric
                    best_model_file, best_optimizer_file = save_best_model(epoch_i, best_model_file, best_optimizer_file)
            elif args.dataset_name == "usptoS":
                current_metric = calculate_mrr(epoch_i, 0, pred_list, args)
                if current_metric["mrr"] > best_metric["mrr"]:
                    best_metric = current_metric
                    best_model_file, best_optimizer_file = save_best_model(epoch_i, best_model_file, best_optimizer_file)
            elif args.dataset_name == "usptoL":
                current_metric = calculate_num(epoch_i, 0, pred_list, args)
                if current_metric["num"] > best_metric["num"]:
                    best_metric = current_metric
                    best_model_file, best_optimizer_file = save_best_model(epoch_i, best_model_file, best_optimizer_file)


    if args.dataset_name == "bigg":
        message_str = "Model: %s, AUCROC: %.4f, Acc: %.4f, Pre: %.4f, Rec: %.4f, F1: %.4f, Epoch: %d" % (args.sub_dataset_dir, best_metric["AUCROC"], best_metric["Acc"], best_metric["Pre"], best_metric["Rec"], best_metric["F1"], best_metric["Epoch"])
    if args.dataset_name == "usptoS":
        message_str = "Model: %s, mrr: %.4f, mr: %.4f, h1: %.4f, h3: %.4f, h5: %.4f, h10: %.4f, h30: %.4f, h50: %.4f, h100: %.4f, h300: %.4f, h500: %.4f, Epoch: %d" % (args.sub_dataset_dir, best_metric["mrr"], best_metric["mr"], best_metric["h1"], best_metric["h3"], best_metric["h5"], best_metric["h10"], best_metric["h30"], best_metric["h50"], best_metric["h100"], best_metric["h300"], best_metric["h500"], best_metric["Epoch"])
    if args.dataset_name == "usptoL":
        message_str = "Model: %s, num: %d, Epoch: %d" % (args.sub_dataset_dir, best_metric["num"], best_metric["Epoch"])
    with open (os.path.join(args.log_dir, args.main_log_file), "a", encoding="utf-8") as file_path:
        file_path.write(message_str+"\n")
    print(message_str)


def save_best_model(epoch_i, best_model_file, best_optimizer_file):
    os.makedirs(args.model_save_dir, exist_ok=True)
    if os.path.exists(os.path.join(args.model_save_dir, best_model_file)):
        os.remove(os.path.join(args.model_save_dir, best_model_file))
        os.remove(os.path.join(args.model_save_dir, best_optimizer_file))

    best_model_file = args.sub_dataset_dir + "_model_" + str(epoch_i) + ".pth"
    torch.save(model.state_dict(), os.path.join(args.model_save_dir, best_model_file))
    best_optimizer_file = args.sub_dataset_dir + "_optimizer_" + str(epoch_i) + ".pth"
    torch.save(optimizer.state_dict(), os.path.join(args.model_save_dir, best_optimizer_file))

    return best_model_file, best_optimizer_file


def calculate_aucroc(epoch_i, loss_sum, pred_list, label_list, args):
    metric = {"AUCROC":0, "Acc":0, "Pre":0, "Rec":0, "F1":0, "Epoch":0}

    all_pred = torch.cat(pred_list, dim=0)
    all_label = torch.cat(label_list, dim=0)
    metric["AUCROC"] = roc_auc_score(all_label, all_pred)

    all_pred[all_pred >= 0.5] = 1
    all_pred[all_pred < 0.5] = 0
    all_pred = all_pred.int()
    
    metric["Acc"] = accuracy_score(all_label, all_pred)
    metric["Pre"] = precision_score(all_label, all_pred)
    metric["Rec"] = recall_score(all_label, all_pred)
    metric["F1"] = f1_score(all_label, all_pred)
    metric["Epoch"] = epoch_i

    message_str = "Epoch: %d, Loss: %.4f, AUCROC: %.4f, Acc: %.4f, Pre: %.4f, Rec: %.4f, F1: %.4f," % (metric["Epoch"], loss_sum, metric["AUCROC"], metric["Acc"], metric["Pre"], metric["Rec"], metric["F1"])
    with open (os.path.join(args.log_dir, args.sub_log_file), "a", encoding="utf-8") as file:
        file.write(message_str+"\n")
    print(message_str)

    return metric


def calculate_mrr(epoch_i, loss_sum, pred_list, args):
    metric = {"mrr": 0, "mr":0, "h1":0, "h3":0, "h5":0, "h10":0, "h30":0, "h50":0, "h100":0, "h300":0, "h500":0, "Epoch":0}

    all_pred = torch.cat(pred_list, dim=0)
    rank_list = []
    for i in range(0, all_pred.shape[0], test_dataset.product_num):
        score = all_pred[i: i+test_dataset.product_num]
        rank = (score > score[0]).sum()
        rank_list.append(rank)

    rank_list = np.array(rank_list) + 1   # 加一为了防止出现rank = 0
    metric["mrr"] = float(np.mean(1 / rank_list))
    metric["mr"] = float(np.mean(rank_list))
    metric["h1"] = float(np.mean(rank_list <= 1))
    metric["h3"] = float(np.mean(rank_list <= 3))
    metric["h5"] = float(np.mean(rank_list <= 5))
    metric["h10"] = float(np.mean(rank_list <= 10))
    metric["h30"] = float(np.mean(rank_list <= 30))
    metric["h50"] = float(np.mean(rank_list <= 50))
    metric["h100"] = float(np.mean(rank_list <= 100))
    metric["h300"] = float(np.mean(rank_list <= 300))
    metric["h500"] = float(np.mean(rank_list <= 500))
    metric["Epoch"] = epoch_i

    message_str = "Epoch: %d, Loss: %.4f, mrr: %.4f, mr: %.4f, h1: %.4f, h3: %.4f, h5: %.4f, h10: %.4f, h30: %.4f, h50: %.4f, h100: %.4f, h300: %.4f, h500: %.4f" % (metric["Epoch"], loss_sum, metric["mrr"], metric["mr"], metric["h1"], metric["h3"], metric["h5"], metric["h10"], metric["h30"], metric["h50"], metric["h100"], metric["h300"], metric["h500"])
    with open (os.path.join(args.log_dir, args.sub_log_file), "a", encoding="utf-8") as file:
        file.write(message_str+"\n")
    print(message_str)

    return metric


def calculate_num(epoch_i, loss_sum, pred_list, args):
    metric = {"num":0, "Epoch":0}

    all_pred = torch.cat(pred_list, dim=0)
    rank_list = []
    for i in range(0, all_pred.shape[0], test_dataset.product_num):
        score = all_pred[i: i+test_dataset.product_num]
        rank = (score > score[0]).sum()
        rank_list.append(rank)
    
    metric["num"] = len([r for r in rank_list if r == 0])
    metric["Epoch"] = epoch_i

    message_str = "Epoch: %d, Loss: %.4f, num: %d" % (epoch_i, loss_sum, metric["num"])
    with open (os.path.join(args.log_dir, args.sub_log_file), "a", encoding="utf-8") as file:
        file.write(message_str+"\n")
    print(message_str)

    return metric


if __name__ == "__main__":
    parser, args = parse()

    if args.dataset_name == "bigg":
        args = parser.parse_args()
        os.makedirs(args.log_dir, exist_ok=True)

        train_dataset = ReactionDataset(args, usage="train")
        test_dataset = copy.deepcopy(train_dataset)
        test_dataset.usage = "test"

    elif args.dataset_name == "usptoS" or args.dataset_name == "usptoL":
        args = parser.parse_args()
        os.makedirs(args.log_dir, exist_ok=True)

        train_dataset = ReactionDataset(args, usage="train")
        test_dataset = ReactionDataset(args, usage="test")
    
    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=train_dataset.collate, num_workers=8, drop_last=False)
    test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=test_dataset.collate, num_workers=8, drop_last=False)

    model = MURA(pos_reaction_num=train_dataset.pos_incidence_mat.shape[1], emb_dim=args.emb_dim, conv_dim=args.conv_dim, k=args.k, p=args.p, args=args).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if args.pretrain_file is not None:
        model.load_state_dict(torch.load(args.pretrain_file))
        # optimizer.load_state_dict(torch.load(args.pretrain_file.replace("model", "optimizer")))

    print(args.sub_log_file)
    train(model, optimizer, train_dataloader, test_dataloader, args)



