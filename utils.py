
import torch


def create_hyperedge_index(incidence_matrix):
    row, col = torch.where(incidence_matrix.T)
    hyperedge_index = torch.cat((col.view(1, -1), row.view(1, -1)), dim=0)
    return hyperedge_index


def hyperlink_score_loss(y_pred, y):
    negative_score = torch.mean(y_pred[y == 0])
    logistic_loss = torch.log(1 + torch.exp(negative_score - y_pred[y == 1]))
    loss = torch.mean(logistic_loss)
    return loss

def cross_entropy_loss(y_pred, label, args):
    pos_num = int(torch.sum(label).detach().to("cpu").item())
    y_pred_for_loss = y_pred.reshape(pos_num, args.neg_num + 1)
    label_for_loss = torch.zeros(pos_num, dtype=torch.long, device=y_pred_for_loss.device)

    loss_fn = torch.nn.CrossEntropyLoss()
    loss = loss_fn(y_pred_for_loss, label_for_loss)
    return loss


def scatter_determinate(src, batch):
    last_i = 0
    current_batch = 0
    out_list = []
    for i, batch_id in enumerate(batch):
        if batch_id != current_batch:
            current_batch = batch_id
            out_list.append(torch.sum(src[last_i:i], dim=0))
            last_i = i
    out_list.append(torch.sum(src[last_i:], dim=0))
    return torch.stack(out_list, dim=0)
    # s = torch.zeros((torch.max(batch)+1, src.shape[1]), device=src.device)
    # for i, batch_id in enumerate(batch):
    #     s[batch_id] += src[i]
    return s


