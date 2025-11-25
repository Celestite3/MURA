
import argparse

def parse():
    parser = argparse.ArgumentParser()
    parser.add_argument('--emb_dim', type=int, default=256)
    parser.add_argument('--conv_dim', type=int, default=128)
    parser.add_argument('--k', type=int, default=3)
    parser.add_argument('--p', type=float, default=0.1)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument("--train_test_split_ratio", type=float, default=0.6)
    parser.add_argument("--choice_product_num", type=int, default=1000)
    parser.add_argument('--fp_dim', type=int, default=50)
    parser.add_argument("--neg_num", type=int, default=4)
    parser.add_argument("--eval_per_epoch", type=int, default=5)
    parser.add_argument('--compartment_num', type=int, default=4)   # do not change! c/e/p 3+1
    parser.add_argument("--max_length", type=int, default=200)
    
    parser.add_argument('--max_epoch', type=int, default=300)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument("--batch_size", type=int, default=64)

    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--model_name", type=str, default="MURAloc", choices=["CHE", "CHEfp", "MURAbase", "MURA", "MURAloc"])
    parser.add_argument("--dataset_name", type=str, default="bigg", choices=["bigg", "usptoS", "usptoL"])
    parser.add_argument("--dataset_dir", type=str, default="data/bigg/data")
    parser.add_argument("--sub_dataset_dir", type=str, default="iND750")

    parser.add_argument("--log_dir", type=str, default="log-juestfortest")
    parser.add_argument("--main_log_file", type=str, default="log-A-MURAloc.txt")
    parser.add_argument("--sub_log_file", type=str, default="log-bigg-iND750-MURAloc.txt")
    parser.add_argument("--model_save_dir", type=str, default="log-juestfortest/MURAloc")

    parser.add_argument("--pretrain_file", type=str, default=None)
    
    return parser, parser.parse_args()