
python main.py --device "cuda:2" --model_name "MURAloc" --dataset_name "bigg" --dataset_dir="data/bigg/data" --sub_dataset_dir="iND750" \
    --max_epoch 300 --eval_per_epoch 5 --lr 0.001 --batch_size 64 --neg_num 1 \
    --log_dir "log_BiGG_test1" --main_log_file "log_BiGG_A_MURA.csv" --sub_log_file "log_BiGG_iND750_MURA.csv"
