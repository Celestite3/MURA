
python main.py --device "cuda:4" --model_name "MURA" --dataset_name "usptoS" --dataset_dir="data/usptoS/data" --sub_dataset_dir="main" \
    --max_epoch 60 --eval_per_epoch 60 --lr 0.0001 --batch_size 64 --neg_num 4 \
    --log_dir "log_USPTO_test1" --main_log_file "log_USPTO_A_MURA.csv" --sub_log_file "log_USPTO_main_MURA.csv"

