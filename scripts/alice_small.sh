!python -u -m InVoLT.run \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./data/alice_data/ \
    --data_path alice_small.csv \
    --model_id alice_small_288_72 \
    --model InVoLT \
    --data custom \
    --features M \
    --seq_len 288 \
    --label_len 0 \
    --pred_len 72 \
    --enc_in 25 \
    --c_out 25 \
    --batch_size 256 \
    --learning_rate 0.005 \
    --train_epochs 20 \
    --patience 5 \
    --involt_rank 64 \
    --involt_graph_k 4 \
    --involt_graph_rho 0.05 \
    --loss SmoothL1 \
    --des Exp \
    --itr 1


!python -u -m InVoLT.run \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./data/alice_data/ \
    --data_path alice_small.csv \
    --model_id alice_small_288_288 \
    --model InVoLT \
    --data custom \
    --features M \
    --seq_len 288 \
    --label_len 0 \
    --pred_len 288 \
    --enc_in 25 \
    --c_out 25 \
    --batch_size 256 \
    --learning_rate 0.0002 \
    --train_epochs 20 \
    --patience 5 \
    --involt_rank 64 \
    --involt_graph_k 4 \
    --involt_graph_rho 0.05 \
    --loss SmoothL1 \
    --des Exp \
    --itr 1


!python -u -m InVoLT.run \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./data/alice_data/ \
    --data_path alice_small.csv \
    --model_id alice_small_288_576 \
    --model InVoLT \
    --data custom \
    --features M \
    --seq_len 288 \
    --label_len 0 \
    --pred_len 576 \
    --enc_in 25 \
    --c_out 25 \
    --batch_size 256 \
    --learning_rate 0.01 \
    --train_epochs 20 \
    --patience 5 \
    --involt_rank 64 \
    --involt_graph_k 4 \
    --involt_graph_rho 0.05 \
    --loss SmoothL1 \
    --des Exp \
    --itr 1


!python -u -m InVoLT.run \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./data/alice_data/ \
    --data_path alice_small.csv \
    --model_id alice_small_288_864 \
    --model InVoLT \
    --data custom \
    --features M \
    --seq_len 288 \
    --label_len 0 \
    --pred_len 864 \
    --enc_in 25 \
    --c_out 25 \
    --batch_size 256 \
    --learning_rate 0.01 \
    --train_epochs 20 \
    --patience 5 \
    --involt_rank 64 \
    --involt_graph_k 4 \
    --involt_graph_rho 0.05 \
    --loss SmoothL1 \
    --des Exp \
    --itr 1

