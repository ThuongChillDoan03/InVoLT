!python -u -m InVoLT.run \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./data/Solar/ \
    --data_path Solar.csv \
    --model_id InVoLT_Solar_720_96 \
    --model InVoLT \
    --data custom \
    --features M \
    --seq_len 720 \
    --label_len 0 \
    --pred_len 96 \
    --enc_in 137 \
    --c_out 137 \
    --batch_size 128 \
    --learning_rate 0.001 \
    --train_epochs 30 \
    --patience 5 \
    --involt_rank 128 \
    --involt_graph_k 16 \
    --involt_graph_rho 0.1 \
    --loss SmoothL1 \
    --des Exp \
    --itr 1


!python -u -m InVoLT.run \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./data/Solar/ \
    --data_path Solar.csv \
    --model_id InVoLT_Solar_720_192 \
    --model InVoLT \
    --data custom \
    --features M \
    --seq_len 720 \
    --label_len 0 \
    --pred_len 192 \
    --enc_in 137 \
    --c_out 137 \
    --batch_size 128 \
    --learning_rate 0.001 \
    --train_epochs 30 \
    --patience 5 \
    --involt_rank 128 \
    --involt_graph_k 16 \
    --involt_graph_rho 0.1 \
    --loss SmoothL1 \
    --des Exp \
    --itr 1


!python -u -m InVoLT.run \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./data/Solar/ \
    --data_path Solar.csv \
    --model_id InVoLT_Solar_720_336 \
    --model InVoLT \
    --data custom \
    --features M \
    --seq_len 720 \
    --label_len 0 \
    --pred_len 336 \
    --enc_in 137 \
    --c_out 137 \
    --batch_size 128 \
    --learning_rate 0.001 \
    --train_epochs 30 \
    --patience 5 \
    --involt_rank 128 \
    --involt_graph_k 16 \
    --involt_graph_rho 0.1 \
    --loss SmoothL1 \
    --des Exp \
    --itr 1


!python -u -m InVoLT.run \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./data/Solar/ \
    --data_path Solar.csv \
    --model_id InVoLT_Solar_720_720 \
    --model InVoLT \
    --data custom \
    --features M \
    --seq_len 720 \
    --label_len 0 \
    --pred_len 720 \
    --enc_in 137 \
    --c_out 137 \
    --batch_size 128 \
    --learning_rate 0.001 \
    --train_epochs 30 \
    --patience 5 \
    --involt_rank 128 \
    --involt_graph_k 16 \
    --involt_graph_rho 0.1 \
    --loss SmoothL1 \
    --des Exp \
    --itr 1

