!python -u -m InVoLT.run \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./data/Wind/ \
    --data_path Wind.csv \
    --model_id InVoLT_Wind_720_96 \
    --model InVoLT \
    --data custom \
    --features M \
    --seq_len 720 \
    --label_len 0 \
    --pred_len 96 \
    --enc_in 7 \
    --c_out 7 \
    --batch_size 32 \
    --learning_rate 0.0001 \
    --train_epochs 30 \
    --patience 5 \
    --involt_rank 128 \
    --involt_graph_k 16 \
    --involt_graph_rho 0.3 \
    --loss SmoothL1 \
    --des Exp \
    --itr 1


!python -u -m InVoLT.run \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./data/Wind/ \
    --data_path Wind.csv \
    --model_id InVoLT_Wind_720_192 \
    --model InVoLT \
    --data custom \
    --features M \
    --seq_len 720 \
    --label_len 0 \
    --pred_len 192 \
    --enc_in 7 \
    --c_out 7 \
    --batch_size 32 \
    --learning_rate 0.0001 \
    --train_epochs 30 \
    --patience 5 \
    --involt_rank 128 \
    --involt_graph_k 16 \
    --involt_graph_rho 0.3 \
    --loss SmoothL1 \
    --des Exp \
    --itr 1


!python -u -m InVoLT.run \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./data/Wind/ \
    --data_path Wind.csv \
    --model_id InVoLT_Wind_720_336 \
    --model InVoLT \
    --data custom \
    --features M \
    --seq_len 720 \
    --label_len 0 \
    --pred_len 336 \
    --enc_in 7 \
    --c_out 7 \
    --batch_size 32 \
    --learning_rate 0.0001 \
    --train_epochs 30 \
    --patience 5 \
    --involt_rank 128 \
    --involt_graph_k 16 \
    --involt_graph_rho 0.3 \
    --loss SmoothL1 \
    --des Exp \
    --itr 1


!python -u -m InVoLT.run \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./data/Wind/ \
    --data_path Wind.csv \
    --model_id InVoLT_Wind_720_720 \
    --model InVoLT \
    --data custom \
    --features M \
    --seq_len 720 \
    --label_len 0 \
    --pred_len 720 \
    --enc_in 7 \
    --c_out 7 \
    --batch_size 32 \
    --learning_rate 0.0001 \
    --train_epochs 30 \
    --patience 5 \
    --involt_rank 128 \
    --involt_graph_k 16 \
    --involt_graph_rho 0.4 \
    --loss SmoothL1 \
    --des Exp \
    --itr 1

