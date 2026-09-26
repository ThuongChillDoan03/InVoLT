import argparse
import os
import random

import numpy as np
import torch

from InVoLT.data_provider.data_factory import data_provider
from InVoLT.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from InVoLT.models.InVoLT import build_innovation_graph


def set_seed(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def prepare_involt(args):
    if args.model != "InVoLT":
        return
    graph_data, graph_loader = data_provider(args, "train")
    channels = graph_data.data_x.shape[1]
    if channels != args.enc_in:
        raise ValueError(f"enc_in={args.enc_in}, but the dataset contains {channels} variables.")
    args.involt_edge_index, args.involt_edge_weight = build_innovation_graph(graph_data.data_x, args.involt_graph_k)
    print(f"InVoLT graph: {args.involt_edge_index.shape[1]} undirected edges")
    del graph_loader, graph_data


def build_setting(args, iteration):
    setting = "{}_{}_{}_{}_{}_sl{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_dt{}_{}_{}".format(args.task_name, args.model_id, args.comment, args.model, args.data, args.seq_len, args.pred_len, args.d_model, args.n_heads, args.e_layers, args.d_layers, args.d_ff, args.factor, args.embed, args.distil, args.des, iteration)
    if args.model == "InVoLT":
        setting += f"_r{args.involt_rank}_k{args.involt_graph_k}_rho{args.involt_graph_rho:g}"
    return setting


set_seed(2026)
parser = argparse.ArgumentParser(description="InVoLT")
parser.add_argument("--task_name", type=str, required=True, default="long_term_forecast", help="task name, options:[long_term_forecast, short_term_forecast, imputation, classification, anomaly_detection]")
parser.add_argument("--is_training", type=int, required=True, default=1, help="status")
parser.add_argument("--model_id", type=str, required=True, default="test", help="model id")
parser.add_argument("--model", type=str, required=True, default="Autoformer", help="model name")
parser.add_argument("--data", type=str, required=True, default="ETTm1", help="dataset type")
parser.add_argument("--root_path", type=str, default="./data/ETT/", help="root path of the data file")
parser.add_argument("--data_path", type=str, default="ETTh1.csv", help="data file")
parser.add_argument("--features", type=str, default="M", help="forecasting task, options:[M, S, MS]")
parser.add_argument("--target", type=str, default="OT", help="target feature in S or MS task")
parser.add_argument("--freq", type=str, default="h", help="frequency for time features encoding")
parser.add_argument("--checkpoints", type=str, default="./checkpoints/", help="location of model checkpoints")
parser.add_argument("--seq_len", type=int, default=96, help="input sequence length")
parser.add_argument("--label_len", type=int, default=48, help="start token length")
parser.add_argument("--pred_len", type=int, default=96, help="prediction sequence length")
parser.add_argument("--seasonal_patterns", type=str, default="Monthly", help="subset for M4")
parser.add_argument("--inverse", action="store_true", default=False, help="inverse output data")
parser.add_argument("--top_k", type=int, default=5, help="for TimesBlock")
parser.add_argument("--num_kernels", type=int, default=6, help="for Inception")
parser.add_argument("--enc_in", type=int, default=7, help="encoder input size")
parser.add_argument("--dec_in", type=int, default=7, help="decoder input size")
parser.add_argument("--c_out", type=int, default=7, help="output size")
parser.add_argument("--d_model", type=int, default=16, help="dimension of model")
parser.add_argument("--n_heads", type=int, default=4, help="number of heads")
parser.add_argument("--e_layers", type=int, default=2, help="number of encoder layers")
parser.add_argument("--d_layers", type=int, default=1, help="number of decoder layers")
parser.add_argument("--d_ff", type=int, default=32, help="dimension of feed-forward network")
parser.add_argument("--moving_avg", type=int, default=25, help="window size of moving average")
parser.add_argument("--factor", type=int, default=1, help="attention factor")
parser.add_argument("--distil", action="store_false", default=True, help="disable encoder distillation")
parser.add_argument("--dropout", type=float, default=0.1, help="dropout")
parser.add_argument("--embed", type=str, default="timeF", help="time feature encoding")
parser.add_argument("--activation", type=str, default="gelu", help="activation")
parser.add_argument("--output_attention", action="store_true", default=False, help="output attention")
parser.add_argument("--channel_independence", type=int, default=1, help="channel independence")
parser.add_argument("--decomp_method", type=str, default="moving_avg", help="series decomposition method")
parser.add_argument("--use_norm", type=int, default=1, help="use normalization")
parser.add_argument("--down_sampling_layers", type=int, default=0, help="number of down-sampling layers")
parser.add_argument("--down_sampling_window", type=int, default=1, help="down-sampling window")
parser.add_argument("--use_future_temporal_feature", type=int, default=0, help="use future temporal features")
parser.add_argument("--begin_order", type=int, default=1, help="begin order")
parser.add_argument("--involt_rank", type=int, default=8, help="InVoLT rank")
parser.add_argument("--involt_graph_k", type=int, default=4, help="InVoLT graph neighbors")
parser.add_argument("--involt_graph_rho", type=float, default=0.9, help="InVoLT contraction limit")
parser.add_argument("--mask_rate", type=float, default=0.25, help="mask ratio")
parser.add_argument("--anomaly_ratio", type=float, default=0.25, help="anomaly ratio")
parser.add_argument("--num_workers", type=int, default=10, help="data loader workers")
parser.add_argument("--itr", type=int, default=1, help="experiment repetitions")
parser.add_argument("--train_epochs", type=int, default=10, help="training epochs")
parser.add_argument("--batch_size", type=int, default=16, help="batch size")
parser.add_argument("--patience", type=int, default=10, help="early stopping patience")
parser.add_argument("--learning_rate", type=float, default=0.001, help="learning rate")
parser.add_argument("--des", type=str, default="test", help="experiment description")
parser.add_argument("--loss", type=str, default="MSE", help="loss function")
parser.add_argument("--huber_delta", type=float, default=1.0, help="Huber or SmoothL1 threshold")
parser.add_argument("--lradj", type=str, default="TST", help="learning-rate schedule")
parser.add_argument("--pct_start", type=float, default=0.2, help="OneCycleLR warm-up ratio")
parser.add_argument("--use_amp", action="store_true", default=False, help="use automatic mixed precision")
parser.add_argument("--comment", type=str, default="none", help="experiment comment")
parser.add_argument("--use_gpu", type=bool, default=True, help="use GPU")
parser.add_argument("--gpu", type=int, default=0, help="GPU index")
parser.add_argument("--use_multi_gpu", action="store_true", default=False, help="use multiple GPUs")
parser.add_argument("--devices", type=str, default="0,1", help="multiple GPU device IDs")
parser.add_argument("--p_hidden_dims", type=int, nargs="+", default=[128, 128], help="projector hidden dimensions")
parser.add_argument("--p_hidden_layers", type=int, default=2, help="projector hidden layers")

args = parser.parse_args()
args.use_gpu = bool(torch.cuda.is_available() and args.use_gpu)

if args.use_gpu and args.use_multi_gpu:
    args.devices = args.devices.replace(" ", "")
    args.device_ids = [int(device_id) for device_id in args.devices.split(",")]
    args.gpu = args.device_ids[0]

print("Args in experiment:")
print(args)
prepare_involt(args)

Exp = Exp_Long_Term_Forecast

if args.is_training:
    for iteration in range(args.itr):
        setting = build_setting(args, iteration)
        exp = Exp(args)
        print(f">>>>>>>start training : {setting}>>>>>>>>>>>>>>>>>>>>>>>>>>")
        exp.train(setting)
        print(f">>>>>>>testing : {setting}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
        exp.test(setting)
        torch.cuda.empty_cache()
else:
    setting = build_setting(args, 0)
    exp = Exp(args)
    print(f">>>>>>>testing : {setting}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
    exp.test(setting, test=1)
    torch.cuda.empty_cache()
