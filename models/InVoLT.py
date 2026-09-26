import math

import numpy as np
import torch
import torch.nn as nn


def build_innovation_graph(data, k):
    values = np.asarray(data, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("Training data must have shape [time, channels].")
    if not np.isfinite(values).all():
        raise ValueError("Training data contains NaN or infinite values.")
    channels = values.shape[1]
    if channels < 2 or k <= 0:
        return torch.empty(2, 0, dtype=torch.long), torch.empty(0, dtype=torch.float32)
    innovations = np.diff(values, axis=0)
    correlation = np.nan_to_num(np.corrcoef(innovations, rowvar=False), nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(correlation, 0.0)
    k = min(k, channels - 1)
    pairs = set()
    for source in range(channels):
        neighbors = np.argpartition(np.abs(correlation[source]), -k)[-k:]
        for target in neighbors:
            if source != target and abs(correlation[source, target]) > 1e-6:
                pairs.add((min(source, int(target)), max(source, int(target))))
    pairs = sorted(pairs)
    if not pairs:
        return torch.empty(2, 0, dtype=torch.long), torch.empty(0, dtype=torch.float32)
    edge_index = torch.tensor(pairs, dtype=torch.long).t().contiguous()
    edge_weight = torch.tensor([correlation[source, target] for source, target in pairs], dtype=torch.float32)
    return edge_index, edge_weight


class ComplexParameter(nn.Module):
    def __init__(self, rows, columns, scale):
        super().__init__()
        self.real = nn.Parameter(torch.empty(rows, columns))
        self.imag = nn.Parameter(torch.empty(rows, columns))
        nn.init.normal_(self.real, std=scale)
        nn.init.normal_(self.imag, std=scale)

    def forward(self):
        return torch.complex(self.real, self.imag)


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.channels = configs.enc_in
        self.rank = configs.involt_rank
        self.graph_rho = configs.involt_graph_rho
        if self.rank <= 0:
            raise ValueError("involt_rank must be positive.")
        if not 0.0 <= self.graph_rho <= 1.0:
            raise ValueError("involt_graph_rho must be in [0, 1].")
        if configs.c_out != self.channels:
            raise ValueError("InVoLT requires c_out == enc_in for multivariate-to-multivariate forecasting.")
        input_frequencies = self.seq_len // 2 + 1
        output_frequencies = self.pred_len // 2 + 1
        self.level_reader = ComplexParameter(input_frequencies, self.rank, 1.0 / math.sqrt(input_frequencies))
        self.innovation_reader = ComplexParameter(input_frequencies, self.rank, 1.0 / math.sqrt(input_frequencies))
        self.level_writer = ComplexParameter(output_frequencies, self.rank, 1.0 / math.sqrt(self.rank))
        self.volterra_writer = ComplexParameter(output_frequencies, self.rank, 1.0 / math.sqrt(self.rank))
        self.level_gain = nn.Parameter(torch.ones(self.channels, self.rank))
        self.volterra_gain = nn.Parameter(torch.ones(self.channels, self.rank))
        self.horizon_gate = nn.Parameter(torch.full((self.pred_len,), -2.0))
        edge_index = getattr(configs, "involt_edge_index", torch.empty(2, 0, dtype=torch.long))
        edge_weight = getattr(configs, "involt_edge_weight", torch.empty(0, dtype=torch.float32))
        self.register_buffer("edge_index", edge_index.long())
        self.edge_logits = nn.Parameter(torch.atanh(edge_weight.float().clamp(-0.99, 0.99)))
        imaginary_mask = torch.ones(output_frequencies)
        imaginary_mask[0] = 0
        if self.pred_len % 2 == 0:
            imaginary_mask[-1] = 0
        self.register_buffer("imaginary_mask", imaginary_mask)

    @staticmethod
    def phase_activation(value):
        magnitude = value.abs()
        return torch.tanh(magnitude) * value / (magnitude + 1e-6)

    def graph_mix(self, offset):
        if self.edge_index.shape[1] == 0:
            return offset
        source, target = self.edge_index
        weight = torch.tanh(self.edge_logits)
        degree = offset.new_zeros(self.channels)
        degree = degree.index_add(0, source, weight.abs()).index_add(0, target, weight.abs()).clamp_min(1e-6)
        normalized_weight = weight / torch.sqrt(degree[source] * degree[target])
        mixed = torch.zeros_like(offset).index_add(2, source, offset.index_select(2, target) * normalized_weight.view(1, 1, -1))
        mixed = mixed.index_add(2, target, offset.index_select(2, source) * normalized_weight.view(1, 1, -1))
        gate = (self.graph_rho * torch.sigmoid(self.horizon_gate)).view(1, self.pred_len, 1)
        return (1.0 - gate) * offset + gate * mixed

    def forecast(self, x_enc):
        mean = x_enc.mean(dim=1, keepdim=True).detach()
        centered = x_enc - mean
        scale = torch.sqrt(centered.var(dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
        normalized = centered / scale
        innovation = torch.cat([torch.zeros_like(normalized[:, :1]), normalized[:, 1:] - normalized[:, :-1]], dim=1)
        level_spectrum = torch.fft.rfft(normalized.transpose(1, 2), dim=-1, norm="ortho").transpose(1, 2)
        innovation_spectrum = torch.fft.rfft(innovation.transpose(1, 2), dim=-1, norm="ortho").transpose(1, 2)
        level_mode = torch.einsum("bfc,fr->bcr", level_spectrum, self.level_reader())
        innovation_mode = torch.einsum("bfc,fr->bcr", innovation_spectrum, self.innovation_reader())
        volterra_mode = self.phase_activation(level_mode) * self.phase_activation(innovation_mode)
        future_spectrum = torch.einsum("bcr,fr->bcf", level_mode * self.level_gain, self.level_writer())
        future_spectrum = future_spectrum + torch.einsum("bcr,fr->bcf", volterra_mode * self.volterra_gain, self.volterra_writer())
        future_spectrum = torch.complex(future_spectrum.real, future_spectrum.imag * self.imaginary_mask.view(1, 1, -1))
        offset = torch.fft.irfft(future_spectrum, n=self.pred_len, dim=-1, norm="ortho").transpose(1, 2)
        prediction = normalized[:, -1:] + self.graph_mix(offset)
        return prediction * scale + mean

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name != "long_term_forecast":
            raise ValueError("InVoLT only supports long_term_forecast.")
        if x_enc.is_cuda:
            with torch.autocast(device_type="cuda", enabled=False):
                return self.forecast(x_enc.float())
        return self.forecast(x_enc.float())
