import numpy as np
import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch
import torch.distributed as distributed
import torch.nn.functional as F
from einops import rearrange, repeat, pack, unpack
from torch import nn, einsum
from torch.cuda.amp import autocast


def gelu(x):
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))

class WaveletTransformLayer(nn.Module):
    def __init__(self, args):
        super(WaveletTransformLayer, self).__init__()
        self.hidden_size = args.hidden_size

        self.low_conv = nn.Conv1d(args.hidden_size, args.hidden_size, kernel_size=2, stride=1, padding=1,
                                  groups=args.hidden_size)
        # 高通滤波器 (Detail)
        self.high_conv = nn.Conv1d(args.hidden_size, args.hidden_size, kernel_size=2, stride=1, padding=1,
                                   groups=args.hidden_size)

        self.LayerNorm = LayerNorm(args.hidden_size)

    def forward(self, x):
        # x: [Batch, Seq, Hidden] -> [Batch, Hidden, Seq]
        x_t = x.transpose(1, 2)
        low = self.low_conv(x_t)
        high = self.high_conv(x_t)
        # 融合回时域表示 (取相同长度)
        out = (low[:, :, :x.size(1)] + high[:, :, :x.size(1)]).transpose(1, 2)
        return self.LayerNorm(out + x)

class AdaptiveSpectralRouter(nn.Module):
    def __init__(self, args):
        super(AdaptiveSpectralRouter, self).__init__()
        self.fourier_path = FourierLayer(args)
        self.wavelet_path = WaveletTransformLayer(args)

        # 自适应大脑：基于幅值谱判断
        self.magnitude_selector = nn.Sequential(
            nn.Linear(args.hidden_size, args.hidden_size // 2),
            nn.ReLU(),
            nn.Linear(args.hidden_size // 2, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # 1. 计算信号能量特征（幅值谱）
        x_fft = torch.fft.rfft(x, dim=1, norm='ortho')
        magnitude = torch.abs(x_fft).mean(dim=1)  # [Batch, Hidden] 全局能量分布

        # 2. 学习权重 alpha
        # alpha -> 1 倾向于傅里叶；alpha -> 0 倾向于小波
        alpha = self.magnitude_selector(magnitude).unsqueeze(-1)  # [Batch, 1, 1]

        # 3. 分别计算两条路径
        out_fourier = self.fourier_path(x)
        out_wavelet = self.wavelet_path(x)

        # 4. 自适应融合
        return alpha * out_fourier + (1 - alpha) * out_wavelet
def swish(x):
    return x * torch.sigmoid(x)


ACT2FN = {"gelu": gelu, "relu": F.relu, "swish": swish}


class WaveletFamily:
    def __init__(self, filter_type, pass_weight, filter_length, sigma):
        """
        Initialize the WaveletFamily with a specific filter type and pass weight.
        :param filter_type: Type of wavelet filter ('haar', 'db2', etc.)
        :param pass_weight: Scaling factor for the filters
        """
        self.filter_type = filter_type
        self.pass_weight = pass_weight
        self.filter_length = filter_length
        self.sigma = sigma

    def generate_filters(self):
        """
        Generate lowpass and highpass filters based on the selected wavelet type.
        :return: lowpass_filter, highpass_filter (torch.Tensor)
        """
        if self.filter_type == "haar":
            lowpass = torch.tensor([self.pass_weight, self.pass_weight], dtype=torch.float32)
            highpass = torch.tensor([self.pass_weight, -self.pass_weight], dtype=torch.float32)

        elif self.filter_type == "db2":
            sqrt3 = torch.sqrt(torch.tensor(3.0, dtype=torch.float32))
            norm_factor = torch.sqrt(torch.tensor(2.0, dtype=torch.float32))  # Normalization factor
            lowpass = torch.tensor(
                [
                    (1 + sqrt3) / 4 * self.pass_weight,
                    (3 + sqrt3) / 4 * self.pass_weight,
                    (3 - sqrt3) / 4 * self.pass_weight,
                    (1 - sqrt3) / 4 * self.pass_weight,
                ],
                dtype=torch.float32,
            )
            highpass = torch.tensor(
                [
                    (1 - sqrt3) / 4 * self.pass_weight,
                    -(3 - sqrt3) / 4 * self.pass_weight,
                    (3 + sqrt3) / 4 * self.pass_weight,
                    -(1 + sqrt3) / 4 * self.pass_weight,
                ],
                dtype=torch.float32,
            )
            # Normalize db2
            lowpass = lowpass / norm_factor
            highpass = highpass / norm_factor

        elif self.filter_type == "coiflet":
            lowpass = torch.tensor(
                [
                    -0.0156557281, -0.0727326195, 0.3848648469, 0.8525720202,
                    0.3378976625, -0.0727326195, -0.0156557281
                ],
                dtype=torch.float32,
            ) * self.pass_weight
            highpass = torch.tensor(
                [
                    0.0156557281, -0.0727326195, -0.3378976625, 0.8525720202,
                    -0.3848648469, -0.0727326195, 0.0156557281
                ],
                dtype=torch.float32,
            ) * self.pass_weight

        elif self.filter_type == "meyer":
            x = torch.linspace(-1, 1, self.filter_length)
            lowpass = torch.cos(0.5 * torch.pi * x) * self.pass_weight
            highpass = torch.sin(0.5 * torch.pi * x) * self.pass_weight

        elif self.filter_type == "morlet":
            sigma = self.sigma
            x = torch.linspace(-3 * sigma, 3 * sigma, self.filter_length)
            lowpass = torch.exp(-0.5 * x ** 2 / sigma ** 2) * torch.cos(2 * torch.pi * 0.5 * x) * self.pass_weight
            highpass = torch.exp(-0.5 * x ** 2 / sigma ** 2) * torch.sin(2 * torch.pi * 0.5 * x) * self.pass_weight

        elif self.filter_type == "mexican_hat":
            sigma = self.sigma
            x = torch.linspace(-3 * sigma, 3 * sigma, self.filter_length)
            gaussian = torch.exp(-0.5 * x ** 2 / sigma ** 2)
            lowpass = (1 - x ** 2 / sigma ** 2) * gaussian * self.pass_weight
            highpass = (-x / sigma ** 2) * gaussian * self.pass_weight

        else:
            raise ValueError(f"Unknown filter type: {self.filter_type}")

        return lowpass, highpass


class LayerNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-12):
        """Construct a layernorm module in the TF style (epsilon inside the square root).
        """
        super(LayerNorm, self).__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x):
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.variance_epsilon)
        return self.weight * x + self.bias


class Embeddings(nn.Module):
    """Construct the embeddings from item, position.
    """

    def __init__(self, args):
        super(Embeddings, self).__init__()

        self.item_embeddings = nn.Embedding(args.item_size, args.hidden_size, padding_idx=0)
        self.position_embeddings = nn.Embedding(args.max_seq_length, args.hidden_size)

        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)

        self.args = args

    def forward(self, input_ids):
        seq_length = input_ids.size(1)
        position_ids = torch.arange(seq_length, dtype=torch.long, device=input_ids.device)
        position_ids = position_ids.unsqueeze(0).expand_as(input_ids)
        items_embeddings = self.item_embeddings(input_ids)
        position_embeddings = self.position_embeddings(position_ids)
        embeddings = items_embeddings + position_embeddings

        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_in, d_hid, dropout=0.1):
        super().__init__()
        self.w_1 = nn.Conv1d(d_in, d_hid, 1)
        self.w_2 = nn.Conv1d(d_hid, d_in, 1)
        self.layer_norm = nn.LayerNorm(d_in)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        output = x.transpose(1, 2)
        output = self.w_2(F.relu(self.w_1(output)))
        output = output.transpose(1, 2)
        output = self.dropout(output)
        output = self.layer_norm(output + residual)
        return output


class MultiHeadAttention(nn.Module):
    def __init__(self, hidden_size, num_units, num_heads, dropout_rate):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        assert hidden_size % num_heads == 0

        self.linear_q = nn.Linear(hidden_size, num_units)
        self.linear_k = nn.Linear(hidden_size, num_units)
        self.linear_v = nn.Linear(hidden_size, num_units)
        self.dropout = nn.Dropout(dropout_rate)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, queries, keys):
        """
        :param queries: A 3d tensor with shape of [N, T_q, C_q]
        :param keys: A 3d tensor with shape of [N, T_k, C_k]

        :return: A 3d tensor with shape of (N, T_q, C)

        """
        Q = self.linear_q(queries)  # (N, T_q, C)
        K = self.linear_k(keys)  # (N, T_k, C)
        V = self.linear_v(keys)  # (N, T_k, C)

        # Split and Concat
        split_size = self.hidden_size // self.num_heads
        Q_ = torch.cat(torch.split(Q, split_size, dim=2), dim=0)  # (h*N, T_q, C/h)
        K_ = torch.cat(torch.split(K, split_size, dim=2), dim=0)  # (h*N, T_k, C/h)
        V_ = torch.cat(torch.split(V, split_size, dim=2), dim=0)  # (h*N, T_k, C/h)

        # Multiplication
        matmul_output = torch.bmm(Q_, K_.transpose(1, 2)) / self.hidden_size ** 0.5  # (h*N, T_q, T_k)

        # Key Masking
        key_mask = torch.sign(torch.abs(keys.sum(dim=-1))).repeat(self.num_heads, 1)  # (h*N, T_k)
        key_mask_reshaped = key_mask.unsqueeze(1).repeat(1, queries.shape[1], 1)  # (h*N, T_q, T_k)
        key_paddings = torch.ones_like(matmul_output) * (-2 ** 32 + 1)
        matmul_output_m1 = torch.where(torch.eq(key_mask_reshaped, 0), key_paddings, matmul_output)  # (h*N, T_q, T_k)

        # Causality - Future Blinding
        diag_vals = torch.ones_like(matmul_output[0, :, :])  # (T_q, T_k)
        tril = torch.tril(diag_vals)  # (T_q, T_k)
        causality_mask = tril.unsqueeze(0).repeat(matmul_output.shape[0], 1, 1)  # (h*N, T_q, T_k)
        causality_paddings = torch.ones_like(causality_mask) * (-2 ** 32 + 1)
        matmul_output_m2 = torch.where(torch.eq(causality_mask, 0), causality_paddings,
                                       matmul_output_m1)  # (h*N, T_q, T_k)

        # Activation
        matmul_output_sm = self.softmax(matmul_output_m2)  # (h*N, T_q, T_k)

        # Query Masking
        query_mask = torch.sign(torch.abs(queries.sum(dim=-1))).repeat(self.num_heads, 1)  # (h*N, T_q)
        query_mask = query_mask.unsqueeze(-1).repeat(1, 1, keys.shape[1])  # (h*N, T_q, T_k)
        matmul_output_qm = matmul_output_sm * query_mask

        # Dropout
        matmul_output_dropout = self.dropout(matmul_output_qm)

        # Weighted Sum
        output_ws = torch.bmm(matmul_output_dropout, V_)  # ( h*N, T_q, C/h)

        # Restore Shape
        output = torch.cat(torch.split(output_ws, output_ws.shape[0] // self.num_heads, dim=0), dim=2)  # (N, T_q, C)

        # Residual Connection
        output_res = output + queries

        return output_res


class SelfAttention(nn.Module):
    def __init__(self, args):
        super(SelfAttention, self).__init__()
        if args.hidden_size % args.num_attention_heads != 0:
            raise ValueError(
                "The hidden size (%d) is not a multiple of the number of attention "
                "heads (%d)" % (args.hidden_size, args.num_attention_heads)
            )
        self.num_attention_heads = args.num_attention_heads
        self.attention_head_size = int(args.hidden_size / args.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = nn.Linear(args.hidden_size, self.all_head_size)
        self.key = nn.Linear(args.hidden_size, self.all_head_size)
        self.value = nn.Linear(args.hidden_size, self.all_head_size)

        self.attn_dropout = nn.Dropout(args.attention_probs_dropout_prob)
        self.dense = nn.Linear(args.hidden_size, args.hidden_size)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.out_dropout = nn.Dropout(args.hidden_dropout_prob)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, input_tensor, attention_mask):
        mixed_query_layer = self.query(input_tensor)
        mixed_key_layer = self.key(input_tensor)
        mixed_value_layer = self.value(input_tensor)

        # [batch_size heads seq_len head_size]
        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        # Take the dot product between "query" and "key" to get the raw attention scores.
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))

        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        # Apply the attention mask is (precomputed for all layers in BertModel forward() function)
        # [batch_size heads seq_len seq_len] scores
        # [batch_size 1 1 seq_len]
        attention_scores = attention_scores + attention_mask

        # Normalize the attention scores to probabilities.
        # DAKSR / 相似度调制核心

        # Normalize the attention scores to probabilities.
        attention_probs = nn.Softmax(dim=-1)(attention_scores)
        # This is actually dropping out entire tokens to attend to, which might
        # seem a bit unusual, but is taken from the original Transformer paper.
        # Fixme
        attention_probs = self.attn_dropout(attention_probs)
        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        hidden_states = self.dense(context_layer)
        hidden_states = self.out_dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)

        return hidden_states


class Intermediate(nn.Module):
    def __init__(self, args):
        super(Intermediate, self).__init__()
        self.dense_1 = nn.Linear(args.hidden_size, args.hidden_size * 4)
        if isinstance(args.hidden_act, str):
            self.intermediate_act_fn = ACT2FN[args.hidden_act]
        else:
            self.intermediate_act_fn = args.hidden_act

        self.dense_2 = nn.Linear(args.hidden_size * 4, args.hidden_size)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)

    def forward(self, input_tensor):

        hidden_states = self.dense_1(input_tensor)
        hidden_states = self.intermediate_act_fn(hidden_states)

        hidden_states = self.dense_2(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)

        return hidden_states


class Layer(nn.Module):
    def __init__(self, args):
        super(Layer, self).__init__()
        self.attention = SelfAttention(args)
        self.intermediate = Intermediate(args)

    def forward(self, hidden_states, attention_mask):
        attention_output = self.attention(hidden_states, attention_mask)
        intermediate_output = self.intermediate(attention_output)
        return intermediate_output


class Encoder(nn.Module):
    def __init__(self, args):
        super(Encoder, self).__init__()
        layer = Layer(args)
        self.layer = nn.ModuleList([copy.deepcopy(layer) for _ in range(args.num_hidden_layers)])

    def forward(self, hidden_states, attention_mask, output_all_encoded_layers=True):
        all_encoder_layers = []
        for layer_module in self.layer:
            hidden_states = layer_module(hidden_states, attention_mask)
            if output_all_encoded_layers:
                all_encoder_layers.append(hidden_states)
        if not output_all_encoded_layers:
            all_encoder_layers.append(hidden_states)
        return all_encoder_layers


class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class GraphEmbedding(nn.Module):
    def __init__(self, item_size, hidden_size, item_embeddings, device, num_gcn_layers=2):
        super(GraphEmbedding, self).__init__()
        self.device = device
        self.item_size = item_size
        self.hidden_size = hidden_size
        self.num_gcn_layers = num_gcn_layers

        # 使用 SASRec 的 item_embeddings 作为初始特征 E^{(0)}
        self.item_embeddings = item_embeddings

    def forward(self, adj_matrix):
        # adj_matrix: 稀疏物品-物品邻接矩阵 (I x I)
        initial_features = self.item_embeddings.weight

        adj_normalized = self.normalize_adj_sparse(adj_matrix)

        all_layer_features = [initial_features]
        current_features = initial_features

        # 2. LightGCN 传播 (L 步)
        for layer in range(self.num_gcn_layers):
            # 稀疏矩阵乘法: Sparse(IxI) @ Dense(IxD) -> Dense(IxD)
            current_features = torch.sparse.mm(adj_normalized, current_features)
            all_layer_features.append(current_features)

        # 3. LightGCN 最终嵌入：层级平均聚合
        all_features_stacked = torch.stack(all_layer_features, dim=0)
        graph_embeddings = torch.mean(all_features_stacked, dim=0)

        return graph_embeddings

    def normalize_adj_sparse(self, adj):
        """
        稀疏矩阵归一化: D^{-1/2} (A + I) D^{-1/2}
        """
        # 获取现有的索引和值
        indices = adj._indices()
        values = adj._values()

        # 构造对角线索引 (自连接)
        row_indices = torch.arange(self.item_size, device=self.device)
        col_indices = torch.arange(self.item_size, device=self.device)
        self_loop_indices = torch.stack([row_indices, col_indices], dim=0)
        self_loop_values = torch.ones(self.item_size, device=self.device)

        # 拼接 A 和 I
        new_indices = torch.cat([indices, self_loop_indices], dim=1)
        new_values = torch.cat([values, self_loop_values], dim=0)

        adj_with_loop = torch.sparse_coo_tensor(new_indices, new_values, (self.item_size, self.item_size)).coalesce()

        # 2. 计算度矩阵 D
        # sparse.sum(dim=1) 在旧版 PyTorch 可能不支持，用简单的 hack
        row_sum = torch.sparse.sum(adj_with_loop, dim=1).to_dense()

        # 3. 计算 D^{-1/2}
        d_inv_sqrt = torch.pow(row_sum, -0.5)
        d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.

        # 4. 计算 D^{-1/2} A D^{-1/2}
        # 对于稀疏矩阵 A，等价于 scaling values: v_ij = v_ij * d_i^{-0.5} * d_j^{-0.5}

        final_indices = adj_with_loop.indices()
        final_values = adj_with_loop.values()

        row_idx = final_indices[0]
        col_idx = final_indices[1]

        # 获取每个非零元素对应的 D^{-1/2}
        row_norm = d_inv_sqrt[row_idx]
        col_norm = d_inv_sqrt[col_idx]

        norm_values = final_values * row_norm * col_norm

        return torch.sparse_coo_tensor(final_indices, norm_values, (self.item_size, self.item_size)).to(self.device)


class WaveletLayer(nn.Module):
    def __init__(self, args):
        super(WaveletLayer, self).__init__()
        self.args = args
        self.hidden_size = args.hidden_size
        self.out_dropout = nn.Dropout(args.hidden_dropout_prob)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)

        # WaveRec 的核心参数
        self.filter_type = getattr(args, 'filter_type', 'db2')  # 默认使用 Daubechies-2
        self.pass_weight = getattr(args, 'pass_weight', 1.0)
        self.filter_length = getattr(args, 'filter_length', 4)  # Db2 长度为4
        self.sigma = getattr(args, 'sigma', 1.0)  # 仅用于 Morlet/MexicanHat

        # 可学习的高频缩放系数 beta
        # 初始化 sqrt_beta，使得 beta^2 初始值较小或为1，控制高频噪声
        self.sqrt_beta = nn.Parameter(torch.randn(1, 1, args.hidden_size))

        # 生成滤波器
        wavelet_family = WaveletFamily(self.filter_type, self.pass_weight, self.filter_length, self.sigma)
        self.lowpass_filter, self.highpass_filter = wavelet_family.generate_filters()

    def forward(self, input_tensor):
        # input_tensor shape: [Batch, Seq_Len, Hidden]
        # Conv1d 需要 shape: [Batch, Hidden, Seq_Len]
        x = input_tensor.transpose(1, 2)

        # 准备滤波器 (移动到通过 input 确定的 device)
        device = x.device
        low_f = self.lowpass_filter.view(1, 1, -1).repeat(self.hidden_size, 1, 1).to(device)
        high_f = self.highpass_filter.view(1, 1, -1).repeat(self.hidden_size, 1, 1).to(device)

        low_out = F.conv1d(x, low_f, padding='same', groups=self.hidden_size)
        high_out = F.conv1d(x, high_f, padding='same', groups=self.hidden_size)

        # 还原维度 [Batch, Seq_Len, Hidden]
        low_out = low_out.transpose(1, 2)
        high_out = high_out.transpose(1, 2)

        # WaveRec 融合方式: Low + (beta^2) * High
        # 这里的 beta 是自适应权重，决定保留多少高频信息
        wavelet_output = low_out + (self.sqrt_beta ** 2) * high_out

        # 残差连接 + LayerNorm
        hidden_states = self.out_dropout(wavelet_output)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)

        return hidden_states


class WaveletFilterLayer(nn.Module):
    def __init__(self, args):
        super(WaveletFilterLayer, self).__init__()
        self.args = args
        self.hidden_size = args.hidden_size
        self.out_dropout = nn.Dropout(args.hidden_dropout_prob)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)

        # WaveRec 参数
        self.filter_type = getattr(args, 'filter_type', 'db2')
        self.pass_weight = getattr(args, 'pass_weight', 1.0)
        self.filter_length = getattr(args, 'filter_length', 4)
        self.sigma = getattr(args, 'sigma', 1.0)

        # 可学习的高频缩放系数 sqrt_beta: [1, 1, Hidden]
        self.sqrt_beta = nn.Parameter(torch.randn(1, 1, args.hidden_size))

        # 生成滤波器
        wavelet_family = WaveletFamily(self.filter_type, self.pass_weight, self.filter_length, self.sigma)
        self.lowpass_filter, self.highpass_filter = wavelet_family.generate_filters()

    def forward(self, input_tensor):
        # input_tensor: [Batch, Seq, Hidden] -> Transpose -> [Batch, Hidden, Seq]
        x = input_tensor.transpose(1, 2)
        device = x.device

        # 准备滤波器
        low_f = self.lowpass_filter.view(1, 1, -1).repeat(self.hidden_size, 1, 1).to(device)
        high_f = self.highpass_filter.view(1, 1, -1).repeat(self.hidden_size, 1, 1).to(device)

        kernel_size = low_f.shape[-1]
        if kernel_size % 2 == 0:

            pad_l = (kernel_size - 1) // 2
            pad_r = kernel_size - 1 - pad_l
            x_padded = F.pad(x, (pad_l, pad_r), mode='constant', value=0)

            low_out = F.conv1d(x_padded, low_f, groups=self.hidden_size)
            high_out = F.conv1d(x_padded, high_f, groups=self.hidden_size)
        else:
            # 奇数核长可以直接用 same
            low_out = F.conv1d(x, low_f, padding='same', groups=self.hidden_size)
            high_out = F.conv1d(x, high_f, padding='same', groups=self.hidden_size)

        low_out = low_out.transpose(1, 2)  # -> [Batch, Seq(50), Hidden(64)]
        high_out = high_out.transpose(1, 2)  # -> [Batch, Seq(50), Hidden(64)]

        wavelet_output = low_out + (self.sqrt_beta ** 2) * high_out

        # 残差 + LayerNorm
        hidden_states = self.out_dropout(wavelet_output)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)

        return hidden_states


class WaveletAttentionLayer(nn.Module):
    def __init__(self, args):
        super(WaveletAttentionLayer, self).__init__()
        self.args = args

        #  小波层 (作为滤波器)
        self.wavelet_layer = WaveletFilterLayer(args)

        #  Attention 层
        self.attention_layer = SelfAttention(args)
        #  门控融合 (可选，如果只是单纯串行，甚至可以不需要这个)
        # 用一个简单的线性层做融合，或者直接残差连接
        self.dense = nn.Linear(args.hidden_size * 2, args.hidden_size)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)

    def forward(self, input_tensor, attention_mask):
        # 步骤 1: 先通过小波层提取时频特征/去噪
        # 注意：这里的 wavelet_out 包含低频信息 + 加权后的高频信息
        wavelet_out = self.wavelet_layer(input_tensor)

        # 将处理过的小波特征喂给 Attention
        # 这样 Attention 看到的是经过小波“整理”过的特征
        attention_out = self.attention_layer(wavelet_out, attention_mask)

        return attention_out


class WaveletRecBlock(nn.Module):
    def __init__(self, args):
        super(WaveletRecBlock, self).__init__()
        # 使用上面的并行层
        self.layer = WaveletAttentionLayer(args)
        # FFN 保持不变
        self.feed_forward = Intermediate(args)

    def forward(self, hidden_states, attention_mask):
        # 融合后的输出
        layer_output = self.layer(hidden_states, attention_mask)
        # FFN
        feedforward_output = self.feed_forward(layer_output)
        return feedforward_output


class WaveletRecEncoder(nn.Module):
    def __init__(self, args):
        super(WaveletRecEncoder, self).__init__()
        self.args = args
        block = WaveletRecBlock(args)
        self.blocks = nn.ModuleList([copy.deepcopy(block) for _ in range(args.num_hidden_layers)])

    def forward(self, hidden_states, attention_mask, output_all_encoded_layers=False):
        all_encoder_layers = [hidden_states]
        for layer_module in self.blocks:
            hidden_states = layer_module(hidden_states, attention_mask)
            if output_all_encoded_layers:
                all_encoder_layers.append(hidden_states)
        if not output_all_encoded_layers:
            all_encoder_layers.append(hidden_states)
        return all_encoder_layers


def exists(val):
    return val is not None


def default(val, d):
    return val if exists(val) else d


def noop(*args, **kwargs):
    pass


def l2norm(t):
    return F.normalize(t, p=2, dim=-1)


def log(t, eps=1e-20):
    return torch.log(t.clamp(min=eps))


def uniform_init(*shape):
    t = torch.empty(shape)
    nn.init.kaiming_uniform_(t)
    return t


def gumbel_noise(t):
    noise = torch.zeros_like(t).uniform_(0, 1)
    return -log(-log(noise))


def gumbel_sample(t, temperature=1., dim=-1):
    if temperature == 0:
        return t.argmax(dim=dim)

    return ((t / temperature) + gumbel_noise(t)).argmax(dim=dim)


def laplace_smoothing(x, n_categories, eps=1e-5):
    return (x + eps) / (x.sum() + n_categories * eps)


def sample_vectors(samples, num):
    num_samples, device = samples.shape[0], samples.device
    if num_samples >= num:
        indices = torch.randperm(num_samples, device=device)[:num]
    else:
        indices = torch.randint(0, num_samples, (num,), device=device)

    return samples[indices]


def batched_sample_vectors(samples, num):
    return torch.stack([sample_vectors(sample, num) for sample in samples.unbind(dim=0)], dim=0)


def pad_shape(shape, size, dim=0):
    return [size if i == dim else s for i, s in enumerate(shape)]


def sample_multinomial(total_count, probs):
    device = probs.device
    probs = probs.cpu()

    total_count = probs.new_full((), total_count)
    remainder = probs.new_ones(())
    sample = torch.empty_like(probs, dtype=torch.long)

    for i, p in enumerate(probs):
        s = torch.binomial(total_count, p / remainder)
        sample[i] = s
        total_count -= s
        remainder -= p

    return sample.to(device)


def all_gather_sizes(x, dim):
    size = torch.tensor(x.shape[dim], dtype=torch.long, device=x.device)
    all_sizes = [torch.empty_like(size) for _ in range(distributed.get_world_size())]
    distributed.all_gather(all_sizes, size)
    return torch.stack(all_sizes)


def all_gather_variably_sized(x, sizes, dim=0):
    rank = distributed.get_rank()
    all_x = []

    for i, size in enumerate(sizes):
        t = x if i == rank else x.new_empty(pad_shape(x.shape, size, dim))
        distributed.broadcast(t, src=i, async_op=True)
        all_x.append(t)

    distributed.barrier()
    return all_x


def sample_vectors_distributed(local_samples, num):
    local_samples = rearrange(local_samples, '1 ... -> ...')

    rank = distributed.get_rank()
    all_num_samples = all_gather_sizes(local_samples, dim=0)

    if rank == 0:
        samples_per_rank = sample_multinomial(num, all_num_samples / all_num_samples.sum())
    else:
        samples_per_rank = torch.empty_like(all_num_samples)

    distributed.broadcast(samples_per_rank, src=0)
    samples_per_rank = samples_per_rank.tolist()

    local_samples = sample_vectors(local_samples, samples_per_rank[rank])
    all_samples = all_gather_variably_sized(local_samples, samples_per_rank, dim=0)
    out = torch.cat(all_samples, dim=0)

    return rearrange(out, '... -> 1 ...')


def batched_bincount(x, *, minlength):
    batch, dtype, device = x.shape[0], x.dtype, x.device
    target = torch.zeros(batch, minlength, dtype=dtype, device=device)
    values = torch.ones_like(x)
    target.scatter_add_(-1, x, values)
    return target


def kmeans(
        samples,
        num_clusters,
        num_iters=10,
        use_cosine_sim=False,
        sample_fn=batched_sample_vectors,
        all_reduce_fn=noop
):
    num_codebooks, dim, dtype, device = samples.shape[0], samples.shape[-1], samples.dtype, samples.device

    means = sample_fn(samples, num_clusters)

    for _ in range(num_iters):
        if use_cosine_sim:
            dists = samples @ rearrange(means, 'h n d -> h d n')
        else:
            dists = -torch.cdist(samples, means, p=2)

        buckets = torch.argmax(dists, dim=-1)
        bins = batched_bincount(buckets, minlength=num_clusters)
        all_reduce_fn(bins)

        zero_mask = bins == 0
        bins_min_clamped = bins.masked_fill(zero_mask, 1)

        new_means = buckets.new_zeros(num_codebooks, num_clusters, dim, dtype=dtype)

        new_means.scatter_add_(1, repeat(buckets, 'h n -> h n d', d=dim), samples)
        new_means = new_means / rearrange(bins_min_clamped, '... -> ... 1')
        all_reduce_fn(new_means)

        if use_cosine_sim:
            new_means = l2norm(new_means)

        means = torch.where(
            rearrange(zero_mask, '... -> ... 1'),
            means,
            new_means
        )

    return means, bins


def batched_embedding(indices, embeds):
    batch, dim = indices.shape[1], embeds.shape[-1]
    indices = repeat(indices, 'h b n -> h b n d', d=dim)
    embeds = repeat(embeds, 'h c d -> h b c d', b=batch)
    return embeds.gather(2, indices)


# regularization losses

def orthogonal_loss_fn(t):
    # eq (2) from https://arxiv.org/abs/2112.00384
    h, n = t.shape[:2]
    normed_codes = l2norm(t)
    cosine_sim = einsum('h i d, h j d -> h i j', normed_codes, normed_codes)
    return (cosine_sim ** 2).sum() / (h * n ** 2) - (1 / n)


# distance types

class EuclideanCodebook(nn.Module):
    def __init__(
            self,
            dim,
            codebook_size,
            num_codebooks=1,
            kmeans_init=False,
            kmeans_iters=10,
            sync_kmeans=True,
            decay=0.8,
            eps=1e-5,
            threshold_ema_dead_code=2,
            use_ddp=False,
            learnable_codebook=False,
            sample_codebook_temp=0
    ):
        super().__init__()
        self.decay = decay
        init_fn = uniform_init if not kmeans_init else torch.zeros
        # print(dim, codebook_size, num_codebooks)
        embed = init_fn(num_codebooks, codebook_size, dim)
        # print(embed)
        self.codebook_size = codebook_size
        self.num_codebooks = num_codebooks

        self.kmeans_iters = kmeans_iters
        self.eps = eps
        self.threshold_ema_dead_code = threshold_ema_dead_code
        self.sample_codebook_temp = sample_codebook_temp

        assert not (
                use_ddp and num_codebooks > 1 and kmeans_init), 'kmeans init is not compatible with multiple codebooks in distributed environment for now'

        self.sample_fn = sample_vectors_distributed if use_ddp and sync_kmeans else batched_sample_vectors
        self.kmeans_all_reduce_fn = distributed.all_reduce if use_ddp and sync_kmeans else noop
        self.all_reduce_fn = distributed.all_reduce if use_ddp else noop

        self.register_buffer('initted', torch.Tensor([not kmeans_init]))
        self.register_buffer('cluster_size', torch.zeros(num_codebooks, codebook_size))
        self.register_buffer('embed_avg', embed.clone())

        self.learnable_codebook = learnable_codebook
        if learnable_codebook:
            self.embed = nn.Parameter(embed)
        else:
            self.register_buffer('embed', embed)
        # print(self.initted)

    @torch.jit.ignore
    def init_embed_(self, data):
        if self.initted:
            return

        embed, cluster_size = kmeans(
            data,
            self.codebook_size,
            self.kmeans_iters,
            sample_fn=self.sample_fn,
            all_reduce_fn=self.kmeans_all_reduce_fn
        )

        self.embed.data.copy_(embed)
        self.embed_avg.data.copy_(embed.clone())
        self.cluster_size.data.copy_(cluster_size)
        self.initted.data.copy_(torch.Tensor([True]))

    def replace(self, batch_samples, batch_mask):
        for ind, (samples, mask) in enumerate(zip(batch_samples.unbind(dim=0), batch_mask.unbind(dim=0))):
            if not torch.any(mask):
                continue

            sampled = self.sample_fn(rearrange(samples, '... -> 1 ...'), mask.sum().item())
            self.embed.data[ind][mask] = rearrange(sampled, '1 ... -> ...')

    def expire_codes_(self, batch_samples):
        if self.threshold_ema_dead_code == 0:
            return

        expired_codes = self.cluster_size < self.threshold_ema_dead_code

        if not torch.any(expired_codes):
            return

        batch_samples = rearrange(batch_samples, 'h ... d -> h (...) d')
        self.replace(batch_samples, batch_mask=expired_codes)

    @autocast(enabled=False)
    def forward(self, x):
        needs_codebook_dim = x.ndim < 4
        x = x.float()

        if needs_codebook_dim:
            x = rearrange(x, '... -> 1 ...')

        shape, dtype = x.shape, x.dtype
        flatten = rearrange(x, 'h ... d -> h (...) d')
        # print(flatten.shape)
        self.init_embed_(flatten)

        embed = self.embed if not self.learnable_codebook else self.embed.detach()
        # print(embed)
        # print(flatten.shape, embed.shape)
        # flatten: 2110 * 3703 embed: 8192*3703
        # print(f"flatten: {flatten}")
        dist = -torch.cdist(flatten, embed, p=2)
        # print(dist.shape)
        embed_ind = gumbel_sample(dist, dim=-1, temperature=self.sample_codebook_temp)
        # print(embed_ind.shape)
        embed_onehot = F.one_hot(embed_ind, self.codebook_size).type(dtype)
        # print(embed_onehot.shape)
        embed_ind = embed_ind.view(*shape[:-1])
        # print(embed_ind.shape)
        quantize = batched_embedding(embed_ind, self.embed)
        # print(embed_onehot.shape)
        if self.training:
            cluster_size = embed_onehot.sum(dim=1)
            # print(cluster_size.shape)
            self.all_reduce_fn(cluster_size)
            self.cluster_size.data.lerp_(cluster_size, 1 - self.decay)

            embed_sum = einsum('h n d, h n c -> h c d', flatten, embed_onehot)
            self.all_reduce_fn(embed_sum.contiguous())
            self.embed_avg.data.lerp_(embed_sum, 1 - self.decay)

            cluster_size = laplace_smoothing(self.cluster_size, self.codebook_size, self.eps) * self.cluster_size.sum()
            # print(cluster_size.shape)
            embed_normalized = self.embed_avg / rearrange(cluster_size, '... -> ... 1')
            self.embed.data.copy_(embed_normalized)
            self.expire_codes_(x)

        if needs_codebook_dim:
            quantize, embed_ind = map(lambda t: rearrange(t, '1 ... -> ...'), (quantize, embed_ind))
        # print(quantize.shape)
        return quantize, embed_ind, dist, self.embed


class CosineSimCodebook(nn.Module):
    def __init__(
            self,
            dim,
            codebook_size,
            num_codebooks=1,
            kmeans_init=False,
            kmeans_iters=10,
            sync_kmeans=True,
            decay=0.8,
            eps=1e-5,
            threshold_ema_dead_code=2,
            use_ddp=False,
            learnable_codebook=False,
            sample_codebook_temp=0.
    ):
        super().__init__()
        self.decay = decay

        if not kmeans_init:
            embed = l2norm(uniform_init(num_codebooks, codebook_size, dim))
        else:
            embed = torch.zeros(num_codebooks, codebook_size, dim)

        self.codebook_size = codebook_size
        self.num_codebooks = num_codebooks

        self.kmeans_iters = kmeans_iters
        self.eps = eps
        self.threshold_ema_dead_code = threshold_ema_dead_code
        self.sample_codebook_temp = sample_codebook_temp

        self.sample_fn = sample_vectors_distributed if use_ddp and sync_kmeans else batched_sample_vectors
        self.kmeans_all_reduce_fn = distributed.all_reduce if use_ddp and sync_kmeans else noop
        self.all_reduce_fn = distributed.all_reduce if use_ddp else noop

        self.register_buffer('initted', torch.Tensor([not kmeans_init]))
        self.register_buffer('cluster_size', torch.zeros(num_codebooks, codebook_size))

        self.learnable_codebook = learnable_codebook
        if learnable_codebook:
            self.embed = nn.Parameter(embed)
        else:
            self.register_buffer('embed', embed)

    @torch.jit.ignore
    def init_embed_(self, data):
        if self.initted:
            return
        embed, cluster_size = kmeans(
            data,
            self.codebook_size,
            self.kmeans_iters,
            use_cosine_sim=True,
            sample_fn=self.sample_fn,
            all_reduce_fn=self.kmeans_all_reduce_fn
        )

        self.embed.data.copy_(embed)
        self.cluster_size.data.copy_(cluster_size)
        self.initted.data.copy_(torch.Tensor([True]))

    def replace(self, batch_samples, batch_mask):
        batch_samples = l2norm(batch_samples)

        for ind, (samples, mask) in enumerate(zip(batch_samples.unbind(dim=0), batch_mask.unbind(dim=0))):
            if not torch.any(mask):
                continue

            sampled = self.sample_fn(rearrange(samples, '... -> 1 ...'), mask.sum().item())
            self.embed.data[ind][mask] = rearrange(sampled, '1 ... -> ...')

    def expire_codes_(self, batch_samples):
        if self.threshold_ema_dead_code == 0:
            return

        expired_codes = self.cluster_size < self.threshold_ema_dead_code

        if not torch.any(expired_codes):
            return

        batch_samples = rearrange(batch_samples, 'h ... d -> h (...) d')
        self.replace(batch_samples, batch_mask=expired_codes)

    @autocast(enabled=False)
    def forward(self, x):
        needs_codebook_dim = x.ndim < 4

        x = x.float()

        if needs_codebook_dim:
            x = rearrange(x, '... -> 1 ...')

        shape, dtype = x.shape, x.dtype

        flatten = rearrange(x, 'h ... d -> h (...) d')
        flatten = l2norm(flatten)

        self.init_embed_(flatten)

        embed = self.embed if not self.learnable_codebook else self.embed.detach()
        embed = l2norm(embed)
        dist = einsum('h n d, h c d -> h n c', flatten, embed)
        embed_ind = gumbel_sample(dist, dim=-1, temperature=self.sample_codebook_temp)
        # print(embed_ind.shape)
        embed_onehot = F.one_hot(embed_ind, self.codebook_size).type(dtype)
        # print(embed_onehot.shape)
        embed_ind = embed_ind.view(*shape[:-1])

        quantize = batched_embedding(embed_ind, self.embed)

        if self.training:
            bins = embed_onehot.sum(dim=1)
            self.all_reduce_fn(bins)

            self.cluster_size.data.lerp_(bins, 1 - self.decay)

            zero_mask = (bins == 0)
            bins = bins.masked_fill(zero_mask, 1.)

            embed_sum = einsum('h n d, h n c -> h c d', flatten, embed_onehot)
            self.all_reduce_fn(embed_sum)

            embed_normalized = embed_sum / rearrange(bins, '... -> ... 1')
            embed_normalized = l2norm(embed_normalized)

            embed_normalized = torch.where(
                rearrange(zero_mask, '... -> ... 1'),
                embed,
                embed_normalized
            )

            self.embed.data.lerp_(embed_normalized, 1 - self.decay)
            self.expire_codes_(x)

        if needs_codebook_dim:
            quantize, embed_ind = map(lambda t: rearrange(t, '1 ... -> ...'), (quantize, embed_ind))

        return quantize, embed_ind, dist, self.embed

    # main class


class VectorQuantize(nn.Module):
    def __init__(
            self,
            dim,
            codebook_size,
            codebook_dim=None,
            heads=1,
            separate_codebook_per_head=False,
            decay=0.8,
            eps=1e-5,
            kmeans_init=False,
            kmeans_iters=10,
            sync_kmeans=True,
            use_cosine_sim=False,
            threshold_ema_dead_code=0,
            channel_last=True,
            accept_image_fmap=False,
            commitment_weight=1.,
            orthogonal_reg_weight=0.,
            orthogonal_reg_active_codes_only=False,
            orthogonal_reg_max_codes=None,
            sample_codebook_temp=0.,
            sync_codebook=False
    ):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.separate_codebook_per_head = separate_codebook_per_head

        codebook_dim = default(codebook_dim, dim)
        codebook_input_dim = codebook_dim * heads
        requires_projection = codebook_input_dim != dim
        self.project_in = nn.Linear(dim, codebook_input_dim) if requires_projection else nn.Identity()
        self.project_out = nn.Linear(codebook_input_dim, dim) if requires_projection else nn.Identity()

        self.eps = eps
        self.commitment_weight = commitment_weight

        has_codebook_orthogonal_loss = orthogonal_reg_weight > 0
        self.orthogonal_reg_weight = orthogonal_reg_weight
        self.orthogonal_reg_active_codes_only = orthogonal_reg_active_codes_only
        self.orthogonal_reg_max_codes = orthogonal_reg_max_codes

        codebook_class = EuclideanCodebook if not use_cosine_sim else CosineSimCodebook
        self._codebook = codebook_class(
            dim=codebook_dim,
            num_codebooks=heads if separate_codebook_per_head else 1,
            codebook_size=codebook_size,
            kmeans_init=kmeans_init,
            kmeans_iters=kmeans_iters,
            sync_kmeans=sync_kmeans,
            decay=decay,
            eps=eps,
            threshold_ema_dead_code=threshold_ema_dead_code,
            use_ddp=sync_codebook,
            learnable_codebook=has_codebook_orthogonal_loss,
            sample_codebook_temp=sample_codebook_temp
        )

        self.codebook_size = codebook_size

        self.accept_image_fmap = accept_image_fmap
        self.channel_last = channel_last

    @property
    def codebook(self):
        codebook = self._codebook.embed
        if self.separate_codebook_per_head:
            return codebook

        return rearrange(codebook, '1 ... -> ...')

    def get_codes_from_indices(self, indices):
        codebook = self.codebook
        is_multiheaded = codebook.ndim > 2

        if not is_multiheaded:
            codes = codebook[indices]
            return rearrange(codes, '... h d -> ... (h d)')

        indices, ps = pack([indices], 'b * h')
        indices = rearrange(indices, 'b n h -> b h n')

        indices = repeat(indices, 'b h n -> b h n d', d=codebook.shape[-1])
        codebook = repeat(codebook, 'h n d -> b h n d', b=indices.shape[0])

        codes = codebook.gather(2, indices)
        codes = rearrange(codes, 'b h n d -> b n (h d)')
        codes, = unpack(codes, ps, 'b * d')
        return codes

    def forward(
            self,
            x,
            mask=None
    ):
        only_one = x.ndim == 2

        if only_one:
            x = rearrange(x, 'b d -> b 1 d')
        # print(x.shape)
        shape, device, heads, is_multiheaded, codebook_size = x.shape, x.device, self.heads, self.heads > 1, self.codebook_size

        need_transpose = not self.channel_last and not self.accept_image_fmap

        if self.accept_image_fmap:
            height, width = x.shape[-2:]
            x = rearrange(x, 'b c h w -> b (h w) c')

        if need_transpose:
            x = rearrange(x, 'b d n -> b n d')

        x = self.project_in(x)
        if is_multiheaded:
            ein_rhs_eq = 'h b n d' if self.separate_codebook_per_head else '1 (b h) n d'
            x = rearrange(x, f'b n (h d) -> {ein_rhs_eq}', h=heads)

        quantize, embed_ind, dist, embed = self._codebook(x)
        # print(embed)
        # print(quantize.shape, embed.shape)
        # print(self.training)
        codes = self.get_codes_from_indices(embed_ind)
        # print(codes.shape)
        if self.training:
            quantize = x + (quantize - x).detach()

        loss = torch.tensor([0.], device=device, requires_grad=self.training)

        if self.training:
            if self.commitment_weight > 0:
                detached_quantize = quantize.detach()

                if exists(mask):
                    # with variable lengthed sequences
                    commit_loss = F.mse_loss(detached_quantize, x, reduction='none')

                    if is_multiheaded:
                        mask = repeat(mask, 'b n -> c (b h) n', c=commit_loss.shape[0],
                                      h=commit_loss.shape[1] // mask.shape[0])

                    commit_loss = commit_loss[mask].mean()
                else:
                    commit_loss = F.mse_loss(detached_quantize, x)

                loss = loss + commit_loss * self.commitment_weight

            if self.orthogonal_reg_weight > 0:
                codebook = self._codebook.embed

                if self.orthogonal_reg_active_codes_only:
                    # only calculate orthogonal loss for the activated codes for this batch
                    unique_code_ids = torch.unique(embed_ind)
                    codebook = codebook[unique_code_ids]

                num_codes = codebook.shape[0]
                if exists(self.orthogonal_reg_max_codes) and num_codes > self.orthogonal_reg_max_codes:
                    rand_ids = torch.randperm(num_codes, device=device)[:self.orthogonal_reg_max_codes]
                    codebook = codebook[rand_ids]

                orthogonal_reg_loss = orthogonal_loss_fn(codebook)
                loss = loss + orthogonal_reg_loss * self.orthogonal_reg_weight

        if is_multiheaded:
            if self.separate_codebook_per_head:
                quantize = rearrange(quantize, 'h b n d -> b n (h d)', h=heads)
                embed_ind = rearrange(embed_ind, 'h b n -> b n h', h=heads)
            else:
                quantize = rearrange(quantize, '1 (b h) n d -> b n (h d)', h=heads)
                embed_ind = rearrange(embed_ind, '1 (b h) n -> b n h', h=heads)

        quantize = self.project_out(quantize)

        if need_transpose:
            quantize = rearrange(quantize, 'b n d -> b d n')

        if self.accept_image_fmap:
            quantize = rearrange(quantize, 'b (h w) c -> b c h w', h=height, w=width)
            embed_ind = rearrange(embed_ind, 'b (h w) ... -> b h w ...', h=height, w=width)

        if only_one:
            quantize = rearrange(quantize, 'b 1 d -> b d')
            embed_ind = rearrange(embed_ind, 'b 1 -> b')
        # print(self._codebook.embed)
        return quantize, embed_ind, loss, dist, self._codebook.embed


class ResidualVectorQuant(nn.Module):
    def __init__(self, dim, codebook_size, num_res_layers=3, **kwargs):
        super().__init__()
        self.num_res_layers = num_res_layers
        self.vq_layers = nn.ModuleList(
            [VectorQuantize(dim=dim, codebook_size=codebook_size, **kwargs) for _ in range(num_res_layers)])

    def forward(self, x):
        original_x = x
        quantized_outputs = []
        residuals = []
        loss = 0
        embed_inds = []
        dist_list = []
        _codebook_list = []
        for layer in self.vq_layers:
            quantized, embed_ind, layer_loss, dist, _codebook = layer(x)
            loss += layer_loss
            dist_list.append(dist)
            _codebook_list.append(_codebook)
            residuals.append(x - quantized)
            quantized_outputs.append(quantized)
            embed_inds.append(embed_ind)  # Store embed_ind for each layer
            x = residuals[-1]  # Update x to be the residual for the next layer

        # Optionally, you can accumulate residuals or combine quantized outputs in a different manner
        final_quantized_output = sum(quantized_outputs)  # This is a simple way to combine outputs

        # The final residual can either be added back or processed differently
        final_output = final_quantized_output

        # Return the final output along with other useful info as needed
        return final_output, embed_inds, loss, dist_list[0], _codebook_list[0]


class FourierLayer(nn.Module):
    def __init__(self, args):
        super(FourierLayer, self).__init__()
        self.out_dropout = nn.Dropout(args.hidden_dropout_prob)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.p_idx = args.boundary_freq // 2 + 1

        self.fc1 = nn.Linear(args.hidden_size, args.hidden_size, bias=True)
        self.fc2 = nn.Linear(args.hidden_size, args.hidden_size, bias=True)

    def gated_fusion(self, x1, x2):
        x11 = self.fc1(x1)
        x22 = self.fc2(x2)
        z = torch.sigmoid(x11 + x22)
        out = z * x1 + (1 - z) * x2
        return out

    def forward(self, input_tensor):
        # [batch, seq_len, hidden]
        batch, seq_len, hidden = input_tensor.shape
        x = torch.fft.rfft(input_tensor, dim=1, norm='ortho')

        low_freq = x[:]
        low_freq[:, self.p_idx:, :] = 0
        low_freq = torch.fft.irfft(low_freq, n=seq_len, dim=1, norm='ortho')

        high_freq = input_tensor - low_freq

        sequence_emb_fft = self.gated_fusion(low_freq, high_freq)

        hidden_states = self.out_dropout(sequence_emb_fft)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)

        return hidden_states


class GDSDRecLayer(nn.Module):
    def __init__(self, args):
        super(GDSDRecLayer, self).__init__()
        self.args = args
        self.filter_layer = FourierLayer(args)
        self.attention_layer = SelfAttention(args)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.out_dropout = nn.Dropout(args.hidden_dropout_prob)

    def forward(self, input_tensor, attention_mask):
        fft = self.filter_layer(input_tensor)  # torch.Size([256, 50, 64])
        hidden_states = self.attention_layer(fft, attention_mask)  # torch.Size([256, 50, 64])

        return hidden_states


class GDSDRecBlock(nn.Module):
    def __init__(self, args):
        super(GDSDRecBlock, self).__init__()
        self.layer = GDSDRecLayer(args)
        self.feed_forward = Intermediate(args)

    def forward(self, hidden_states, attention_mask):
        fft = self.layer.filter_layer(hidden_states)

        # 传递给 Attention
        layer_output = self.layer.attention_layer(fft, attention_mask)

        feedforward_output = self.feed_forward(layer_output)
        return feedforward_output


class GDSDRecEncoder(nn.Module):
    def __init__(self, args):
        super(GDSDRecEncoder, self).__init__()
        self.args = args
        block = GDSDRecBlock(args)
        self.blocks = nn.ModuleList([copy.deepcopy(block) for _ in range(args.num_hidden_layers)])

    def forward(self, hidden_states, attention_mask, output_all_encoded_layers=False):
        all_encoder_layers = [hidden_states]
        for layer_module in self.blocks:
            hidden_states = layer_module(hidden_states, attention_mask)
            if output_all_encoded_layers:
                all_encoder_layers.append(hidden_states)
        if not output_all_encoded_layers:
            all_encoder_layers.append(hidden_states)  # hidden_states => torch.Size([256, 50, 64])
        return all_encoder_layers