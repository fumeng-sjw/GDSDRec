import numpy as np
from tqdm import tqdm
import random
import gc
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import recall_at_k, ndcg_k, generate_padded_sequences_tensor, build_co_occurrence_matrix
from collections import defaultdict


class Trainer:
    def __init__(self, model, train_dataloader, cluster_dataloader, eval_dataloader, test_dataloader, device, args):
        self.args = args
        self.device = device
        self.model = model
        self.seq_model = self.model.seq_model

        self.batch_size = self.args.batch_size
        self.sim = self.args.sim

        self.train_dataloader = train_dataloader
        self.cluster_dataloader = cluster_dataloader

        self.eval_dataloader = eval_dataloader
        self.test_dataloader = test_dataloader

        self.seq_model.cuda()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.args.lr,
                                           weight_decay=self.args.weight_decay)

        print("Total Parameters:", sum([p.nelement() for p in self.model.parameters()]))

    def save(self, file_name):
        torch.save(self.model.cpu().state_dict(), file_name)
        self.model.to(self.device)

    def load(self, file_name):
        self.model.load_state_dict(torch.load(file_name))

    def train(self, epoch):
        self.iteration(epoch, self.train_dataloader, self.cluster_dataloader)

    def valid(self, epoch):
        return self.iteration(epoch, self.eval_dataloader, train=False)

    def test(self, epoch):
        return self.iteration(epoch, self.test_dataloader, train=False)

    def iteration(self, epoch, dataloader, train=True):
        raise NotImplementedError

    def predict_full(self, seq_out):
        test_item_emb = self.model.item_embeddings.weight
        rating_pred = torch.matmul(seq_out, test_item_emb.transpose(0, 1))
        return rating_pred

    def get_full_sort_score(self, epoch, answers, pred_list):
        recall, ndcg = [], []
        for k in [5, 10, 15, 20]:
            recall.append(recall_at_k(answers, pred_list, k))
            ndcg.append(ndcg_k(answers, pred_list, k))
        post_fix = {
            "Epoch": epoch,
            "HR@5": "{:.4f}".format(recall[0]),
            "NDCG@5": "{:.4f}".format(ndcg[0]),
            "HR@10": "{:.4f}".format(recall[1]),
            "NDCG@10": "{:.4f}".format(ndcg[1]),
            "HR@20": "{:.4f}".format(recall[3]),
            "NDCG@20": "{:.4f}".format(ndcg[3]),
        }
        print(post_fix)
        with open(self.args.log_file, "a") as f:
            f.write(str(post_fix) + "\n")
        return [recall[0], ndcg[0], recall[1], ndcg[1], recall[3], ndcg[3]], str(post_fix)


class GDSDRecTrainer(Trainer):
    def __init__(self, model, train_dataloader, cluster_dataloader, eval_dataloader, test_dataloader, device, args,
                 full_user_seq=None):
        super(GDSDRecTrainer, self).__init__(model, train_dataloader, cluster_dataloader, eval_dataloader,
                                             test_dataloader, device, args)
        self.full_user_seq = full_user_seq
        self.item_to_intent_id = {}
        self.intent_to_sequence_ids = defaultdict(list)
        self.sequences_list = []
        self.args.graph_update_freq = getattr(args, 'graph_update_freq', 5)
        # 初始化行为拓扑图（将在 train() 中构建）
        self.adj_matrix = None
        # 假设 user_seq 已被传递到 trainer

    def iteration(self, epoch, dataloader, cluster_dataloader=None, train=True):

        if train:
            raise NotImplementedError("Training logic should be called via GDSDRecTrainer.train(epoch).")

        else:  # Val or Test (train=False)
            rec_data_iter = tqdm(enumerate(dataloader), total=len(dataloader),
                                 desc=f"Epoch {epoch} {'Valid' if self.eval_dataloader is dataloader else 'Test'}")
            self.model.eval()
            pred_list, answer_list = None, None

            for i, batch in rec_data_iter:
                batch = tuple(t.to(self.device) for t in batch)
                user_ids, input_ids, input_seq_len, target_pos, answers = batch

                # 序列编码 (SASRecModel)
                rec_output = self.model.seq_model(input_ids)
                rec_output = rec_output[:, -1, :]  # 取最后一个有效 item 的表示

                # 预测分数
                rating_pred = self.predict_full(rec_output)
                rating_pred = rating_pred.cpu().data.numpy().copy()
                batch_user_index = user_ids.cpu().numpy()

                # 历史互动过滤 (防止推荐已互动过的物品)
                rating_pred[self.args.train_matrix[batch_user_index].toarray() > 0] = 0

                # Top-K 排序
                ind = np.argpartition(rating_pred, -20)[:, -20:]
                arr_ind = rating_pred[np.arange(len(rating_pred))[:, None], ind]
                arr_ind_argsort = np.argsort(arr_ind)[np.arange(len(rating_pred)),
                                  ::-1]  # FIX: 原代码这里可能是 len(pred_list) 导致报错，应修正为 len(rating_pred)
                batch_pred_list = ind[np.arange(len(rating_pred))[:, None], arr_ind_argsort]

                if i == 0:
                    pred_list = batch_pred_list
                    answer_list = answers.cpu().data.numpy()
                else:
                    pred_list = np.append(pred_list, batch_pred_list, axis=0)
                    answer_list = np.append(answer_list, answers.cpu().data.numpy(), axis=0)

            metrices_list, log_info = self.get_full_sort_score(epoch, answer_list, pred_list)
            return metrices_list, log_info

    def train(self, epoch):
        if epoch % self.args.graph_update_freq == 0 or self.adj_matrix is None:
            print(f"Epoch {epoch}: Updating Intent Mapping (Graph & VQ)...")
            self.model.eval()  # 切换到评估模式，避免 BN/Dropout 影响，且节省显存

            # 1. 构建/获取邻接矩阵
            if self.adj_matrix is None:
                print("Building co-occurrence matrix...")
                self.adj_matrix = build_co_occurrence_matrix(
                    self.full_user_seq, self.args.item_size, self.device
                )

            # 2. 计算全图意图 (使用 no_grad 避免梯度积累，极大提速)
            with torch.no_grad():
                # 这里只获取 ID，不需要 Loss
                _, intent_ids, _ = self.model.get_item_intents_and_loss(self.adj_matrix)

            # 3. 更新 Item ID -> Intent ID 映射表
            intent_ids_np = intent_ids.cpu().numpy()
            self.item_to_intent_id = {}
            # 过滤掉 padding(0) 和 mask
            valid_indices = np.arange(1, self.args.item_size - 1)
            for item_id in valid_indices:
                if item_id < len(intent_ids_np):
                    self.item_to_intent_id[item_id] = intent_ids_np[item_id]

            # 4. 更新 Intent ID -> Sequence IDs 映射表 (用于对比学习采样)
            self.intent_to_sequence_ids = defaultdict(list)
            sequences_list_temp = []
            sequence_counter = 0

            # 遍历 cluster_dataloader (只包含输入序列) 来建立索引
            rec_t_data_iter = tqdm(enumerate(self.cluster_dataloader), total=len(self.cluster_dataloader),
                                   desc="Building Intent Maps")

            for i, (rec_batch) in rec_t_data_iter:
                rec_batch = tuple(t.to(self.device) for t in rec_batch)
                # dataset 返回: user_id, input_seq, len, target_pos, answer
                _, subsequence, _, _, _ = rec_batch

                batch_size_ = subsequence.size(0)
                sequences_list_temp.append(subsequence.detach().cpu().numpy())

                # 计算每个序列的“多数派意图”
                subsequence_np = subsequence.cpu().numpy()
                for batch_idx in range(batch_size_):
                    seq = subsequence_np[batch_idx]
                    valid_items = seq[seq > 0]

                    # 查表获取序列中物品的意图
                    item_intent_ids = [self.item_to_intent_id.get(itm, 0) for itm in valid_items]

                    majority_intent_id = 0
                    if item_intent_ids:
                        from collections import Counter
                        c = Counter(item_intent_ids)
                        # 过滤掉意图 0 (通常是默认/背景意图)
                        if 0 in c and len(c) > 1: del c[0]
                        if c: majority_intent_id = c.most_common(1)[0][0]

                    # 记录索引
                    self.intent_to_sequence_ids[majority_intent_id].append(sequence_counter + batch_idx)

                sequence_counter += batch_size_

            self.sequences_list = np.concatenate(sequences_list_temp, axis=0)
            gc.collect()  # 清理内存


        self.model.train()
        avg_loss = 0.0

        rec_t_data_iter = tqdm(enumerate(self.train_dataloader), total=len(self.train_dataloader),
                               desc=f"Epoch {epoch} Training")

        for i, (rec_batch) in rec_t_data_iter:
            self.optimizer.zero_grad()
            rec_batch = tuple(t.to(self.device) for t in rec_batch)
            _, input_seq, input_seq_len, target_pos, target = rec_batch
            batch_size = input_seq.size(0)

            random_sequences = self.get_sequences_in_same_cluster(input_seq)
            same_cl_seqs = np.stack([s.cpu().numpy() if isinstance(s, torch.Tensor) else s for s in random_sequences],
                                    axis=0)
            same_cl_seqs_tensor = torch.tensor(same_cl_seqs, dtype=torch.long).to(self.device)

            # 2. 计算目标项嵌入 (x0_gt)
            x0_gt = self.model.calculate_x0(target)

            # 3. 编码序列以获取指导信号 s
            s, H_s = self.model.calculate_s(same_cl_seqs_tensor, self.args.p)

            # 4. 扩散过程
            t = torch.randint(0, self.args.timesteps, (batch_size,), device=self.device).long()
            diff_loss, predicted_x_0 = self.calculate_diff_loss(self.model, x0_gt, s, t)

            # 5. 反向采样增强视图
            s_rep = H_s[:, -1, :]
            x0_hat_out = self.model.sample_from_reverse_process(s_rep)

            # 6. 获取锚点序列表示
            H_in = self.model.seq_model(input_seq)
            x0_rep = H_in[:, -1, :]

            # 7. 对比学习损失 (HICL)
            cl_loss = self.calculate_cl_loss(
                x0_rep, x0_hat_out, H_in, H_s, target_pos[:, -1]
            )

            # 8. 推荐损失
            logits = self.predict_full(x0_rep)
            rec_loss = nn.CrossEntropyLoss()(logits, target_pos[:, -1])

            # 9. 组合损失
            multi_task_loss = (
                    self.args.rec_weight * rec_loss +
                    self.args.diff_weight * diff_loss +
                    self.args.cl_weight * cl_loss
            )

            multi_task_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            avg_loss += rec_loss.item()

        # 日志
        log_record = {"epoch": epoch, "avg_loss": "{:.4f}".format(avg_loss / len(rec_t_data_iter))}
        if (epoch + 1) % self.args.print_log_freq == 0:
            print(str(log_record))
        with open(self.args.log_file, "a") as f:
            f.write(str(log_record) + "\n")

    @torch.no_grad()
    def get_sequences_in_same_cluster(self, input_sequence):
        """
        获取与输入序列属于同一意图簇的随机序列。
        使用 RVQ 第一层 (Layer 0) 的 Codebook 作为意图原型。
        """
        batch_size = input_sequence.size(0)
        majority_intent_ids = []


        for i in range(batch_size):
            seq = input_sequence[i].cpu().numpy()
            valid_items = seq[seq > 0]

            item_intent_ids = []
            for item_id in valid_items:
                intent_id = self.item_to_intent_id.get(item_id, 0)
                item_intent_ids.append(intent_id)

            if not item_intent_ids:
                majority_intent_id = 0
            else:
                from collections import Counter
                c = Counter(item_intent_ids)
                majority_intent_id = c.most_common(1)[0][0]

            majority_intent_ids.append(majority_intent_id)


        majority_intent_ids_tensor = torch.tensor(majority_intent_ids).to(self.device).long()


        layer0_vq = self.model.vq_layer.vq_layers[0]

        codebook = layer0_vq.codebook

        # 处理可能的维度 (1, num_intents, dim) -> (num_intents, dim)
        if codebook.dim() > 2:
            codebook = codebook.squeeze(0)

        # 获取原型向量
        target_prototype = codebook[majority_intent_ids_tensor]


        random_sequences = []
        for i, intent_id in enumerate(majority_intent_ids):
            # intent_to_sequence_ids 也是基于 Layer 0 构建的
            seq_ids_in_cluster = self.intent_to_sequence_ids.get(intent_id, [])

            if seq_ids_in_cluster:
                rand_seq_id = random.choice(seq_ids_in_cluster)
                random_sequences.append(self.sequences_list[rand_seq_id])
            else:
                random_sequences.append(input_sequence[i].cpu().numpy())

        return random_sequences

    def _calculate_hfal_loss(self, H_i, H_s):
        # H_i 是原始序列，H_s 是增强后的引导序列

        # 1. 傅里叶高频对齐
        p_idx = self.args.boundary_freq // 2 + 1
        Hi_f = torch.fft.rfft(H_i, dim=1)
        Hs_f = torch.fft.rfft(H_s, dim=1)
        f_loss = torch.mean(torch.abs(Hi_f[:, p_idx:, :] - Hs_f[:, p_idx:, :]) ** 2)

        # 2. 小波细节对齐 (简单 MSE 模拟)
        # 实际中小波对齐通常计算其 Detail 分量，这里用差值的 L2 范数
        w_loss = F.mse_loss(H_i, H_s)

        return (f_loss + w_loss) / 2

    def calculate_diff_loss(self, model, x_start, s, t, noise=None, loss_type="l2"):

        if noise is None:
            noise = torch.randn_like(x_start)

        x_noisy = model.forward_process(x_start=x_start, t=t, noise=noise)

        predicted_x = model(x_noisy, s, t)

        if loss_type == 'l1':
            loss = F.l1_loss(x_start, predicted_x)
        elif loss_type == 'l2':
            loss = F.mse_loss(x_start, predicted_x)
        elif loss_type == "huber":
            loss = F.smooth_l1_loss(x_start, predicted_x)
        else:
            raise NotImplementedError()

        return loss, predicted_x

    def calculate_cl_loss(self, x0_rep, x0_hat_rep, H_in, H_s, target):
        """
        计算高频增强的对比学习损失 (HICL)。
        x0_rep: 锚点序列最终表示 (B x D)
        x0_hat_rep: 扩散增强视图 (B x D)
        H_in, H_s: 完整序列表示 (B x L x D), 用于 HFAL
        target: 目标项 ID (B,)
        """
        batch_size = x0_rep.shape[0]


        sem_nce_logits, sem_nce_labels = self.info_nce(
            z_i=x0_rep,
            z_j=x0_hat_rep,
            temp=self.args.temperature,
            batch_size=batch_size,
            sim=self.args.sim,
            intent_id=target  # 使用 target item ID 进行 FNM
        )
        hicl_loss_nce = nn.CrossEntropyLoss()(sem_nce_logits, sem_nce_labels)

        # 2. HFAL Component ($\mathcal{L}_{hfal}$)
        hfal_loss = self._calculate_hfal_loss(H_in, H_s)

        hicl_loss = hicl_loss_nce + self.args.alpha * hfal_loss

        return hicl_loss

    def info_nce(self, z_i, z_j, temp, batch_size, sim='dot', intent_id=None):

        N = 2 * batch_size
        z = torch.cat((z_i, z_j), dim=0)
        if sim == 'cos':
            sim = F.cosine_similarity(z.unsqueeze(1), z.unsqueeze(0), dim=2) / temp
        elif sim == 'dot':
            sim = torch.mm(z, z.t()) / temp

        sim_i_j = torch.diag(sim, batch_size)
        sim_j_i = torch.diag(sim, -batch_size)

        positive_samples = torch.cat((sim_i_j, sim_j_i), dim=0).reshape(N, 1)

        mask = self.mask_correlated_samples(intent_id)
        negative_samples = sim
        negative_samples[mask == 0] = float("-inf")

        labels = torch.zeros(N).to(positive_samples.device).long()
        logits = torch.cat((positive_samples, negative_samples), dim=1)
        return logits, labels

    def mask_correlated_samples(self, label):
        label = label.view(1, -1)
        label = label.expand((2, label.shape[-1])).reshape(1, -1)
        label = label.contiguous().view(-1, 1)
        mask = torch.eq(label, label.t())
        return mask == 0

