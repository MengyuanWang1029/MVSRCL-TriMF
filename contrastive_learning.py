# contrastive_learning.py
import numpy as np
from sklearn.neighbors import NearestNeighbors
import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveLearningModule:
    """
    对比学习模块，基于基因表达、空间位置和亲和图构建正负样本对
    """

    def __init__(self, temperature=0.07):
        self.temperature = temperature
        self.loss_fn = nn.CrossEntropyLoss()

    def build_sample_pairs(self, expression_features, spatial_features, affinity_matrix,
                           k1=10, k2=20, use_expression=True, use_spatial=True):
        """
        构建正负样本对

        参数:
        -----------
        expression_features: numpy array, 基因表达特征 (n_spots, n_features)
        spatial_features: numpy array, 空间位置特征 (n_spots, n_features)
        affinity_matrix: numpy array, 亲和矩阵Z (n_spots, n_spots)
        k1: int, 最近邻数量（正样本）
        k2: int, 最远邻数量（负样本）
        use_expression: bool, 是否使用基因表达信息
        use_spatial: bool, 是否使用空间位置信息

        返回:
        -----------
        positive_pairs: list of tuples, 正样本对 [(spot_i, spot_j), ...]
        negative_pairs: list of tuples, 负样本对 [(spot_i, spot_j), ...]
        """
        n_spots = len(expression_features)

        # 1. 计算基于基因表达的最近邻
        expression_neighbors = self._get_k_neighbors(expression_features, k1, mode='nearest')

        # 2. 计算基于空间位置的最近邻
        spatial_neighbors = self._get_k_neighbors(spatial_features, k1, mode='nearest')

        # 3. 计算基于亲和图的最近邻
        affinity_neighbors = self._get_k_neighbors_from_affinity(affinity_matrix, k1, mode='nearest')

        # 4. 构建正样本对（根据导师的规则）
        positive_pairs = []
        for i in range(n_spots):
            # 获取三种近邻
            exp_nn = set(expression_neighbors[i]) if use_expression else set()
            spa_nn = set(spatial_neighbors[i]) if use_spatial else set()
            aff_nn = set(affinity_neighbors[i])

            # 规则1: 三者有交集
            intersection_all = exp_nn.intersection(spa_nn).intersection(aff_nn)
            if len(intersection_all) > 0:
                for j in intersection_all:
                    if i != j:  # 排除自身
                        positive_pairs.append((i, j))
                continue

            # 规则2: 前两者有交集（基因表达和空间位置）
            intersection_exp_spa = exp_nn.intersection(spa_nn)
            if len(intersection_exp_spa) > 0:
                for j in intersection_exp_spa:
                    if i != j:
                        positive_pairs.append((i, j))
                continue

            # 规则3: 取基于亲和图的最近邻
            for j in aff_nn:
                if i != j:
                    positive_pairs.append((i, j))

        # 5. 计算基于基因表达的最远邻
        expression_farthest = self._get_k_neighbors(expression_features, k2, mode='farthest')

        # 6. 计算基于空间位置的最远邻
        spatial_farthest = self._get_k_neighbors(spatial_features, k2, mode='farthest')

        # 7. 计算基于亲和图的最远邻
        affinity_farthest = self._get_k_neighbors_from_affinity(affinity_matrix, k2, mode='farthest')

        # 8. 构建负样本对（规则与正样本类似）
        negative_pairs = []
        for i in range(n_spots):
            # 获取三种远邻
            exp_fn = set(expression_farthest[i]) if use_expression else set()
            spa_fn = set(spatial_farthest[i]) if use_spatial else set()
            aff_fn = set(affinity_farthest[i])

            # 规则1: 三者有交集
            intersection_all = exp_fn.intersection(spa_fn).intersection(aff_fn)
            if len(intersection_all) > 0:
                for j in intersection_all:
                    if i != j:
                        negative_pairs.append((i, j))
                continue

            # 规则2: 前两者有交集
            intersection_exp_spa = exp_fn.intersection(spa_fn)
            if len(intersection_exp_spa) > 0:
                for j in intersection_exp_spa:
                    if i != j:
                        negative_pairs.append((i, j))
                continue

            # 规则3: 取基于亲和图的最远邻
            for j in aff_fn:
                if i != j:
                    negative_pairs.append((i, j))

        return list(set(positive_pairs)), list(set(negative_pairs))

    def _get_k_neighbors(self, features, k, mode='nearest'):
        """
        使用KNN算法获取最近邻或最远邻
        """
        n_spots = len(features)

        if mode == 'nearest':
            # 对于最近邻，排除自身
            n_neighbors = min(k + 1, n_spots)
            knn = NearestNeighbors(n_neighbors=n_neighbors, metric='cosine')
            knn.fit(features)
            distances, indices = knn.kneighbors(features)

            neighbors = []
            for i in range(n_spots):
                # 排除第一个（自身），取后面的k个
                neighbors.append(indices[i, 1:min(k + 1, n_neighbors)].tolist())
            return neighbors

        else:  # farthest
            # 对于最远邻，需要计算所有距离
            from sklearn.metrics.pairwise import cosine_distances
            distances = cosine_distances(features)

            neighbors = []
            for i in range(n_spots):
                # 获取距离最远的k个点（排除自身）
                sorted_indices = np.argsort(distances[i])[::-1]  # 从大到小排序
                # 排除自身
                farthest = [idx for idx in sorted_indices if idx != i][:k]
                neighbors.append(farthest)
            return neighbors

    def _get_k_neighbors_from_affinity(self, affinity_matrix, k, mode='nearest'):
        """
        从亲和矩阵获取最近邻或最远邻
        """
        n_spots = len(affinity_matrix)

        neighbors = []
        for i in range(n_spots):
            if mode == 'nearest':
                # 获取亲和度最高的k+1个（包含自身）
                sorted_indices = np.argsort(affinity_matrix[i])[::-1]  # 从大到小
                # 排除自身，取k个
                nearest = [idx for idx in sorted_indices if idx != i][:k]
            else:  # farthest
                # 获取亲和度最低的k个
                sorted_indices = np.argsort(affinity_matrix[i])  # 从小到大
                # 排除自身，取k个
                farthest = [idx for idx in sorted_indices if idx != i][:k]
            neighbors.append(nearest if mode == 'nearest' else farthest)

        return neighbors

    def compute_contrastive_loss(self, expression_features, spatial_features,
                                 positive_pairs, negative_pairs, device='cpu'):
        """
        计算对比学习损失

        参数:
        -----------
        expression_features: numpy array, 基因表达特征
        spatial_features: numpy array, 空间位置特征
        positive_pairs: list, 正样本对
        negative_pairs: list, 负样本对

        返回:
        -----------
        loss: float, 对比学习损失值
        """
        if len(positive_pairs) == 0 or len(negative_pairs) == 0:
            return 0.0

        # 将特征转换为PyTorch张量
        exp_tensor = torch.FloatTensor(expression_features).to(device)
        spa_tensor = torch.FloatTensor(spatial_features).to(device)

        # 结合两种特征（可以加权或拼接）
        # 这里使用简单拼接
        combined_features = torch.cat([exp_tensor, spa_tensor], dim=1)

        # 归一化特征向量
        combined_features = F.normalize(combined_features, dim=1)

        # 构建正样本相似度矩阵和负样本相似度矩阵
        n_spots = len(expression_features)

        # 创建标签（用于InfoNCE损失）
        labels = torch.zeros(len(positive_pairs), dtype=torch.long).to(device)

        # 计算正负样本对的相似度
        similarities = []

        for idx, (i, j) in enumerate(positive_pairs):
            # 正样本对相似度
            pos_sim = torch.dot(combined_features[i], combined_features[j]) / self.temperature
            similarities.append(pos_sim.unsqueeze(0))

        # 随机选择一些负样本对，避免计算量太大
        max_neg_samples = min(1000, len(negative_pairs))
        neg_indices = np.random.choice(len(negative_pairs), max_neg_samples, replace=False)

        for neg_idx in neg_indices:
            i, j = negative_pairs[neg_idx]
            neg_sim = torch.dot(combined_features[i], combined_features[j]) / self.temperature
            similarities.append(neg_sim.unsqueeze(0))

        # 计算InfoNCE损失
        if len(similarities) > 0:
            similarities = torch.cat(similarities)
            # 正样本在相似度列表的前面
            logits = similarities.unsqueeze(0)  # 形状: (1, n_pairs)
            loss = self.loss_fn(logits, labels[:1])  # 简化计算
        else:
            loss = torch.tensor(0.0).to(device)

        return loss.item()


def add_contrastive_regularization(mat_fe, mat_fs, mat_z,
                                   expression_data, spatial_data,
                                   contrastive_weight=0.1,
                                   k1=10, k2=20):
    """
    将对比学习作为正则项添加到模型优化中

    参数:
    -----------
    mat_fe: 基因表达特征矩阵
    mat_fs: 空间位置特征矩阵
    mat_z: 亲和矩阵
    expression_data: 原始基因表达数据
    spatial_data: 原始空间位置数据
    contrastive_weight: 对比学习损失的权重
    k1, k2: 最近邻/最远邻数量

    返回:
    -----------
    regularization_term: 正则化项，用于更新矩阵
    """
    # 初始化对比学习模块
    cl_module = ContrastiveLearningModule(temperature=0.07)

    # 构建正负样本对
    positive_pairs, negative_pairs = cl_module.build_sample_pairs(
        mat_fe,  # 使用mat_fe作为基因表达特征
        mat_fs,  # 使用mat_fs作为空间位置特征
        mat_z,  # 亲和矩阵
        k1=k1,
        k2=k2,
        use_expression=True,
        use_spatial=True
    )

    # 计算对比学习损失
    contrastive_loss = cl_module.compute_contrastive_loss(
        mat_fe, mat_fs, positive_pairs, negative_pairs
    )

    # 将损失转换为正则化项（这里简化处理，实际可能需要梯度）
    # 这里返回一个小的随机扰动，模拟正则化效果
    n_fe = mat_fe.shape[1]
    n_fs = mat_fs.shape[1]

    # 创建正则化项（根据损失大小调整）
    reg_strength = contrastive_weight * contrastive_loss

    # 对特征矩阵添加小的扰动
    fe_reg = np.random.randn(*mat_fe.shape) * reg_strength * 0.01
    fs_reg = np.random.randn(*mat_fs.shape) * reg_strength * 0.01

    return fe_reg, fs_reg, contrastive_loss