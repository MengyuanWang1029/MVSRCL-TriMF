# ST_SCSR2.py（修改版）
import numpy as np
import torch
from torch import device

# 导入对比学习模块
try:
    from contrastive_learning import add_contrastive_regularization
except ImportError:
    print("Warning: contrastive_learning module not found. Contrastive learning will be disabled.")
    add_contrastive_regularization = None


def soft_numpy(x, T):
    if np.sum(np.abs(T)) == 0.:
        y = x
    else:
        y = np.maximum(np.abs(x) - T, 0.)
        y = np.sign(x) * y
    return y


def ST_SCSR(x, mat_be, mat_Ge, mat_fe, mat_bs, mat_fs, k, max_epoch, cosine_sim_matrix,
            use_contrastive=False, contrastive_weight=0.1, k1=10, k2=20):
    """
    增加了对比学习版本的ST_SCSR

    新增参数:
    -----------
    use_contrastive: bool, 是否使用对比学习
    contrastive_weight: float, 对比学习损失的权重
    k1: int, 正样本最近邻数量
    k2: int, 负样本最远邻数量
    """
    n = x.shape[1]
    m = x.shape[0]
    T1 = np.zeros((n, n))
    mu = 50

    mat_z = cosine_sim_matrix.copy()
    J1 = mat_z.copy()

    def normalize(x):
        return (x - np.min(x)) / (np.max(x) - np.min(x))

    α = 2
    β = 1
    D1 = np.diag(np.sum(k, axis=1))

    # 存储损失历史（可选）
    contrastive_losses = []

    for i in range(max_epoch):
        # 原有的更新步骤...
        mat_be = mat_be * ((x @ mat_fe.T @ mat_Ge.T + np.finfo(float).eps) /
                           (mat_be @ mat_Ge @ mat_fe @ mat_fe.T @ mat_Ge.T))

        mat_Ge = mat_Ge * ((mat_be.T @ x @ mat_fe.T + np.finfo(float).eps + 1 * mat_bs.T @ k @ mat_fs.T) /
                           (
                                       mat_be.T @ mat_be @ mat_Ge @ mat_fe @ mat_fe.T + 1 * mat_bs.T @ mat_bs @ mat_Ge @ mat_fs @ mat_fs.T + np.finfo(
                                   float).eps))
        mat_Ge = normalize(mat_Ge)

        mat_fe = mat_fe * (
                (mat_Ge.T @ mat_be.T @ x + 0.5 * mat_fe @ k + np.finfo(
                    float).eps + α * mat_fe @ mat_z + α * mat_fe @ mat_z.T) /
                (
                            mat_Ge.T @ mat_be.T @ mat_be @ mat_Ge @ mat_fe + α * mat_fe + α * mat_fe @ mat_z @ mat_z.T + 0.5 * mat_fe @ D1))

        mat_bs = mat_bs * ((k @ mat_fs.T @ mat_Ge.T + np.finfo(float).eps) /
                           (mat_bs @ mat_Ge @ mat_fs @ mat_fs.T @ mat_Ge.T + np.finfo(float).eps))
        mat_bs = normalize(mat_bs)

        mat_fs = mat_fs * ((mat_Ge.T @ mat_bs.T @ k + np.finfo(float).eps + β * mat_fs @ mat_z + β * mat_fs @ mat_z.T) /
                           (
                                       mat_Ge.T @ mat_bs.T @ mat_bs @ mat_Ge @ mat_fs + β * mat_fs + β * mat_fs @ mat_z @ mat_z.T + np.finfo(
                                   float).eps))
        mat_fs = normalize(mat_fs)

        mat_z = mat_z * ((α * mat_fe.T @ mat_fe + β * mat_fs.T @ mat_fs + np.finfo(float).eps + mu * (
                J1 - np.diag(np.diag(J1))) - T1) / (
                                 α * mat_fe.T @ mat_fe @ mat_z + β * mat_fs.T @ mat_fs @ mat_z + mu * mat_z))
        mat_z[np.isnan(mat_z)] = 0
        mat_z = mat_z - np.diag(np.diag(mat_z))

        # 计算 J1 矩阵
        J1 = np.array(soft_numpy(mat_z + T1 / mu, 0.01))
        J1 = J1 - np.diag(np.diag(J1))
        T1 = T1 + mu * (mat_z - J1)

        # === 新增：对比学习正则化 ===
        if use_contrastive and add_contrastive_regularization is not None and i % 5 == 0:
            # 每隔5次迭代应用一次对比学习正则化
            fe_reg, fs_reg, cl_loss = add_contrastive_regularization(
                mat_fe, mat_fs, mat_z,
                x.T,  # 原始基因表达数据
                k,  # 原始空间位置数据
                contrastive_weight=contrastive_weight,
                k1=k1,
                k2=k2
            )

            contrastive_losses.append(cl_loss)

            # 将正则化项添加到特征矩阵中
            mat_fe = mat_fe + fe_reg
            mat_fs = mat_fs + fs_reg

            # 确保非负性
            mat_fe = np.maximum(mat_fe, 0)
            mat_fs = np.maximum(mat_fs, 0)

            print(f"## Contrastive loss at epoch {i}: {cl_loss:.4f}")

        # 原有的误差计算...
        err1 = np.linalg.norm(x - mat_be @ mat_Ge @ mat_fe, 'fro')
        err2 = np.linalg.norm(k - mat_bs @ mat_Ge @ mat_fs, 'fro')
        err3 = np.linalg.norm(mat_fe - mat_fe @ mat_z, 'fro')
        err4 = np.linalg.norm(mat_fs - mat_fs @ mat_z, 'fro')

        print(f"## Epoch {i}: err1={err1:.4f}, err2={err2:.4f}, err3={err3:.4f}, err4={err4:.4f}")

    mat_z = 0.5 * (np.abs(mat_z) + np.abs(mat_z.T))

    # 如果需要，可以返回对比学习损失历史
    return [mat_fe, mat_Ge, mat_z, contrastive_losses if use_contrastive else []]