import numpy as np
import scipy.sparse as sp
import scipy
import tensorflow as tf
import os
import multiprocessing

def get_target(quadruples, file_paths):
    def read_dict(file_paths):
        ent2id_dict = {}
        ids = []
        for file_path in file_paths:
            id = set()
            with open(file_path, "r", encoding="utf-8") as fr:
                for line in fr:
                    params = line.strip("\n").split("\t")
                    ent2id_dict[params[1]] = int(params[0])
                    id.add(int(params[0]))
            ids.append(id)
        return ent2id_dict, ids

    ent2id_dict, ids = read_dict([file_paths + "/ent_ids_" + str(i) for i in range(1,3)])

    r_hs, r_ts = {}, {}
    for (h, r, t) in quadruples:
        if r not in r_hs:
            r_hs[r] = set()
        if r not in r_ts:
            r_ts[r] = set()
        r_hs[r].add(h)
        r_ts[r].add(t)
    assert len(r_hs) == len(r_ts)
    return r_hs, r_ts, ids


def normalize_adj(adj):
    adj = sp.coo_matrix(adj)
    rowsum = np.array(adj.sum(1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    return d_mat_inv_sqrt.dot(adj).transpose().dot(d_mat_inv_sqrt).T


def load_quadruples(file_name):
    quadruples = []
    entity = set()
    rel = set([0])
    coo = set([0])
    for line in open(file_name, 'r', encoding='utf-8-sig'):
        params = line.split()
        head, r, tail, coord = int(params[0]), int(params[1]), int(params[2]), int(params[3])  ###
        entity.add(head);
        entity.add(tail);
        rel.add(r + 1);
        coo.add(coord + 1)  ###
        quadruples.append([head, r + 1, tail, coord + 1])  ####
    return entity, rel, quadruples, coo


def load_alignment_pair(file_name):
    alignment_pair = []
    c = 0
    for line in open(file_name, 'r', encoding='utf-8-sig'):
        e1, e2 = line.split()
        alignment_pair.append((int(e1), int(e2)))
    return alignment_pair


def get_matrix(quadruples, entity, rel, coo):  ###
    ent_size = max(entity) + 1
    rel_size = (max(rel) + 1)
    coo_size = (max(coo) + 1)
    print(ent_size, rel_size, coo_size)
    adj_matrix = sp.lil_matrix((ent_size, ent_size))
    adj_features = sp.lil_matrix((ent_size, ent_size))
    radj = []
    rel_in = np.zeros((ent_size, rel_size))
    rel_out = np.zeros((ent_size, rel_size))

    ########3

    for i in range(max(entity) + 1):
        adj_features[i, i] = 1  # 将邻接特征矩阵的对角线元素设置为 1。


    coo_link = np.zeros((ent_size, coo_size))  # 初始化一个全零矩阵 coo_link。
    for h, r, t, coord in quadruples:
        adj_matrix[h, t] = 1;
        adj_matrix[t, h] = 1;
        adj_features[h, t] = 1;
        adj_features[t, h] = 1;
        radj.append([h, t, r, coord]);
        radj.append([t, h, r + rel_size, coord]);  # r 表示正向关系，r+ rel_size 表示反向关系。例如，如果 rel_size 是 10，那么原始关系的 ID 范围是 0 到 9，反向关系的 ID 范围是 10 到 19。
        coo_link[h][coord] += 1;
        coo_link[t][coord] += 1  ####coo_link[h][coord] += 1 表示实体 h 在空间 coord 上出现一次。coo_link[t][coord] += 1 表示实体 t 在空间 coord 上出现一次。
        rel_out[h][r] += 1;
        rel_in[t][r] += 1

    count = -1
    s = set()
    d = {}  # 字典
    r_index, coo_index, r_val = [], [], []  # r_index、coo_index 和 r_val 分别用于存储关系索引、空间索引和关系值
    '''
    r_index：关系索引
    r_index 用于存储关系索引。它是一个二维列表，其中每个元素都是一个二元组 [count, r]，表示第 count 条边的关系类型为 r。count 是一个计数器，用于标识唯一的一条边（无论是正向还是反向），而 r 是关系类型。

    coo_index：空间索引
    coo_index 用于存储空间索引。它是一个二维列表，其中每个元素都是一个二元组 [count, coord]，表示第 count 条边的坐标为 coord。count 和 r_index 中的 count 对应，coord 是坐标。

    r_val：关系值
    r_val 用于存储关系值。它是一个一维列表，其中每个元素是一个浮点数，表示第 count 条边的关系权重。在初始化时，每个关系的值都被设置为 1，之后会根据边的计数进行归一化处理。
    '''
    for h, t, r, coord in sorted(radj, key=lambda x: x[0] * 10e10 + x[1] * 10e5):
        if ' '.join([str(h), str(t)]) in s:
            r_index.append([count, r])
            coo_index.append([count, coord])
            r_val.append(1)
            d[count] += 1
        else:
            count += 1
            d[count] = 1
            s.add(' '.join([str(h), str(t)]))
            r_index.append([count, r])
            coo_index.append([count, coord])
            r_val.append(1)
    for i in range(len(r_index)):
        r_val[i] /= d[r_index[i][0]]

    coo_features = coo_link
    coo_features = normalize_adj(sp.lil_matrix(coo_features))
    rel_features = np.concatenate([rel_in, rel_out], axis=1)
    rel_features = normalize_adj(
        sp.lil_matrix(rel_features))
    adj_features = normalize_adj(adj_features)
    return adj_matrix, r_index, r_val, coo_index, adj_features, rel_features, coo_features  ###


def load_data(lang, train_ratio=1000):

    entity1, rel1, quadruples1, coo1 = load_quadruples(lang + 'quadruples_1')
    entity2, rel2, quadruples2, coo2 = load_quadruples(lang + 'quadruples_2')


    train_pair = load_alignment_pair(lang + 'sup_pairs')
    dev_pair = load_alignment_pair(lang + 'ref_pairs')

    dev_pair = train_pair[train_ratio:] + dev_pair
    train_pair = train_pair[:train_ratio]


    # 调用 get_matrix 函数，构建邻接矩阵、关系索引、关系值、空间索引、邻接特征、关系特征和空间特征：合并 quadruples1 和 quadruples2。合并实体、关系和空间信息。
    adj_matrix, r_index, r_val, coo_index, adj_features, rel_features, coo_features = get_matrix(quadruples1 + quadruples2,
                                                                                                entity1.union(entity2),
                                                                                                rel1.union(rel2),
                                                                                                coo1.union(coo2))

    # 将训练集对齐对、验证集对齐对、邻接矩阵、关系索引、关系值、空间索引、邻接特征、关系特征和空间特征转换为 NumPy 数组（或保持为原始格式）并返回。
    return np.array(train_pair), np.array(dev_pair), adj_matrix, np.array(r_index), np.array(r_val), np.array(
        coo_index), adj_features, rel_features, coo_features  ###


def get_hits(vec, test_pair, wrank=None, top_k=(1, 5,
                                                10)):
    Lvec = np.array([vec[e1] for e1, e2 in test_pair])
    Rvec = np.array([vec[e2] for e1, e2 in test_pair])

    Lvec = Lvec / np.linalg.norm(Lvec, axis=-1, keepdims=True)
    Rvec = Rvec / np.linalg.norm(Rvec, axis=-1, keepdims=True)
    sim_o = -Lvec.dot(Rvec.T)
    sim = sim_o.argsort(-1)
    if wrank is not None:
        srank = np.zeros_like(sim)
        for i in range(srank.shape[0]):
            for j in range(srank.shape[1]):
                srank[i, sim[i, j]] = j
        rank = np.max(np.concatenate([np.expand_dims(srank, -1), np.expand_dims(wrank, -1)], -1), axis=-1)
        sim = rank.argsort(-1)
    top_lr = [0] * len(top_k)
    MRR_lr = 0
    for i in range(Lvec.shape[0]):
        rank = sim[i, :]
        rank_index = np.where(rank == i)[0][0]
        MRR_lr += 1 / (rank_index + 1)
        for j in range(len(top_k)):
            if rank_index < top_k[j]:
                top_lr[j] += 1
    top_rl = [0] * len(top_k)
    MRR_rl = 0
    sim = sim_o.argsort(0)
    for i in range(Rvec.shape[0]):
        rank = sim[:, i]
        rank_index = np.where(rank == i)[0][0]
        MRR_rl += 1 / (rank_index + 1)
        for j in range(len(top_k)):
            if rank_index < top_k[j]:
                top_rl[j] += 1
    print('For each left:')
    for i in range(len(top_lr)):
        print('Hits@%d: %.2f%%' % (top_k[i], top_lr[i] / len(test_pair) * 100))
    print('MRR: %.3f' % (MRR_lr / Lvec.shape[0]))
    print('For each right:')
    for i in range(len(top_rl)):
        print('Hits@%d: %.2f%%' % (top_k[i], top_rl[i] / len(test_pair) * 100))
    print('MRR: %.3f' % (MRR_rl / Rvec.shape[0]))
