"""# -*- coding:utf-8 -*-
"""
Author:
    Weichen Shen,weichenswc@163.com

说明（已补充注释）:
    本模块负责处理模型输入特征的元信息定义、输入特征布局构建、
    embedding 矩阵的创建与查找、可变长度序列特征的池化与查找等。
    所有注释均为中文，旨在帮助理解每个类和函数的用途与参数含义。
"""

from collections import OrderedDict, namedtuple, defaultdict
from itertools import chain

import torch
import torch.nn as nn
import numpy as np

from .layers.sequence import SequencePoolingLayer
from .layers.utils import concat_fun

DEFAULT_GROUP_NAME = "default_group"


# SparseFeat: 用于定义稀疏离散特征（例如类别 id）的元数据
class SparseFeat(namedtuple('SparseFeat',
                            ['name', 'vocabulary_size', 'embedding_dim', 'use_hash', 'dtype', 'embedding_name',
                             'group_name'])):
    __slots__ = ()

    def __new__(cls, name, vocabulary_size, embedding_dim=4, use_hash=False, dtype="int32", embedding_name=None,
                group_name=DEFAULT_GROUP_NAME):
        """
        Args:
            name: 特征名（字符串）
            vocabulary_size: 该稀疏特征的词表大小（int）
            embedding_dim: 嵌入维度，支持 'auto' 自动计算（int 或 "auto"）
            use_hash: 是否使用哈希映射（目前 torch 版本不支持在运行时 hash）
            dtype: 数据类型描述（例如 "int32"）
            embedding_name: 如果多个特征共享 embedding，可指定同名 embedding；默认与 name 相同
            group_name: 特征分组名称，用于将 embedding 按组组织（例如用于交叉或不同模块）
        Returns:
            一个不可变的 SparseFeat 实例（namedtuple）
        """
        if embedding_name is None:
            embedding_name = name
        if embedding_dim == "auto":
            # 常见经验公式：6 * vocabulary_size^(1/4)
            embedding_dim = 6 * int(pow(vocabulary_size, 0.25))
        if use_hash:
            # 提醒：hash on the fly 在 torch 版本中不支持（和原作者注释一致）
            print(
                "Notice! Feature Hashing on the fly currently is not supported in torch version,you can use tensorflow version!")
        return super(SparseFeat, cls).__new__(cls, name, vocabulary_size, embedding_dim, use_hash, dtype,
                                              embedding_name, group_name)

    def __hash__(self):
        # 使对象可哈希并基于 name 唯一标识
        return self.name.__hash__()


# VarLenSparseFeat: 用于表示可变长度的序列稀疏特征（例如用户历史交互序列）
class VarLenSparseFeat(namedtuple('VarLenSparseFeat',
                                  ['sparsefeat', 'maxlen', 'combiner', 'length_name'])):
    __slots__ = ()

    def __new__(cls, sparsefeat, maxlen, combiner="mean", length_name=None):
        """
        Args:
            sparsefeat: 一个 SparseFeat 对象，表示序列中单项的特征类型
            maxlen: 序列最大长度（用于输入占位）
            combiner: 聚合方式，常见 'mean' / 'sum' / 'max' 等
            length_name: 若提供，则代表序列真实长度对应的 dense 字段名（用于不使用 mask 的聚合）
        """
        return super(VarLenSparseFeat, cls).__new__(cls, sparsefeat, maxlen, combiner, length_name)

    # 以下属性只是把内部的 sparsefeat 字段代理出来，方便使用
    @property
    def name(self):
        return self.sparsefeat.name

    @property
    def vocabulary_size(self):
        return self.sparsefeat.vocabulary_size

    @property
    def embedding_dim(self):
        return self.sparsefeat.embedding_dim

    @property
    def use_hash(self):
        return self.sparsefeat.use_hash

    @property
    def dtype(self):
        return self.sparsefeat.dtype

    @property
    def embedding_name(self):
        return self.sparsefeat.embedding_name

    @property
    def group_name(self):
        return self.sparsefeat.group_name

    def __hash__(self):
        # 基于 name 唯一标识
        return self.name.__hash__()


# DenseFeat: 用于定义连续值或多维数值特征（例如数值特征或 one-hot 展开后的连续向量）
class DenseFeat(namedtuple('DenseFeat', ['name', 'dimension', 'dtype'])):
    __slots__ = ()

    def __new__(cls, name, dimension=1, dtype="float32"):
        """
        Args:
            name: 特征名
            dimension: 该特征的维度（默认为 1）
            dtype: 数据类型描述
        """
        return super(DenseFeat, cls).__new__(cls, name, dimension, dtype)

    def __hash__(self):
        return self.name.__hash__()


def get_feature_names(feature_columns):
    """
    返回输入特征的名字列表，顺序与 build_input_features 生成的 OrderedDict 保持一致。
    Args:
        feature_columns: 特征列列表，元素应为 SparseFeat / VarLenSparseFeat / DenseFeat
    Returns:
        list of feature names (strings)
    """
    features = build_input_features(feature_columns)
    return list(features.keys())


# 将 feature_columns 转换为输入 tensor 的位置索引映射
def build_input_features(feature_columns):
    # Return OrderedDict: {feature_name:(start, start+dimension)}
    features = OrderedDict()

    start = 0
    for feat in feature_columns:
        feat_name = feat.name
        if feat_name in features:
            # 避免重复定义相同名字的特征
            continue
        if isinstance(feat, SparseFeat):
            # 稀疏特征占一个位置（其原始表示为 id）
            features[feat_name] = (start, start + 1)
            start += 1
        elif isinstance(feat, DenseFeat):
            # 连续特征占 dimension 个连续位置
            features[feat_name] = (start, start + feat.dimension)
            start += feat.dimension
        elif isinstance(feat, VarLenSparseFeat):
            # 可变长序列在输入中通常以固定长度 maxlen 存放（padding）
            features[feat_name] = (start, start + feat.maxlen)
            start += feat.maxlen
            # 如果提供了 length_name，则为序列真实长度分配一个单独的位置
            if feat.length_name is not None and feat.length_name not in features:
                features[feat.length_name] = (start, start + 1)
                start += 1
        else:
            raise TypeError("Invalid feature column type,got", type(feat))
    return features


def combined_dnn_input(sparse_embedding_list, dense_value_list):
    """
    将稀疏特征 embedding 列表与 dense 值列表拼接为 DNN 的输入向量。
    Args:
        sparse_embedding_list: list of tensors, 每项 shape 为 (batch_size, 1, embedding_dim) 或 (batch, maxlen, dim)
        dense_value_list: list of tensors, 每项为 (batch_size, dimension)
    Returns:
        拼接后的 2D Tensor (batch_size, total_dim)
    注意：
        - 先将各自的列表按最后一维 cat，再 flatten 成 (batch, -1)，最后将 sparse 与 dense 拼接
        - 若只有一类存在则直接返回该类 flatten 后的结果
    """
    if len(sparse_embedding_list) > 0 and len(dense_value_list) > 0:
        sparse_dnn_input = torch.flatten(
            torch.cat(sparse_embedding_list, dim=-1), start_dim=1)
        dense_dnn_input = torch.flatten(
            torch.cat(dense_value_list, dim=-1), start_dim=1)
        return concat_fun([sparse_dnn_input, dense_dnn_input])
    elif len(sparse_embedding_list) > 0:
        return torch.flatten(torch.cat(sparse_embedding_list, dim=-1), start_dim=1)
    elif len(dense_value_list) > 0:
        return torch.flatten(torch.cat(dense_value_list, dim=-1), start_dim=1)
    else:
        raise NotImplementedError


def get_varlen_pooling_list(embedding_dict, features, feature_index, varlen_sparse_feature_columns, device):
    """
    对变长序列特征做 pooling 操作（如 mean、sum、max），并返回每个 sequence 的 embedding 池化结果列表。
    Args:
        embedding_dict: nn.ModuleDict，{embedding_name: nn.Embedding}
        features: 输入特征 tensor，shape (batch_size, total_input_dim)
        feature_index: build_input_features 返回的映射 {feature_name: (start, end)}
        varlen_sparse_feature_columns: VarLenSparseFeat 列表
        device: 计算设备，如 'cpu' 或 'cuda'
    Returns:
        varlen_sparse_embedding_list: list of pooled embeddings，通常每项 shape (batch_size, embedding_dim)
    说明：
        - 如果 VarLenSparseFeat.length_name 为 None，则根据序列值中的 0 （或其他约定）生成 mask；
          mask 用于忽略 padded 部分（shape: batch x maxlen）。
        - 如果 length_name 提供，则使用真实长度来做不带 mask 的 pooling（SequencePoolingLayer 支持 length 输入）。
    """
    varlen_sparse_embedding_list = []
    for feat in varlen_sparse_feature_columns:
        seq_emb = embedding_dict[feat.name]
        if feat.length_name is None:
            # 使用 0 作为 padding 标记，构造 mask（True 表示有效位置）
            seq_mask = features[:, feature_index[feat.name][0]:feature_index[feat.name][1]].long() != 0

            emb = SequencePoolingLayer(mode=feat.combiner, supports_masking=True, device=device)(
                [seq_emb, seq_mask])
        else:
            # 通过显式的序列长度做 pooling（不使用 mask）
            seq_length = features[:, feature_index[feat.length_name][0]:feature_index[feat.length_name][1]].long()
            emb = SequencePoolingLayer(mode=feat.combiner, supports_masking=False, device=device)(
                [seq_emb, seq_length])
        varlen_sparse_embedding_list.append(emb)
    return varlen_sparse_embedding_list


def create_embedding_matrix(feature_columns, init_std=0.0001, linear=False, sparse=False, device='cpu'):
    """
    为所有稀疏和变长稀疏特征创建一个 nn.ModuleDict 的 embedding 矩阵集合。
    Args:
        feature_columns: 特征列列表
        init_std: 初始化时的正态分布标准差
        linear: 如果为 True，则 embedding_dim=1（常用于线性部分）
        sparse: 是否为稀疏更新（Embedding 的 sparse 参数）
        device: 将 embedding_module 转移到哪个设备
    Returns:
        embedding_dict: nn.ModuleDict，key 为 embedding_name，value 为 nn.Embedding
    说明：
        - 对于 VarLenSparseFeat 这里也把其内层 sparsefeat 的 embedding_name 一并创建
        - 注：注释中原作者对 EmbeddingBag 的代码被注释掉了；此处保持原实现，使用普通 Embedding
    """
    sparse_feature_columns = list(
        filter(lambda x: isinstance(x, SparseFeat), feature_columns)) if len(feature_columns) else []

    varlen_sparse_feature_columns = list(
        filter(lambda x: isinstance(x, VarLenSparseFeat), feature_columns)) if len(feature_columns) else []

    # 将 sparse.features 与 varlen sparse 对应的 embedding 一起创建
    embedding_dict = nn.ModuleDict(
        {feat.embedding_name: nn.Embedding(feat.vocabulary_size, feat.embedding_dim if not linear else 1, sparse=sparse)
         for feat in
         sparse_feature_columns + varlen_sparse_feature_columns}
    )

    # 原注释中提到可以使用 EmbeddingBag，但被注释掉了；保持现状
    # for feat in varlen_sparse_feature_columns:
    #     embedding_dict[feat.embedding_name] = nn.EmbeddingBag(
    #         feat.dimension, embedding_size, sparse=sparse, mode=feat.combiner)

    # 使用正态分布初始化 embedding 权重
    for tensor in embedding_dict.values():
        nn.init.normal_(tensor.weight, mean=0, std=init_std)

    return embedding_dict.to(device)


def embedding_lookup(X, sparse_embedding_dict, sparse_input_dict, sparse_feature_columns, return_feat_list=(),
                     mask_feat_list=(), to_list=False):
    """
    根据输入 X（通常是模型输入的 tensor）和 embedding dict，查找稀疏特征对应的 embedding 向量并按 group 组织返回。
    Args:
        X: 输入 Tensor，shape (batch_size, total_input_dim)
        sparse_embedding_dict: nn.ModuleDict，{embedding_name: nn.Embedding}
        sparse_input_dict: OrderedDict, {feature_name:(start, start+dimension)}，由 build_input_features 生成
        sparse_feature_columns: list of SparseFeat，稀疏特征信息
        return_feat_list: 可选，只返回这份列表内的特征 embedding；为空则返回全部
        mask_feat_list: 保留参数（原始实现预留用于 hash transform），当前未使用
        to_list: 如果为 True，则把所有组中的 embedding 平铺成一个 list 返回（而不是按组 的 dict）
    Returns:
        group_embedding_dict: defaultdict(list)，key 为 group_name，value 为 list of embedding tensors
    说明：
        - embedding_dict 的 key 用 embedding_name 获取具体的 nn.Embedding
        - 这里直接把输入切片并 long() 转为索引传入 embedding，假定输入中该位置存储的是 id（或已做过 offset）
    """
    group_embedding_dict = defaultdict(list)
    for fc in sparse_feature_columns:
        feature_name = fc.name
        embedding_name = fc.embedding_name
        if (len(return_feat_list) == 0 or feature_name in return_feat_list):
            # TODO: add hash function
            # if fc.use_hash:
            #     raise NotImplementedError("hash function is not implemented in this version!")
            lookup_idx = np.array(sparse_input_dict[feature_name])
            input_tensor = X[:, lookup_idx[0]:lookup_idx[1]].long()
            emb = sparse_embedding_dict[embedding_name](input_tensor)
            group_embedding_dict[fc.group_name].append(emb)
    if to_list:
        # 将所有组的 embedding 平铺成 list
        return list(chain.from_iterable(group_embedding_dict.values()))
    return group_embedding_dict


def varlen_embedding_lookup(X, embedding_dict, sequence_input_dict, varlen_sparse_feature_columns):
    """
    针对可变长度序列特征的 embedding 查找（不做 pooling，仅返回 sequence-level 的 embedding 矩阵）。
    Args:
        X: 输入 Tensor，shape (batch_size, total_input_dim)
        embedding_dict: nn.ModuleDict，{embedding_name: nn.Embedding}
        sequence_input_dict: 与 build_input_features 类似的 mapping，表示序列特征在输入中的位置
        varlen_sparse_feature_columns: VarLenSparseFeat 列表
    Returns:
        varlen_embedding_vec_dict: dict，key 为 feature_name，value 为该序列对应的 embedding 张量（padding 的 embedding）
    说明：
        - 本函数返回的是按位置 slice 后送入 embedding 的结果，形状通常为 (batch, maxlen, embedding_dim)
    """
    varlen_embedding_vec_dict = {}
    for fc in varlen_sparse_feature_columns:
        feature_name = fc.name
        embedding_name = fc.embedding_name
        if fc.use_hash:
            # 如果使用哈希，原代码预留了位置；当前版本未实现 hash on the fly
            # lookup_idx = Hash(fc.vocabulary_size, mask_zero=True)(sequence_input_dict[feature_name])
            # TODO: add hash function
            lookup_idx = sequence_input_dict[feature_name]
        else:
            lookup_idx = sequence_input_dict[feature_name]
        varlen_embedding_vec_dict[feature_name] = embedding_dict[embedding_name](
            X[:, lookup_idx[0]:lookup_idx[1]].long())  # (lookup_idx)

    return varlen_embedding_vec_dict


def get_dense_input(X, features, feature_columns):
    """
    从输入 X 中提取出所有 DenseFeat 对应的张量并返回列表。
    Args:
        X: 输入 Tensor，shape (batch, total_input_dim)
        features: feature_index 映射（feature_name -> (start, end)）
        feature_columns: 特征列列表
    Returns:
        dense_input_list: list of Tensor，每项为该 dense 特征对应的子 tensor，dtype 已转换为 float
    """
    dense_feature_columns = list(filter(lambda x: isinstance(
        x, DenseFeat), feature_columns)) if feature_columns else []
    dense_input_list = []
    for fc in dense_feature_columns:
        lookup_idx = np.array(features[fc.name])
        input_tensor = X[:, lookup_idx[0]:lookup_idx[1]].float()
        dense_input_list.append(input_tensor)
    return dense_input_list


def maxlen_lookup(X, sparse_input_dict, maxlen_column):
    """
    用于根据 maxlen_column 获取序列的全长输入（用于 DIN/DIEN 的输入格式化校验）。
    Args:
        X: 输入 Tensor
        sparse_input_dict: feature_index 映射
        maxlen_column: 一个表示 maxlen 的列名列表（通常仅包含一个元素）
    Returns:
        该 maxlen 对应的切片 tensor（long 类型）
    Raises:
        ValueError: 如果未提供 maxlen_column 或为空
    """
    if maxlen_column is None or len(maxlen_column)==0:
        raise ValueError('please add max length column for VarLenSparseFeat of DIN/DIEN input')
    lookup_idx = np.array(sparse_input_dict[maxlen_column[0]])
    return X[:, lookup_idx[0]:lookup_idx[1]].long()
"""