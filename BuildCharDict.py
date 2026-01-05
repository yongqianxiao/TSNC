#!/usr/bin/env python
# -*- coding: UTF-8 -*-
'''
@Project ：srcDeepEDMD 
@File    ：BuildCharDict.py
@IDE     ：PyCharm 
@Author  ：Yongqian Xiao (xiaoyongqian18@nudt.edu.cn)
@Date    ：2025/4/6 21:22 
@Function: 
'''
import torch
import torch.nn as nn
import json
import numpy as np
import os


class CharacterEmbeddingDictionary:
    def __init__(self, embedding_dim=64, seed=None):
        """
        初始化字符嵌入词典

        参数:
            embedding_dim: 嵌入维度
            seed: 随机种子，确保可重复性
        """
        # 设置随机种子
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)

        self.embedding_dim = embedding_dim
        self.char_to_idx = {}
        self.idx_to_char = {}
        self.next_idx = 0

        # 添加特殊字符
        self._add_char("<PAD>")  # 填充字符
        self._add_char("<UNK>")  # 未知字符

        self.pad_idx = self.char_to_idx["<PAD>"]
        self.unk_idx = self.char_to_idx["<UNK>"]

        # 初始化嵌入层
        self.embedding = None
        self.build_vocabulary()

    def _add_char(self, char):
        """将字符添加到词典"""
        if char not in self.char_to_idx:
            self.char_to_idx[char] = self.next_idx
            self.idx_to_char[self.next_idx] = char
            self.next_idx += 1

    def build_vocabulary(self, chars=None):
        """
        构建字符词典

        参数:
            chars: 要包含的字符列表，如果为None则使用默认字符集
        """
        if chars is None:
            # 默认包含ASCII字符、数字和常见符号
            chars = (
                "abcdefghijklmnopqrstuvwxyz"  # 小写字母
                "ABCDEFGHIJKLMNOPQRSTUVWXYZ"  # 大写字母
                "0123456789"  # 数字
                "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"  # 符号
                " \t\n"  # 空格和常见空白字符
            )

        # 添加所有字符到词典
        for char in chars:
            self._add_char(char)

        # 初始化嵌入层
        self.embedding = nn.Embedding(len(self.char_to_idx), self.embedding_dim, padding_idx=self.pad_idx)

        return self

    def char_to_index(self, char):
        """将字符转换为索引"""
        return self.char_to_idx.get(char, self.unk_idx)

    def text_to_indices(self, text):
        """将文本转换为字符索引序列"""
        return [self.char_to_index(char) for char in text]

    def get_embedding(self, char):
        """获取单个字符的嵌入向量"""
        idx = self.char_to_index(char)
        with torch.no_grad():
            return self.embedding(torch.tensor([idx])).numpy()[0]

    def get_embeddings(self, text):
        """获取文本的字符嵌入序列"""
        indices = self.text_to_indices(text)
        indices_tensor = torch.tensor(indices)

        with torch.no_grad():
            return self.embedding(indices_tensor).numpy()

    def save(self, path_prefix):
        """
        保存字符嵌入词典

        参数:
            path_prefix: 文件路径前缀，将保存为两个文件：
                         {path_prefix}_vocab.json - 词典映射
                         {path_prefix}_embedding.pt - 嵌入权重
        """
        # 保存字符到索引的映射
        vocab_path = f"{path_prefix}_vocab.json"
        with open(vocab_path, 'w', encoding='utf-8') as f:
            json.dump({
                'char_to_idx': self.char_to_idx,
                'idx_to_char': {str(k): v for k, v in self.idx_to_char.items()},
                'next_idx': self.next_idx,
                'pad_idx': self.pad_idx,
                'unk_idx': self.unk_idx,
                'embedding_dim': self.embedding_dim
            }, f, ensure_ascii=False, indent=2)

        # 保存嵌入权重
        embedding_path = f"{path_prefix}_embedding.pt"
        if self.embedding is not None:
            torch.save(self.embedding.state_dict(), embedding_path)

        return vocab_path, embedding_path

    @classmethod
    def load(cls, path_prefix):
        """
        从文件加载字符嵌入词典

        参数:
            path_prefix: 保存时使用的文件路径前缀
        """
        vocab_path = f"{path_prefix}_vocab.json"
        embedding_path = f"{path_prefix}_embedding.pt"

        # 加载词典映射
        with open(vocab_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # 创建实例
        embedding_dim = data['embedding_dim']
        char_dict = cls(embedding_dim=embedding_dim)

        # 恢复词典状态
        char_dict.char_to_idx = data['char_to_idx']
        char_dict.idx_to_char = {int(k): v for k, v in data['idx_to_char'].items()}
        char_dict.next_idx = data['next_idx']
        char_dict.pad_idx = data['pad_idx']
        char_dict.unk_idx = data['unk_idx']

        # 创建嵌入层
        char_dict.embedding = nn.Embedding(len(char_dict.char_to_idx), embedding_dim, padding_idx=char_dict.pad_idx)

        # 加载嵌入权重
        if os.path.exists(embedding_path):
            char_dict.embedding.load_state_dict(torch.load(embedding_path))

        return char_dict


# 使用示例
def main():
    # 创建字符嵌入词典
    char_dict = CharacterEmbeddingDictionary(embedding_dim=32, seed=42)
    char_dict.build_vocabulary()

    # 保存词典
    save_prefix = "char_embeddings"
    vocab_path, embedding_path = char_dict.save(save_prefix)
    print(f"词典已保存到 {vocab_path} 和 {embedding_path}")

    # 加载词典
    loaded_dict = CharacterEmbeddingDictionary.load(save_prefix)
    # loaded_dict = char_dict
    print(f"加载成功，词典大小: {len(loaded_dict.char_to_idx)}")

    # 测试字符嵌入
    test_chars = "Hello123!@#"
    print(f"测试字符: '{test_chars}'")

    # 获取单个字符的嵌入
    print("\n单个字符嵌入:")
    for char in test_chars[:3]:  # 只显示前3个字符
        embedding = loaded_dict.get_embedding(char)
        print(f"字符 '{char}' 的嵌入向量 (前5个元素): {embedding[:5]}...")

    # 获取文本的嵌入序列
    embeddings = loaded_dict.get_embeddings(test_chars)
    print(f"\n文本嵌入形状: {embeddings.shape}")

    # 验证嵌入一致性
    embeddings2 = loaded_dict.get_embeddings(test_chars)
    print(f"嵌入一致性检查: {np.array_equal(embeddings, embeddings2)}")

    # 测试未知字符
    if "€" not in loaded_dict.char_to_idx:
        print(f"\n字符 '€' 不在词典中")
        euro_idx = loaded_dict.char_to_index("€")
        print(f"映射到索引: {euro_idx} (对应字符: {loaded_dict.idx_to_char[euro_idx]})")


if __name__ == "__main__":
    main()
