# NLP基础代码练习

"""
本文件包含NLP基础概念的代码实现和练习
主要内容：
1. 文本预处理
2. 不同的文本表示方法
3. 基础的NLP任务实现
"""

import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
import re

class TextProcessor:
    """文本预处理类"""
    
    def __init__(self):
        self.vocab = {}
        self.word_to_idx = {}
        self.idx_to_word = {}
        
    def tokenize(self, text):
        """简单的分词实现"""
        # 转小写，去除标点符号，分割单词
        text = text.lower()
        text = re.sub(r'[^\w\s]', '', text)
        tokens = text.split()
        return tokens
    
    def build_vocab(self, texts, min_freq=1):
        """构建词汇表"""
        word_counts = Counter()
        
        for text in texts:
            tokens = self.tokenize(text)
            word_counts.update(tokens)
        
        # 过滤低频词
        self.vocab = {word: count for word, count in word_counts.items() 
                     if count >= min_freq}
        
        # 添加特殊标记
        special_tokens = ['<PAD>', '<UNK>', '<SOS>', '<EOS>']
        for token in special_tokens:
            self.vocab[token] = 0
        
        # 构建索引映射
        self.word_to_idx = {word: idx for idx, word in enumerate(self.vocab.keys())}
        self.idx_to_word = {idx: word for word, idx in self.word_to_idx.items()}
        
        print(f"词汇表大小: {len(self.vocab)}")
        return self.vocab

class TextRepresentation:
    """文本表示方法实现"""
    
    def __init__(self, processor):
        self.processor = processor
    
    def one_hot_encoding(self, text):
        """One-hot编码实现"""
        tokens = self.processor.tokenize(text)
        vocab_size = len(self.processor.vocab)
        
        one_hot_matrix = []
        for token in tokens:
            vector = np.zeros(vocab_size)
            if token in self.processor.word_to_idx:
                idx = self.processor.word_to_idx[token]
                vector[idx] = 1
            else:
                # 未知词用<UNK>表示
                unk_idx = self.processor.word_to_idx['<UNK>']
                vector[unk_idx] = 1
            one_hot_matrix.append(vector)
        
        return np.array(one_hot_matrix)
    
    def bag_of_words(self, text):
        """词袋模型实现"""
        tokens = self.processor.tokenize(text)
        vocab_size = len(self.processor.vocab)
        
        bow_vector = np.zeros(vocab_size)
        for token in tokens:
            if token in self.processor.word_to_idx:
                idx = self.processor.word_to_idx[token]
                bow_vector[idx] += 1
            else:
                unk_idx = self.processor.word_to_idx['<UNK>']
                bow_vector[unk_idx] += 1
        
        return bow_vector
    
    def tf_idf(self, texts):
        """TF-IDF实现"""
        # 计算TF (Term Frequency)
        tf_matrix = []
        for text in texts:
            bow = self.bag_of_words(text)
            tf = bow / np.sum(bow) if np.sum(bow) > 0 else bow
            tf_matrix.append(tf)
        tf_matrix = np.array(tf_matrix)
        
        # 计算IDF (Inverse Document Frequency)
        doc_count = len(texts)
        vocab_size = len(self.processor.vocab)
        idf_vector = np.zeros(vocab_size)
        
        for i in range(vocab_size):
            docs_with_term = np.sum(tf_matrix[:, i] > 0)
            if docs_with_term > 0:
                idf_vector[i] = np.log(doc_count / docs_with_term)
        
        # 计算TF-IDF
        tfidf_matrix = tf_matrix * idf_vector
        return tfidf_matrix

# 简单的Word2Vec实现 (Skip-gram模型的概念版)
class SimpleWord2Vec:
    """简化版Word2Vec实现"""
    
    def __init__(self, vocab_size, embedding_dim=100):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        
        # 初始化权重矩阵
        self.W1 = np.random.randn(vocab_size, embedding_dim) * 0.01  # 输入层到隐藏层
        self.W2 = np.random.randn(embedding_dim, vocab_size) * 0.01  # 隐藏层到输出层
    
    def softmax(self, x):
        """Softmax激活函数"""
        exp_x = np.exp(x - np.max(x))
        return exp_x / np.sum(exp_x)
    
    def forward(self, center_word_idx):
        """前向传播"""
        # 获取中心词的embedding
        h = self.W1[center_word_idx]
        
        # 计算输出概率
        u = np.dot(h, self.W2)
        y_pred = self.softmax(u)
        
        return h, y_pred
    
    def get_word_embedding(self, word_idx):
        """获取词向量"""
        return self.W1[word_idx]

# 示例使用代码
if __name__ == "__main__":
    # 示例文本数据
    sample_texts = [
        "The cat sat on the mat",
        "The dog ran in the park", 
        "I love natural language processing",
        "Machine learning is fascinating",
        "Deep learning transforms artificial intelligence"
    ]
    
    # 初始化文本处理器
    processor = TextProcessor()
    vocab = processor.build_vocab(sample_texts)
    
    # 文本表示示例
    text_repr = TextRepresentation(processor)
    
    # One-hot编码示例
    sample_text = "The cat sat"
    one_hot = text_repr.one_hot_encoding(sample_text)
    print(f"\nOne-hot编码维度: {one_hot.shape}")
    
    # 词袋模型示例
    bow = text_repr.bag_of_words(sample_text)
    print(f"词袋模型维度: {bow.shape}")
    
    # TF-IDF示例
    tfidf = text_repr.tf_idf(sample_texts)
    print(f"TF-IDF矩阵维度: {tfidf.shape}")
    
    # 简单Word2Vec示例
    vocab_size = len(processor.vocab)
    w2v = SimpleWord2Vec(vocab_size, embedding_dim=50)
    
    # 获取"cat"的词向量（如果存在）
    if "cat" in processor.word_to_idx:
        cat_idx = processor.word_to_idx["cat"]
        cat_embedding = w2v.get_word_embedding(cat_idx)
        print(f"\n'cat'的词向量维度: {cat_embedding.shape}")
    
    print("\n✅ NLP基础代码练习完成！")