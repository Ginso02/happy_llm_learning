# 第一章NLP基础概念 - 代码实践 🚀

"""
这个文件包含第一章学习内容的代码实践
通过运行代码来加深对NLP基础概念的理解
"""

import numpy as np
import matplotlib.pyplot as plt
from collections import Counter, defaultdict
import re
import jieba  # 中文分词库

# 设置中文字体（如果有matplotlib中文显示问题）
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class NLPBasicsDemo:
    """NLP基础概念演示类"""
    
    def __init__(self):
        print("🎉 欢迎来到NLP基础概念的代码世界！")
        print("让我们用代码来理解那些抽象的概念吧～")
        
    def demo_chinese_segmentation(self):
        """演示中文分词"""
        print("\n" + "="*50)
        print("🔤 中文分词演示")
        print("="*50)
        
        text = "雍和宫的荷花开得很好，今天天气真不错！"
        print(f"原文：{text}")
        
        # 使用jieba进行中文分词
        words = list(jieba.cut(text))
        print(f"分词结果：{' | '.join(words)}")
        
        # 演示错误分词的影响
        wrong_words = ["雍", "和", "宫的", "荷花", "开得", "很好"]
        print(f"❌ 错误分词：{' | '.join(wrong_words)}")
        print("可以看出，错误分词会破坏语义理解！")
        
    def demo_subword_tokenization(self):
        """演示子词切分概念"""
        print("\n" + "="*50)
        print("✂️ 子词切分演示")
        print("="*50)
        
        word = "unhappiness"
        print(f"原词：{word}")
        
        # 模拟BPE子词切分
        subwords = ["un", "happi", "ness"]
        meanings = ["否定前缀", "快乐词根", "名词后缀"]
        
        print("子词切分结果：")
        for sw, meaning in zip(subwords, meanings):
            print(f"  {sw} -> {meaning}")
            
        print(f"重构含义：{meanings[0]} + {meanings[1]} + {meanings[2]} = 不快乐的状态")
        print("💡 这样即使没见过完整单词，也能理解含义！")
        
    def demo_pos_tagging(self):
        """演示词性标注概念"""
        print("\n" + "="*50)
        print("🏷️ 词性标注演示")
        print("="*50)
        
        sentence = "她正在公园里弹吉他"
        words = ["她", "正在", "公园", "里", "弹", "吉他"]
        pos_tags = ["代词", "副词", "名词", "介词", "动词", "名词"]
        
        print(f"句子：{sentence}")
        print("词性标注结果：")
        for word, pos in zip(words, pos_tags):
            print(f"  {word} -> {pos}")
            
    def demo_text_classification(self):
        """演示文本分类"""
        print("\n" + "="*50)
        print("📂 文本分类演示")
        print("="*50)
        
        news_examples = [
            ("NBA季后赛即将开始，湖人队备战充分", "体育"),
            ("苹果公司发布新款MacBook Pro", "科技"),
            ("央行宣布降准0.5个百分点", "财经"),
            ("新电影《流浪地球3》票房破亿", "娱乐")
        ]
        
        print("文本分类示例：")
        for text, category in news_examples:
            print(f"📰 文本：{text}")
            print(f"🏷️ 类别：{category}")
            print("-" * 30)
            
    def demo_ner(self):
        """演示命名实体识别"""
        print("\n" + "="*50)
        print("🎯 命名实体识别演示")
        print("="*50)
        
        text = "李雷和韩梅梅计划在2024年4月7日去上海旅行"
        print(f"文本：{text}")
        
        entities = [
            ("李雷", "人名", "PER"),
            ("韩梅梅", "人名", "PER"),
            ("2024年4月7日", "时间", "TIME"),
            ("上海", "地名", "LOC")
        ]
        
        print("识别出的实体：")
        for entity, type_zh, type_en in entities:
            print(f"  📍 {entity} -> {type_zh}({type_en})")
            
    def demo_text_representation_evolution(self):
        """演示文本表示方法的演进"""
        print("\n" + "="*50)
        print("🔢 文本表示演进演示")
        print("="*50)
        
        # 构建小词汇表
        vocab = ["我", "爱", "自然", "语言", "处理"]
        vocab_size = len(vocab)
        word_to_idx = {word: idx for idx, word in enumerate(vocab)}
        
        print(f"词汇表：{vocab}")
        print(f"词汇表大小：{vocab_size}")
        
        # One-hot编码演示
        print("\n🔸 One-hot编码演示：")
        for word in vocab[:3]:  # 只演示前3个词
            one_hot = np.zeros(vocab_size)
            one_hot[word_to_idx[word]] = 1
            print(f"'{word}' -> {one_hot}")
            
        print("💡 问题：向量维度高，且稀疏（大部分都是0）")
        
        # 模拟Word2Vec密集向量
        print("\n🔸 Word2Vec风格的密集向量演示：")
        np.random.seed(42)  # 为了结果可重复
        dense_vectors = {}
        embedding_dim = 4  # 简化为4维
        
        for word in vocab:
            # 生成随机的密集向量（实际Word2Vec是训练得到的）
            dense_vectors[word] = np.random.randn(embedding_dim)
            
        for word in vocab[:3]:
            vector = dense_vectors[word]
            print(f"'{word}' -> [{vector[0]:.2f}, {vector[1]:.2f}, {vector[2]:.2f}, {vector[3]:.2f}]")
            
        print("💡 优势：维度低，信息密集，能表达语义关系！")
        
    def demo_similarity_calculation(self):
        """演示相似度计算"""
        print("\n" + "="*50)
        print("📏 语义相似度计算演示")
        print("="*50)
        
        # 模拟一些词向量（实际应该是训练得到的）
        np.random.seed(42)
        word_vectors = {
            "国王": np.array([0.1, 0.8, 0.2, 0.6]),
            "王后": np.array([0.2, 0.7, 0.3, 0.5]),  # 与国王相似
            "男人": np.array([0.3, 0.6, 0.1, 0.4]),
            "女人": np.array([0.4, 0.5, 0.4, 0.3]),
            "苹果": np.array([0.8, 0.1, 0.9, 0.2])   # 完全不同的概念
        }
        
        def cosine_similarity(v1, v2):
            """计算余弦相似度"""
            return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        
        # 计算一些词对的相似度
        word_pairs = [
            ("国王", "王后"),
            ("国王", "男人"),
            ("王后", "女人"),
            ("国王", "苹果")
        ]
        
        print("词语相似度计算：")
        for word1, word2 in word_pairs:
            sim = cosine_similarity(word_vectors[word1], word_vectors[word2])
            print(f"  {word1} vs {word2}: {sim:.3f}")
            
        print("\n💡 相似度越接近1越相似，越接近0越不相似")
        
    def demo_ngram_model(self):
        """演示N-gram语言模型"""
        print("\n" + "="*50)
        print("📊 N-gram语言模型演示")
        print("="*50)
        
        # 简单的训练文本
        texts = [
            "今天天气很好",
            "今天天气不错", 
            "天气很好适合出门",
            "天气不错可以出去玩"
        ]
        
        print("训练文本：")
        for text in texts:
            print(f"  - {text}")
            
        # 构建bigram统计
        bigram_counts = defaultdict(int)
        word_counts = defaultdict(int)
        
        for text in texts:
            words = ["<START>"] + list(text) + ["<END>"]
            for i in range(len(words)-1):
                bigram = (words[i], words[i+1])
                bigram_counts[bigram] += 1
                word_counts[words[i]] += 1
                
        print("\n🔸 Bigram统计示例：")
        for bigram, count in list(bigram_counts.items())[:5]:
            prob = count / word_counts[bigram[0]]
            print(f"  P({bigram[1]}|{bigram[0]}) = {count}/{word_counts[bigram[0]]} = {prob:.3f}")
            
        # 简单预测
        print("\n🔸 预测下一个字：")
        print("给定'今天'，下一个字可能是：")
        candidates = []
        for (w1, w2), count in bigram_counts.items():
            if w1 == "今":
                prob = count / word_counts[w1]
                candidates.append((w2, prob))
                
        candidates.sort(key=lambda x: x[1], reverse=True)
        for word, prob in candidates:
            print(f"  '{word}': {prob:.3f}")
            
    def run_all_demos(self):
        """运行所有演示"""
        print("🌟 开始运行NLP基础概念代码演示")
        
        self.demo_chinese_segmentation()
        self.demo_subword_tokenization()
        self.demo_pos_tagging()
        self.demo_text_classification()
        self.demo_ner()
        self.demo_text_representation_evolution()
        self.demo_similarity_calculation()
        self.demo_ngram_model()
        
        print("\n" + "="*50)
        print("🎉 所有演示完成！")
        print("通过这些代码，你应该对NLP基础概念有了更直观的理解")
        print("="*50)

# 运行演示
if __name__ == "__main__":
    demo = NLPBasicsDemo()
    demo.run_all_demos()