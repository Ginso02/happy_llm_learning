# 第一章NLP基础概念 - 纯Python演示 🚀

"""
这个文件不依赖外部库，只用Python标准库来演示NLP基础概念
适合初学者理解概念
"""

from collections import Counter, defaultdict
import re
import math

class NLPBasicsDemo:
    """NLP基础概念演示类（纯Python实现）"""
    
    def __init__(self):
        print("🎉 欢迎来到NLP基础概念的代码世界！")
        print("让我们用纯Python代码来理解那些抽象的概念吧～")
        
    def demo_simple_tokenization(self):
        """演示简单的中文"分词"（按字符分割）"""
        print("\n" + "="*50)
        print("🔤 简单文本分割演示")
        print("="*50)
        
        text = "今天天气真好"
        print(f"原文：{text}")
        
        # 按字符分割
        chars = list(text)
        print(f"按字分割：{' | '.join(chars)}")
        
        # 英文按空格分割
        english_text = "The weather is very nice today"
        english_words = english_text.split()
        print(f"英文原文：{english_text}")
        print(f"英文分词：{' | '.join(english_words)}")
        
    def demo_subword_concept(self):
        """演示子词切分概念"""
        print("\n" + "="*50)
        print("✂️ 子词切分概念演示")
        print("="*50)
        
        # 英文子词切分示例
        examples = [
            ("unhappiness", ["un", "happy", "ness"], ["否定前缀", "快乐", "名词后缀"]),
            ("preprocessing", ["pre", "process", "ing"], ["前缀", "处理", "动名词后缀"]),
            ("wonderful", ["wonder", "ful"], ["奇迹", "形容词后缀"])
        ]
        
        for word, subwords, meanings in examples:
            print(f"原词：{word}")
            print("子词分解：")
            for sw, meaning in zip(subwords, meanings):
                print(f"  {sw} -> {meaning}")
            print(f"完整含义：{' + '.join(meanings)}")
            print("-" * 30)
            
    def demo_bag_of_words(self):
        """演示词袋模型"""
        print("\n" + "="*50)
        print("👜 词袋模型演示")
        print("="*50)
        
        documents = [
            "我爱自然语言处理",
            "自然语言处理很有趣",
            "机器学习和自然语言处理相关"
        ]
        
        print("文档集合：")
        for i, doc in enumerate(documents):
            print(f"文档{i+1}：{doc}")
            
        # 构建词汇表
        all_chars = set()
        for doc in documents:
            all_chars.update(list(doc))
        vocab = sorted(list(all_chars))
        print(f"\n词汇表（按字符）：{vocab}")
        
        # 构建词袋向量
        print("\n词袋向量表示：")
        for i, doc in enumerate(documents):
            vector = []
            char_count = Counter(doc)
            for char in vocab:
                vector.append(char_count.get(char, 0))
            print(f"文档{i+1}: {vector[:10]}...")  # 只显示前10个元素
            
    def demo_text_classification(self):
        """演示文本分类概念"""
        print("\n" + "="*50)
        print("📂 文本分类演示")
        print("="*50)
        
        # 简单的分类规则（基于关键词）
        news_examples = [
            ("篮球比赛精彩激烈", "体育", ["篮球", "比赛", "激烈"]),
            ("新手机发布会举行", "科技", ["手机", "发布会", "科技"]),
            ("股市今日大涨", "财经", ["股市", "大涨", "金融"]),
            ("电影票房创新高", "娱乐", ["电影", "票房", "娱乐"])
        ]
        
        # 定义分类关键词
        category_keywords = {
            "体育": ["篮球", "足球", "比赛", "运动", "激烈"],
            "科技": ["手机", "电脑", "科技", "发布会", "创新"],
            "财经": ["股市", "金融", "经济", "大涨", "投资"],
            "娱乐": ["电影", "明星", "票房", "娱乐", "演出"]
        }
        
        print("分类规则：根据关键词匹配")
        print("文本分类结果：")
        
        for text, true_category, keywords in news_examples:
            print(f"\n📰 文本：{text}")
            print(f"🏷️ 真实类别：{true_category}")
            
            # 简单的分类算法：计算与各类别关键词的匹配度
            scores = {}
            for category, cat_keywords in category_keywords.items():
                score = sum(1 for keyword in cat_keywords if keyword in text)
                scores[category] = score
                
            predicted = max(scores, key=scores.get)
            print(f"📊 各类别得分：{scores}")
            print(f"🎯 预测类别：{predicted}")
            print(f"✅ 预测{'正确' if predicted == true_category else '错误'}")
            
    def demo_ner_concept(self):
        """演示命名实体识别概念"""
        print("\n" + "="*50)
        print("🎯 命名实体识别概念演示")
        print("="*50)
        
        text = "小明在北京大学学习人工智能"
        print(f"文本：{text}")
        
        # 预定义的实体词典（实际NER会用机器学习）
        entity_dict = {
            "小明": "人名",
            "北京大学": "机构名",
            "人工智能": "专业名"
        }
        
        print("实体识别结果：")
        entities_found = []
        for entity, entity_type in entity_dict.items():
            if entity in text:
                entities_found.append((entity, entity_type))
                print(f"  📍 {entity} -> {entity_type}")
                
        # 简单的实体标注
        marked_text = text
        for entity, entity_type in entities_found:
            marked_text = marked_text.replace(entity, f"[{entity}({entity_type})]")
        print(f"标注后文本：{marked_text}")
        
    def demo_ngram_language_model(self):
        """演示N-gram语言模型"""
        print("\n" + "="*50)
        print("📊 N-gram语言模型演示")
        print("="*50)
        
        # 训练语料
        sentences = [
            "今天天气很好",
            "今天心情很好",
            "天气很好出门",
            "心情很好工作"
        ]
        
        print("训练语料：")
        for sentence in sentences:
            print(f"  - {sentence}")
            
        # 构建bigram统计
        bigram_counts = defaultdict(int)
        unigram_counts = defaultdict(int)
        
        for sentence in sentences:
            chars = ["<START>"] + list(sentence) + ["<END>"]
            for i in range(len(chars)-1):
                unigram_counts[chars[i]] += 1
                bigram_counts[(chars[i], chars[i+1])] += 1
            # 统计最后一个字符
            unigram_counts[chars[-1]] += 1
            
        print(f"\n单字符统计（前5个）：")
        for char, count in list(unigram_counts.items())[:5]:
            print(f"  '{char}': {count}次")
            
        print(f"\nBigram统计（前8个）：")
        for (char1, char2), count in list(bigram_counts.items())[:8]:
            print(f"  ('{char1}', '{char2}'): {count}次")
            
        # 计算条件概率
        print(f"\n条件概率示例：")
        test_char = "今"
        print(f"给定'{test_char}'，下一个字符的概率：")
        
        candidates = []
        for (c1, c2), count in bigram_counts.items():
            if c1 == test_char:
                prob = count / unigram_counts[c1]
                candidates.append((c2, prob, count))
                
        candidates.sort(key=lambda x: x[1], reverse=True)
        for char, prob, count in candidates:
            print(f"  P('{char}'|'{test_char}') = {count}/{unigram_counts[test_char]} = {prob:.3f}")
            
    def demo_text_similarity(self):
        """演示文本相似度计算"""
        print("\n" + "="*50)
        print("📏 文本相似度计算演示")
        print("="*50)
        
        texts = [
            "我喜欢看电影",
            "我爱看电影",
            "他喜欢打篮球",
            "今天天气很好"
        ]
        
        print("文本集合：")
        for i, text in enumerate(texts):
            print(f"文本{i+1}：{text}")
            
        # 计算Jaccard相似度（基于字符集合）
        def jaccard_similarity(text1, text2):
            set1 = set(text1)
            set2 = set(text2)
            intersection = len(set1.intersection(set2))
            union = len(set1.union(set2))
            return intersection / union if union > 0 else 0
        
        print("\nJaccard相似度矩阵：")
        print("     ", end="")
        for i in range(len(texts)):
            print(f"文本{i+1}  ", end="")
        print()
        
        for i, text1 in enumerate(texts):
            print(f"文本{i+1}", end=" ")
            for j, text2 in enumerate(texts):
                sim = jaccard_similarity(text1, text2)
                print(f"{sim:.3f}  ", end="")
            print()
            
        print("\n💡 相似度解释：")
        print("- 1.000：完全相同")
        print("- 0.000：完全不同")
        print("- 文本1和文本2相似度较高（都有'我'、'看'、'电影'）")
        
    def demo_word_frequency_analysis(self):
        """演示词频分析"""
        print("\n" + "="*50)
        print("📈 词频分析演示")
        print("="*50)
        
        text = "自然语言处理是人工智能的重要分支，自然语言处理技术在现代人工智能系统中发挥重要作用"
        print(f"分析文本：{text}")
        
        # 字符频率统计
        char_freq = Counter(text)
        # 排除标点符号
        char_freq = {k: v for k, v in char_freq.items() if k.isalnum()}
        
        print(f"\n字符频率统计（按频率降序）：")
        for char, freq in char_freq.most_common(10):
            print(f"  '{char}': {freq}次")
            
        # 简单的TF计算（Term Frequency）
        total_chars = sum(char_freq.values())
        print(f"\n字符TF值（频率/总字符数）：")
        for char, freq in list(char_freq.most_common(5)):
            tf = freq / total_chars
            print(f"  '{char}': {tf:.4f}")
            
    def run_all_demos(self):
        """运行所有演示"""
        print("🌟 开始运行NLP基础概念代码演示（纯Python版本）")
        
        self.demo_simple_tokenization()
        self.demo_subword_concept()
        self.demo_bag_of_words()
        self.demo_text_classification()
        self.demo_ner_concept()
        self.demo_ngram_language_model()
        self.demo_text_similarity()
        self.demo_word_frequency_analysis()
        
        print("\n" + "="*50)
        print("🎉 所有演示完成！")
        print("通过这些代码，你应该对NLP基础概念有了更直观的理解")
        print("接下来可以学习第二章：Transformer架构！")
        print("="*50)

# 运行演示
if __name__ == "__main__":
    demo = NLPBasicsDemo()
    demo.run_all_demos()