# Chinese MiniGPT

> 基于 PyTorch 从零实现的中文 GPT 风格文本生成系统

一个面向中文文本生成的 MiniGPT 项目，实现了从语料处理、SentencePiece BPE 分词、Transformer Decoder 建模、自回归训练、验证集评估、Early Stopping、模型保存恢复到可控文本生成的完整 NLP 工程流程。

---

# 项目背景

为了深入理解 GPT 类大语言模型的核心原理，而非仅调用现成框架，本项目使用 PyTorch 从零实现一个轻量级中文文本生成模型。

项目目标：

* 理解 Transformer Decoder 架构
* 理解自回归语言模型训练过程
* 掌握中文 Tokenizer 构建
* 掌握文本生成采样策略
* 掌握模型训练与调参方法
* 构建完整训练 → 推理工程闭环

---

# 技术栈

* Python
* PyTorch
* SentencePiece
* CUDA（可选GPU训练）

---

# 项目结构

```
MiniGPT/
│
├── data/
│   ├── 百年孤独.txt
│   ├── novel.txt
│   └── ...
│
├── main.py
├── generate.py
│
├── model.pt
│
└── README.md
```

---

# 核心功能

## 1. 自动语料加载

自动扫描：

```
data/*.txt
```

并合并为训练语料：

```
text_files = data_dir.glob("*.txt")
```

支持后续扩展多本小说、剧本或文本数据集。

---

## 2. 中文 BPE Tokenizer

采用 SentencePiece 构建中文子词词表：

```
vocab_size = 5000
model_type = "bpe"
```

训练流程：

```
原始文本
    ↓
SentencePiece
    ↓
BPE子词
    ↓
Token ID
```

相比字符级建模：

* Token数量更少
* 上下文利用率更高
* 中文语义保留更完整

---

## 3. GPT Decoder实现

模型采用 Decoder Only Transformer。

结构如下：

```
Input Tokens
      ↓
Token Embedding
      ↓
Position Embedding
      ↓
Transformer Block × 6
      ↓
LayerNorm
      ↓
Linear Head
      ↓
Next Token Prediction
```

---

## 4. Multi-Head Self Attention

实现：

* Query
* Key
* Value
* Causal Mask

保证模型只能看到历史Token。

```
wei = wei.masked_fill(
    self.tril[:T, :T] == 0,
    float('-inf')
)
```

---

## 5. Feed Forward Network

采用标准Transformer结构：

```
Linear
↓
ReLU
↓
Linear
```

维度扩展：

```
192
↓
768
↓
192
```

---

## 6. 自回归语言模型训练

训练目标：

```
预测下一个Token
```

示例：

```
输入：
多年以后，奥雷里亚诺

标签：
以后，奥雷里亚诺回想起
```

损失函数：

```
CrossEntropyLoss
```

优化器：

```
Adam
```

---

# 模型训练优化

## Validation Loss监控

数据集划分：

```
Train 90%
Validation 10%
```

实现：

```
estimate_loss()
```

持续监控：

* Train Loss
* Validation Loss

---

## Early Stopping

训练过程中发现：

```
Train Loss持续下降

Validation Loss开始上升
```

出现典型过拟合。

解决方案：

```
early_stopping_patience = 4
```

当验证集连续不提升时：

```
自动停止训练
```

避免继续过拟合。

---

## Best Checkpoint Recovery

记录：

```
best_valid_loss
```

自动保存：

```
best_state
```

训练结束恢复：

```
m.load_state_dict(best_state)
```

保证最终模型性能最优。

---

# 文本生成优化

训练完成后保存：

```
model.pt
```

推理阶段使用：

```
python generate.py
```

无需重新训练。

---

## Temperature Sampling

控制随机性：

```
temperature = 0.45
```

效果：

* 越低越稳定
* 越高越发散

---

## Top-K Sampling

```
top_k = 10
```

仅保留概率最高的候选词。

降低无意义生成。

---

## Repetition Penalty

实现重复惩罚：

```
repetition_penalty = 1.2
```

作用范围：

```
repeat_last_n = 64
```

解决：

* 无限复读
* 句子循环
* 重复词堆积

问题。

---

## Prompt Engineering

支持结构化Prompt控制：

```
人物：奥雷里亚诺、乌尔苏拉

地点：马孔多

事件：一封迟到的信改变了家族命运

正文：
多年以后，奥雷里亚诺回想起那个下午……
```

通过Prompt约束：

* 人物
* 场景
* 事件
* 风格

提高生成一致性。

---

# 项目迭代过程

项目并非一次完成，而是通过多轮实验不断优化。

---

## 第一阶段：字符级Tokenizer

最初采用：

```
今 天 天 气 很 好
```

问题：

* Token序列过长
* 上下文利用率低
* 重复生成严重

---

## 第二阶段：Jieba词级Tokenizer

尝试：

```
jieba.lcut()
```

问题：

* 词表规模过大（6000+）
* 数据稀疏
* 泛化能力下降

出现明显过拟合。

---

## 第三阶段：SentencePiece BPE

最终采用：

```
SentencePiece BPE
```

效果：

* Token数量降低
* 训练更稳定
* 文本连贯性提升

---

## 第四阶段：上下文窗口优化

最初：

```
block_size = 64
```

问题：

* 人物跳转
* 情节断裂
* 上下文遗忘

优化：

```
block_size = 256
```

效果：

* 长距离依赖增强
* 场景一致性提高

---

## 第五阶段：模型容量优化

从：

```
n_embed = 64
n_layer = 2
```

升级至：

```
n_embed = 192
n_layer = 6
n_head = 6
```

效果：

* Loss下降更稳定
* 长句生成能力增强
* 文本丰富度提升

---

## 第六阶段：采样策略优化

Greedy Search：

```
她看着他。
她看着他。
她看着他。
```

优化：

```
Temperature
Top-K
Repetition Penalty
```

显著减少重复问题。

---

# 项目亮点

### 从零实现GPT核心架构

基于PyTorch实现Decoder-Only Transformer，覆盖Embedding、Self-Attention、FeedForward、LayerNorm、Residual等核心模块。

### 完整NLP训练闭环

实现：

* Tokenizer训练
* 数据集构建
* 模型训练
* Validation评估
* Early Stopping
* Checkpoint保存恢复
* 推理生成

完整流程。

### 系统化调参与优化

围绕：

* 过拟合
* 文本重复
* 人物跳转
* 上下文遗忘

等问题进行定位分析与优化。

### 工程化设计

实现：

* 自动语料读取
* 自动Tokenizer训练
* 自动保存模型
* 训练推理解耦

具备基础LLM工程开发能力。

---

# 项目收获

通过本项目深入理解：

* Transformer原理
* GPT训练机制
* 中文BPE分词
* 自回归语言模型
* Loss监控与Early Stopping
* Text Generation Sampling
* Prompt Engineering
* PyTorch模型开发

---

# 总结

基于 PyTorch 从零实现并持续优化中文 MiniGPT 文本生成系统，完整覆盖数据处理、SentencePiece BPE 分词、Transformer Decoder 建模、自回归训练、过拟合控制、模型保存恢复以及可控文本生成等核心 NLP 与大模型工程能力。
