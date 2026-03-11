基于你上传的三个文件内容，我为你编写了一份专业、完整的 README.md 文档：

---

# 🤖 Transformer - Attention Is All You Need 论文复现



---

## 📋 目录

- [项目简介](#-项目简介)
- [核心特性](#-核心特性)
- [模型架构](#-模型架构)
- [环境要求](#-环境要求)
- [快速开始](#-快速开始)
- [文件结构](#-文件结构)
- [测试结果](#-测试结果)
- [使用示例](#-使用示例)
- [参考文献](#-参考文献)

---

## 📖 项目简介

本项目使用 **PyTorch** 完整复现了 Google 2017 年发表的经典论文 **《Attention Is All You Need》** 中提出的 **Transformer** 模型。

Transformer 彻底改变了自然语言处理领域，是现代大语言模型（如 GPT、BERT、LLaMA 等）的基础架构。本项目从零开始实现了完整的 Transformer 架构，包括：

- ✅ 多头自注意力机制 (Multi-Head Attention)
- ✅ 编码器 - 解码器架构 (Encoder-Decoder)
- ✅ 位置编码 (Positional Embedding)
- ✅ 掩码机制 (Padding & Look-ahead Mask)
- ✅ Pre-LN 架构 (更稳定的训练)

---

## ✨ 核心特性

| 特性 | 说明 | 状态 |
|------|------|------|
| **Pre-LN 架构** | 先归一化后注意力，支持深层网络训练 | ✅ |
| **多头注意力** | 支持自定义头数和维度 | ✅ |
| **掩码机制** | Padding Mask + Look-ahead Mask | ✅ |
| **残差连接** | 所有子层均有残差连接 | ✅ |
| **位置编码** | 可学习的位置嵌入 | ✅ |
| **完整测试** | 8 项自动化测试覆盖全部功能 | ✅ |
| **GPU 加速** | 支持 CUDA 加速计算 | ✅ |

---

## 🏗️ 模型架构

```
┌─────────────────────────────────────────────────────────────────┐
│                        Transformer                               │
├─────────────────────────────────────────────────────────────────┤
│  ┌─────────────┐                           ┌─────────────┐      │
│  │  Encoder    │                           │   Decoder   │      │
│  │  (N×6)      │                           │   (N×6)     │      │
│  │             │                           │             │      │
│  │  ┌───────┐  │      ┌─────────────┐      │  ┌───────┐  │      │
│  │  │ MHA   │  │      │             │      │  │ MHA   │  │      │
│  │  │ +FFN  │  │─────▶│  Enc Output │─────▶│  │ +CA   │  │      │
│  │  └───────┘  │      │             │      │  │ +FFN  │  │      │
│  │             │      └─────────────┘      │  └───────┘  │      │
│  └─────────────┘                           └─────────────┘      │
│         ▲                                        │              │
│         │                                        ▼              │
│    [Input Seq]                              [Output Seq]         │
└─────────────────────────────────────────────────────────────────┘

MHA = Multi-Head Attention
CA  = Cross-Attention
FFN = Feed-Forward Network
```

### 组件说明

| 组件 | 功能 | 输入形状 | 输出形状 |
|------|------|----------|----------|
| `MultiHeadAttention` | 多头自注意力 | `(N, seq, d_model)` | `(N, seq, d_model)` |
| `TransformerBlock` | Encoder 层 | `(N, seq, d_model)` | `(N, seq, d_model)` |
| `DecoderBlock` | Decoder 层 | `(N, seq, d_model)` | `(N, seq, d_model)` |
| `Encoder` | 编码器 | `(N, src_len)` | `(N, src_len, d_model)` |
| `Decoder` | 解码器 | `(N, trg_len)` | `(N, trg_len, vocab_size)` |
| `Transformer` | 完整模型 | `(N, src_len), (N, trg_len)` | `(N, trg_len, vocab_size)` |

---

## 🛠️ 环境要求

### 必需依赖

```yaml
python: >= 3.8
pytorch: >= 1.8.0 (推荐 2.10.0+)
cuda: 可选 (推荐 11.8+)
```

### 安装命令

```bash
# 创建conda环境 (可选)
conda create -n yt-transformer python=3.10
conda activate yt-transformer

# 安装PyTorch (根据CUDA版本选择)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 验证安装
python -c "import torch; print(f'PyTorch {torch.__version__}')"
```

---

## 🚀 快速开始

### 1. 运行测试套件

```bash
python test.py
```

**预期输出：**
```
🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀
开始运行 Transformer 测试套件
🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀

============================================================
测试 1: 基本前向传播
============================================================
✅ 输出形状正确：torch.Size([2, 8, 100])
✅ 测试 1 通过!

... (8个测试全部通过)

============================================================
测试总结：8 通过，0 失败
============================================================

✅✅✅✅✅✅✅✅✅✅✅✅✅✅✅✅✅✅✅✅✅✅✅✅✅✅✅✅✅✅
所有测试通过！Transformer 实现正确！
✅✅✅✅✅✅✅✅✅✅✅✅✅✅✅✅✅✅✅✅✅✅✅✅✅✅✅✅✅✅
```

### 2. 使用模型

```python
import torch
from main import Transformer

# 初始化模型
model = Transformer(
    src_vocab_size=10000,      # 源语言词表大小
    trg_vocab_size=10000,      # 目标语言词表大小
    src_pad_idx=0,             # 源语言padding索引
    trg_pad_idx=0,             # 目标语言padding索引
    embed_size=256,            # 嵌入维度
    num_layers=6,              # 编码器/解码器层数
    forward_expansion=4,       # FFN扩展倍数
    heads=8,                   # 注意力头数
    dropout=0.1,               # Dropout概率
    device="cuda",             # 运行设备
    max_length=100             # 最大序列长度
)

# 准备输入数据
src = torch.randint(1, 1000, (2, 20))   # (batch_size, src_len)
trg = torch.randint(1, 1000, (2, 15))   # (batch_size, trg_len)

# 前向传播
output = model(src, trg)
print(f"输出形状：{output.shape}")  # (2, 15, 10000)
```

### 3. 保存和加载模型

```python
# 保存模型
torch.save(model.state_dict(), "transformer.pth")

# 加载模型
model.load_state_dict(torch.load("transformer.pth", weights_only=True))
```

---

## 📁 文件结构

```
Attention Is All You Need/
├── main.py                 # 核心模型实现
│   ├── MultiHeadAttention  # 多头注意力
│   ├── TransformerBlock    # Encoder 层
│   ├── DecoderBlock        # Decoder 层
│   ├── Encoder             # 编码器
│   ├── Decoder             # 解码器
│   └── Transformer         # 完整模型
│
├── test.py                 # 测试套件 (8项测试)
│   ├── test_transformer_basic           # 基本前向传播
│   ├── test_transformer_with_padding    # Padding Mask
│   ├── test_transformer_gradient_flow   # 梯度流动
│   ├── test_transformer_different_lengths # 不同长度
│   ├── test_transformer_parameter_count # 参数量统计
│   ├── test_transformer_mask_values     # Mask 值验证
│   ├── test_transformer_inference_mode  # 推理模式
│   └── test_transformer_save_load       # 保存加载
│
├── README.md               # 项目文档
└── requirements.txt        # 依赖列表 (可选)
```

---

## 📊 测试结果

### 测试覆盖率

| 测试项 | 验证内容 | 状态 |
|--------|----------|------|
| 基本前向传播 | 输出形状正确性 | ✅ |
| Padding Mask | 掩码屏蔽正确性 | ✅ |
| 梯度流动 | 反向传播正常 | ✅ |
| 不同序列长度 | 4种长度组合 | ✅ |
| 参数量统计 | 18.7M 参数验证 | ✅ |
| Mask 值验证 | 可视化验证 | ✅ |
| 推理模式 | eval + no_grad | ✅ |
| 保存加载 | 权重一致性 | ✅ |

### 模型参数量

```
配置：embed_size=256, num_layers=6, heads=8, forward_expansion=4
总参数量：18,786,576
可训练参数：18,786,576
```

---

## 💡 使用示例

### 训练循环模板

```python
import torch
import torch.nn as nn
from main import Transformer

# 初始化
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = Transformer(...).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
criterion = nn.CrossEntropyLoss(ignore_index=0)

# 训练循环
for epoch in range(num_epochs):
    model.train()
    for src, trg in dataloader:
        src, trg = src.to(device), trg.to(device)
        
        optimizer.zero_grad()
        
        # 解码器输入去掉最后一个token
        trg_input = trg[:, :-1]
        # 目标去掉第一个token
        trg_output = trg[:, 1:]
        
        output = model(src, trg_input)
        
        # 计算损失
        loss = criterion(
            output.reshape(-1, output.shape[-1]),
            trg_output.reshape(-1)
        )
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
    
    print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")
```

### 推理示例

```python
model.eval()
with torch.no_grad():
    src = torch.tensor([[1, 5, 6, 4, 3, 0, 0]]).to(device)
    trg = torch.tensor([[1, 0, 0, 0, 0]]).to(device)  # 从<sos>开始
    output = model(src, trg)
    next_token = output.argmax(dim=2)[:, -1]
```

---

## 🔧 配置参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `src_vocab_size` | 10000 | 源语言词表大小 |
| `trg_vocab_size` | 10000 | 目标语言词表大小 |
| `embed_size` | 256 | 词嵌入维度 (d_model) |
| `num_layers` | 6 | Encoder/Decoder 层数 (N) |
| `heads` | 8 | 注意力头数 |
| `forward_expansion` | 4 | FFN 扩展倍数 |
| `dropout` | 0.1 | Dropout 概率 |
| `max_length` | 100 | 最大序列长度 |

---

## 📚 参考文献

1. **原始论文**: Vaswani, A., et al. (2017). ["Attention Is All You Need"](https://arxiv.org/abs/1706.03762). NeurIPS 2017.

2. **Pre-LN 架构**: Xiong, R., et al. (2020). ["On Layer Normalization in the Transformer Architecture"](https://arxiv.org/abs/2002.04745). ICML 2020.

3. **PyTorch 官方教程**: [Transformer Module](https://pytorch.org/tutorials/beginner/transformer_tutorial.html)

---

## 📝 许可证

本项目采用 **MIT License** 开源协议。

---

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

---