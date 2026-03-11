# 《attention is all you need》论文使用pytorch实现代码复现

import torch
import torch.nn as nn
import torch.nn.functional as F


print(f"PyTorch version: {torch.__version__}")
assert torch.__version__ >= "1.8.0", "PyTorch 1.8.0+ required"

# 多头注意力机制的实现
class MultiHeadAttention(nn.Module):
    def __init__(self, embed_size, heads):
        '''
        :param embed_size: 输入的维度
        :param heads: 头的数量
        '''
        
        # 继承父类的构造函数
        super(MultiHeadAttention, self).__init__()
        # 确保embed_size可以被heads整除
        assert embed_size % heads == 0, "embed_size must be divisible by heads"
        
        # 初始化参数,包括头的数量、模型的维度和每个头的维度
        self.heads = heads
        self.embed_size = embed_size
        self.heads_dim = embed_size // heads
        
        # 定义线性变换层，用于将输入的Q、K、V映射到每个头的维度
        self.queries = nn.Linear(embed_size, embed_size, bias=False)
        self.keys = nn.Linear(embed_size, embed_size, bias=False)
        self.values = nn.Linear(embed_size, embed_size, bias=False)
        
        # 定义输出线性变换层
        self.fc_out = nn.Linear(embed_size, embed_size)
    
    def forward(self, queries, keys, values, mask = None):
        '''
        :param queries: 查询向量 (batch_size, seq_len, embed_size)
        :param keys: 键向量 (batch_size, seq_len, embed_size)
        :param values: 值向量 (batch_size, seq_len, embed_size)
        :param mask: 掩码
        :return: 注意力输出
        '''
        
        # 获取输入的批次大小, 确保所有输入的批次大小一致
        batch_size = queries.shape[0]
        
        # 获取Q、K、V的序列长度
        values_len,keys_len,queries_len = values.shape[1],keys.shape[1],queries.shape[1]
        
        # 计算Q、K、V的线性变换
        values = self.values(values)
        keys = self.keys(keys)
        queries = self.queries(queries)
        
        # 将Q、K、V的形状调整为(batch_size, seq_len, heads, heads_dim)，以便进行多头注意力计算
        values = values.reshape(batch_size, values_len, self.heads, self.heads_dim)
        keys = keys.reshape(batch_size, keys_len, self.heads, self.heads_dim)
        queries = queries.reshape(batch_size, queries_len, self.heads, self.heads_dim)
        
        # 缩放点积注意力机制
        score = torch.einsum("nqhd,nkhd->nhqk", [queries, keys]) / (self.heads_dim ** 0.5)
        
        # 应用掩码
        if mask is not None:
            score = score.masked_fill(mask == 0, float("-inf"))
            
        # 进行softmax操作，得到注意力权重(keys_len维度上进行归一化)
        attention = torch.softmax(score, dim = 3)
        
        # 计算注意力输出，使用爱因斯坦求和约定进行矩阵乘法
        # out shape = (batch_size, queries_len, heads, heads_dim)
        # attention shape = (batch_size, heads, queries_len, keys_len)
        # values shape = (batch_size, values_len, heads, heads_dim)
        out = torch.einsum("nhql,nlhd->nqhd", [attention, values]).reshape(
            batch_size, queries_len, self.heads * self.heads_dim
        )
        # 映射到输出维度
        out = self.fc_out(out)
        return out

# Transformer块的实现
class TransformerBlock(nn.Module):
    def __init__(self, embed_size, heads, dropout, forward_expansion):
        '''
        :param embed_size: 输入的维度
        :param heads: 头的数量
        :param dropout: 丢弃概率
        :param forward_expansion: 前向扩展的维度
        '''
        
        # 继承父类的构造函数
        super(TransformerBlock, self).__init__()
        
        # 多头自注意力机制
        self.attention = MultiHeadAttention(embed_size, heads)
        
        # 定义归一化层
        # norm1 用于注意力机制后的归一化。
        # norm2 用于前馈神经网络后的归一化
        # 作用：稳定训练过程中的数值分布，加速收敛，防止梯度消失或爆炸。
        self.norm1 = nn.LayerNorm(embed_size)
        self.norm2 = nn.LayerNorm(embed_size)

        # 一个由 nn.Sequential 定义的前馈神经网络（FFN / Position-wise Feed-Forward Network）。
        # 结构：Linear -> ReLU -> Linear。
        # 维度变化：输入维度 embed_size -> 扩展维度 forward_expansion * embed_size -> 恢复维度 embed_size。
        # 目的：引入非线性变换，增加模型的表达能力。forward_expansion 通常是 4（如在原始 Transformer 论文中）。
        self.feed_forward = nn.Sequential(
            # 线性变换，扩展维度，比例通常设为 4
            nn.Linear(embed_size, forward_expansion * embed_size),
            # 非线性激活函数，增加模型的表达能力
            # 平滑性：不像 ReLU 那样硬截断，它是根据概率平滑地保留或抑制信号。
            # 保留负值信息：负值不会被直接归零，而是被加权缩小，保留了更多信息。
            # 性能：通常在 NLP 任务中比 ReLU 收敛更快，精度更高。
            # nn.ReLU(),
            nn.GELU(),
            nn.Linear(forward_expansion * embed_size, embed_size)
        )
        
        # 定义残差连接层，并应用 dropout 以防止过拟合，一般weights=0.1
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask):
        '''
        :param x: 输入张量，形状为 (batch_size, seq_len, d_model)。
        :param mask: 掩码
        :return: Transformer 块的输出
        
        原始 Transformer 论文使用的是 Post-LN，但在深层网络中（>12层），Post-LN 容易导致梯度消失或爆炸，训练非常不稳定，往往需要复杂的学习率 Warmup 策略。
        自 2020 年以来（GPT-2, BERT 后续变体, LLaMA 等），所有主流大模型都采用了 Pre-LN 架构。即：先归一化，再进入子层，最后加残差。
        Pre-LN 使得残差路径上的信号在反向传播时更接近恒等映射，极大地缓解了梯度问题，允许训练更深的模型。
        采用 Pre-LN 架构 (先 Norm 后 Attention/FFN)
        公式: x = x + Dropout(SubLayer(Norm(x)))
        '''
        
        # 原来的实现方式（Post-LN）：
        # attention=self.attention(values,keys,query,mask)
        # x=self.dropout(self.norm1(attention+query))
        # forward=self.feed_forward(x)
        # out=self.dropout(self.norm2(forward+x))
        
        # 多头注意力机制 (Pre-LN)
        # 先归一化
        normed_x= self.norm1(x)
        # 计算注意力 (输入是归一化后的值)
        attention = self.attention(normed_x, normed_x, normed_x, mask)
        # Dropout 并加上原始输入 (残差连接)
        x = x + self.dropout(attention)
        
        # 前馈神经网络 (Pre-LN)
        # 先归一化上一层的输出 x
        normed_x = self.norm2(x)
        # 通过 FFN
        feed_forward_out = self.feed_forward(normed_x)  
        out = x + self.dropout(feed_forward_out)
        return out

# 编码器的实现
# 位置编码:将位置编码添加到输入嵌入(将输入单词被转换为嵌入向量)。
# N=6个相同的层，包含两个子层:一个多头自注意力机制，和一个全连接的前馈网络(两个线性转换与一个ReLU激活)。它按位置应用于输入，这意味着相同的神经网络会应用于属于句子序列的每一个“标记”向量。
# 每个子层(注意和FC网络)周围都有一个残余连接，将该层的输出与其输入相加，然后进行归一化。
# 在每个残余连接之前，应用正则化:“对每个子层的输出应用dropout，然后将其添加到子层输入并正则化。
class Encoder(nn.Module):
    def __init__(
        self,
        src_vocab_size,
        embed_size,
        num_layers,
        heads,
        device,
        forward_expansion,
        dropout,
        max_length
    ):
        '''
        :param src_vocab_size: 源语言的词表大小
        :param embed_size: 嵌入维度
        :param num_layers: 编码器的层数
        :param heads: 多头注意力的头数
        :param device: 设备
        :param forward_expansion: 前向扩展的维度
        :param dropout: 丢弃概率
        :param max_length: 最大长度
        '''
        
        super(Encoder,self).__init__()
        self.embed_size=embed_size
        self.device=device
        
        # word_embedding: 将输入的 token ID (整数) 映射为稠密向量 (维度 embed_size)。
        # position_embedding: 由于 Transformer 没有循环结构（RNN）或卷积结构（CNN），它本身不具备感知顺序的能力。
        # 这里通过查找表的方式，给每个位置 0,1,...,L 分配一个可学习的向量，加到词嵌入上，从而注入位置信息。
        #
        # 词嵌入层
        self.word_embedding=nn.Embedding(src_vocab_size,embed_size)
        # 位置嵌入层
        self.position_embedding=nn.Embedding(max_length,embed_size)
        
        # 使用 nn.ModuleList 堆叠了 num_layers 个 TransformerBlock。
        self.layers=nn.ModuleList(
            [
                TransformerBlock(
                    embed_size,
                    heads,
                    dropout=dropout,
                    forward_expansion=forward_expansion
                ) for _ in range(num_layers)
            ]
        )
        
        # 添加一个 Dropout 层，防止过拟合。
        self.dropout=nn.Dropout(dropout)
        
    def forward(self,x,mask):
        """
            :param x: 输入序列 (Batch_Size, Seq_Len)，包含词表索引
            :param mask: 掩码矩阵，用于屏蔽 Padding 位置
                        形状通常为 (Batch_Size, 1, 1, Seq_Len) 或可广播的形状
            :return: 编码器输出 (Batch_Size, Seq_Len, Embed_Size)
        """
        N,seq_length=x.shape
        
        # 防止输入序列长度超过位置编码表的最大长度
        if seq_length > self.position_embedding.num_embeddings:
            raise ValueError(
                f"Input sequence length ({seq_length}) exceeds max_length ({self.position_embedding.num_embeddings}). "
                "Please increase max_length in Encoder initialization or truncate your input."
            )
        
        # 生成位置索引: [0, 1, ..., seq_length-1]
        # expand 使其变为 (N, seq_length)
        positions = torch.arange(0, seq_length, device=self.device).unsqueeze(0).expand(N, -1)

        # 词嵌入 + 位置嵌入
        out = self.dropout(self.word_embedding(x)+self.position_embedding(positions))
        
        # 在 Encoder 中，Self-Attention 的 Q, K, V 都是同一个输入 out
        for layer in self.layers:
            out = layer(out, mask)
        return out

# 解码器的实现
# 位置编码:编码器的编码相类似。
# N=6个相同的层，包含3个子层。第一，屏蔽多头注意力或屏蔽因果注意力，以防止位置注意到后续位置。禁用点积注意力模块的软最大层，对应的值设置为−∞。第二个组件或“编码器-解码器注意力”对解码器的输出执行多头注意力，“键”和“值”向量来自编码器的输出，但“查询”来自前面的解码器层，使得解码器中的每个位置都能覆盖输入序列中的所有位置。，最后是完连接的网络。
# 每个子层周围的残差连接和层归一化，类似于编码器。
# 然后重复在编码器中执行的相同残差dropout。
class DecoderBlock(nn.Module):
    def __init__(self, embed_size, heads, dropout, forward_expansion, device):
        '''
        :param embed_size: 输入的维度
        :param heads: 多头注意力的头数
        :param forward_expansion: 前向扩展的维度
        :param dropout: 丢弃概率
        :param device: 设备
        '''
        
        super(DecoderBlock, self).__init__()
        self.device=device
        
        # 屏蔽多头注意力
        self.attention = MultiHeadAttention(embed_size, heads)
        self.cross_attention = MultiHeadAttention(embed_size, heads)
        
        # 归一化
        self.norm1 = nn.LayerNorm(embed_size)
        self.norm2 = nn.LayerNorm(embed_size)
        self.norm3 = nn.LayerNorm(embed_size)
        
        # 前馈神经网络
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_size, forward_expansion * embed_size),
            nn.GELU(),
            nn.Linear(forward_expansion * embed_size, embed_size)
        )
        
        # 
        self.dropout = nn.Dropout(dropout)
        
        
    def forward(self, x, enc_out, src_mask, trg_mask):
        """
        :param x: Decoder 的输入 (Batch, Trg_Len, Embed)
        :param enc_out: Encoder 的输出 (Batch, Src_Len, Embed)
        :param src_mask: Encoder 的 Padding Mask (用于 Cross-Attention)
                         形状: (Batch, 1, 1, Src_Len)
        :param trg_mask: Decoder 的 Mask (Padding + Look-ahead)
                         形状: (Batch, 1, Trg_Len, Trg_Len)
        :return: Decoder 层的输出
        """
        assert x.shape[0] == enc_out.shape[0], "Batch size mismatch"
        assert x.shape[2] == enc_out.shape[2], "Embed size mismatch"
        
        # 1. 屏蔽多头注意力 (Self-Attention)
        # 输入 x 经过归一化后进入 Self-Attention，生成 attention_out
        normed_x = self.norm1(x)
        attention_out = self.attention(
            queries = normed_x,
            keys = normed_x,
            values = normed_x,
            mask = trg_mask
        )
        x = x + self.dropout(attention_out)

        # 2. 编码器-解码器注意力 (Cross-Attention)
        normed_x = self.norm2(x)
        cross_attention_out = self.cross_attention(
            queries=normed_x,
            keys=enc_out,
            values=enc_out,
            mask=src_mask
        )
        x = x + self.dropout(cross_attention_out)
        
        # 3. 前馈神经网络
        normed_x = self.norm3(x)
        feed_forward_out = self.feed_forward(normed_x)
        out = x + self.dropout(feed_forward_out)
        
        return out


class Decoder(nn.Module):
    def __init__(
        self,
        trg_vocab_size,
        embed_size,
        num_layers,
        heads,
        dropout,
        forward_expansion,
        device,
        max_length
    ):
        super(Decoder, self).__init__()
        self.device = device
        self.word_embedding = nn.Embedding(trg_vocab_size, embed_size)
        self.position_embedding = nn.Embedding(max_length, embed_size)
        
        self.layers = nn.ModuleList(
            [
                DecoderBlock(
                    embed_size,
                    heads,
                    dropout,
                    forward_expansion,
                    device
                ) for _ in range(num_layers)
            ]
        )
        
        self.fc_out = nn.Linear(embed_size, trg_vocab_size)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, enc_out, src_mask, trg_mask):
        N, seq_length = x.shape
        positions = torch.arange(0, seq_length, device=self.device).unsqueeze(0).expand(N, -1)
        x = self.dropout(self.word_embedding(x) + self.position_embedding(positions))
        
        for layer in self.layers:
            x = layer(x, enc_out, src_mask, trg_mask)
        out = self.fc_out(x)
        return out
    
class Transformer(nn.Module):
    def __init__(
        self,
        src_vocab_size,
        trg_vocab_size,
        src_pad_idx,
        trg_pad_idx,
        embed_size = 256,
        num_layers = 6,
        forward_expansion = 4,
        heads = 8,
        dropout = 0.1,
        device = None,
        max_length = 100
    ):
        '''
        :param src_vocab_size: 源语言的词表大小
        :param trg_vocab_size: 目标语言的词表大小
        :param src_pad_idx: 源语言的 padding 索引
        :param trg_pad_idx: 目标语言的 padding 索引
        '''
        super(Transformer, self).__init__()
        
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            
        self.encoder = Encoder(
            src_vocab_size,
            embed_size,
            num_layers,
            heads,
            device,
            forward_expansion,
            dropout,
            max_length
        )
        
        self.decoder = Decoder(
            trg_vocab_size,
            embed_size,
            num_layers,
            heads,
            dropout,
            forward_expansion,
            device,
            max_length
        )
        
        self.src_pad_idx = src_pad_idx
        self.trg_pad_idx = trg_pad_idx
        self.device = device
        
    def make_src_mask(self, src):
        """
        创建源序列掩码 (屏蔽 padding)
        src shape: (N, src_len)
        mask shape: (N, 1, 1, src_len)
        """
       
        # src != self.src_pad_idx 生成一个布尔张量，表示哪些位置不是 padding (True)，哪些位置是 padding (False)。
        # unsqueeze(1) 和 unsqueeze(2) 将其形状从 (N, src_len) 扩展为 (N, 1, 1, src_len)，以便在计算注意力时进行广播。
        # 这样在计算注意力分数时，padding 位置的分数会被设置为 -inf，从而在 softmax 后得到的权重为 0，确保模型不会关注这些位置。
        src_mask = (src != self.src_pad_idx).unsqueeze(1).unsqueeze(2)
        
        return src_mask.to(self.device)
    
    def make_trg_mask(self, trg):
        """
        创建目标序列掩码 (屏蔽 padding + 未来位置)
        """
        
        # trg shape: (N, trg_len)
        N, trg_len = trg.shape
        
        # 1. 创建 padding mask
        # trilu 用于生成一个下三角矩阵，确保每个位置只能关注之前的位置（包括当前），实现因果掩码。
        # expand 将其扩展为 (N, 1, trg_len, trg_len)，以便在计算注意力时进行广播。
        # ones((trg_len, trg_len)) 生成一个全是1的矩阵，tril 将其转换为下三角矩阵，expand 扩展为 (N, 1, trg_len, trg_len)
        trg_pad_mask = (trg != self.trg_pad_idx).unsqueeze(1).unsqueeze(2)
        # 2. Look-ahead mask (屏蔽未来位置)
        trg_lookahead_mask = torch.tril(torch.ones((trg_len, trg_len), device=self.device)).bool()
        # 3. 结合 padding mask 和 look-ahead mask
        trg_mask = trg_pad_mask & trg_lookahead_mask
        return trg_mask
    
    def forward(self, src, trg):
        """
        :param src: 源序列 (N, src_len)
        :param trg: 目标序列 (N, trg_len)
        :return: 输出概率分布 (N, trg_len, trg_vocab_size)
        """
        
        # 创建掩码
        # 1. src_mask 用于编码器的自注意力，屏蔽掉输入序列中的 padding 位置。
        # 2. trg_mask 用于解码器的自注意力，屏蔽掉目标序列中的 padding 位置和未来位置。
        src_mask = self.make_src_mask(src)
        trg_mask = self.make_trg_mask(trg)
        
        # 通过编码器得到编码输出 enc_src，形状为 (N, src_len, embed_size)
        enc_src = self.encoder(src, src_mask)
        
        # 通过解码器得到输出 out，形状为 (N, trg_len, trg_vocab_size)
        out = self.decoder(trg, enc_src, src_mask, trg_mask)
        
        return out