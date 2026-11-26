import torch
import torch.nn as nn
import math


class FFN(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, input_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(input_dim)

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        out = self.norm(out + x)
        return out
    

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, 
                 embed_dim, 
                 num_heads, 
                 qkv_bias=False,
                 attn_dropout=0.1, 
                 proj_dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=qkv_bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=qkv_bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=qkv_bias)
        self.output_proj = nn.Linear(embed_dim, embed_dim)
        self.attn_dropout = nn.Dropout(attn_dropout)
        self.proj_dropout = nn.Dropout(proj_dropout)
        self.norm = nn.LayerNorm(embed_dim)
        self.scale = 1 / math.sqrt(self.head_dim)

    def forward(self,q,k,v,mask=None):
        # (B, S, D)
        B, _, _ = q.shape
        
        Q = self.q_proj(q).view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)  
        K = self.k_proj(k).view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(v).view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        # (B, num_heads, S, head_dim)
        attn_scores = Q @ K.transpose(-2, -1) * self.scale  # (B, num_heads, S, S)
        attn_scores = attn_scores.masked_fill(mask == 0, float('-inf')) if mask is not None else attn_scores
        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)
        attn_output = attn_weights @ V  # (B, num_heads, S, head_dim)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, -1, self.embed_dim)  # (B, S, D)
        attn_output = self.output_proj(attn_output)
        attn_output = self.proj_dropout(attn_output)
        attn_output = self.norm(attn_output + q) 
        return attn_output

    
class EncoderLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, ffn_hidden_dim, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadSelfAttention(embed_dim,
                                           num_heads, 
                                           attn_dropout=dropout, 
                                           proj_dropout=dropout)
        self.ffn = FFN(embed_dim, ffn_hidden_dim, dropout)

    def forward(self, q, k, v, mask=None):
        attn_output = self.attn(q, k, v, mask)
        ffn_output = self.ffn(attn_output)
        return ffn_output
    
    
class DecoderLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, ffn_hidden_dim, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadSelfAttention(embed_dim,
                                           num_heads, 
                                           attn_dropout=dropout, 
                                           proj_dropout=dropout)
        self.cross_attn = MultiHeadSelfAttention(embed_dim,
                                            num_heads,
                                            attn_dropout=dropout,
                                            proj_dropout=dropout)
        self.ffn = FFN(embed_dim, ffn_hidden_dim, dropout)

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None):
        self_attn_output = self.self_attn(tgt, tgt, tgt, tgt_mask)
        cross_attn_output = self.cross_attn(self_attn_output, memory, memory, memory_mask)
        ffn_output = self.ffn(cross_attn_output)
        return ffn_output


    
class Position_Encoding(nn.Module):
    def __init__(self, embed_dim, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, embed_dim)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_dim, 2) * (-math.log(10000.0) / embed_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, embed_dim)
        self.register_buffer('pe', pe)

    def forward(self, x):
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len, :]
    

class Encoder(nn.Module):
    def __init__(self, num_layers, embed_dim, num_heads, ffn_hidden_dim, vocab_size, max_len=5000, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_encoding = Position_Encoding(embed_dim, max_len)
        self.layers = nn.ModuleList([
            EncoderLayer(embed_dim, num_heads, ffn_hidden_dim, dropout) for _ in range(num_layers)
        ])
    
    def forward(self, src, src_mask=None):
        x = self.embedding(src) * math.sqrt(self.embedding.embedding_dim)  # (B, S, D)
        x = self.pos_encoding(x)
        for layer in self.layers:
            x = layer(x, x, x, src_mask)
        return x
    

class Decoder(nn.Module):
    def __init__(self, num_layers, embed_dim, num_heads, ffn_hidden_dim, vocab_size, max_len=5000, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_encoding = Position_Encoding(embed_dim, max_len)
        self.layers = nn.ModuleList([
            DecoderLayer(embed_dim, num_heads, ffn_hidden_dim, dropout) for _ in range(num_layers)
        ])
        self.fc_out = nn.Linear(embed_dim, vocab_size)
    
    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None):
        x = self.embedding(tgt) * math.sqrt(self.embedding.embedding_dim)  # (B, T, D)
        x = self.pos_encoding(x)
        for layer in self.layers:
            x = layer(x, memory, tgt_mask, memory_mask)
        out = self.fc_out(x)  # (B, T, vocab_size)
        return out
    

class Transformer(nn.Module):
    def __init__(self, 
                 src_vocab_size,
                 tgt_vocab_size,
                 embed_dim=512,
                 num_heads=8,
                 ffn_hidden_dim=2048,
                 num_encoder_layers=6,
                 num_decoder_layers=6,
                 dropout=0.1,
                 max_len=5000):
        super().__init__()
        self.encoder = Encoder(
            num_encoder_layers, embed_dim, num_heads, ffn_hidden_dim, src_vocab_size, max_len, dropout
            )
        self.decoder = Decoder(
            num_decoder_layers, embed_dim, num_heads, ffn_hidden_dim, tgt_vocab_size, max_len, dropout
            )
        
    def forward(self, src, tgt, src_mask=None, tgt_mask=None, memory_mask=None):
        memory = self.encoder(src, src_mask)
        out = self.decoder(tgt, memory, tgt_mask, memory_mask)
        return out
    

def generate_mask(size):
    mask = torch.triu(torch.ones(size, size), diagonal=1).bool()
    return mask == 0


"""
Test the Transformer model with dummy data
"""
if __name__ == "__main__":
    src_vocab_size = 10000
    tgt_vocab_size = 10000
    model = Transformer(src_vocab_size, tgt_vocab_size)
    src = torch.randint(0, src_vocab_size, (32, 10))  # (B, S)
    tgt = torch.randint(0, tgt_vocab_size, (32, 20))  # (B, T)
    tgt_mask = generate_mask(tgt.size(1)).to(src.device)  # (T, T)
    output = model(src, tgt, tgt_mask=tgt_mask)
    print(output.shape)  # (B, T, tgt_vocab_size)
