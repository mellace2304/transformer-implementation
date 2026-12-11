"""Part 6 - Encoder stack, decoder stack, and the full encoder-decoder Transformer.

See docs/plan.md §1 (data flow), §4.12 (stacks + output head), §4.15 (greedy decoding).
"""
import numpy as np
from transformer.layers import Module, Linear, LayerNorm, Dropout, TokenEmbedding, PositionalEncoding
from transformer.model.blocks import EncoderLayer, DecoderLayer
from transformer.functional import make_padding_mask, make_causal_mask


class Encoder(Module):
    """Embedding + positional encoding followed by N EncoderLayers."""

    def __init__(self, vocab_size: int, d_model: int, num_heads: int, d_ff: int,
                 num_layers: int, max_len: int = 512, dropout: float = 0.1,
                 pre_norm: bool = False) -> None:
        super().__init__()
        self.tokembed = TokenEmbedding(vocab_size, d_model)
        self.posembed = PositionalEncoding(d_model,max_len)
        self.drop = Dropout(dropout)
        self.layers = [EncoderLayer(d_model,num_heads,d_ff,dropout,pre_norm) for i in range(num_layers)]

    def forward(self, src: np.ndarray, src_mask: np.ndarray | None = None) -> np.ndarray:
        """(B, T_src) ids -> memory (B, T_src, d_model)."""
        embed = self.drop.forward(self.posembed.forward(self.tokembed.forward(src)))
        for i in range(len(self.layers)):
            embed = self.layers[i].forward(embed,src_mask)
        return embed

    def backward(self, dmemory: np.ndarray) -> None:
        """Backprop the summed memory gradient down to the embedding table."""
        dout = dmemory
        for i in range(len(self.layers)-1,-1,-1):
            dout = self.layers[i].backward(dout)
        self.tokembed.backward(self.posembed.backward(self.drop.backward(dout)))
    

class Decoder(Module):
    """Embedding + positional encoding followed by N DecoderLayers."""

    def __init__(self, vocab_size: int, d_model: int, num_heads: int, d_ff: int,
                 num_layers: int, max_len: int = 512, dropout: float = 0.1,
                 pre_norm: bool = False) -> None:
        super().__init__()
        self.tokembed = TokenEmbedding(vocab_size, d_model)
        self.posembed = PositionalEncoding(d_model,max_len)
        self.drop = Dropout(dropout)
        self.layers = [DecoderLayer(d_model,num_heads,d_ff,dropout,pre_norm) for i in range(num_layers)]
        
    def forward(self, tgt_in: np.ndarray, memory: np.ndarray,
                tgt_mask: np.ndarray | None = None,
                src_mask: np.ndarray | None = None) -> np.ndarray:
        """(B, T_tgt) ids + memory -> hidden states (B, T_tgt, d_model)."""
        self.memory_shape = memory.shape
        embed = self.drop.forward(self.posembed.forward(self.tokembed.forward(tgt_in)))
        for i in range(len(self.layers)):
            embed = self.layers[i].forward(embed,memory,tgt_mask,src_mask)
        return embed
    def backward(self, dout: np.ndarray) -> np.ndarray:
        """Returns dmemory summed over every layer's cross-attention."""
        dmemory = np.zeros(self.memory_shape)
        for i in range(len(self.layers)-1,-1,-1):
            dout, dm = self.layers[i].backward(dout)
            dmemory += dm
        self.tokembed.backward(self.posembed.backward(self.drop.backward(dout)))
        return dmemory            

class Transformer(Module):
    """Full model: Encoder -> Decoder -> Linear to vocabulary logits."""

    def __init__(self, src_vocab: int, tgt_vocab: int, d_model: int = 64,
                 num_heads: int = 4, d_ff: int = 256, num_layers: int = 2,
                 max_len: int = 512, dropout: float = 0.1, pad_id: int = 0,
                 pre_norm: bool = False, tie_weights: bool = False) -> None:
        super().__init__()
        self.encoder = Encoder(src_vocab,d_model,num_heads,d_ff,num_layers,max_len,dropout,pre_norm)
        self.decoder = Decoder(tgt_vocab,d_model,num_heads,d_ff,num_layers,max_len,dropout,pre_norm)
        self.out = Linear(d_model,tgt_vocab)
        self.pad_id = pad_id
    def forward(self, src: np.ndarray, tgt_in: np.ndarray) -> np.ndarray:
        """(B, T_src), (B, T_tgt) ids -> logits (B, T_tgt, V); builds masks internally."""
        src_mask = make_padding_mask(src,self.pad_id)
        tgt_mask = make_causal_mask(tgt_in.shape[1])
        
        memory = self.encoder.forward(src,src_mask)
        vals = self.decoder.forward(tgt_in,memory,tgt_mask,src_mask)
        return self.out.forward(vals)
    def backward(self, dlogits: np.ndarray) -> None:
        """Backprop dL/dlogits through the decoder, then the encoder."""
        dh = self.out.backward(dlogits)
        dmemory = self.decoder.backward(dh)
        self.encoder.backward(dmemory)

    def generate(self, src: np.ndarray, max_new_tokens: int, bos_id: int,
                 eos_id: int) -> np.ndarray:
        """Greedy autoregressive decoding: (B, T_src) -> (B, <= max_new_tokens) ids."""
        src_mask = make_padding_mask(src,self.pad_id)
        memory = self.encoder.forward(src,src_mask=src_mask)
        ys = np.full((memory.shape[0],1),bos_id)
        for i in range(max_new_tokens):
            if (ys == eos_id).any(axis=1).all():
                break
            tgt_mask = make_causal_mask(ys.shape[1])
            h = self.decoder.forward(ys,memory,tgt_mask,src_mask)
            logits = self.out.forward(h)
            next_id = logits[:, -1, :].argmax(axis=-1)
            ys = np.concatenate((ys,next_id[:,None]),axis=1)
        return ys[:, 1:]
                
        

    def save(self, path: str) -> None:
        """Persist parameters to disk."""
        raise NotImplementedError

    def load(self, path: str) -> None:
        """Load parameters from disk."""
        raise NotImplementedError
