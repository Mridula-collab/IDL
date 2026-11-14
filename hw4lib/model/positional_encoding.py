import torch
from torch import nn
import math
from typing import Optional

'''
TODO: Implement these Modules.

This file contains two ways of giving a transformer positional information:

1. PositionalEncoding: Fixed sinusoidal encoding added to the token embeddings
   - Added once, before the first layer
   - Encodes absolute position

2. RotaryPositionalEncoding: Rotates queries and keys inside each attention operation
   - Applied per head, after the q/k projections and the reshape into heads
   - Encodes relative position

Specification for RotaryPositionalEncoding:
- Applied to queries and keys only, never to values
- Pairs dimension i with dimension i + head_dim//2 (the "split-half" convention
  used by Llama and HuggingFace), not with dimension i+1
- The angle for position t and pair i is t / (base ** (2i / head_dim))
- cos and sin are registered as buffers of shape (1, 1, max_len, head_dim),
  so that they broadcast over batch and head
'''

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len):
        """
        Initialize the PositionalEncoding.
        Args:
            d_model (int): The dimension of the model.
            max_len (int): The maximum length of the input sequence.
        """     
        super().__init__()
        self.create_pe_table(d_model, max_len)

    def create_pe_table(self, d_model, max_len):
        """
        Create the positional encoding table.
        
        Args:
            d_model (int): The dimension of the model.
            max_len (int): The maximum length of the input sequence.
        """
        # TODO: Implement create_pe_table
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(max_len, dtype=torch.float).unsqueeze(1) 
        i = torch.arange(0, d_model, 2, dtype=torch.float) 
        divide = 10000 ** (i / d_model)  
        pe[:, 0::2] = torch.sin(position / divide)
        pe[:, 1::2] = torch.cos(position / divide)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
        

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the PositionalEncoding.
        Args:
            x (torch.Tensor): The input tensor of shape (B x T x d_model)
        Returns:
            torch.Tensor: Input with positional encoding added (B x T x d_model)
        Errors:
            - ValueError: If sequence length exceeds maximum length 
        """
        # TODO: Implement forward
        # Step 1: Get sequence length from input tensor
        seq_len = x.shape[1]
        # Step 2: Verify sequence length doesn't exceed maximum length, raise error if it does
        if seq_len > self.pe.size(1):
            raise ValueError(f"Sequence length {seq_len} exceeds the maximum length {self.pe.size(1)}")
        # Step 3: Add positional encodings to input
        return x + self.pe[:, :seq_len, :].to(dtype=x.dtype)

## -------------------------------------------------------------------------------------------------

class RotaryPositionalEncoding(nn.Module):
    def __init__(self, head_dim: int, max_len: int, base: float = 10000.0):
        super().__init__()
        if head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError(f"head_dim must be positive and even for RoPE, but got {head_dim}")
        if max_len <= 0:
            raise ValueError(f"max_len must be positive, but got {max_len}")
            
        self.head_dim = head_dim
        self.max_len = max_len
        self.create_rope_table(head_dim, max_len, base)

    def create_rope_table(self, head_dim: int, max_len: int, base: float):
        inv = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim)) 
        positions = torch.arange(max_len, dtype=torch.float).unsqueeze(1)      
        angles = positions * inv  
        angles = angles.repeat_interleave(2, dim=-1)  # (max_len, head_dim)
        cos_angle = angles.cos().unsqueeze(0).unsqueeze(0)  
        sin_angle = angles.sin().unsqueeze(0).unsqueeze(0)
        self.register_buffer('cos', cos_angle)
        self.register_buffer('sin', sin_angle)

    def rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        """
        Rotate adjacent pairs: [x0, x1, x2, x3] -> [-x1, x0, -x3, x2]
        """
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        return torch.stack((-x2, x1), dim=-1).flatten(-2)

    def forward(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor] = None,
        offset: int = 0,
        start_pos: Optional[int] = None,
    ):
        pos_offset = offset if start_pos is None else start_pos

        if q.ndim != 4 or q.shape[-1] != self.head_dim:
            raise ValueError(
                f"Invalid input shape {tuple(q.shape)}: expected "
                f"(batch, heads, seq_len, {self.head_dim})"
            )
        if k is not None and k.shape[-2:] != q.shape[-2:]:
            raise ValueError(
                f"q and k shape mismatch: {tuple(q.shape)} vs {tuple(k.shape)}"
            )

        seq_len = q.shape[-2]
        if pos_offset < 0 or pos_offset + seq_len > self.cos.size(-2):
            raise ValueError(
                f"Positions {pos_offset} to {pos_offset + seq_len} exceed "
                f"max length {self.cos.size(-2)}"
            )
        cos = self.cos[..., pos_offset : pos_offset + seq_len, :].to(dtype=q.dtype)
        sin = self.sin[..., pos_offset : pos_offset + seq_len, :].to(dtype=q.dtype)
        rotated_q = (q * cos) + (self.rotate_half(q) * sin)
        if k is None:
            return rotated_q

        rotated_k = (k * cos) + (self.rotate_half(k) * sin)
        return rotated_q, rotated_k