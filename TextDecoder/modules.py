# Copyright (c) 2022-2026 RBG.AI Team
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import torch
import torch.nn as nn


class ConvolutionalSubsampler(nn.Module):
    """
    Compresses the temporal dimension of acoustic features by 4x and
    projects them into the LLM's native hidden dimension space.
    """
    def __init__(self, input_dim: int = 1024, output_dim: int = 3072):
        super().__init__()

        # Stage 1: 2x Temporal Reduction
        self.conv1 = nn.Conv1d(
            in_channels=input_dim,
            out_channels=input_dim * 2,
            kernel_size=3, stride=2, padding=1
        )
        self.act1  = nn.GELU()
        self.norm1 = nn.LayerNorm(input_dim * 2)

        # Stage 2: 2x Temporal Reduction (Total 4x) & Projection to LLM Dim
        self.conv2 = nn.Conv1d(
            in_channels=input_dim * 2,
            out_channels=output_dim,
            kernel_size=3, stride=2, padding=1
        )
        self.act2    = nn.GELU()
        self.norm2   = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(0.1)

    def forward(self, acoustic_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Args:
            acoustic_embeddings: [Batch, Time, 1024]
        Returns:
            projected_embeddings: [Batch, Time // 4, output_dim]
        """
        x = acoustic_embeddings.transpose(1, 2)   # → [B, C, T]

        x = self.conv1(x)
        x = x.transpose(1, 2)
        x = self.norm1(self.act1(x))
        x = x.transpose(1, 2)

        x = self.conv2(x)
        x = x.transpose(1, 2)
        x = self.norm2(self.act2(x))

        return self.dropout(x)
