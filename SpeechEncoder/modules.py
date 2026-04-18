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

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from pyannote.audio import Model as PyannoteModel

class PyannoteResNet34(nn.Module):
    def __init__(self, pretrained: bool = False):
        super().__init__()
        hf_token = os.environ.get("HF_TOKEN", None)
        # Weights will be populated by the checkpoint loader; pretrained set to False
        self.model = PyannoteModel.from_pretrained(
            "pyannote/wespeaker-voxceleb-resnet34-LM", use_auth_token=hf_token)

    def forward(self, x):
        # Disabling AMP prevents BatchNorm FP16 overflow during inference
        with torch.cuda.amp.autocast(enabled=False):
            x = x.float().unsqueeze(1).transpose(2, 3)
            backbone = self.model

            if hasattr(backbone, "model"): backbone = backbone.model
            if hasattr(backbone, "resnet"): backbone = backbone.resnet

            if hasattr(backbone, "conv1"):
                x = backbone.conv1(x)
                x = backbone.bn1(x)
                x = F.relu(x)
                if hasattr(backbone, "maxpool"): x = backbone.maxpool(x)
                x = backbone.layer1(x)
                x = backbone.layer2(x)
                x = backbone.layer3(x)
                x_frames = backbone.layer4(x)
            else:
                raise AttributeError("Could not find standard ResNet layers.")

            x_flat = x_frames.mean(dim=2)
            mean, std = torch.mean(x_flat, dim=2), torch.std(x_flat, dim=2)

            return x_flat, torch.cat([mean, std], dim=1)

class FrameLevelAcousticAdapter(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.conv = nn.Conv1d(in_channels=input_dim, out_channels=output_dim, kernel_size=3, padding=1)
        self.norm = nn.LayerNorm(output_dim)
        self.activation = nn.GELU()

    def forward(self, acoustic_frames, target_seq_len):
        x = self.activation(self.norm(self.conv(acoustic_frames).transpose(1, 2)))
        x = F.adaptive_avg_pool1d(x.transpose(1, 2), target_seq_len)
        return x.transpose(1, 2)

class GatedCrossModalFusion(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = int(config.hidden_size)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=self.hidden_size, num_heads=8, batch_first=True, dropout=0.0)
        self.gate_net = nn.Sequential(
            nn.Linear(self.hidden_size * 2, self.hidden_size), nn.Sigmoid())
        self.layer_norm = nn.LayerNorm(self.hidden_size)

    def forward(self, semantic_emb, acoustic_emb, attention_mask=None):
        key_padding_mask = ~(attention_mask.bool()) if attention_mask is not None else None
        attn_output, _ = self.cross_attn(
            query=semantic_emb, key=acoustic_emb, value=acoustic_emb,
            key_padding_mask=key_padding_mask)
        fused = semantic_emb + (self.gate_net(torch.cat([semantic_emb, attn_output], dim=-1)) * attn_output)
        if attention_mask is not None:
            fused = fused * attention_mask.unsqueeze(-1).type_as(fused)
        return self.layer_norm(fused)
