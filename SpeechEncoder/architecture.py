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
from typing import Optional, Dict
from transformers import Wav2Vec2BertModel, PreTrainedModel, PretrainedConfig
import warnings

from .modules import PyannoteResNet34, FrameLevelAcousticAdapter, GatedCrossModalFusion

warnings.filterwarnings('ignore')

class AuraSpeechEncoderConfig(PretrainedConfig):
    model_type = "AuraSpeechEncoder"

    def __init__(
        self,
        hidden_size: int = 1024,
        acoustic_hidden_dim: int = 256,
        acoustic_input_channels: int = 80,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.acoustic_hidden_dim = acoustic_hidden_dim
        self.acoustic_input_channels = acoustic_input_channels

class AuraSpeechEncoder(PreTrainedModel):
    config_class = AuraSpeechEncoderConfig

    def __init__(self, config: AuraSpeechEncoderConfig):
        super().__init__(config)
        self.config = config

        self.semantic_encoder = Wav2Vec2BertModel.from_pretrained("facebook/w2v-bert-2.0")
        self.acoustic_encoder = PyannoteResNet34(pretrained=False)
        self.acoustic_adapter = FrameLevelAcousticAdapter(input_dim=256, output_dim=config.hidden_size)
        self.fusion_layer = GatedCrossModalFusion(config)
        self.eval()

    @torch.no_grad()
    def forward(
        self,
        features: Dict,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs  # Captures leftover kwargs like `tasks=[]` passed by inference scripts
    ) -> Dict[str, torch.Tensor]:

        input_features   = features["input_features"]
        a_input_features = features["acoustic_ip_features"]

        bert_out = self.semantic_encoder(
            input_features,
            attention_mask=attention_mask,
            output_hidden_states=False,
            return_dict=True
        )
        sem_h = bert_out.last_hidden_state

        x_frames, _ = self.acoustic_encoder(a_input_features)
        adapted_acoustic = self.acoustic_adapter(x_frames, target_seq_len=sem_h.shape[1])

        # Inference-only direct fusion
        fused_emb = self.fusion_layer(sem_h, adapted_acoustic, attention_mask=None)

        return {'embeddings': fused_emb}