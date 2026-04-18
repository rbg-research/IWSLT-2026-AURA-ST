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
import logging
from transformers import AutoModelForCausalLM, PreTrainedModel, PretrainedConfig

from .modules import ConvolutionalSubsampler

logger = logging.getLogger(__name__)


class AuraTextDecoderConfig(PretrainedConfig):
    model_type = "AuraTextDecoder"

    def __init__(
            self,
            llm_model_name: str = "google/gemma-4-e2b",
            speech_hidden_dim: int = 1024,
            llm_hidden_dim: int = 2048,
            **kwargs,
    ):
        super().__init__(**kwargs)
        self.llm_model_name = llm_model_name
        self.speech_hidden_dim = speech_hidden_dim
        self.llm_hidden_dim = llm_hidden_dim


class AuraTextDecoder(PreTrainedModel):
    config_class = AuraTextDecoderConfig

    def __init__(self, config: AuraTextDecoderConfig, tokenizer):
        super().__init__(config)
        self.config = config
        self.tokenizer = tokenizer

        logger.info(f"Loading Base LLM: {config.llm_model_name} in bfloat16")
        self.llm = AutoModelForCausalLM.from_pretrained(
            config.llm_model_name,
            dtype=torch.bfloat16,
        )

        # Detect the exact Gemma-4 backbone structure
        if hasattr(self.llm, "model") and hasattr(self.llm.model, "language_model"):
            self._text_model = self.llm.model.language_model
            _text_cfg = self.llm.model.language_model.config
            logger.info("Detected Gemma4ForConditionalGeneration. Using .model.language_model as text backbone.")
        elif hasattr(self.llm, "model") and hasattr(self.llm.model, "embed_tokens"):
            self._text_model = self.llm.model
            _text_cfg = self.llm.model.config
            logger.info("Detected Gemma4ForCausalLM. Using .model as text backbone.")
        else:
            raise RuntimeError(
                f"Unrecognised Gemma-4 model hierarchy for {config.llm_model_name}. "
                "Expected .model.language_model or .model with embed_tokens."
            )

        self._has_ple = bool(getattr(_text_cfg, "hidden_size_per_layer_input", 0))
        self.config.llm_hidden_dim = self.llm.get_input_embeddings().weight.shape[1]

        self._freeze_llm()

        # Instantiate the temporal reduction bridge
        self.subsampler = ConvolutionalSubsampler(
            input_dim=config.speech_hidden_dim,
            output_dim=self.config.llm_hidden_dim,
        )

        self._pad_id = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        )

        _top_cfg = getattr(self.llm, "config", None)
        _inner = getattr(_top_cfg, "text_config", _top_cfg)
        self._softcap = getattr(_inner, "final_logit_softcapping", None)

        self.eval()

    def _freeze_llm(self):
        for param in self.llm.parameters():
            param.requires_grad = False
        logger.info(f"{self.config.llm_model_name} Base is fully frozen.")

    @torch.no_grad()
    def _compute_ple(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Computes Per-Layer Embeddings required by the Gemma-4 architecture."""
        return self._text_model.get_per_layer_inputs(
            input_ids=input_ids,
            inputs_embeds=None,
        )

    def forward(self, *args, **kwargs):
        """
        Inference-only release:
        The teacher-forced training forward pass has been permanently removed.
        Autoregressive generation is strictly handled externally via custom decoding loops.
        """
        raise NotImplementedError("Teacher-forced training passes are disabled in this distribution.")
