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
from pathlib import Path
from peft import LoraConfig, get_peft_model, TaskType, PeftModel

from SpeechEncoder.architecture import AuraSpeechEncoder, AuraSpeechEncoderConfig
from TextDecoder.architecture import AuraTextDecoder, AuraTextDecoderConfig

logger = logging.getLogger(__name__)
MAX_AUDIO_TOKENS = 400


class S2TTOmniAdapter(torch.nn.Module):
    def __init__(self, speech_encoder_path: str, aligner_path: str, llm_model_name: str, tokenizer, device="cuda",
                 resume_path=None):
        super().__init__()
        self.device = device

        logger.info("Loading Frozen Phase 1 Speech Encoder...")
        spk_cfg = AuraSpeechEncoderConfig()
        self.encoder = AuraSpeechEncoder(spk_cfg).to(self.device)
        ckpt_enc = torch.load(speech_encoder_path, map_location=self.device)

        # Dynamically strip multi-task heads from the state_dict during load
        state_dict = ckpt_enc.get('model_state', ckpt_enc)
        keys_to_delete = [
            k for k in state_dict.keys()
            if any(head in k for head in
                   ['mlm_head', 'speaker_id_head', 'language_id_head', 'gender_id_head', 'loss_controller', 'vq_proj',
                    'quantizer', 'acoustic_mask_embed', 'acoustic_proj', 'logit_scale'])
        ]
        for k in keys_to_delete:
            state_dict.pop(k, None)

        self.encoder.load_state_dict(state_dict, strict=False)
        self.encoder.eval()
        for p in self.encoder.parameters(): p.requires_grad = False

        logger.info("Loading Phase 3 Modality Aligner...")
        txt_cfg = AuraTextDecoderConfig(llm_model_name=llm_model_name)
        self.decoder = AuraTextDecoder(txt_cfg, tokenizer).to(self.device)

        ckpt_dec = torch.load(aligner_path, map_location=self.device)
        self.decoder.load_state_dict(ckpt_dec['model_state'], strict=False)
        for p in self.decoder.parameters(): p.requires_grad = False

        # Bypass execution fix for downstream PEFT loading
        for name, module in self.decoder.llm.named_modules():
            for child_name, child in module.named_children():
                if type(child).__name__ == "Gemma4ClippableLinear":
                    setattr(module, child_name, child.linear)

        if resume_path and Path(resume_path).exists():
            logger.info(f"Restoring LoRA weights from {resume_path}...")
            self.decoder.llm.config.torch_dtype = torch.bfloat16
            self.decoder.llm.config.dtype = torch.bfloat16

            self.decoder.llm = PeftModel.from_pretrained(
                self.decoder.llm,
                resume_path,
                is_trainable=False,
                autocast_adapter_dtype=False
            )
        else:
            logger.info("Injecting Fresh Task-Specific LoRA Adapters for S2TT...")
            lora_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                inference_mode=False,
                r=16,
                lora_alpha=32,
                lora_dropout=0.05,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
            )

            self.decoder.llm.config.dtype = torch.bfloat16
            self.decoder.llm = get_peft_model(
                self.decoder.llm,
                lora_config,
                autocast_adapter_dtype=False
            )

    def forward(self, sem, aco, mask, p_ids, p_mask, t_ids, t_mask):
        with torch.no_grad():
            spk_out = self.encoder(features={"input_features": sem, "acoustic_ip_features": aco},
                                   attention_mask=mask)
            speech_embeddings = spk_out['embeddings']

            batch_max_out_len = (speech_embeddings.shape[1] // 4) + 1
            speech_mask = torch.zeros((mask.shape[0], batch_max_out_len), dtype=torch.long, device=self.device)

            for i in range(mask.shape[0]):
                valid_in_len = mask[i].sum().item()
                l1 = (valid_in_len - 1) // 2 + 1 if valid_in_len > 0 else 0
                valid_out_len = (l1 - 1) // 2 + 1 if l1 > 0 else 0
                valid_out_len = min(valid_out_len, MAX_AUDIO_TOKENS, batch_max_out_len)
                speech_mask[i, :valid_out_len] = 1

        out = self.decoder(
            speech_embeddings=speech_embeddings,
            speech_attention_mask=speech_mask,
            prompt_input_ids=p_ids, prompt_attention_mask=p_mask,
            target_input_ids=t_ids, target_attention_mask=t_mask
        )
        return out
