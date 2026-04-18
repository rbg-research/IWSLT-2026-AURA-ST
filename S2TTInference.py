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
import argparse
import json
import torch
import torchaudio
import numpy as np
import warnings
from pathlib import Path
from tqdm import tqdm
from transformers import AutoTokenizer, AutoFeatureExtractor

# Defuse fragmentation during large sequence generation
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
warnings.filterwarnings("ignore")

from s2tt_data_model import S2TTOmniAdapter
from utility import build_instruction_prompt, get_logger

logger = get_logger("s2tt_inference")


class S2TTInferencePipeline:
    def __init__(self, speech_encoder_path, aligner_path, lora_path, llm_model_name="google/gemma-4-e2b",
                 llm_type="gemma"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.llm_type = llm_type

        logger.info("Initializing S2TT Inference Pipeline...")
        self.tokenizer = AutoTokenizer.from_pretrained(llm_model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Robust EOS tracking for multi-token stoppers
        self.eos_ids = self.tokenizer.eos_token_id
        if not isinstance(self.eos_ids, list):
            self.eos_ids = [self.eos_ids]

        self.feature_extractor = AutoFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0")
        self.acoustic_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000, n_fft=400, win_length=400, hop_length=160, n_mels=80
        ).to(self.device)

        # Load the OmniAdapter with the trained Phase 3 LoRA weights
        self.model = S2TTOmniAdapter(
            speech_encoder_path=speech_encoder_path,
            aligner_path=aligner_path,
            llm_model_name=llm_model_name,
            tokenizer=self.tokenizer,
            device=self.device,
            resume_path=lora_path
        )
        self.model.eval()

    @torch.no_grad()
    def generate(self, audio_path, source_lang, target_lang="English", max_new_tokens=150):
        # Process Audio safely
        waveform, sr = torchaudio.load(audio_path)
        if waveform.shape[0] > 1: waveform = waveform.mean(dim=0, keepdim=True)
        audio = waveform.squeeze().numpy()

        if sr != 16000:
            resampler = torchaudio.transforms.Resample(sr, 16000)
            audio = resampler(torch.tensor(audio)).numpy()

        max_samples = 30 * 16000
        if len(audio) > max_samples:
            audio = audio[:max_samples]
        if len(audio) < 16000:
            audio = np.pad(audio, (0, 16000 - len(audio)))

        sem = self.feature_extractor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(self.device)
        aco = torch.clamp(self.acoustic_transform(torch.tensor(audio).unsqueeze(0).to(self.device)),
                          min=1e-5).log().squeeze(0).transpose(0, 1).unsqueeze(0)
        mask = torch.ones(sem.shape[0], sem.shape[1], dtype=torch.long, device=self.device)

        # Build the Instruction Prompt
        instruction = f"Translate this audio exactly from {source_lang} to {target_lang}."
        eos_token = self.tokenizer.eos_token if self.tokenizer.eos_token else ""
        prompt_text, _ = build_instruction_prompt(instruction, "", self.llm_type, eos_token)

        p_tokens = self.tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
        p_ids = p_tokens.input_ids.to(self.device)

        with torch.amp.autocast(device_type=self.device, dtype=torch.bfloat16):
            # Forward Pass through Encoder & Subsampler
            spk_out = self.model.encoder(features={"input_features": sem, "acoustic_ip_features": aco},
                                         attention_mask=mask, tasks=[])
            speech_embeddings = spk_out['embeddings']

            projected_audio = self.model.decoder.subsampler(speech_embeddings.to(torch.bfloat16))

            a_len = int(mask.sum().item())
            l1 = (a_len - 1) // 2 + 1 if a_len > 0 else 0
            valid_out_len = (l1 - 1) // 2 + 1 if l1 > 0 else 0

            valid_out_len = min(valid_out_len, 400, projected_audio.shape[1])
            a_emb = projected_audio[0, :valid_out_len]

            p_ids = p_ids[0, :200]
            p_emb = self.model.decoder.llm.get_input_embeddings()(p_ids)

            inputs_embeds = torch.cat([a_emb, p_emb], dim=0).unsqueeze(0)

            a_ids = torch.full((valid_out_len,), self.model.decoder._pad_id, dtype=torch.long, device=self.device)
            ple_ids = torch.cat([a_ids, p_ids], dim=0).unsqueeze(0)

            # Custom Greedy Decode Loop
            generated_ids = []
            past_key_values = None
            current_inputs_embeds = inputs_embeds
            current_ple_ids = ple_ids

            for _ in range(max_new_tokens):
                if self.model.decoder._has_ple:
                    per_layer_inputs = self.model.decoder._compute_ple(current_ple_ids)
                else:
                    per_layer_inputs = None

                out = self.model.decoder._text_model(
                    inputs_embeds=current_inputs_embeds,
                    per_layer_inputs=per_layer_inputs,
                    past_key_values=past_key_values,
                    use_cache=True,
                    return_dict=True
                )
                past_key_values = out.past_key_values
                hidden_states = out.last_hidden_state

                logits = self.model.decoder.llm.lm_head(hidden_states[:, -1:, :])
                if self.model.decoder._softcap:
                    logits = torch.tanh(logits / self.model.decoder._softcap) * self.model.decoder._softcap

                next_token_id = torch.argmax(logits, dim=-1)

                if next_token_id.item() in self.eos_ids:
                    break

                generated_ids.append(next_token_id.item())

                current_inputs_embeds = self.model.decoder.llm.get_input_embeddings()(next_token_id)
                current_ple_ids = next_token_id

        return self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    def process_directory(self, data_root, source_lang, output_json, output_txt):
        # Dynamically scan for all .wav files in the provided root directory
        audio_files = sorted(list(Path(data_root).rglob("*.wav")))
        logger.info(f"Found {len(audio_files)} .wav files in {data_root}")

        results = []
        translations_only = []

        for audio_path in tqdm(audio_files, desc=f"Translating {source_lang} -> English"):
            # Extract user_id: Path looks like data_root/H065/recordings/HTE_0251.wav
            # audio_path.parent = 'recordings', audio_path.parent.parent = 'H065'
            if audio_path.parent.name == "recordings":
                user_id = audio_path.parent.parent.name
            else:
                user_id = audio_path.parent.name # Fallback just in case

            file_name = audio_path.name

            translation = self.generate(
                audio_path=str(audio_path),
                source_lang=source_lang,
                target_lang="English"
            )

            # Build the custom JSON format requested
            results.append({
                "user_id": user_id,
                "file_name": file_name,
                "translation": translation
            })

            translations_only.append(translation.replace("\n", " "))

        with open(output_json, 'w') as f:
            json.dump(results, f, indent=4, ensure_ascii=False)

        with open(output_txt, 'w') as f:
            f.write("\n".join(translations_only) + "\n")

        logger.info(f"Filled JSON saved to: {output_json}")
        logger.info(f"IWSLT Submission TXT saved to: {output_txt}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_root",
        type=str,
        default="data/TestSet/hausa",
        help="Root directory containing the test audio files (e.g., data/TestSet/hausa or data/TestSet/igbo or data/TestSet/yorba)")
    parser.add_argument(
        "--source_lang",
        type=str,
        default="Hausa", help="Source language of the test set (e.g., Hausa or Igbo or Yorba)")

    parser.add_argument("--speech_encoder_ckpt", type=str,
                        default="checkpoints/speech_encoder_pretrained/checkpoint_epoch_17_loss_0.6818.pt")
    parser.add_argument("--aligner_ckpt", type=str,
                        default="checkpoints/s2t_alignment_bridge_checkpoints/best_aligner.pt")
    parser.add_argument("--lora_ckpt", type=str,
                        default="checkpoints/s2tt_lora_checkpoints/best_s2tt_lora")

    parser.add_argument("--llm_model_name", type=str, default="google/gemma-4-e2b")
    parser.add_argument("--llm_type", type=str, default="gemma", choices=["gemma"])

    parser.add_argument("--output_json", type=str, default="KIT-RBG-AI.st.primary.aura.hausa-english.json")
    parser.add_argument("--output_txt", type=str, default="KIT-RBG-AI.st.primary.aura.hausa-english.txt")

    args = parser.parse_args()

    pipeline = S2TTInferencePipeline(
        speech_encoder_path=args.speech_encoder_ckpt,
        aligner_path=args.aligner_ckpt,
        lora_path=args.lora_ckpt,
        llm_model_name=args.llm_model_name,
        llm_type=args.llm_type
    )

    pipeline.process_directory(
        data_root=args.data_root,
        source_lang=args.source_lang,
        output_json=args.output_json,
        output_txt=args.output_txt
    )