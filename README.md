# IWSLT-2026-AURA-ST

**AURA-ST: Acoustic-Unconstrained Residual Architecture for Speech Translation**

This repository contains the inference implementation of **AURA-ST**, designed for low-resource Speech-to-Text Translation (S2TT) tasks for the IWSLT 2026 evaluation. AURA-ST fuses a discrete acoustic projection network with a frozen Large Language Model (`google/gemma-4-e2b`) using Parameter-Efficient Fine-Tuning (LoRA).

This release is structured for **inference only**.

---

## 🏆 Model Performance

Based on our internal validation split (proxy teacher-forced decoding), the provided checkpoints achieve the following performance:

* **Primary Submission Model (Epoch 3 LoRA):** 85.83 BLEU 
* **Contrastive Submission Model (Epoch 10 LoRA):** 91.29 BLEU

*(Note: Full training progression and convergence metrics are available in the `logs_store/` directory).*

---

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have Python 3.10+ installed. Install the required inference dependencies:

```bash
pip install -r requirements.txt
```

### 2. Checkpoint Downloads
All model weights are hosted externally on Google Drive due to size constraints.

#### 🔗 [Download Checkpoints Here](https://drive.google.com/drive/u/1/folders/1G36CzUlXASXsQ14mc0fHPB7GiypO8qnE)

Download the contents and structure them in your project directory exactly like this:
```
checkpoints/
├── speech_encoder_pretrained/
│   └── checkpoint_epoch_17_loss_0.6818.pt
├── s2t_alignment_bridge_checkpoints/
│   └── best_aligner.pt
└── s2tt_lora_checkpoints/
    ├── best_s2tt_lora.zip          <-- (Primary Submission)
    └── best_s2tt_lora_final.zip    <-- (Contrastive Submission)
```

#### ⚠️ Important LoRA Setup:
Navigate to the `checkpoints/s2tt_lora_checkpoints/` directory and unzip the LoRA adapter you wish to evaluate.

For the Primary Submission, unzip `best_s2tt_lora.zip`.

For the Contrastive Submission, unzip `best_s2tt_lora_final.zip`.

#### 📁 Data Preparation
The inference script is designed to automatically scan and process directories containing .wav files.

Structure your test data by language. The script extracts the `user_id` from the directory structure (e.g., data/TestSet/hausa/H065/recordings/HTE_0251.wav).

```
data/
└── TestSet/
    ├── hausa/
    │   ├── H065/
    │   │   └── recordings/
    │   │       ├── HTE_0251.wav
    │   │       └── ...
    ├── igbo/
    └── yorba/
```

#### ⚡ Running Inference

Use the `S2TTInference.py` script to generate translations. The script processes the audio files and outputs both a structured JSON file and a raw text file formatted for the IWSLT shared task submission.

##### Basic Execution (Hausa to English)
Assuming you have unzipped the primary LoRA into a folder named `best_s2tt_lora`:

```bash
python S2TTInference.py \
    --data_root "data/TestSet/hausa" \
    --source_lang "Hausa" \
    --speech_encoder_ckpt "checkpoints/speech_encoder_pretrained/checkpoint_epoch_17_loss_0.6818.pt" \
    --aligner_ckpt "checkpoints/s2t_alignment_bridge_checkpoints/best_aligner.pt" \
    --lora_ckpt "checkpoints/s2tt_lora_checkpoints/best_s2tt_lora" \
    --output_json "KIT-RBG-AI.st.primary.aura.hausa-english.json" \
    --output_txt "KIT-RBG-AI.st.primary.aura.hausa-english.txt"
```

##### Changing Languages and Submissions
To run inference for Igbo using the Contrastive model, update the arguments accordingly:
```bash
python S2TTInference.py \
    --data_root "data/TestSet/igbo" \
    --source_lang "Igbo" \
    --lora_ckpt "checkpoints/s2tt_lora_checkpoints/best_s2tt_lora_final" \
    --output_json "KIT-RBG-AI.st.contrastive.aura.igbo-english.json" \
    --output_txt "KIT-RBG-AI.st.contrastive.aura.igbo-english.txt"
```

#### 📜 Logging History
For transparency and reproducibility, the original training logs are preserved in the `logs_store/` directory. 
These logs detail the convergence behavior across Phase 1 (Speech Encoder Pretraining), Phase 2 (Text Decoder Alignment), and Phase 3 (S2TT LoRA Fine-Tuning).

#### 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
