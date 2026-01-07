# Bengali Empathetic Conversations Fine-Tuning

## Project Overview
Fine-tune **LLaMA 3.1-8B-Instruct** on Bengali empathetic conversations using **LoRA/Unsloth** for parameter-efficient training. The model generates empathetic responses in Bengali.

## Dataset
- **Source:** Bengali Empathetic Conversations Corpus  
- **Columns:** `Questions` (input), `Answers` (target)  
- **Preprocessing:** Drop nulls, convert to instruction-response format, split into train/validation/test.

## Pipeline
1. Load and clean dataset  
2. Convert to instruction-response format  
3. Tokenize full sequences (max length preserved)  
4. Load pretrained LLaMA 3.1-8B-Instruct  
5. Apply LoRA for efficient fine-tuning  
6. Train with mixed precision and gradient checkpointing  
7. Generate model responses on test data  
8. Evaluate using BLEU, ROUGE, and human evaluation  
9. Save experiment logs and outputs  

## LoRA/Unsloth Config
- **LoRA:** r=16, alpha=32, dropout=0.05  
- **Target Modules:** `q_proj`, `k_proj`, `v_proj`, `o_proj`  

## Outputs
- **Human evaluation responses:** `human_evaluation.csv`  
- **Experiment log and metrics:** Saved in notebook  

## How to Run
1. Set `DATASET_PATH` to dataset location  
2. Run notebook cells sequentially  
3. Outputs will be saved automatically
