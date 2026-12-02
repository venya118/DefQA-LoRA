# DefQA-LoRA

# DefQA-LoRA: QLoRA fine-tuning of a small LLM on defence-tech Q&A

I fine-tuned Qwen2.5-1.5B-Instruct with QLoRA on a Q&A dataset I built from
public Wikipedia articles on defence and aerospace technology.

## Pipeline
1. Collected 26 public Wikipedia articles, split into 674 chunks (~250 words)
2. Generated 450 question-answer pairs from 150 chunks using the base model
3. Cleaned: removed duplicates and too-short/too-long answers (450 -> 373)
4. Manually checked 30 pairs, removed 5 bad ones (~17%)
5. Split: 329 train / 38 test
6. QLoRA (4-bit NF4, LoRA r=16, alpha=32, attention projections, 3 epochs, lr 2e-4)
7. Evaluated ROUGE-L on held-out questions

## Results (38 test questions)
| Model | ROUGE-L |
|---|---|
| Base (4-bit, adapter off) | [BEFORE] |
| Fine-tuned (QLoRA adapter) | 0.332 |

Training loss fell from 3.07 to about 1.0 (see loss screenshots).

## Examples
[paste your 3 before/after examples]

## Limitations
- Training answers were generated automatically by the base model, so the data is noisy
- Test questions come from the same text chunks as training questions, so the test is easier than truly unseen text
- Only ROUGE-L was used, which measures word overlap, not factual correctness
- Small test set (38 questions)

## Next steps
RAG with FAISS, quantization benchmarks (FP16 vs 4-bit), LLM-as-judge evaluation

## Files
notebook.ipynb, defqa_dataset.json, defqa-lora.zip (adapter), loss screenshots

## Author
Venya Rajput
