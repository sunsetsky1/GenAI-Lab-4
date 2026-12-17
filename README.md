# Medical yes/no/maybe question answering

## Task
The model reads a medical question and its research context, and answers yes, no or maybe.

- Dataset: PubMedQA (`qiaojin/PubMedQA`, `pqa_labeled`), split into 700 train, 100 validation, 200 test (stratified, seed 42)
- Model: Qwen2.5-1.5B-Instruct with a LoRA adapter trained with GRPO
- Reward: 1 if the final answer is correct, otherwise 0. The answer is read from the last `Answer: ...` line, or from the first word if there is none.
- Trained model: https://huggingface.co/YOUR_HF_USERNAME/qwen-pubmedqa-grpo

## Results
| Model | Validation accuracy | Test accuracy |
|---|---|---|
| Before training | 0.58 |  |
| After training | 0.79 | 0.63 |

Three trainings of the final setup scored 0.70, 0.68 and 0.79 on validation, so results vary noticeably between runs. The third is the published model.

## Examples (include at least one failure)
| Question | Model answer | True answer | Correct |
|---|---|---|---|
| Does regular walking lower blood pressure in adults with mild hypertension?| yes | yes| correct|
|Does vitamin C supplementation shorten recovery after knee surgery? | no| no |correct
| Is screen time before bed linked to poor sleep in teenagers? |no | maybe | incorrect|


## Demo video
added on github
## How to run
```bash
pip install -r requirements.txt
python app.py
```
Open the link printed in the terminal. A GPU is recommended; CPU works but is slow. The first start downloads the model.

This is a course project, not a medical tool.