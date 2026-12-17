import re

import gradio as gr
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
# Change this to your Hugging Face username
ADAPTER = "sunsetsky/qwen-pubmedqa-grpo"

# These prompts must match the ones used in training
SYSTEM = ("Answer the medical question using the context. "
          "Explain in at most two sentences. The last line must be exactly "
          "Answer: yes, Answer: no, or Answer: maybe, with no quotes or bold.")
INSTRUCTION = ("Explain briefly, then finish with a final line written exactly as "
               "'Answer: yes', 'Answer: no' or 'Answer: maybe'.")

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32
tok = AutoTokenizer.from_pretrained(BASE)
base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=dtype).to(device)
model = PeftModel.from_pretrained(base, ADAPTER).eval()


def extract(text):
    text = text.lower().replace("*", "").replace("'", "")
    found = re.findall(r"answer:\s*(yes|no|maybe)\b", text)
    if found:
        return found[-1]
    start = re.match(r"\s*(yes|no|maybe)\b", text)
    return start.group(1) if start else None


def answer(question, context):
    if not question.strip() or not context.strip():
        return "Enter both a question and a context.", ""
    user = f"Context:\n{context}\n\nQuestion: {question}\n\n{INSTRUCTION}"
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": user}]
    inputs = tok.apply_chat_template(
        messages, add_generation_prompt=True,
        return_tensors="pt", return_dict=True).to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
    text = tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    label = extract(text)
    return (label.capitalize() if label else "No clear answer"), text


demo = gr.Interface(
    fn=answer,
    inputs=[gr.Textbox(label="Medical question", lines=2),
            gr.Textbox(label="Context (research abstract)", lines=10)],
    outputs=[gr.Textbox(label="Answer"), gr.Textbox(label="Model output", lines=8)],
    title="PubMedQA: yes, no or maybe",
    description="A course project. It can be wrong and is not medical advice.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch(share=True)
