# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "mlx",
#     "mlx-lm",
# ]
# ///

from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler  # <--- The missing piece!

model_path = "mlx-community/gemma-4-26b-a4b-it-4bit"

print(f"🚀 Loading {model_path} onto M5 GPU...")
model, tokenizer = load(model_path)

# Ensure the template is set to handle Gemma 4's chat structure
if tokenizer.chat_template is None:
    tokenizer.chat_template = (
        "{% for message in messages %}"
        "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}"
        "{% endfor %}"
        "{% if add_generation_prompt %}"
        "{{ '<|im_start|>assistant\n' }}"
        "{% endif %}"
    )

# Tailoring the prompt to your studio project
messages = [
    {"role": "user", "content": "Explain why a 16.1 third-order ambisonic setup is superior to standard 7.1 for spatial audio immersion in a small studio."}
]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

print("\n--- Generating Response ---\n")

# Correct use of the new sampler API
response = generate(
    model, 
    tokenizer, 
    prompt=prompt, 
    max_tokens=1000, 
    verbose=True,
    sampler=make_sampler(temp=0.7) 
)