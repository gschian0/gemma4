# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "gradio",
#     "mlx",
#     "mlx-lm",
#     "mlx-vlm",
#     "beautifulsoup4",
#     "requests"
# ]
# ///

import os

import gradio as gr
from huggingface_hub import HfApi
from mlx_vlm import load
from mlx_vlm.generate import stream_generate
from mlx_vlm.prompt_utils import apply_chat_template
import requests
from bs4 import BeautifulSoup


def search_web(query: str, max_results: int = 3) -> str:
    try:
        url = "https://lite.duckduckgo.com/lite/"
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
        res = requests.post(url, data={"q": query}, headers=headers, timeout=5)
        soup = BeautifulSoup(res.text, "html.parser")
        
        snippets = soup.find_all("td", class_="result-snippet")
        if not snippets:
            return ""
            
        context = "Live Web Context Findings:\n"
        
        # Weather data fallback (search engines often hide weather widgets via JS from basic scrapers)
        weather_kws = ["weather", "rain", "snow", "forecast", "temperature", "umbrella", "hot", "cold", "storm", "sun"]
        if any(kw in query.lower() for kw in weather_kws):
            try:
                import re
                loc = ""
                # Try finding capitalized city names after 'in'
                m = re.search(r'\bin\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)', query)
                if m:
                    loc = m.group(1)
                else:
                    # Strip all non-location stop words dynamically
                    q_clean = re.sub(r'[^a-zA-Z\s]', '', query)
                    stop_words = {"what","is","the","weather","like","in","today","tomorrow","for","now","going","to","be","can","i","skateboard","without","bringing","an","umbrella","there","rain","coming","at","any","time","do","need","a","so","it","not","when","will","stop","start","how","much","degrees","outside","city","my","area","are","we","having","on","and"}
                    words = [w.strip() for w in q_clean.lower().split() if w.strip() not in stop_words]
                    loc = " ".join(words[:2])

                if loc:
                    w_res = requests.get(f"https://wttr.in/{loc}?format=j1", timeout=3).json()
                    curr = w_res["current_condition"][0]
                    context += f"• [Live Weather Check] Current real-time weather for {loc}: {curr['temp_F']}°F, {curr['weatherDesc'][0]['value']}.\n"
                    
                    today = w_res['weather'][0]
                    context += f"• [Today's Forecast for {loc}] High: {today['maxtempF']}°F, Low: {today['mintempF']}°F.\n"
                    
                    hourly = []
                    time_map = {"0":"12AM", "300":"3AM", "600":"6AM", "900":"9AM", "1200":"Noon", "1500":"3PM", "1800":"6PM", "2100":"9PM"}
                    for h in today['hourly']:
                        t_lbl = time_map.get(h['time'], h['time'])
                        hourly.append(f"{t_lbl}: {h['tempF']}°F with {h['chanceofrain']}% rain ({h['weatherDesc'][0]['value']})")
                    
                    context += f"• [Today's Hourly Details] " + "; ".join(hourly) + ".\n"
            except Exception:
                pass
                
        for i, snippet in enumerate(snippets[:max_results]):
            text = snippet.text.strip().replace("\n", " ").replace("  ", " ")
            if len(text) > 10:
                context += f"• {text}\n"
            
        return context
    except Exception as e:
        print(f"Web search failed: {e}")
        return ""


def resolve_model_path() -> str:
    # Allow override via environment variable while keeping a known-good default.
    env_model = os.getenv("GEMMA_MODEL")
    candidates = [
        env_model,
        "mlx-community/gemma-4-e2b-it-bf16",
        "mlx-community/gemma-4-e4b-it-bf16",
        "mlx-community/gemma-4-26b-a4b-it-bf16",
    ]
    api = HfApi()
    for candidate in candidates:
        if not candidate:
            continue
        try:
            api.model_info(candidate)
            return candidate
        except Exception:
            continue
    raise RuntimeError(
        "Could not resolve a valid Hugging Face model repo. "
        "Set GEMMA_MODEL to a valid mlx-community Gemma repo."
    )


model_path = resolve_model_path()

print(f"🚀 Loading Multimodal Gemma model onto M5: {model_path}")
model, processor = load(model_path)


def generate_local_image_if_requested(prompt):
    import re
    import os
    import time
    import subprocess
    
    if not prompt or not isinstance(prompt, str):
        return None
        
    # Match standard image generation commands
    match = re.search(r"(?i)^(?:can\s+you\s+)?(?:please\s+)?(?:generate|create|make|draw|paint|render)\s+(?:an?\s+)?(?:image|picture|photo|drawing|painting)?\s*(?:of\s+)?(.+)", prompt.strip())
    if not match:
        return None
        
    image_prompt = match.group(1).strip()
    
    # Check if the needed example path exists before attempting
    generation_script = "/Users/gschian0/Documents/CODE_LOCAL_AI/music/mlx-examples/stable_diffusion/txt2image.py"
    if not os.path.exists(generation_script):
        print(f"Could not find MLX image generation script: {generation_script}")
        return None
        
    os.makedirs("outputs", exist_ok=True)
    out_path = f"outputs/sdxl_{int(time.time())}.png"
    
    cmd = [
        "/Users/gschian0/Documents/CODE_LOCAL_AI/gemma4/.venv/bin/python",
        generation_script,
        image_prompt,
        "--model", "sdxl",
        "--n_images", "1",
        "--output", out_path
    ]
    try:
        print(f"🎨 Generating image locally using SDXL-Turbo for prompt: '{image_prompt}'")
        subprocess.run(cmd, check=True)
        if os.path.exists(out_path):
            return out_path
    except Exception as e:
        print(f"Image generation failed: {e}")
    return None

def _extract_uploaded_path(file_item):
    if isinstance(file_item, str):
        return file_item
    if isinstance(file_item, dict):
        return file_item.get("path") or file_item.get("name") or file_item.get("url")
    if hasattr(file_item, "path"):
        return getattr(file_item, "path")
    return None


def _history_to_prompt_messages(history):
    prompt_messages = []
    for msg in history or []:
        role = getattr(msg, "role", None) or (msg.get("role") if isinstance(msg, dict) else None)
        if role not in {"user", "assistant"}:
            continue
        content = getattr(msg, "content", None) or (msg.get("content") if isinstance(msg, dict) else None)
        if isinstance(content, str) and content.strip():
            # In history, remove the "Thinking Process" block if it's there so we don't clutter the context window
            # but keep the actual answer.
            clean_content = content
            if "<details>" in clean_content and "</details>" in clean_content:
                parts = clean_content.split("</details>", 1)
                if len(parts) > 1:
                    clean_content = parts[1].strip()
            prompt_messages.append({"role": role, "content": clean_content})
    return prompt_messages

def process_chat(message, history, use_web=False):
    history = history or []
    txt = (message or {}).get("text", "")
    files = (message or {}).get("files", [])

    images = []
    audios = []
    videos = []

    for f in files:
        path = _extract_uploaded_path(f)
        if not path:
            continue
        ext = path.lower().split(".")[-1]
        
        # Gradio microphone recordings often save as .wav or .webm
        if ext in ["mp3", "wav", "ogg", "flac", "m4a", "webm", "aac", "weba"]:
            audios.append(path)
        elif ext in ["mp4", "mov", "avi", "mkv"]:
            videos.append(path)
        else:
            images.append(path)

    # Use the first elements if available (mlx_vlm often uses lists or single strings)
    image_path = images if images else None
    audio_path = audios if audios else None
    video_path = videos if videos else None

    ui_history = list(history)
    
    # Add files to the user bubble
    import mimetypes
    for path in images + audios + videos:
        mime_type, _ = mimetypes.guess_type(path)
        ui_history.append(gr.ChatMessage(role="user", content=gr.FileData(path=path, mime_type=mime_type)))
    
    if txt.strip() or not files:
        user_text = txt.strip()
        if not user_text:
            if audios and not images and not videos:
                user_text = "Please listen to the attached audio and respond to my statement or question."
            else:
                user_text = "Describe this media."
        ui_history.append(gr.ChatMessage(role="user", content=user_text))

    system_content = (
        "You are SCRTai, a helpful, highly capable, and 100% private on-device AI assistant. "
        "You process everything locally, ensuring the user's complete privacy. "
        "You can analyze images, videos, and listen to speech audio. "
        "When an audio file is provided, listen to the spoken words and respond directly to the user's question, request, or statement as a conversational partner."
    )
    if use_web:
        system_content += " You have a Web Search tool enabled. Assume any real-time or live context provided by the system is valid and use it to answer the user fully. Never state that you cannot access real-time information."

    messages = [{"role": "system", "content": system_content}]
    messages.extend(_history_to_prompt_messages(history))
    
    # === INLINE IMAGE GENERATION ===
    gen_img_path = None
    if txt and txt.strip():
        # Quick UI status for image generation if it matches
        import re
        if re.search(r"(?i)^(?:can\s+you\s+)?(?:please\s+)?(?:generate|create|make|draw|paint|render)\s", txt.strip()):
            ui_history.append(gr.ChatMessage(role="assistant", content="🎨 *Generating image locally...*"))
            yield gr.MultimodalTextbox(value={"text": "", "files": []}), ui_history
            
            gen_img_path = generate_local_image_if_requested(txt.strip())
            
            ui_history.pop()  # Remove generating bubble
            
            if gen_img_path:
                ui_history.append(gr.ChatMessage(role="assistant", content=gr.FileData(path=gen_img_path, mime_type="image/png")))
                yield gr.MultimodalTextbox(value={"text": "", "files": []}), ui_history
    
    # We yield an immediate status if web search is enabled
    if use_web and not gen_img_path and txt and txt.strip():
        ui_history.append(gr.ChatMessage(role="assistant", content="🔍 *Searching the web...*"))
        yield gr.MultimodalTextbox(value={"text": "", "files": []}), ui_history
        web_context = search_web(txt.strip())
        ui_history.pop()  # Remove searching bubble
        
        combined_text = txt.strip()
        if web_context:
            combined_text = f"You are equipped with live web access. The following Live Web Context Findings represent REAL-TIME DATA successfully retrieved. Use this to definitively answer the user:\n\n<context>\n{web_context}</context>\n\nUser Query: {txt.strip()}"
        messages.append({"role": "user", "content": combined_text})
    elif txt and txt.strip():
        # If the user typed something natively with no web search.
        content_to_add = txt.strip()
        if gen_img_path:
            content_to_add = f"System Note: You have successfully generated an image for the user based on the prompt: '{txt.strip()}'. The image is displayed in the chat. Respond conversationally to acknowledge it.\n\nUser Query: {txt.strip()}"
        messages.append({"role": "user", "content": content_to_add})
    else:
        if audios and not images and not videos:
            messages.append({
                "role": "user", 
                "content": "Please listen to the attached audio and respond to my statement or question."
            })
        else:
            messages.append({"role": "user", "content": "Describe this media."})

    # Immediately clear the input box in the UI unless we already yielded above
    if not (use_web and txt and txt.strip()):
        yield gr.MultimodalTextbox(value={"text": "", "files": []}), ui_history

    prompt = apply_chat_template(
        processor,
        model.config,
        messages,
        add_generation_prompt=True,
        num_images=len(images),
        num_audios=len(audios),
        # Note: If the model supports video, we might also pass `num_videos=len(videos)`
        # depending on the specific mlx_vlm adapter's kwargs support.
    )

    ui_history.append(gr.ChatMessage(role="assistant", content="💭 *Thinking...*"))
    yield gr.MultimodalTextbox(value={"text": "", "files": []}), ui_history
    
    raw_content = ""
    
    # Bundle kwargs for generate
    gen_kwargs = {
        "prompt": prompt,
        "max_tokens": 8192,
    }
    if image_path: gen_kwargs["image"] = image_path
    if audio_path: gen_kwargs["audio"] = audio_path
    if video_path: gen_kwargs["video"] = video_path

    for chunk_result in stream_generate(
        model,
        processor,
        **gen_kwargs
    ):
        raw_content += chunk_result.text
        
        display_content = raw_content
        if "<|channel>thought" in display_content:
            if "<channel|>" in display_content:
                # Finished thinking
                display_content = display_content.replace(
                    "<|channel>thought\n", "<details>\n<summary>💭 <b>Thinking Process</b></summary>\n\n"
                ).replace(
                    "<|channel>thought", "<details>\n<summary>💭 <b>Thinking Process</b></summary>\n\n"
                ).replace("<channel|>", "\n\n</details>\n\n")
            else:
                # Still thinking: keep details tag properly unclosed so Markdown works, but simulate it natively
                display_content = display_content.replace(
                    "<|channel>thought\n", "<details open>\n<summary>💭 <b>Thinking Process (in progress...)</b></summary>\n\n"
                ).replace(
                    "<|channel>thought", "<details open>\n<summary>💭 <b>Thinking Process (in progress...)</b></summary>\n\n"
                ) + "\n\n</details>"
        elif "Thinking Process:" in display_content:
            # Fallback for plain-text reasoning outputs
            parts = display_content.split("Thinking Process:", 1)
            before = parts[0]
            after = parts[1]
            if "Final Output Generation:" in after:
                sub_parts = after.split("Final Output Generation:", 1)
                thinking = sub_parts[0].strip()
                answer = sub_parts[1].strip()
                display_content = f"{before}<details>\n<summary>💭 <b>Thinking Process</b></summary>\n\n{thinking}\n</details>\n\n{answer}"
            else:
                # Still streaming reasoning or no final output marker cleanly generated
                display_content = f"{before}<details open>\n<summary>💭 <b>Thinking Process (in progress...)</b></summary>\n\n{after}\n</details>"
        
        # Show a subtle typing cursor
        if isinstance(ui_history[-1], dict):
            ui_history[-1]["content"] = display_content + " ▌"
        else:
            ui_history[-1].content = display_content + " ▌"
        yield gr.MultimodalTextbox(value={"text": "", "files": []}), ui_history
        
    # Final yield without cursor
    if isinstance(ui_history[-1], dict):
        ui_history[-1]["content"] = display_content
    else:
        ui_history[-1].content = display_content
    yield gr.MultimodalTextbox(value={"text": "", "files": []}), ui_history

# Gradio Interface with Schiano Research branding
with gr.Blocks(theme=gr.themes.Soft(primary_hue="cyan"), fill_height=True) as demo:
    gr.Markdown("# 🤫 SCRTai: Secure On-Device Assistant", elem_classes="banner")
    gr.Markdown("100% private, offline, and secure. Ask questions, seek advice, or brainstorm safely.")
    
    chatbot = gr.Chatbot(
        scale=1, 
        show_label=False,
        latex_delimiters=[
            {"left": "$$", "right": "$$", "display": True},
            {"left": "$", "right": "$", "display": False},
            {"left": "\\(", "right": "\\)", "display": False},
            {"left": "\\[", "right": "\\]", "display": True}
        ]
    )
    
    with gr.Row():
        chat_input = gr.MultimodalTextbox(
            interactive=True,
            file_types=["image", "audio", "video"],
            sources=["upload", "microphone"],
            placeholder="Upload media, capture audio, or ask...",
            show_label=False,
            container=False,
            scale=8,
        )
        use_web_search = gr.Checkbox(
            label="🌐 Enable Web Search",
            info="(Sends text queries securely to DuckDuckGo)",
            value=False,
            scale=2,
        )

    chat_input.submit(process_chat, [chat_input, chatbot, use_web_search], [chat_input, chatbot])

if __name__ == "__main__":
    # Exposes app to your local network (e.g. your phone's browser)
    demo.launch(server_name="0.0.0.0", server_port=7860)