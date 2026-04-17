# SCRTai: Secure On-Device Assistant 🤫

A 100% private, offline, and secure multimodal AI assistant powered by Google's Gemma 4 framework and Apple's MLX running locally on your M-series Mac.

## Core Features
- **Multimodal Chat (Text/Image/Audio)**: Chat naturally with speech files, pictures, or text right in the unified interface.
- **On-Device Image Generation**: Type requests like *"generate an image of a red sports car"* or *"draw a cute dog"* to seamlessly generate visuals offline using SDXL-Turbo. Images appear right inside your chat box.
- **Real-Time Web Knowledge**: Optional "Enable Web Search" toggle hooks the agent into live events and weather via DuckDuckGo, extracting structured RAG context.
- **Math Formatting**: Built-in LaTeX and KaTeX formatting for advanced equations (`$$` and `\\[`).
- **Memory Context Management**: "Thinking Process" loops intelligently collapse inside `<details>` tags to prevent UI clutter while maintaining conversational history.

---

## 🧠 Technologies Built On

- **[`uv`](https://github.com/astral-sh/uv)**: An incredibly fast Python package installer and virtual environment manager written in Rust. **Why use it?** Machine learning projects often require heavy, specific library versions that can pollute your global Mac system and cause conflicts ("dependency hell"). `uv` prevents this by automatically siloing all dependencies into an invisible local `.venv` folder. This keeps your Mac pristine and cleanly uninstalls just by deleting the project folder.
- **[Gradio](https://www.gradio.app/)**: An open-source Python framework used to rapidly build web UIs for AI models. **Why use it?** Instead of writing complex frontend HTML/CSS/React code, Gradio allows us to spin up a fully capable, responsive chatbot UI purely in Python. It natively handles drag-and-drop file uploads, audio microphone recording, chat history state, LaTeX math rendering, and inline image streaming. 

---

## 🚀 Installation & Setup

### 1. Install `uv`
If you haven't installed `uv` on your Mac yet, you can do so by running the official installer in your terminal:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```
*Alternatively, you can install it via Homebrew:*
```bash
brew install uv
```

### 2. Enter the Directory
```bash
cd ~/Documents/CODE_LOCAL_AI/gemma4
```

### 3. Run the App
To run the assistant, you simply use the `uv run` command. `uv` will automatically read your project's dependencies, construct an isolated virtual environment, download `mlx-vlm` and `Gradio`, and launch the app—all in seconds!

```bash
uv run gemma_chat.py
```

### 4. Open the Interface
Once the model vectors are loaded into your Mac's unified memory, the terminal will print a **Local URL** (usually `http://127.0.0.1:7860`). Click or copy this link into your web browser.

---

## 🎨 Usage Guide

- **Standard Prompting**: Just type normally. The assistant retains conversational context until you restart the server.
- **Attaching Media**: Use the paperclip icon or drag-and-drop `.jpg`, `.png`, `.wav`, or `.mp3` files directly onto the input box. You can pair images with text (ex: *"Describe this picture"* or *"Listen to my voice instruction"*).
- **Inline Image Generation**: The AI is programmed to intercept specific verbs. To generate photos, start your prompt with phrases like:
  - *"Can you please generate an image of..."*
  - *"Draw a..."* 
  - *"Make a picture of..."*
  - *"Paint a..."*
- **Live Search**: Check the **"Enable Web Search"** widget in the bottom right corner when you need the AI to check live events, weather forecasts, or factual queries.

*Everything stays securely on your device.*
