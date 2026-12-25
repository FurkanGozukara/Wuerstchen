<!-- SECOURSES:START -->
<div align="center">

# Würstchen V2 Text to Image App: Fast 1024x1024 Images on Your PC

**A Gradio app for the Würstchen V2 diffusion model with live previews, automatic saving and a Windows installer that sets up the libraries and about 11 GB of models.**

<a href="https://www.patreon.com/posts/89265135"><img src="https://img.shields.io/badge/Patreon-Get%20the%20files-F96854?style=for-the-badge&amp;logo=patreon&amp;logoColor=white" alt="Würstchen Auto Windows Installer: Fast Diffusion for Image Generation"></a>
<a href="https://furkangozukara.com/apps/wurstchen-auto-windows-installer-fast-diffusion-for-image-generation/"><img src="https://img.shields.io/badge/Guide-furkangozukara.com-0EA5E9?style=for-the-badge&amp;logo=readthedocs&amp;logoColor=white" alt="Guide on furkangozukara.com"></a>
<a href="https://www.youtube.com/@SECourses"><img src="https://img.shields.io/badge/YouTube-SECourses-C50C0C?style=for-the-badge&amp;logo=youtube&amp;logoColor=white" alt="SECourses video tutorial on YouTube"></a>
<a href="https://discord.com/servers/software-engineering-courses-secourses-772774097734074388"><img src="https://img.shields.io/badge/Discord-Community-5865F2?style=for-the-badge&amp;logo=discord&amp;logoColor=white" alt="SECourses Discord community"></a>

</div>

> [!IMPORTANT]
> **Made for SECourses Patreon members.** Get the 1-click installer, the files and every update from this Patreon post: **[Würstchen Auto Windows Installer: Fast Diffusion for Image Generation](https://www.patreon.com/posts/89265135)**
>
> Not a member, or want to use it in another way? Ask me through [the About page of furkangozukara.com](https://furkangozukara.com/about/).
>
> Built on: [dome272/Wuerstchen](https://github.com/dome272/Wuerstchen)

Würstchen is a text-to-image model that works in a very small latent space, which makes 1024x1024 images faster than SDXL. This repository holds the Gradio app that SECourses uses to run it on Windows and in the cloud.

Würstchen V2 is from 2023, and Stable Cascade was later built on the same architecture. For everyday image generation today, start with the [SwarmUI installer and model downloader](https://www.patreon.com/posts/114517862).

## What you get

- Shows a preview while the first stage is still running.
- Saves every image in the `outputs` folder with a running number.
- Creates up to 20 images per prompt, with separate steps and guidance for the prior and the decoder.
- `--share` gives a public Gradio link, and the environment variable `ENABLE_CPU_OFFLOAD=1` moves idle models to system memory.

## Files in this repository

| File | Purpose |
| --- | --- |
| `wuerstchen_app.py` | The app that the Windows installer starts. It saves each image and accepts `--share`. |
| `wuerstchen_app2.py` | An earlier version without automatic saving. The Google Colab notebook starts this one. |
| `previewer/modules.py` | The small network that turns the latents into preview images. |
| `wuerstchen_requirements.txt` | Pinned versions of Torch, diffusers, transformers, xFormers and Gradio. |
| `style.css`, `share_btn.py` | The look of the page and the share button of the original demo. |

## Run it by hand

Use Python 3.10 on a PC with an NVIDIA GPU:

```bash
git clone https://github.com/FurkanGozukara/Wuerstchen
cd Wuerstchen
python -m venv venv
venv\Scripts\activate
pip install -r wuerstchen_requirements.txt
python wuerstchen_app.py
```

The interface started as a Hugging Face Space ([configuration reference](https://huggingface.co/docs/hub/spaces-config-reference)). More tutorials are on the [SECourses YouTube channel](https://www.youtube.com/SECourses).

## 📖 Guides on furkangozukara.com

- [Würstchen Auto Windows Installer: Fast Diffusion for Image Generation](https://furkangozukara.com/apps/wurstchen-auto-windows-installer-fast-diffusion-for-image-generation/): Würstchen is a fast diffusion model that makes 1024x1024 images faster than SDXL; this auto installer sets it up on Windows and saves images automatically.
- [Best Local AI Image Model 2026: 6 Tested on Text, Edits and VRAM](https://furkangozukara.com/guides/best-local-ai-image-model/): Six open image models on 11 poster and photo-edit jobs: seconds, peaks, text errors, side-by-side outputs, a pick per GPU from 8 to 32 GB, free ComfyUI steps.
- [SwarmUI Install Guide: ComfyUI Backend, Presets and the Model Downloader](https://furkangozukara.com/guides/swarmui-install-guide-presets-model-downloader/): SwarmUI install guide for Windows: set up the ComfyUI backend, import 105 ready presets and download models in one-click bundles with the model downloader.
- [AI Image Generation and Editing Apps](https://furkangozukara.com/topics/ai-image/): Text-to-image and image editing apps and guides: Qwen Image, FLUX, HiDream, SANA, Forge, Automatic1111, InstantID, IC-Light, background removal and more.

## 🧩 Related SECourses apps and posts

- **[Stable Cascade 1-Click Installer & Gradio App With 275 Styles](https://www.patreon.com/posts/98410661)**: Stable Cascade, the model Stability AI released in February 2024, in an advanced Gradio app with 275 styles, multi-line prompts and FP8 mode for 5 GB VRAM. ([guide](https://furkangozukara.com/apps/stable-cascade-1-click-installer-gradio-app-with-275-styles/))
- **[Würstchen Google Colab Notebook: Fast Diffusion Image Generation](https://www.patreon.com/posts/89280042)**: Würstchen fast diffusion text-to-image model in a Google Colab notebook: upload it, pick a T4 GPU, run the cells and open the Gradio link to generate images. ([guide](https://furkangozukara.com/apps/wurstchen-google-colab-notebook-fast-diffusion-image-generation/))
- **[SwarmUI Auto Installer & Ultimate Image and Video Model Downloader](https://www.patreon.com/posts/114517862)**: SwarmUI auto installer with extensions plus a unified AI models downloader for SwarmUI, ComfyUI, Automatic1111 and Forge, with 105 ready SwarmUI presets. ([guide](https://furkangozukara.com/apps/swarmui-auto-installer-ultimate-image-and-video-model-downloader/))

## ❓ Questions and answers

**Where is the Würstchen auto installer?**

The installer of this repo is in the [Würstchen post on Patreon](https://www.patreon.com/posts/auto-windows-for-89265135). It creates its own virtual environment.

**How large are the Würstchen models?**

About 11 GB in total. They download into the Hugging Face cache folder on the first run.

**Can I run Würstchen in Google Colab?**

Yes. The [Würstchen Colab notebook post](https://www.patreon.com/posts/89280042) has a notebook for a T4 GPU.

**Which one should I try, Würstchen or Stable Cascade?**

Stable Cascade is the newer model from the same family, and its [SECourses app](https://www.patreon.com/posts/98410661) has 275 styles and lower VRAM modes.

## 🔗 SECourses links

[Patreon](https://www.patreon.com/c/SECourses) · [furkangozukara.com](https://furkangozukara.com/) · [YouTube](https://www.youtube.com/@SECourses) · [Discord](https://discord.com/servers/software-engineering-courses-secourses-772774097734074388) · [Stable Diffusion and generative AI hub](https://github.com/FurkanGozukara/Stable-Diffusion) · [About Dr. Furkan Gözükara](https://furkangozukara.com/about/)

<!-- SECOURSES:END -->
