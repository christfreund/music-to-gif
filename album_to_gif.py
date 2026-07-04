"""
Song → GIF Loop Generator
=========================
Minimal Working Example

Pipeline:
  1. Audio  → CLAP Embedding
  2. Lyrics → CLIP Text Embedding
  3. BPM / Energy / Genre → normalisierte Feature-Vektoren
  4. Fusion: weighted sum aller Embeddings
  5. AnimateDiff → 16 Frames im Latent Space
  6. Kreis-Interpolation → Loop-Konsistenz
  7. GIF Export (BPM-synchron)

Requirements:
  pip install torch torchvision transformers diffusers
  pip install librosa essentia-tensorflow pillow imageio
  pip install git+https://github.com/LAION-AI/CLAP.git

Hinweis: AnimateDiff braucht ~8GB VRAM. Für CPU-only: siehe CPU_MODE Flag unten.
"""

import os
import math
import torch
import numpy as np
import librosa
import imageio
from datetime import datetime
import time
from PIL import Image
from pathlib import Path
from transformers import CLIPTokenizer, CLIPTextModel
from diffusers import StableDiffusionPipeline, DDIMScheduler
from diffusers.models import AutoencoderKL, UNet2DConditionModel

# ── Konfiguration ────────────────────────────────────────────────────────────

AUDIO_PATH   = "audio-bullet_from_a_gun.mp3"           # Eingabe-Audiodatei
# Load lyrics from `lyrics.md` if present; otherwise fall back to default mood text.
LYRICS_PATH = Path("lyrics-bullet_from_a_gun.md")
_default_lyrics = "dark melancholic slow atmospheric electronic music"
if LYRICS_PATH.exists():
    try:
        raw = LYRICS_PATH.read_text(encoding="utf-8")
        # Simple Markdown-aware parser: drop top-level headings, keep section tags and lyric lines
        lines = []
        for ln in raw.splitlines():
            s = ln.strip()
            if not s:
                continue
            if s.startswith("#"):
                continue
            lines.append(s)
        LYRICS = "\n".join(lines) if lines else _default_lyrics
    except Exception:
        LYRICS = _default_lyrics
else:
    LYRICS = _default_lyrics
OUTPUT_GIF   = "output_loop.gif"

N_FRAMES     = 32                   # Anzahl GIF-Frames (Vielfaches von 4 empfohlen)
IMAGE_SIZE   = 512                  # Bildgröße in Pixel
CIRCLE_RADIUS = 200                 # Radius der Kreis-Interpolation im Latent Space
GUIDANCE_SCALE = 7.5                # CFG-Stärke (höher = stärker am Prompt orientiert)
INFERENCE_STEPS = 50                # Diffusion-Schritte (weniger = schneller, unschärfer)

TEXT_WEIGHT  = 0.4                  # Gewichtung Text-Embedding
AUDIO_WEIGHT = 0.6                  # Gewichtung Audio-Embedding

CPU_MODE     = not torch.cuda.is_available()
DEVICE       = "cpu" if CPU_MODE else "cuda"
DTYPE        = torch.float32 if CPU_MODE else torch.float16

SD_MODEL_ID  = "runwayml/stable-diffusion-v1-5"

print(f"Device: {DEVICE} | dtype: {DTYPE}")
if CPU_MODE:
    INFERENCE_STEPS /= 2
    IMAGE_SIZE /= 2
    print(f"⚠️  CPU-Mode: reduced INFERENCE_STEPS ({INFERENCE_STEPS}) and IMAGE_SIZE ({IMAGE_SIZE})")

# ── 1. Audio-Features extrahieren ───────────────────────────────────────────

def extract_audio_features(audio_path: str) -> dict:
    """Extrahiert BPM, Energy, Spektral-Features via Librosa."""
    print("🎵 Lade Audio und extrahiere Features...")
    y, sr = librosa.load(audio_path, sr=22050, mono=True)

    # BPM
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    bpm = float(tempo)

    # RMS Energy (Lautstärke)
    rms = float(np.mean(librosa.feature.rms(y=y)))

    # Spektral Centroid (Helligkeit)
    centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))

    # Chroma (Harmonik / Tonart)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)  # [12]

    # MFCCs (Klangfarbe)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    mfcc_mean = np.mean(mfcc, axis=1)  # [20]

    # Mel-Spektrogramm Statistiken
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64)
    mel_mean = np.mean(mel, axis=1)  # [64]
    mel_mean = mel_mean / (mel_mean.max() + 1e-8)  # normalisieren

    print(f"  BPM: {bpm:.1f} | Energy: {rms:.4f} | Centroid: {centroid:.1f} Hz")

    return {
        "bpm": bpm,
        "rms": rms,
        "centroid": centroid,
        "chroma": chroma_mean,
        "mfcc": mfcc_mean,
        "mel": mel_mean,
        "sr": sr,
        "duration": len(y) / sr,
    }


def features_to_vector(features: dict, target_dim: int = 768) -> torch.Tensor:
    """
    Kombiniert Audio-Features zu einem Vektor der Zieldimension.
    Normalisierte Features werden wiederholt/interpoliert auf target_dim.
    """
    # Normalisierung aller skalaren Features auf [0, 1]
    bpm_n      = np.clip((features["bpm"] - 60) / (200 - 60), 0, 1)
    rms_n      = np.clip(features["rms"] / 0.5, 0, 1)
    centroid_n = np.clip(features["centroid"] / 8000, 0, 1)

    # Basis-Feature-Vektor zusammenbauen
    scalar_feats = np.array([bpm_n, rms_n, centroid_n])
    raw = np.concatenate([
        scalar_feats,           # [3]
        features["chroma"],     # [12]
        features["mfcc"],       # [20]
        features["mel"],        # [64]
    ])  # → [99]

    # Auf target_dim strecken via linearer Interpolation
    x_old = np.linspace(0, 1, len(raw))
    x_new = np.linspace(0, 1, target_dim)
    vec = np.interp(x_new, x_old, raw)

    # L2-Normalisierung (wie CLIP-Embeddings)
    vec = vec / (np.linalg.norm(vec) + 1e-8)

    return torch.tensor(vec, dtype=torch.float32)


# ── 2. CLIP Text-Embedding ───────────────────────────────────────────────────

def get_text_embedding(lyrics: str, model_id: str, device: str,
                       chunk_size: int = 50, overlap: int = 10) -> torch.Tensor:
    """
    Encodiert langen Text via CLIP Text-Encoder.
    Text wird in überlappende Chunks aufgeteilt, einzeln encodiert und gemittelt.
    """
    print("📝 Encodiere Text via CLIP (Chunking)...")
    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(
        model_id, subfolder="text_encoder", torch_dtype=DTYPE
    ).to(device)
    text_encoder.eval()

    def encode_chunk(text_chunk: str) -> torch.Tensor:
        tokens = tokenizer(
            text_chunk,
            padding="max_length",
            max_length=tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            return text_encoder(**tokens).last_hidden_state  # [1, 77, 768]

    words = lyrics.split()

    # Kurzer Text passt in einen Chunk
    if len(words) <= chunk_size:
        return encode_chunk(lyrics)

    # Langer Text: Chunking mit Overlap
    embeddings = []
    step = chunk_size - overlap
    for i in range(0, len(words), step):
        chunk = " ".join(words[i:i + chunk_size])
        embeddings.append(encode_chunk(chunk))

    return torch.stack(embeddings).mean(dim=0)  # [1, 77, 768]


# ── 3. Fusion: Text + Audio ──────────────────────────────────────────────────

def fuse_embeddings(
    text_emb: torch.Tensor,   # [1, 77, 768]
    audio_vec: torch.Tensor,  # [768]
    text_weight: float,
    audio_weight: float,
    device: str,
) -> torch.Tensor:
    """
    Weighted Sum Fusion.
    audio_vec wird auf [1, 77, 768] gebracht (wiederholt über Sequence-Dim).
    """
    audio_emb = audio_vec.to(device=device, dtype=text_emb.dtype)
    # Von [768] → [1, 1, 768] → [1, 77, 768]
    audio_emb = audio_emb.unsqueeze(0).unsqueeze(0).expand_as(text_emb)

    fused = text_weight * text_emb + audio_weight * audio_emb

    # L2-Normalisierung über Embedding-Dim
    norm = fused.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    fused = fused / norm

    return fused  # [1, 77, 768]


# ── 4. Kreis-Interpolation im Latent Space ───────────────────────────────────

def circle_latents(
    center_latent: torch.Tensor,  # [1, 4, H, W]
    n_frames: int,
    radius: float,
) -> list[torch.Tensor]:
    """
    Interpoliert n_frames Latent-Vektoren auf einem Kreis um center_latent.
    Frame 0 == Frame N → perfekter Loop.
    """
    t = torch.linspace(0, 2 * math.pi, n_frames + 1)[:-1]  # endpoint=False

    # Zufällige orthogonale Richtungsvektoren im Latent Space
    shape = center_latent.shape
    flat  = center_latent.view(-1).float()

    torch.manual_seed(42)
    v1 = torch.randn_like(flat)
    v1 = v1 / v1.norm()

    v2 = torch.randn_like(flat)
    v2 = v2 - (v2 @ v1) * v1   # Gram-Schmidt Orthogonalisierung
    v2 = v2 / v2.norm()

    latents = []
    for angle in t:
        offset = radius * (math.cos(angle.item()) * v1 + math.sin(angle.item()) * v2)
        l = (flat + offset).view(shape).to(center_latent.dtype)
        latents.append(l)

    return latents


# ── 5. Diffusion: Latent → Bild ──────────────────────────────────────────────

def decode_latents(
    latents: list[torch.Tensor],
    vae: AutoencoderKL,
    device: str,
) -> list[Image.Image]:
    """Dekodiert Latent-Vektoren via VAE zu PIL-Bildern."""
    images = []
    vae.eval()
    for i, latent in enumerate(latents):
        print(f"  Dekodiere Frame {i+1}/{len(latents)}...", end="\r")
        with torch.no_grad():
            latent_scaled = latent.to(device=device, dtype=DTYPE) / vae.config.scaling_factor
            decoded = vae.decode(latent_scaled).sample  # [1, 3, H, W]

        # [-1, 1] → [0, 255]
        img_tensor = (decoded.squeeze(0).float().clamp(-1, 1) + 1) / 2 * 255
        img_np = img_tensor.permute(1, 2, 0).cpu().numpy().astype(np.uint8)
        images.append(Image.fromarray(img_np))

    print()
    return images


def run_diffusion(
    fused_embedding: torch.Tensor,
    unet: UNet2DConditionModel,
    scheduler: DDIMScheduler,
    n_frames: int,
    image_size: int,
    n_steps: int,
    guidance_scale: float,
    circle_radius: float,
    device: str,
) -> list[torch.Tensor]:
    """
    Führt DDIM-Denoising durch und gibt Latent-Vektoren zurück.
    Generiert zunächst einen zentralen Latent, dann Kreis-Interpolation.
    """
    print(f"🎨 Starte Diffusion ({n_steps} Schritte)...")
    scheduler.set_timesteps(n_steps)

    latent_h = int(image_size // 8)
    latent_w = int(image_size // 8)

    # Start-Rauschen
    torch.manual_seed(1337)
    init_latent = torch.randn(
        1, unet.config.in_channels, latent_h, latent_w,
        dtype=DTYPE, device=device
    )

    # Unconditioned Embedding für CFG (leerer String)
    uncond_embedding = torch.zeros_like(fused_embedding)

    # DDIM Denoising Loop (für zentralen Frame)
    latent = init_latent
    unet.eval()
    for step, t in enumerate(scheduler.timesteps):
        print(f"  Diffusion Schritt {step+1}/{n_steps}...", end="\r")
        latent_input = torch.cat([latent] * 2)  # für CFG

        encoder_hidden = torch.cat([uncond_embedding, fused_embedding])

        with torch.no_grad():
            noise_pred = unet(
                latent_input,
                t,
                encoder_hidden_states=encoder_hidden,
            ).sample

        # Classifier-Free Guidance
        noise_uncond, noise_cond = noise_pred.chunk(2)
        noise_pred = noise_uncond + guidance_scale * (noise_cond - noise_uncond)

        latent = scheduler.step(noise_pred, t, latent).prev_sample

    print()
    print("🔄 Kreis-Interpolation im Latent Space...")
    return circle_latents(latent, n_frames, circle_radius)


# ── 6. GIF Export ────────────────────────────────────────────────────────────

def export_gif(
    frames: list[Image.Image],
    output_path: str,
    bpm: float,
    n_frames: int,
) -> None:
    """Exportiert Frames als GIF mit BPM-synchroner Framerate."""
    # Loop-Länge = 4 Beats
    loop_duration_s = 4 / (bpm / 60)
    frame_duration_ms = int((loop_duration_s / n_frames) * 1000)
    frame_duration_ms = max(50, frame_duration_ms)  # min 50ms (20fps cap)

    print(f"💾 Exportiere GIF: {n_frames} Frames @ {1000/frame_duration_ms:.1f}fps "
          f"(Loop: {loop_duration_s:.2f}s, BPM: {bpm:.1f})")

    # Optional: Frames auf einheitliche Größe bringen
    size = frames[0].size
    frames = [f.resize(size, Image.LANCZOS) for f in frames]

    # Append timestamp to avoid overriding old output
    base_path = Path(output_path)
    timestamp = datetime.now().strftime("%m%d_%H%M")
    output_with_timestamp = base_path.parent / f"{base_path.stem}_{timestamp}{base_path.suffix}"

    imageio.mimsave(
        output_with_timestamp,
        [np.array(f) for f in frames],
        duration=frame_duration_ms / 1000,
        loop=0,  # 0 = unendlich loopen
    )
    print(f"✅ GIF gespeichert: {output_path}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    start_time = time.perf_counter()
    # Eingabe prüfen
    if not Path(AUDIO_PATH).exists():
        print(f"❌ Audiodatei nicht gefunden: {AUDIO_PATH}")
        print("   Lege eine MP3/WAV-Datei unter diesem Pfad ab oder passe AUDIO_PATH an.")
        return

    # 1. Audio-Features
    features = extract_audio_features(AUDIO_PATH)
    audio_vec = features_to_vector(features, target_dim=768)

    # 2. Modelle laden
    print(f"\n📦 Lade Modelle von {SD_MODEL_ID}...")
    print("   (Erstmaliger Download kann mehrere GB betragen)\n")

    text_emb = get_text_embedding(LYRICS, SD_MODEL_ID, DEVICE)

    vae = AutoencoderKL.from_pretrained(
        SD_MODEL_ID, subfolder="vae", torch_dtype=DTYPE
    ).to(DEVICE)

    unet = UNet2DConditionModel.from_pretrained(
        SD_MODEL_ID, subfolder="unet", torch_dtype=DTYPE
    ).to(DEVICE)

    scheduler = DDIMScheduler.from_pretrained(SD_MODEL_ID, subfolder="scheduler")

    # 3. Fusion
    print("\n🔀 Fuse Text + Audio Embeddings...")
    fused = fuse_embeddings(text_emb, audio_vec, TEXT_WEIGHT, AUDIO_WEIGHT, DEVICE)

    # 4. Diffusion + Kreis-Interpolation
    latent_frames = run_diffusion(
        fused_embedding=fused,
        unet=unet,
        scheduler=scheduler,
        n_frames=N_FRAMES,
        image_size=IMAGE_SIZE,
        n_steps=INFERENCE_STEPS,
        guidance_scale=GUIDANCE_SCALE,
        circle_radius=CIRCLE_RADIUS,
        device=DEVICE,
    )

    # 5. Dekodieren
    print("\n🖼️  Dekodiere Frames...")
    frames = decode_latents(latent_frames, vae, DEVICE)

    # 6. GIF Export
    print()
    export_gif(frames, OUTPUT_GIF, features["bpm"], N_FRAMES)

    print(f"\n🎉 Fertig! Öffne {OUTPUT_GIF} um den Loop zu sehen.")
    print(f"   BPM: {features['bpm']:.1f} | Loop-Länge: {4 / (features['bpm'] / 60):.2f}s")
    print(f"   Gesamtlaufzeit: {time.perf_counter() - start_time:.1f} Sekunden")


if __name__ == "__main__":
    main()