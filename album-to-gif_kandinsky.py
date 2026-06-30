"""
Album → GIF Loop Generator (Kandinsky 2.1)
==========================================
Vier Inputs:
  1. Album-Cover (Bild)        → CLIP ViT-B/32 Image-Encoder → Ellipsen-Zentrum
  2. Lyrics (Markdown)         → LLM-Summary → CLIP ViT-B/32 Text → Achse A
  3. Genius-Annotations (.md)  → LLM-Summary → CLIP ViT-B/32 Text → Achse B
  4. Audio (.mp3)              → wav2clip (ViT-B/32) → moduliert Radius & Tempo

Alle Embeddings: nativ 512-dim CLIP ViT-B/32 Space — kein Padding, kein Mismatch.

Generator: Kandinsky 2.1
  - wurde explizit auf CLIP ViT-B/32 Image-Embeddings [512] trainiert
  - nimmt image_embeds direkt entgegen, kein Text-Conditioning nötig
  - Decoder: Image-Embedding → Bild (64×64 Latent, dann Upsampling auf 512×512)

Pipeline pro Frame:
  1. Ellipsen-Punkt [512] berechnen
  2. Kandinsky Decoder: prior embedding + fixes Rauschen → Bild
  3. 16 Frames → GIF (BPM-synchrone Framerate)

Requirements:
  pip install torch torchvision transformers diffusers accelerate
  pip install librosa pillow imageio numpy requests
  pip install wav2clip
"""

import os
import re
import math
import time
import random
import torch
import numpy as np
import librosa
import imageio
import requests
from pathlib import Path
from datetime import datetime
from PIL import Image
from transformers import (
    CLIPTokenizer,
    CLIPTextModel,
    CLIPImageProcessor,
    CLIPVisionModelWithProjection,
)
from diffusers import (
    KandinskyPipeline,
)

# ── Konfiguration ─────────────────────────────────────────────────────────────

COVER_PATH          = "Skepta-Ignorance_Is_Bliss.png"
LYRICS_MD_PATH      = "lyrics-bullet_from_a_gun.md"
ANNOTATIONS_MD_PATH = "annotations-bullet_from_a_gun.md"
AUDIO_PATH          = "bullet_from_a_gun-Skepta.mp3"
OUTPUT_GIF          = "output_loop.gif"

# Kandinsky 2.1 Modelle
KANDINSKY_DECODER_ID = "kandinsky-community/kandinsky-2-1"

# CLIP ViT-B/32 — gleicher Space wie wav2clip
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"   # → 512 dim

N_FRAMES         = 16
IMAGE_SIZE       = 512
DECODER_STEPS    = 25    # Kandinsky Decoder Denoising-Schritte
GUIDANCE_SCALE   = 4.0   # Kandinsky empfiehlt niedrigere Werte als SD (~4)

BASE_RADIUS      = 0.9
RADIUS_AUDIO_MOD = 0.6
TEMPO_AUDIO_MOD  = 0.7

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL   = "gemini-2.5-flash"
GEMINI_API_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"

CPU_MODE = not torch.cuda.is_available()
DEVICE   = "cpu" if CPU_MODE else "cuda"
DTYPE    = torch.float32 if CPU_MODE else torch.float16

if CPU_MODE:
    print("⚠️  CPU-Modus: reduziere Steps für akzeptable Laufzeit")
    DECODER_STEPS = 5
    IMAGE_SIZE    = 256

print(f"Device: {DEVICE} | dtype: {DTYPE}")


# ── 1. LLM-Zusammenfassung via Gemini ─────────────────────────────────────────

def summarize_with_llm(text: str, focus: str, max_retries: int = 5) -> str:
    """
    Fasst langen Text via Google Gemini Free-Tier auf ~50 Wörter zusammen.
    API-Key kostenlos unter https://aistudio.google.com/apikey
    """
    if not GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY nicht gesetzt. Kostenlosen Key holen unter "
            "https://aistudio.google.com/apikey und via "
            "export GEMINI_API_KEY='AIza...' setzen."
        )

    prompt = f"""Summarize the emotional and visual essence of the following {focus} in
exactly around 50 words. Focus on mood, imagery, atmosphere, and visual metaphors —
not plot or literal events. Output ONLY the summary, no preamble, no quotation marks.

{focus.upper()}:
{text[:6000]}
"""

    for attempt in range(max_retries):
        response = requests.post(
            GEMINI_API_URL,
            headers={"x-goog-api-key": GEMINI_API_KEY, "Content-Type": "application/json"},
            json={
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"maxOutputTokens": 200, "temperature": 0.7},
            },
            timeout=60,
        )

        if response.status_code in (429, 503):
            wait = (2 ** attempt) + random.uniform(0, 1)
            print(f"⚠️  {response.status_code} – Gemini überlastet. "
                  f"Retry {attempt+1}/{max_retries} in {wait:.1f}s...")
            time.sleep(wait)
            continue

        response.raise_for_status()
        data = response.json()
        try:
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()
        except (KeyError, IndexError):
            raise RuntimeError(f"Unerwartetes Gemini-Response-Format: {data}")

    raise RuntimeError(f"Gemini API nach {max_retries} Versuchen nicht erreichbar.")


def strip_markdown(md_text: str) -> str:
    text = re.sub(r"^#+\s*", "", md_text, flags=re.MULTILINE)
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"\*(.+?)\*", r"\1", text)
    text = re.sub(r"^>\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"\[(.+?)\]\(.+?\)", r"\1", text)
    text = re.sub(r"`{1,3}.+?`{1,3}", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_md(path: str) -> str:
    return strip_markdown(Path(path).read_text(encoding="utf-8"))


# ── 2. CLIP ViT-B/32 Encoder (Text + Bild, nativ 512-dim) ────────────────────

class ClipEncoder:
    """
    Einheitlicher CLIP ViT-B/32 Encoder für Text und Bilder.
    Output: gepoolte Embeddings [512] — nativ kompatibler Space mit wav2clip.
    """

    def __init__(self, clip_model_id: str, device: str, dtype: torch.dtype):
        self.device = device
        self.dtype  = dtype

        # Text-Encoder
        self.tokenizer    = CLIPTokenizer.from_pretrained(clip_model_id)
        self.text_encoder = CLIPTextModel.from_pretrained(
            clip_model_id, torch_dtype=dtype
        ).to(device)
        self.text_encoder.eval()

        # Bild-Encoder
        self.img_processor = CLIPImageProcessor.from_pretrained(clip_model_id)
        self.img_encoder   = CLIPVisionModelWithProjection.from_pretrained(
            clip_model_id, torch_dtype=dtype
        ).to(device)
        self.img_encoder.eval()

    def encode_text(self, text: str) -> torch.Tensor:
        """Text → gepooltes Embedding [512] via EOS-Token-Konvention."""
        tokens = self.tokenizer(
            text,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            output  = self.text_encoder(**tokens)
            hidden  = output.last_hidden_state          # [1, 77, 512]
            eos_idx = tokens["input_ids"].argmax(dim=-1)
            pooled  = hidden[0, eos_idx[0]]             # [512]

        return pooled.float()

    def encode_image(self, image_path: str) -> torch.Tensor:
        """Bild → gepooltes Embedding [512] via CLIP Vision Projection."""
        image  = Image.open(image_path).convert("RGB")
        inputs = self.img_processor(images=image, return_tensors="pt").to(self.device)

        with torch.no_grad():
            output = self.img_encoder(**inputs)
            pooled = output.image_embeds[0]             # [512]

        return pooled.float()


# ── 3. wav2clip Audio-Encoder (nativ 512-dim, gleicher Space wie CLIP ViT-B/32)

def encode_audio_wav2clip(audio_path: str, device: str) -> torch.Tensor:
    """Vollständiges Audio → wav2clip Embedding [512]."""
    import wav2clip
    print("🎵 Encodiere Audio via wav2clip...")
    model = wav2clip.get_model(device=device)
    audio, _ = librosa.load(audio_path, sr=16000, mono=True)
    emb = wav2clip.embed_audio(audio, model)
    return torch.tensor(emb[0], dtype=torch.float32)


def encode_audio_segments_wav2clip(
    audio_path: str, n_segments: int, device: str
) -> tuple[torch.Tensor, np.ndarray]:
    """
    Audio in n_segments aufteilen → Embeddings [n_segments, 512]
    und normalisierte RMS-Energien [n_segments] für Ellipsen-Modulation.
    """
    import wav2clip
    print(f"🎵 Encodiere {n_segments} Audio-Segmente via wav2clip...")
    model = wav2clip.get_model(device=device)
    audio, _ = librosa.load(audio_path, sr=16000, mono=True)

    seg_len    = len(audio) // n_segments
    embeddings = []
    energies   = []

    for i in range(n_segments):
        start   = (i-0.5) * seg_len
        end     = start + 1.5 * seg_len
        segment = audio[max(0, int(start)) : min(int(end), len(audio))]

        emb = wav2clip.embed_audio(segment, model)
        embeddings.append(torch.tensor(emb[0], dtype=torch.float32))
        energies.append(float(np.sqrt(np.mean(segment.astype(float) ** 2))))

    energies = np.array(energies)
    energies = (energies - energies.min()) / (energies.max() - energies.min() + 1e-8)

    return torch.stack(embeddings), energies


def get_bpm(audio_path: str) -> float:
    y, sr = librosa.load(audio_path, sr=22050, mono=True)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    return float(tempo)


# ── 4. Ellipsen-Geometrie ─────────────────────────────────────────────────────

def build_ellipse_points(
    center:        torch.Tensor,   # [512]
    axis_a:        torch.Tensor,   # [512] Lyrics-Richtung
    axis_b:        torch.Tensor,   # [512] Annotations-Richtung
    n_frames:      int,
    base_radius:   float,
    audio_energies: np.ndarray,    # [n_frames] normalisiert [0,1]
    radius_mod:    float,
    tempo_mod:     float,
) -> list[torch.Tensor]:
    """
    n_frames Punkte auf einer Ellipse um center.
    Achse A: Lyrics-Richtung (Hauptachse)
    Achse B: Annotations-Richtung (Gram-Schmidt orthogonalisiert)
    Audio-Energie moduliert Radius und Winkel-Spacing pro Frame.
    Frame 0 == Frame N → geschlossener Loop.
    """
    a_norm = axis_a / (axis_a.norm() + 1e-8)
    b_norm = axis_b / (axis_b.norm() + 1e-8)

    # Gram-Schmidt: b orthogonal zu a machen
    b_orth = b_norm - (b_norm @ a_norm) * a_norm
    b_orth = b_orth / (b_orth.norm() + 1e-8)

    # Tempo-Modulation: ungleichmäßiges Winkel-Spacing
    weights    = 1.0 + tempo_mod * (audio_energies - 0.5) * 2
    weights    = np.clip(weights, 0.2, 3.0)
    cumulative = np.cumsum(weights)
    cumulative = cumulative / cumulative[-1] * 2 * math.pi
    t_values   = np.concatenate([[0.0], cumulative[:-1]])

    points = []
    for i, t in enumerate(t_values):
        energy = audio_energies[i]
        radius = base_radius * (1.0 + radius_mod * (energy - 0.5) * 2)
        radius = max(0.1, radius)
        point  = center + radius * (math.cos(t) * a_norm + math.sin(t) * b_orth)
        points.append(point)

    return points


# ── 5. Kandinsky 2.1 Generierung ──────────────────────────────────────────────

def load_kandinsky(device: str, dtype: torch.dtype):
    """Lädt nur den Decoder – Prior wird übersprungen."""
    print(f"📦 Lade Kandinsky Decoder ({KANDINSKY_DECODER_ID})...")
    decoder = KandinskyPipeline.from_pretrained(
        KANDINSKY_DECODER_ID, torch_dtype=dtype
    ).to(device)
    return decoder



def generate_frame_kandinsky(
    clip_embedding:  torch.Tensor,      # [512] Ellipsen-Punkt
    decoder:         KandinskyPipeline,
    fixed_noise:     torch.Tensor,      # [1, 4, H, W] fixes Rauschen
    decoder_steps:   int,
    guidance_scale:  float,
    image_size:      int,
    device:          str,
    dtype:           torch.dtype,
) -> Image.Image:
    """
    Generiert ein einzelnes Frame via Kandinsky 2.1.
 
    Der Prior wird übersprungen: KandinskyPriorPipeline.__call__ akzeptiert
    nur Text-Prompts, keine Image-Embeddings direkt. Der Decoder dagegen
    nimmt image_embeds [1, 512] direkt entgegen — genau was wir brauchen.

    Kandinsky 2.1 erwartet zwingend einen prompt-String — wir übergeben ""
    (leeren String). Das ist laut offizieller Doku explizit erlaubt,
    z.B. beim Interpolations-Workflow: 'prompt can be left empty'.
    Die eigentliche Steuerung passiert vollständig über image_embeds [512].
 
    Unsere Ellipsen-Punkte [512] werden direkt als image_embeds übergeben.
    negative_image_embeds: Null-Vektor als neutrale Gegenrichtung für CFG.
 
    fixes Rauschen (latents) → alle Frames haben dieselbe räumliche Grundstruktur,
    nur das Embedding-Conditioning variiert entlang der Ellipse.

    """
    image_embeds = clip_embedding.unsqueeze(0).to(device=device, dtype=dtype)  # [1, 512]
    neg_embeds   = torch.zeros_like(image_embeds)                               # [1, 512]
 
    # Fixes Rauschen auf Decoder-Latent-Größe zuschneiden
    # Kandinsky Decoder arbeitet intern mit 64×64 Latents (unabhängig von image_size)
    noise = fixed_noise[:, :, :64, :64].to(device=device, dtype=dtype)
 
    with torch.no_grad():
        result = decoder(
            prompt="",
            image_embeds=image_embeds,
            negative_image_embeds=neg_embeds,
            height=image_size,
            width=image_size,
            num_inference_steps=decoder_steps,
            guidance_scale=guidance_scale,
            latents=noise,
        )
 
    return result.images[0]



# ── 6. GIF Export ─────────────────────────────────────────────────────────────

def export_gif(
    frames: list[Image.Image], output_path: str, bpm: float, n_frames: int
) -> None:
    loop_duration_s = 4 / (bpm / 60)
    frame_ms = max(50, int((loop_duration_s / n_frames) * 1000))

    print(f"💾 Exportiere GIF: {n_frames} Frames @ {1000/frame_ms:.1f}fps "
          f"(Loop: {loop_duration_s:.2f}s, BPM: {bpm:.1f})")
    
    # Append timestamp to avoid overriding old output
    base_path = Path(output_path)
    timestamp = datetime.now().strftime("%m%d_%H%M")
    output_with_timestamp = base_path.parent / f"{base_path.stem}_{timestamp}{base_path.suffix}"

    imageio.mimsave(
        output_with_timestamp,
        [np.array(f) for f in frames],
        duration=frame_ms / 1000,
        loop=0,
    )
    print(f"✅ GIF gespeichert: {output_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    for path, label in [
        (COVER_PATH, "Cover"),
        (LYRICS_MD_PATH, "Lyrics"),
        (ANNOTATIONS_MD_PATH, "Annotations"),
        (AUDIO_PATH, "Audio"),
    ]:
        if not Path(path).exists():
            print(f"❌ {label} nicht gefunden: {path}")
            return

    # ── CLIP ViT-B/32 Encoder laden ──
    print("📦 Lade CLIP ViT-B/32...")
    clip = ClipEncoder(CLIP_MODEL_ID, DEVICE, DTYPE)

    # ── Input 1: Cover → CLIP Image Embedding [512] ──
    print("\n🖼️  Encodiere Cover...")
    cover_embedding = clip.encode_image(COVER_PATH)          # [512]

    # ── Input 2: Lyrics → LLM-Summary → CLIP Text Embedding [512] ──
    print("\n📝 Fasse Lyrics zusammen...")
    lyrics_raw     = load_md(LYRICS_MD_PATH)
    lyrics_summary = summarize_with_llm(lyrics_raw, focus="song lyrics")
    print(f"   → {lyrics_summary}")
    lyrics_embedding = clip.encode_text(lyrics_summary)      # [512]

    # ── Input 3: Annotations → LLM-Summary → CLIP Text Embedding [512] ──
    print("\n📝 Fasse Annotations zusammen...")
    annotations_raw     = load_md(ANNOTATIONS_MD_PATH)
    annotations_summary = summarize_with_llm(
        annotations_raw, focus="genius annotations explaining the song's deeper meaning"
    )
    print(f"   → {annotations_summary}")
    annotations_embedding = clip.encode_text(annotations_summary)  # [512]

    # ── Input 4: Audio → wav2clip Energie-Modulation + BPM ──
    print()
    bpm = get_bpm(AUDIO_PATH)
    print(f"   BPM: {bpm:.1f}")
    audio_embedding, audio_energies = encode_audio_segments_wav2clip(AUDIO_PATH, N_FRAMES, DEVICE)
    # audio_energies [N_FRAMES]: normalisierte RMS-Energie pro Segment
    # → moduliert Radius und Winkel-Spacing der Ellipse

    # ── Ellipsen-Punkte: Cover-Zentrum, Lyrics/Annotations als Achsen ──
    print("\n🔄 Berechne Ellipsen-Punkte...")
    print(f"   Alle Embeddings im CLIP ViT-B/32 Space [512] ✓")

    axis_a = lyrics_embedding      - cover_embedding   # Richtung: Cover → Lyrics
    axis_b = annotations_embedding - cover_embedding   # Richtung: Cover → Annotations

    ellipse_points = build_ellipse_points(
        center        = audio_embedding,
        axis_a        = lyrics_embedding,
        axis_b        = annotations_embedding,
        n_frames      = N_FRAMES,
        base_radius   = BASE_RADIUS,
        audio_energies= audio_energies,
        radius_mod    = RADIUS_AUDIO_MOD,
        tempo_mod     = TEMPO_AUDIO_MOD,
    )

    # ── Kandinsky laden ──
    decoder = load_kandinsky(DEVICE, DTYPE)

    # ── Fixes Rauschen für alle Frames ──
    torch.manual_seed(1337)
    fixed_noise = torch.randn(
        1, 4, IMAGE_SIZE // 8, IMAGE_SIZE // 8,
        dtype=DTYPE, device=DEVICE,
    )

    # ── Pro Ellipsen-Punkt: Frame generieren ──
    print(f"\n🎨 Generiere {N_FRAMES} Frames...")
    frames = []
    for i, point in enumerate(ellipse_points):
        print(f"  Frame {i+1}/{N_FRAMES}...", end="\r")
        frame = generate_frame_kandinsky(
            clip_embedding  = point,
            decoder         = decoder,
            fixed_noise     = fixed_noise,
            decoder_steps   = DECODER_STEPS,
            guidance_scale  = GUIDANCE_SCALE,
            image_size      = IMAGE_SIZE,
            device          = DEVICE,
            dtype           = DTYPE,
        )
        frames.append(frame)

    print()

    # ── GIF Export ──
    export_gif(frames, OUTPUT_GIF, bpm, N_FRAMES)
    print(f"\n🎉 Fertig! {OUTPUT_GIF}")


if __name__ == "__main__":
    main()