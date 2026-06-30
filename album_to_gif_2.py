"""
Album → GIF Loop Generator
===========================
Vier Inputs:
  1. Album-Cover (Bild)        → CLIP Image-Encoder      → Embedding-Zentrum der Ellipse
  2. Lyrics (Markdown)         → LLM-Summary → CLIP Text  → Hauptachse A der Ellipse
  3. Genius-Annotations (.md)  → LLM-Summary → CLIP Text  → Hauptachse B der Ellipse
  4. Audio (.mp3)              → wav2clip → CLIP-Space    → moduliert Radius & Tempo

Pipeline:
  Cover-Embedding = Zentrum der Ellipse
  Lyrics-Embedding - Cover-Embedding   = Achse A (Hauptachse)
  Annotation-Embedding - Cover-Embedding = Achse B (Nebenachse)

  16 Punkte auf der Ellipse:
      e(t) = center + radius(t) * [cos(t) * A_norm + sin(t) * B_norm]

  Audio-Energie pro Segment moduliert:
      - radius(t)   (lautere Passage = größere Auslenkung vom Cover)
      - t-Spacing   (energiereiche Passage = schnellere Bewegung auf der Ellipse)

  Für jeden der 16 Punkte:
      - SAME initial noise
      - vollständiger Re-Denoise mit diesem Embedding als CLIP-Conditioning
      - VAE-Decode → Frame

  16 Frames → GIF (BPM-synchrone Framerate)

Requirements:
  pip install torch torchvision transformers diffusers accelerate
  pip install librosa pillow imageio numpy requests
  pip install wav2clip  # https://github.com/descriptinc/lyrebird-wav2clip
"""

import os
import re
import math
import torch
import numpy as np
import librosa
import imageio
import requests
from pathlib import Path
from datetime import datetime
from PIL import Image
from transformers import (
    CLIPTokenizer, CLIPTextModel,
    CLIPImageProcessor, CLIPVisionModelWithProjection, CLIPTextModelWithProjection,
)
from diffusers import AutoencoderKL, UNet2DConditionModel, DDIMScheduler

# ── Konfiguration ────────────────────────────────────────────────────────────

COVER_PATH       = "Skepta-Ignorance_Is_Bliss.png"
LYRICS_MD_PATH   = "lyrics-bullet_from_a_gun.md"
ANNOTATIONS_MD_PATH = "annotations-bullet_from_a_gun.md"
AUDIO_PATH       = "bullet_from_a_gun-Skepta.mp3"
OUTPUT_GIF       = "output_loop.gif"

SD_MODEL_ID      = "runwayml/stable-diffusion-v1-5"
CLIP_MODEL_ID    = "openai/clip-vit-large-patch14"   # CLIP ViT-L/14, kompatibel zu SD 1.5 Text-Encoder

N_FRAMES         = 32
IMAGE_SIZE       = 256
INFERENCE_STEPS  = 30
GUIDANCE_SCALE   = 7.5

BASE_RADIUS      = 10          # Grund-Radius der Ellipse im CLIP-Space
RADIUS_AUDIO_MOD = 2.6          # wie stark Audio-Energie den Radius zusätzlich moduliert
TEMPO_AUDIO_MOD  = 0.7          # wie stark Audio-Energie das Tempo entlang der Ellipse moduliert

GEMINI_API_KEY   = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL     = "gemini-2.5-flash"   # stabiler Free-Tier-Alias (10 RPM / 500 RPD, Stand Q2 2026)
GEMINI_API_URL   = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"


CPU_MODE         = not torch.cuda.is_available()
DEVICE           = "cpu" if CPU_MODE else "cuda"
DTYPE            = torch.float32 if CPU_MODE else torch.float16

if CPU_MODE:
    print("⚠️  CPU-Modus: reduziere Steps/Größe für akzeptable Laufzeit")
    # INFERENCE_STEPS = 10
    # IMAGE_SIZE = 256

print(f"Device: {DEVICE} | dtype: {DTYPE}")


# ── 1. LLM-Zusammenfassung (Lyrics & Annotations → ~50 Wörter) ──────────────

def summarize_with_llm(text: str, focus: str) -> str:
    """
    Fasst langen Text via Google Gemini API (kostenloser Free-Tier) auf
    ~50 Wörter zusammen. API-Key kostenlos unter https://aistudio.google.com/apikey
    Free-Tier (Stand Q2 2026): ~10 Requests/Minute, ~500 Requests/Tag -- für
    diesen Anwendungsfall (2 Calls pro Song) völlig ausreichend.
    """
    if not GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY nicht gesetzt. Kostenlosen Key holen unter "
            "https://aistudio.google.com/apikey und z.B. via "
            "export GEMINI_API_KEY='AIza...' setzen."
        )
 
    prompt = f"""Summarize the emotional and visual essence of the following {focus} in
exactly around 50 words. Focus on mood, imagery, atmosphere, and visual metaphors —
not plot or literal events. Output ONLY the summary, no preamble, no quotation marks.
 
{focus.upper()}:
{text[:6000]}
"""
 
    response = requests.post(
        GEMINI_API_URL,
        headers={
            "x-goog-api-key": GEMINI_API_KEY,
            "Content-Type": "application/json",
        },
        json={
            "contents": [
                {"role": "user", "parts": [{"text": prompt}]}
            ],
            "generationConfig": {
                "maxOutputTokens": 200,
                "temperature": 0.7,
            },
        },
        timeout=60,
    )
 
    if response.status_code == 429:
        raise RuntimeError(
            "Gemini Free-Tier Rate-Limit erreicht (10 Req/Min, 500 Req/Tag). "
            "Kurz warten und erneut versuchen."
        )
    response.raise_for_status()
 
    data = response.json()
    try:
        summary = data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except (KeyError, IndexError):
        raise RuntimeError(f"Unerwartetes Gemini-Response-Format: {data}")
 
    return summary

def strip_markdown(md_text: str) -> str:
    """Entfernt Markdown-Syntax für saubereren Plain-Text vor dem LLM-Call."""
    text = re.sub(r"^#+\s*", "", md_text, flags=re.MULTILINE)      # Headers
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)                    # Bold
    text = re.sub(r"\*(.+?)\*", r"\1", text)                        # Italic
    text = re.sub(r"^>\s*", "", text, flags=re.MULTILINE)           # Blockquotes
    text = re.sub(r"\[(.+?)\]\(.+?\)", r"\1", text)                 # Links
    text = re.sub(r"`{1,3}.+?`{1,3}", "", text)                     # Code
    text = re.sub(r"\n{3,}", "\n\n", text)                          # Mehrfach-Leerzeilen
    return text.strip()


def load_md(path: str) -> str:
    raw = Path(path).read_text(encoding="utf-8")
    return strip_markdown(raw)


# ── 2. CLIP Text-Encoder (für zusammengefasste Texte) ───────────────────────

class ClipTextEncoder:
    """Wrapper für CLIP Text-Encoding, sowohl im SD-kompatiblen Format
    (für Conditioning) als auch als gepooltes Embedding (für die Ellipsen-Geometrie)."""

    def __init__(self, sd_model_id: str, device: str, dtype: torch.dtype):
        self.device = device
        self.dtype = dtype
        self.tokenizer = CLIPTokenizer.from_pretrained(sd_model_id, subfolder="tokenizer")
        self.text_encoder = CLIPTextModel.from_pretrained(
            sd_model_id, subfolder="text_encoder", torch_dtype=dtype
        ).to(device)
        self.text_encoder.eval()

    def encode_full(self, text: str) -> torch.Tensor:
        """Volles Sequenz-Embedding [1, 77, 768] für Cross-Attention-Conditioning."""
        tokens = self.tokenizer(
            text, padding="max_length", max_length=self.tokenizer.model_max_length,
            truncation=True, return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            return self.text_encoder(**tokens).last_hidden_state  # [1, 77, 768]

    def encode_pooled(self, text: str) -> torch.Tensor:
        """Gepooltes Embedding [768] für Vektor-Arithmetik (Ellipsen-Geometrie).
        Nutzt den EOS-Token-Hidden-State als Sequenz-Repräsentation (CLIP-Konvention)."""
        tokens = self.tokenizer(
            text, padding="max_length", max_length=self.tokenizer.model_max_length,
            truncation=True, return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            output = self.text_encoder(**tokens)
            hidden = output.last_hidden_state  # [1, 77, 768]
            eos_idx = tokens["input_ids"].argmax(dim=-1)  # Position des EOS-Tokens, hat gesamte Quintessenz der Sequenz kodiert
            pooled = hidden[0, eos_idx[0]]  # [768]
        return pooled


# ── 3. CLIP Image-Encoder (für Cover) ────────────────────────────────────────

def encode_cover_image(image_path: str, clip_model_id: str, device: str, dtype: torch.dtype):
    """
    Encodiert das Cover via CLIP Vision-Encoder.
    Gibt sowohl ein gepooltes [768]-Embedding (für Ellipsen-Zentrum) zurück,
    als auch ein auf 77-Token-Sequenzformat gebrachtes Embedding (für Conditioning).
    """
    print("🖼️  Encodiere Album-Cover via CLIP...")
    processor = CLIPImageProcessor.from_pretrained(clip_model_id)
    vision_model = CLIPVisionModelWithProjection.from_pretrained(
        clip_model_id, torch_dtype=dtype
    ).to(device)
    vision_model.eval()

    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt").to(device)

    with torch.no_grad():
        output = vision_model(**inputs)
        pooled = output.image_embeds[0]  # [768] - projiziert in CLIP joint space

    return pooled.float()


def project_to_sd_conditioning_space(
    pooled_vec: torch.Tensor,
    text_encoder: ClipTextEncoder,
) -> torch.Tensor:
    """
    Bringt einen gepoolten [768]-Vektor (z.B. aus Ellipsen-Interpolation)
    in das [1, 77, 768] Sequenzformat, das SD als Cross-Attention-Conditioning
    erwartet. Der Vektor wird über alle 77 Token-Positionen repliziert.

    Dies ist eine Approximation: SD erwartet eigentlich eine echte Token-Sequenz
    mit unterschiedlicher Information pro Position. Da wir mit einem einzelnen
    Punkt im Embedding-Space arbeiten, replizieren wir ihn -- das funktioniert
    in der Praxis ausreichend gut, weil Cross-Attention ohnehin über alle
    Positionen aggregiert.
    """
    seq = pooled_vec.unsqueeze(0).unsqueeze(0).expand(1, 77, -1).clone()
    return seq.to(dtype=text_encoder.dtype)


# ── 4. wav2clip Audio-Encoder ────────────────────────────────────────────────

def encode_audio_wav2clip(audio_path: str, device: str) -> torch.Tensor:
    """
    Encodiert Audio via wav2clip in den CLIP-Embedding-Space.
    wav2clip wurde via Distillation trainiert, sodass sein Output-Space
    direkt mit CLIP's Image/Text-Space vergleichbar ist.
    """
    import wav2clip

    print("🎵 Encodiere Audio via wav2clip...")
    model = wav2clip.get_model(device=device)
    audio, sr = librosa.load(audio_path, sr=16000, mono=True)  # wav2clip erwartet 16kHz

    embedding = wav2clip.embed_audio(audio, model)  # [1, 512] numpy array
    embedding = torch.tensor(embedding[0], dtype=torch.float32)

    return embedding


def encode_audio_segments_wav2clip(
    audio_path: str, n_segments: int, device: str
) -> tuple[torch.Tensor, np.ndarray]:
    """
    Teilt Audio in n_segments und encodiert jedes Segment separat via wav2clip.
    Gibt zusätzlich die RMS-Energie pro Segment zurück (für Radius-/Tempo-Modulation).
    """
    import wav2clip

    print(f"🎵 Encodiere {n_segments} Audio-Segmente via wav2clip...")
    model = wav2clip.get_model(device=device)
    audio, sr = librosa.load(audio_path, sr=16000, mono=True)

    seg_len = len(audio) // n_segments
    embeddings = []
    energies = []

    for i in range(n_segments):
        start = i * seg_len
        end = start + seg_len if i < n_segments - 1 else len(audio)
        segment = audio[start:end]

        emb = wav2clip.embed_audio(segment, model)
        embeddings.append(torch.tensor(emb[0], dtype=torch.float32))

        rms = float(np.sqrt(np.mean(segment.astype(float) ** 2)))
        energies.append(rms)

    energies = np.array(energies)
    energies = (energies - energies.min()) / (energies.max() - energies.min() + 1e-8)  # → [0,1]

    return torch.stack(embeddings), energies  # [n_segments, 512], [n_segments]


def get_bpm(audio_path: str) -> float:
    y, sr = librosa.load(audio_path, sr=22050, mono=True)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    return float(tempo)


# ── 5. Dimensions-Brücke: wav2clip (512) → SD-CLIP-Space (768) ──────────────

def bridge_audio_to_clip_dim(audio_vec: torch.Tensor, target_dim: int = 768) -> torch.Tensor:
    """
    wav2clip nutzt 512 Dimensionen (CLIP ViT-B/32 Space), während SD 1.5's
    Text-Encoder 768 Dimensionen erwartet (CLIP ViT-L/14 Space). Diese sind
    NICHT direkt kompatibel -- ein echtes Modell bräuchte einen trainierten
    Adapter. Hier: einfache lineare Interpolation als Approximation für den
    Prototyp. Für Produktionsqualität: kleines MLP auf Paar-Daten trainieren.
    """
    vec_np = audio_vec.numpy()
    x_old = np.linspace(0, 1, len(vec_np))
    x_new = np.linspace(0, 1, target_dim)
    bridged = np.interp(x_new, x_old, vec_np)
    bridged = bridged / (np.linalg.norm(bridged) + 1e-8)
    return torch.tensor(bridged, dtype=torch.float32)


# ── 6. Ellipsen-Geometrie mit Audio-Modulation ───────────────────────────────

def build_ellipse_points(
    center: torch.Tensor,        # [768] Cover-Embedding
    axis_a: torch.Tensor,        # [768] Lyrics-Richtung (unnormalisiert)
    axis_b: torch.Tensor,        # [768] Annotations-Richtung (unnormalisiert)
    n_frames: int,
    base_radius: float,
    audio_energies: np.ndarray,  # [n_segments] normalisiert [0,1], len == n_frames erwartet
    radius_mod: float,
    tempo_mod: float,
) -> list[torch.Tensor]:
    """
    Erzeugt n_frames Punkte auf einer Ellipse um `center`, mit axis_a/axis_b
    als (nicht notwendig orthogonalen) Hauptachsen.

    Audio-Energie pro Frame moduliert:
      - radius(t): lautere Passagen → größere Auslenkung vom Cover
      - Tempo entlang der Ellipse: energiereiche Passagen → größere Winkel-Schritte
        (ungleichmäßige t-Verteilung statt linear)

    Frame 0 und Frame n_frames sind identisch (t=0 und t=2π) → geschlossener Loop.
    """
    a_norm = axis_a / (axis_a.norm() + 1e-8)
    b_norm = axis_b / (axis_b.norm() + 1e-8)

    # Orthogonalisierung (Gram-Schmidt) für eine "saubere" Ellipse,
    # sonst überlappen sich die Achsen je nach Ähnlichkeit von Lyrics/Annotations
    b_orth = b_norm - (b_norm @ a_norm) * a_norm
    b_orth = b_orth / (b_orth.norm() + 1e-8)

    # Tempo-Modulation: kumulative Summe der (1 + Energie) als ungleichmäßiges Spacing
    weights = 1.0 + tempo_mod * (audio_energies - 0.5) * 2  # zentriert um 1.0
    weights = np.clip(weights, 0.2, 3.0)
    cumulative = np.cumsum(weights)
    cumulative = cumulative / cumulative[-1] * 2 * math.pi  # normalisiert auf [0, 2π]
    t_values = np.concatenate([[0.0], cumulative[:-1]])     # t startet bei 0

    points = []
    for i, t in enumerate(t_values):
        # Radius-Modulation durch Audio-Energie an diesem Frame
        energy = audio_energies[i]
        radius = base_radius * (1.0 + radius_mod * (energy - 0.5) * 2)
        radius = max(0.1, radius)

        point = center + radius * (math.cos(t) * a_norm + math.sin(t) * b_orth)
        points.append(point)

    return points


# ── 7. SD Diffusion mit fixem Noise, pro Frame neu konditioniert ────────────

def denoise_with_conditioning(
    conditioning: torch.Tensor,   # [1, 77, 768]
    fixed_noise: torch.Tensor,    # [1, 4, H, W] -- IDENTISCH für alle Frames
    unet: UNet2DConditionModel,
    scheduler: DDIMScheduler,
    n_steps: int,
    guidance_scale: float,
    device: str,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Ein vollständiger DDIM-Denoising-Durchlauf für ein einzelnes Frame-Embedding."""
    scheduler.set_timesteps(n_steps)
    latent = fixed_noise.clone()

    uncond = torch.zeros_like(conditioning)
    encoder_hidden = torch.cat([uncond, conditioning])

    unet.eval()
    for t in scheduler.timesteps:
        latent_input = torch.cat([latent] * 2)
        with torch.no_grad():
            noise_pred = unet(latent_input, t, encoder_hidden_states=encoder_hidden).sample
        noise_uncond, noise_cond = noise_pred.chunk(2)
        noise_pred = noise_uncond + guidance_scale * (noise_cond - noise_uncond)
        latent = scheduler.step(noise_pred, t, latent).prev_sample

    return latent


def decode_latent(latent: torch.Tensor, vae: AutoencoderKL, device: str, dtype: torch.dtype) -> Image.Image:
    vae.eval()
    with torch.no_grad():
        scaled = latent.to(device=device, dtype=dtype) / vae.config.scaling_factor
        decoded = vae.decode(scaled).sample

    img_tensor = (decoded.squeeze(0).float().clamp(-1, 1) + 1) / 2 * 255
    img_np = img_tensor.permute(1, 2, 0).cpu().numpy().astype(np.uint8)
    return Image.fromarray(img_np)


# ── 8. GIF Export ────────────────────────────────────────────────────────────

def export_gif(frames: list[Image.Image], output_path: str, bpm: float, n_frames: int) -> None:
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


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    for path, label in [
        (COVER_PATH, "Cover"), (LYRICS_MD_PATH, "Lyrics"),
        (ANNOTATIONS_MD_PATH, "Annotations"), (AUDIO_PATH, "Audio"),
    ]:
        if not Path(path).exists():
            print(f"❌ {label} nicht gefunden: {path}")
            return

    # ── Input 1: Cover → CLIP Image Embedding ──
    cover_embedding = encode_cover_image(COVER_PATH, CLIP_MODEL_ID, DEVICE, DTYPE)  # [768]

    # ── Input 2 & 3: Lyrics & Annotations → LLM-Summary → CLIP Text Embedding ──
    text_encoder = ClipTextEncoder(SD_MODEL_ID, DEVICE, DTYPE)

    print("\n📝 Fasse Lyrics zusammen...")
    lyrics_raw = load_md(LYRICS_MD_PATH)
    lyrics_summary = summarize_with_llm(lyrics_raw, focus="song lyrics")
    print(f"   → {lyrics_summary}")
    lyrics_embedding = text_encoder.encode_pooled(lyrics_summary)  # [768]

    print("\n📝 Fasse Genius-Annotations zusammen...")
    annotations_raw = load_md(ANNOTATIONS_MD_PATH)
    annotations_summary = summarize_with_llm(
        annotations_raw, focus="genius annotations explaining the song's meaning"
    )
    print(f"   → {annotations_summary}")
    annotations_embedding = text_encoder.encode_pooled(annotations_summary)  # [768]

    # ── Input 4: Audio → wav2clip Segmente + BPM ──
    print()
    bpm = get_bpm(AUDIO_PATH)
    _, audio_energies = encode_audio_segments_wav2clip(AUDIO_PATH, N_FRAMES, DEVICE)
    # Hinweis: die Segment-Embeddings selbst werden hier nicht in die Ellipsen-
    # Geometrie eingespeist (s. Audio-Idee oben) -- nur die Energie wird genutzt.
    # Falls stattdessen die 3D-Variante gewünscht ist: audio_vec separat bridgen
    # (bridge_audio_to_clip_dim) und als dritte Achse analog zu axis_a/axis_b nutzen.

    # ── Ellipsen-Punkte berechnen ──
    print("\n🔄 Berechne Ellipsen-Punkte (Lyrics × Annotations, audio-moduliert)...")
    axis_a = lyrics_embedding# - cover_embedding
    axis_b = annotations_embedding# - cover_embedding

    ellipse_points = build_ellipse_points(
        center=cover_embedding,
        axis_a=axis_a,
        axis_b=axis_b,
        n_frames=N_FRAMES,
        base_radius=BASE_RADIUS,
        audio_energies=audio_energies,
        radius_mod=RADIUS_AUDIO_MOD,
        tempo_mod=TEMPO_AUDIO_MOD,
    )

    # ── Modelle laden ──
    print(f"\n📦 Lade SD-Modelle von {SD_MODEL_ID}...")
    vae = AutoencoderKL.from_pretrained(SD_MODEL_ID, subfolder="vae", torch_dtype=DTYPE).to(DEVICE)
    unet = UNet2DConditionModel.from_pretrained(SD_MODEL_ID, subfolder="unet", torch_dtype=DTYPE).to(DEVICE)
    scheduler = DDIMScheduler.from_pretrained(SD_MODEL_ID, subfolder="scheduler")

    # ── Fixes Rauschen für ALLE Frames ──
    torch.manual_seed(1337)
    latent_h = IMAGE_SIZE // 8
    latent_w = IMAGE_SIZE // 8
    fixed_noise = torch.randn(1, unet.config.in_channels, latent_h, latent_w, dtype=DTYPE, device=DEVICE)

    # ── Pro Ellipsen-Punkt: vollständiger Re-Denoise ──
    print(f"\n🎨 Generiere {N_FRAMES} Frames (je {INFERENCE_STEPS} Steps)...")
    frames = []
    for i, point in enumerate(ellipse_points):
        print(f"\n  Frame {i+1}/{N_FRAMES}", end="\r")
        conditioning = project_to_sd_conditioning_space(point, text_encoder)
        latent = denoise_with_conditioning(
            conditioning, fixed_noise, unet, scheduler,
            INFERENCE_STEPS, GUIDANCE_SCALE, DEVICE, DTYPE,
        )
        frame = decode_latent(latent, vae, DEVICE, DTYPE)
        frames.append(frame)

    # ── GIF Export ──
    print()
    export_gif(frames, OUTPUT_GIF, bpm, N_FRAMES)

    print(f"\n🎉 Fertig! {OUTPUT_GIF}")


if __name__ == "__main__":
    main()
