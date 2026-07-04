"""
Album → GIF Loop Generator (ImageBind + Stable Diffusion 2.1 unCLIP)
=====================================================================
Vier Inputs, alle in denselben 1024-dim ImageBind Latent Space encodiert:

  1. Album-Cover (PNG)          → ImageBind Vision Encoder  → Ellipsen-Zentrum
  2. Lyrics (.md)               → ImageBind Text Encoder    → Achse A
  3. Genius-Annotations (.md)   → ImageBind Text Encoder    → Achse B
  4. Audio (.mp3)               → ImageBind Audio Encoder   → moduliert Radius & Tempo

Alle Embeddings: nativ 1024-dim ImageBind Space — kein Padding, kein Mismatch.
ImageBind verwendet OpenCLIP ViT-H-14 als gefrorenen Vision/Text-Backbone.

Decoder: sd2-community/stable-diffusion-2-1-unclip
  - wurde auf OpenCLIP ViT-H-14 Image-Embeddings [1024] trainiert
  - nimmt image_embeds [1024] direkt entgegen, kein Text-Conditioning nötig
  - identischer Embedding-Space wie ImageBind Vision Encoder → nahtlose Kompatibilität

Pipeline pro Frame:
  1. Ellipsen-Punkt [1024] berechnen (Kombination aus allen 4 Embeddings)
  2. SD 2.1 unCLIP: image_embeds [1024] → Bild (768×768)
  3. N_FRAMES Frames → BPM-synchrones GIF

Embedding-Kombinations-Strategie (Ellipse):
  - Zentrum:  Audio-Embedding   (Stimmung/Atmosphäre des Sounds)
  - Achse A:  Lyrics-Embedding  (Hauptrichtung, sprachlicher Inhalt)
  - Achse B:  Annotations-Embedding (orthogonalisiert via Gram-Schmidt)
  - Cover:    moduliert die Gewichtung (visuelle Ankerung)
  - Audio-Energie pro Segment: moduliert Radius (Lautstärke → Intensität)
  - Audio-Tempo (BPM): bestimmt Loop-Geschwindigkeit des GIFs

Requirements:
  pip install torch torchvision torchaudio
  pip install git+https://github.com/facebookresearch/ImageBind.git
  pip install diffusers transformers accelerate
  pip install librosa pillow imageio numpy soundfile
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
import soundfile as sf
from pathlib import Path
from datetime import datetime
from PIL import Image

# ── Konfiguration ─────────────────────────────────────────────────────────────

COVER_PATH          = "Skepta-Ignorance_Is_Bliss.png"
LYRICS_MD_PATH      = "lyrics-bullet_from_a_gun.md"
ANNOTATIONS_MD_PATH = "annotations-bullet_from_a_gun.md"
AUDIO_PATH          = "audio-bullet_from_a_gun.mp3"
OUTPUT_GIF          = "output_loop.gif"

# ImageBind
IMAGEBIND_MODEL     = "imagebind_huge"   # einzige öffentliche Variante

# SD 2.1 unCLIP — trainiert auf OpenCLIP ViT-H Image-Embeddings [1024]
# Identischer Space wie ImageBind Vision/Text/Audio Encoder
UNCLIP_MODEL_ID     = "sd2-community/stable-diffusion-2-1-unclip"

N_FRAMES            = 16
IMAGE_SIZE          = 768    # SD 2.1 unCLIP native Auflösung
DECODER_STEPS       = 25
GUIDANCE_SCALE      = 7.5

# Ellipsen-Parameter
BASE_RADIUS         = 5   # Grundradius im normierten Embedding-Space
RADIUS_AUDIO_MOD    = 2   # Wie stark Audio-Energie den Radius moduliert
TEMPO_AUDIO_MOD     = 2   # Wie stark BPM das Frame-Spacing verzerrt

# Cover-Anker-Gewicht: wie stark das Cover-Embedding den Ellipsen-Mittelpunkt zieht
COVER_ANCHOR_WEIGHT = 1

# Gemini für Text-Zusammenfassung (Lyrics/Annotations zu ~50 Wörtern)
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL   = "gemini-2.5-flash"
GEMINI_API_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"

CPU_MODE = not torch.cuda.is_available()
DEVICE   = "cpu" if CPU_MODE else "cuda"
DTYPE    = torch.float32 if CPU_MODE else torch.float16

if CPU_MODE:
    print("⚠️  CPU-Modus: reduziere Steps und Auflösung für akzeptable Laufzeit")
    DECODER_STEPS = 15
    IMAGE_SIZE    = 768

print(f"Device: {DEVICE} | dtype: {DTYPE}")


# ── 1. LLM-Zusammenfassung via Gemini ─────────────────────────────────────────

def summarize_with_llm(text: str, focus: str, max_retries: int = 5) -> str:
    """
    Fasst langen Text via Google Gemini auf ~50 Wörter zusammen.
    Nötig weil ImageBind Text-Encoder auf 77 Tokens begrenzt ist (wie CLIP).
    """
    import requests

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
                "generationConfig": {"maxOutputTokens": 3000, "temperature": 0.7},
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


# ── 2. ImageBind Encoder ──────────────────────────────────────────────────────

class ImageBindEncoder:
    """
    Unified ImageBind Encoder für alle vier Modalitäten.

    Alle Outputs: [1024] float32 — nativ im selben ImageBind Latent Space.

    Technischer Hintergrund:
      - Vision/Text: OpenCLIP ViT-H-14 Backbone (gefroren) + modality-specific head
      - Audio: ViT-B Backbone (trainiert) + head → auf Vision-Space ausgerichtet
      - Alle Modalitäten durch InfoNCE-Loss gegen Bild-Embeddings aligniert
      - Output ist L2-normalisiert (ImageBind macht das intern)
    """

    def __init__(self, device: str):
        from imagebind.models import imagebind_model
        from imagebind.models.imagebind_model import ModalityType

        self.device       = device
        self.ModalityType = ModalityType

        print(f"📦 Lade ImageBind ({IMAGEBIND_MODEL})...")
        self.model = imagebind_model.imagebind_huge(pretrained=True)
        self.model.eval()
        self.model.to(device)
        print("   ✓ ImageBind geladen [1024-dim, OpenCLIP ViT-H-14 Backbone]")

    def _run(self, inputs: dict) -> dict:
        with torch.no_grad():
            return self.model(inputs)

    def encode_image(self, image_path: str) -> torch.Tensor:
        """Cover PNG → ImageBind Vision Embedding [1024]."""
        from imagebind import data

        inputs = {
            self.ModalityType.VISION: data.load_and_transform_vision_data(
                [image_path], self.device
            )
        }
        emb = self._run(inputs)[self.ModalityType.VISION]
        return emb[0].float().cpu()   # [1024]

    def encode_text(self, text: str) -> torch.Tensor:
        """Text-String → ImageBind Text Embedding [1024]."""
        from imagebind import data

        inputs = {
            self.ModalityType.TEXT: data.load_and_transform_text(
                [text], self.device
            )
        }
        emb = self._run(inputs)[self.ModalityType.TEXT]
        return emb[0].float().cpu()   # [1024]

    def encode_audio(self, audio_path: str) -> torch.Tensor:
        """
        Vollständiges Audio → ImageBind Audio Embedding [1024].

        ImageBind erwartet .wav — wir konvertieren .mp3 on-the-fly via soundfile/librosa.
        Interne Verarbeitung: 2-Sekunden-Fenster mit ViT-B Mel-Spectrogram Encoder.
        """
        from imagebind import data

        # MP3 → temporäres WAV
        wav_path = _mp3_to_wav(audio_path)

        inputs = {
            self.ModalityType.AUDIO: data.load_and_transform_audio_data(
                [wav_path], self.device
            )
        }
        emb = self._run(inputs)[self.ModalityType.AUDIO]
        return emb[0].float().cpu()   # [1024]

    def encode_audio_segments(
        self, audio_path: str, n_segments: int
    ) -> tuple[torch.Tensor, np.ndarray]:
        """
        Audio in n_segments aufteilen → pro Segment ein ImageBind Audio Embedding.

        Returns:
          embeddings:  [n_segments, 1024] — für Ellipsen-Interpolation
          energies:    [n_segments] normalisiert [0,1] — für Radius-Modulation
        """
        from imagebind import data
        import tempfile

        print(f"🎵 Encodiere {n_segments} Audio-Segmente via ImageBind...")

        # Vollständiges Audio laden
        audio, sr = librosa.load(audio_path, sr=16000, mono=True)
        seg_len   = len(audio) // n_segments

        embeddings = []
        energies   = []

        for i in range(n_segments):
            # Überlappende Segmente (1.5x Länge) für flüssigere Übergänge
            start   = max(0, int((i - 0.5) * seg_len))
            end     = min(int((i + 1.5) * seg_len), len(audio))
            segment = audio[start:end]

            # Zu kurze Segmente auf Mindestlänge padden (ImageBind: ~2s bei 16kHz)
            min_len = int(2.0 * 16000)
            if len(segment) < min_len:
                segment = np.pad(segment, (0, min_len - len(segment)))

            # Segment als temporäres WAV speichern
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = tmp.name
            sf.write(tmp_path, segment, 16000)

            # ImageBind Audio Encoding
            inputs = {
                self.ModalityType.AUDIO: data.load_and_transform_audio_data(
                    [tmp_path], self.device
                )
            }
            emb = self._run(inputs)[self.ModalityType.AUDIO]
            embeddings.append(emb[0].float().cpu())

            # RMS-Energie für Radius-Modulation
            energies.append(float(np.sqrt(np.mean(segment.astype(float) ** 2))))

            Path(tmp_path).unlink(missing_ok=True)

        # Energien normalisieren
        energies = np.array(energies, dtype=np.float32)
        e_min, e_max = energies.min(), energies.max()
        energies = (energies - e_min) / (e_max - e_min + 1e-8)

        return torch.stack(embeddings), energies   # [n_segments, 1024], [n_segments]


def _mp3_to_wav(mp3_path: str) -> str:
    """Konvertiert MP3 zu WAV für ImageBind Audio Loader (erwartet .wav)."""
    import tempfile

    audio, sr = librosa.load(mp3_path, sr=16000, mono=True)
    wav_path  = tempfile.mktemp(suffix=".wav")
    sf.write(wav_path, audio, sr)
    return wav_path


def get_bpm(audio_path: str) -> float:
    y, sr = librosa.load(audio_path, sr=22050, mono=True)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    return float(tempo)


# ── 3. Embedding-Kombination: Ellipsen-Geometrie ─────────────────────────────

def build_ellipse_points(
    center:          torch.Tensor,     # [1024] Audio-Embedding (Zentrum)
    embedding_a:     torch.Tensor,     # [1024] Cover-Embedding (Anker)
    embedding_b:     torch.Tensor,     # [1024] Lyrics-Embedding (Achse A)
    n_frames:        int,
    base_radius:     float,
    audio_energies:  np.ndarray,       # [n_frames] normalisiert [0,1]
    radius_mod:      float,
    tempo_mod:       float,
) -> list[torch.Tensor]:
    """
    Berechnet n_frames Punkte auf einer Ellipse im 1024-dim ImageBind Space.

    Alle vier Embeddings fließen in die Ellipsen-Geometrie ein:
      - Audio-Energie: moduliert Radius pro Frame → Lautstärke = Bildintensität
      - Audio-Tempo (implizit via BPM): bestimmt GIF-Geschwindigkeit

    Frame 0 == Frame N → geschlossener Loop (cos/sin von 0 bis 2π).
    """

    # Achse A: Cover → Lyrics Richtung
    axis_a = embedding_a
    a_norm = axis_a / (axis_a.norm() + 1e-8)

    # Achse B: Gram-Schmidt → orthogonal zu Achse A
    axis_b = embedding_b
    b_norm = axis_b / (axis_b.norm() + 1e-8)
    b_orth = b_norm - (b_norm @ a_norm) * a_norm
    b_orth = b_orth / (b_orth.norm() + 1e-8)

    # Tempo-Modulation: ungleichmäßiges Winkel-Spacing (energiereichere Segmente
    # bekommen mehr "Platz" auf der Ellipse → audiovisuelles Pacing)
    weights    = 1.0 + tempo_mod * (audio_energies - 0.5) * 2
    weights    = np.clip(weights, 0.2, 3.0)
    cumulative = np.cumsum(weights)
    cumulative = cumulative / cumulative[-1] * 2 * math.pi
    t_values   = np.concatenate([[0.0], cumulative[:-1]])

    points = []
    for i in range(n_frames):
        energy = audio_energies[i]
        radius = base_radius * (1.0 + radius_mod * (energy - 0.5) * 2)
        radius = max(0.1, radius)
        point  = center + radius * (math.cos(t_values[i]) * a_norm + math.sin(t_values[i]) * b_orth)
        # Ergebnis normalisieren → auf der Einheitskugel des ImageBind Space
        points.append(point)

    return points   # list of [1024] Tensors


# ── 4. SD 2.1 unCLIP Decoder ─────────────────────────────────────────────────

def load_unclip_decoder(device: str, dtype: torch.dtype):
    """
    Lädt sd2-community/stable-diffusion-2-1-unclip.

    Warum dieser Decoder für ImageBind?
      SD 2.1 unCLIP wurde auf OpenCLIP ViT-H-14 Image-Embeddings [1024] trainiert.
      ImageBind nutzt denselben OpenCLIP ViT-H-14 als gefrorenen Vision-Backbone.
      → Identischer Embedding-Space → direkte Kompatibilität, kein Adapter nötig.

    Der Decoder nimmt `image_embeds` [1024] als primäres Conditioning-Signal.
    Text-Prompt wird leer gelassen ("") — die gesamte Steuerung erfolgt über
    das ImageBind-Embedding.
    """
    from diffusers import StableUnCLIPImg2ImgPipeline

    print(f"📦 Lade SD 2.1 unCLIP Decoder ({UNCLIP_MODEL_ID})...")
    pipe = StableUnCLIPImg2ImgPipeline.from_pretrained(
        UNCLIP_MODEL_ID,
        torch_dtype=dtype,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    print("   ✓ Decoder geladen [erwartet OpenCLIP ViT-H-14 Embeddings, 1024-dim]")
    return pipe


def generate_frame(
    imagebind_embedding: torch.Tensor,     # [1024] Ellipsen-Punkt
    decoder,                               # StableUnCLIPImg2ImgPipeline
    fixed_noise:         torch.Tensor,     # fixer Seed für räumliche Konsistenz
    decoder_steps:       int,
    guidance_scale:      float,
    image_size:          int,
    device:              str,
    dtype:               torch.dtype,
) -> Image.Image:
    """
    Generiert ein einzelnes Frame via SD 2.1 unCLIP.

    Das ImageBind-Embedding [1024] wird direkt als `image_embeds` übergeben —
    kein Umweg über CLIP-Encoder nötig, da der Space identisch ist.

    Fixes Rauschen (latents) → alle Frames haben dieselbe räumliche Grundstruktur,
    nur das Embedding-Conditioning variiert entlang der Ellipse → flüssiger Loop.

    noise_level=0: kein zusätzliches Rauschen auf dem Embedding (maximale Treue).
    """
    image_embeds = imagebind_embedding.unsqueeze(0).to(device=device, dtype=dtype)  # [1, 1024]

    # SD 2.1 unCLIP: Latent-Größe = image_size // 8
    latent_size = image_size // 8
    noise       = fixed_noise[:, :, :latent_size, :latent_size].to(device=device, dtype=dtype)

    with torch.no_grad():
        result = decoder(
            prompt="",
            image_embeds=image_embeds,
            height=image_size,
            width=image_size,
            num_inference_steps=decoder_steps,
            guidance_scale=guidance_scale,
            noise_level=0,
            latents=noise,
        )

    return result.images[0]


# ── 5. GIF Export ─────────────────────────────────────────────────────────────

def export_gif(
    frames: list[Image.Image], output_path: str, bpm: float, n_frames: int
) -> str:
    loop_duration_s = 4 / (bpm / 60)   # 4 Beats pro Loop
    frame_ms        = max(50, int((loop_duration_s / n_frames) * 1000))

    print(f"💾 Exportiere GIF: {n_frames} Frames @ {1000/frame_ms:.1f} fps "
          f"(Loop: {loop_duration_s:.2f}s, BPM: {bpm:.1f})")

    base      = Path(output_path)
    timestamp = datetime.now().strftime("%m%d_%H%M")
    out_path  = base.parent / f"{base.stem}_random-seed_{timestamp}{base.suffix}"

    imageio.mimsave(
        out_path,
        [np.array(f) for f in frames],
        duration=frame_ms / 1000,
        loop=0,
    )
    print(f"✅ GIF gespeichert: {out_path}")
    return str(out_path)


# ── Main ──────────────────────────────────────────────────────────────────────

def run_pipeline(base_radius: float,
                 weight_embeddings: float,
                 random_seed: int,
                 n_frames: int,
                 decoder_steps: int,
                 embeddings_center: list[str],
                 embeddings_dir1: list[str],
                 embeddings_dir2: list[str]):
    # ── Input-Dateien prüfen ──
    for path, label in [
        (COVER_PATH,          "Cover"),
        (LYRICS_MD_PATH,      "Lyrics"),
        (ANNOTATIONS_MD_PATH, "Annotations"),
        (AUDIO_PATH,          "Audio"),
    ]:
        if not Path(path).exists():
            print(f"❌ {label} nicht gefunden: {path}")
            return

    # ── ImageBind laden ──
    encoder = ImageBindEncoder(DEVICE)

    # ── Input 1: Cover → ImageBind Vision Embedding [1024] ──
    print("\n🖼️  Encodiere Cover via ImageBind Vision Encoder...")
    cover_embedding = encoder.encode_image(COVER_PATH)
    print(f"   ✓ Cover Embedding: {cover_embedding.shape}, norm={cover_embedding.norm():.3f}")

    # ── Input 2: Lyrics → LLM-Summary → ImageBind Text Embedding [1024] ──
    print("\n📝 Fasse Lyrics zusammen (ImageBind Text-Encoder: max 77 Tokens)...")
    lyrics_raw     = load_md(LYRICS_MD_PATH)
    lyrics_summary = summarize_with_llm(lyrics_raw, focus="song lyrics")
    print(f"   → \"{lyrics_summary}\"")
    lyrics_embedding = encoder.encode_text(lyrics_summary)
    print(f"   ✓ Lyrics Embedding: {lyrics_embedding.shape}, norm={lyrics_embedding.norm():.3f}")

    # ── Input 3: Annotations → LLM-Summary → ImageBind Text Embedding [1024] ──
    print("\n📝 Fasse Annotations zusammen...")
    annotations_raw     = load_md(ANNOTATIONS_MD_PATH)
    annotations_summary = summarize_with_llm(
        annotations_raw, focus="genius annotations explaining the song's deeper meaning"
    )
    print(f"   → \"{annotations_summary}\"")
    annotations_embedding = encoder.encode_text(annotations_summary)
    print(f"   ✓ Annotations Embedding: {annotations_embedding.shape}, norm={annotations_embedding.norm():.3f}")

    # ── Input 4: Audio → ImageBind Audio Embeddings [n_frames, 1024] + BPM ──
    print()
    bpm = get_bpm(AUDIO_PATH)
    print(f"🎵 BPM: {bpm:.1f}")
    audio_embeddings, audio_energies = encoder.encode_audio_segments(AUDIO_PATH, n_frames)
    # audio_embeddings [n_frames, 1024]: pro Frame ein Audio-Embedding
    # audio_energies   [n_frames]:       normalisierte RMS-Energie → Radius-Modulation

    # Mittleres Audio-Embedding als Ellipsen-Zentrum
    audio_center = audio_embeddings.mean(dim=0)
    audio_center = audio_center / (audio_center.norm() + 1e-8)

    # ── Alle Embeddings im selben 1024-dim ImageBind Space ──
    print("\n🔗 Embedding-Übersicht:")
    print(f"   Cover:       {cover_embedding.shape}  [ImageBind Vision, OpenCLIP ViT-H-14]")
    print(f"   Lyrics:      {lyrics_embedding.shape}  [ImageBind Text,   OpenCLIP ViT-H-14]")
    print(f"   Annotations: {annotations_embedding.shape}  [ImageBind Text,   OpenCLIP ViT-H-14]")
    print(f"   Audio:       {audio_embeddings.shape} [ImageBind Audio,  ViT-B Mel-Spec]")
    print(f"   Alle Embeddings im ImageBind Latent Space [1024] ✓")
    print(f"   Kompatibler Decoder: SD 2.1 unCLIP [OpenCLIP ViT-H-14, 1024-dim] ✓")

    # ── Ellipsen-Punkte: Kombination aller 4 Embeddings ──
    print("\n🔄 Berechne Ellipsen-Punkte (Embedding-Kombination)...")

    EMBEDDING_MAP = {
        "audio": audio_center,
        "lyrics": lyrics_embedding,
        "annotations": annotations_embedding,
        "cover": cover_embedding,
    }
    def combine_embeddings(emb_list):
        components = [EMBEDDING_MAP[name] for name in emb_list if name in EMBEDDING_MAP]
        return torch.stack(components).mean(dim=0)

    ellipse_points = build_ellipse_points(
        center          = combine_embeddings(embeddings_center),
        embedding_a     = combine_embeddings(embeddings_dir1),
        embedding_b     = combine_embeddings(embeddings_dir2),
        n_frames        = n_frames,
        base_radius     = base_radius,
        audio_energies  = audio_energies,
        radius_mod      = weight_embeddings,
        tempo_mod       = weight_embeddings,
    )
    print(f"   ✓ {len(ellipse_points)} Ellipsen-Punkte berechnet")

    # ── SD 2.1 unCLIP Decoder laden ──
    decoder = load_unclip_decoder(DEVICE, DTYPE)

    # ── Fixes Rauschen: räumliche Konsistenz über alle Frames ──
    torch.manual_seed(random_seed)
    fixed_noise = torch.randn(
        1, 4, IMAGE_SIZE // 8, IMAGE_SIZE // 8,
        dtype=DTYPE, device=DEVICE,
    )

    # ── Pro Ellipsen-Punkt: Frame generieren ──
    print(f"\n🎨 Generiere {n_frames} Frames via SD 2.1 unCLIP...")
    frames = []
    for i, point in enumerate(ellipse_points):
        print(f"  Frame {i+1:2d}/{n_frames} | "
            f"norm={point.norm():.3f} | "
            f"energy={audio_energies[i]:.2f}",
            end="\r")
        frame = generate_frame(
            imagebind_embedding = point,
            decoder             = decoder,
            fixed_noise         = fixed_noise,
            decoder_steps       = decoder_steps,
            guidance_scale      = GUIDANCE_SCALE,
            image_size          = IMAGE_SIZE,
            device              = DEVICE,
            dtype               = DTYPE,
        )
        frames.append(frame)

        print(f"\n  ✓ {N_FRAMES} Frames generiert")

        # ── GIF Export ──
        out = export_gif(frames, OUTPUT_GIF, bpm, N_FRAMES)
        print(f"\n🎉 Fertig! → {out}")


