import os
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import gradio as gr
import numpy as np
import torch
from PIL import Image
from scipy.io.wavfile import write as write_wav
from transformers import (
    AutoTokenizer,
    BlipForConditionalGeneration,
    BlipProcessor,
    CLIPModel,
    CLIPProcessor,
    VitsModel,
    pipeline,
)

try:
    from mss import mss
except ImportError:
    mss = None


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMP_FRAMES_DIR = os.path.join(BASE_DIR, "temp_frames")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
SCREEN_CAPTURE_PATH = os.path.join(OUTPUTS_DIR, "captura_pantalla.mp4")

os.makedirs(TEMP_FRAMES_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

DEVICE = 0 if torch.cuda.is_available() else -1
TORCH_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

VISION_MODEL_ID = "Salesforce/blip-image-captioning-base"
CLASSIFIER_MODEL_ID = "openai/clip-vit-base-patch32"
TEXT_MODEL_ID = "datificate/gpt2-small-spanish"
TTS_MODEL_ID = "facebook/mms-tts-spa"

EVENT_RULES = {
    "combate": [
        "enemy",
        "battle",
        "fight",
        "weapon",
        "gun",
        "explosion",
        "attack",
        "monster",
        "zombie",
        "boss",
    ],
    "exploracion": [
        "forest",
        "mountain",
        "field",
        "map",
        "road",
        "walking",
        "running",
        "village",
        "landscape",
    ],
    "poca_vida": [
        "health bar",
        "red screen",
        "warning",
        "low health",
        "damage",
        "critical",
    ],
    "menu": [
        "menu",
        "text",
        "button",
        "inventory",
        "pause",
        "settings",
        "interface",
    ],
    "conduccion": [
        "car",
        "vehicle",
        "racing",
        "track",
        "driver",
    ],
}

EVENT_CANDIDATES = {
    "combate": "a combat scene in a video game",
    "exploracion": "an exploration scene in a video game",
    "poca_vida": "a video game scene where the player has low health",
    "menu": "a pause menu or inventory screen in a video game",
    "conduccion": "a racing or driving scene in a video game",
    "escena_general": "a general gameplay scene in a video game",
}

COMMENTARY_TEMPLATES = {
    "combate": "La pelea estalla y cada decision cuenta en este instante.",
    "exploracion": "El jugador recorre el escenario con calma, buscando ventaja antes del siguiente reto.",
    "poca_vida": "La situacion es critica: un error mas podria terminar la partida.",
    "menu": "Hay una pausa tactica mientras el jugador reorganiza su siguiente movimiento.",
    "conduccion": "La velocidad domina la escena y cualquier curva puede cambiar el resultado.",
    "escena_general": "La partida sigue avanzando y el contexto del juego empieza a cambiar.",
}


@dataclass
class FrameAnalysis:
    second: float
    frame_path: str
    description: str
    event: str
    confidence: float
    difference_score: float
    commentary: Optional[str] = None


_vision_processor = None
_vision_model = None
_classifier_processor = None
_classifier_model = None
_text_pipeline = None
_tts_model = None
_tts_tokenizer = None


def clear_temp_frames() -> None:
    for filename in os.listdir(TEMP_FRAMES_DIR):
        file_path = os.path.join(TEMP_FRAMES_DIR, filename)
        if os.path.isfile(file_path):
            os.remove(file_path)


def get_vision_components():
    global _vision_processor, _vision_model
    if _vision_processor is None or _vision_model is None:
        _vision_processor = BlipProcessor.from_pretrained(VISION_MODEL_ID)
        _vision_model = BlipForConditionalGeneration.from_pretrained(VISION_MODEL_ID).to(TORCH_DEVICE)
    return _vision_processor, _vision_model


def get_classifier_components():
    global _classifier_processor, _classifier_model
    if _classifier_processor is None or _classifier_model is None:
        _classifier_processor = CLIPProcessor.from_pretrained(CLASSIFIER_MODEL_ID)
        _classifier_model = CLIPModel.from_pretrained(CLASSIFIER_MODEL_ID).to(TORCH_DEVICE)
    return _classifier_processor, _classifier_model


def get_text_pipeline():
    global _text_pipeline
    if _text_pipeline is None:
        _text_pipeline = pipeline(
            task="text-generation",
            model=TEXT_MODEL_ID,
            device=DEVICE,
        )
    return _text_pipeline


def get_tts_components():
    global _tts_model, _tts_tokenizer
    if _tts_model is None or _tts_tokenizer is None:
        _tts_tokenizer = AutoTokenizer.from_pretrained(TTS_MODEL_ID)
        _tts_model = VitsModel.from_pretrained(TTS_MODEL_ID).to(TORCH_DEVICE)
    return _tts_tokenizer, _tts_model


def capture_screen_video(duration_seconds: int, fps: int) -> str:
    if mss is None:
        raise RuntimeError("Instala la dependencia 'mss' para habilitar la captura de pantalla.")

    with mss() as sct:
        monitor = sct.monitors[1]
        width = monitor["width"]
        height = monitor["height"]
        writer = cv2.VideoWriter(
            SCREEN_CAPTURE_PATH,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )

        frame_interval = 1.0 / max(fps, 1)
        end_time = time.time() + duration_seconds

        while time.time() < end_time:
            raw = np.array(sct.grab(monitor))
            frame = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
            writer.write(frame)
            time.sleep(frame_interval)

        writer.release()

    return SCREEN_CAPTURE_PATH


def extract_frames(video_path: str, interval_seconds: int) -> List[Tuple[str, float, np.ndarray]]:
    clear_temp_frames()
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    interval_frames = max(int(fps * interval_seconds), 1)

    frames = []
    frame_index = 0
    saved_index = 0

    while True:
        success, frame = cap.read()
        if not success:
            break

        if frame_index % interval_frames == 0:
            timestamp = frame_index / fps
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_path = os.path.join(TEMP_FRAMES_DIR, f"frame_{saved_index:03d}.jpg")
            Image.fromarray(rgb_frame).save(frame_path)
            frames.append((frame_path, timestamp, rgb_frame))
            saved_index += 1

        frame_index += 1

    cap.release()
    return frames


def normalize_description(description: str) -> str:
    cleaned = description.replace("Describe la escena del videojuego.", "").strip()
    tokens = cleaned.split()
    if not tokens:
        return "Sin descripcion adicional."

    compressed_tokens = []
    repeated = 0
    previous = None
    for token in tokens:
        normalized = token.lower()
        if normalized == previous:
            repeated += 1
            if repeated >= 2:
                continue
        else:
            repeated = 0
        compressed_tokens.append(token)
        previous = normalized

    return " ".join(compressed_tokens[:30]).strip() or "Sin descripcion adicional."


def detect_event(description: str) -> str:
    normalized = description.lower()
    scores = {}

    for event, keywords in EVENT_RULES.items():
        scores[event] = sum(keyword in normalized for keyword in keywords)

    best_event = max(scores, key=scores.get)
    if scores[best_event] == 0:
        return "escena_general"
    return best_event


def describe_frame(frame_path: str) -> str:
    processor, model = get_vision_components()
    image = Image.open(frame_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    inputs = {key: value.to(TORCH_DEVICE) for key, value in inputs.items()}

    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=30)

    return processor.decode(output[0], skip_special_tokens=True).strip()


def classify_event(frame_path: str, description: str) -> Tuple[str, float]:
    processor, model = get_classifier_components()
    image = Image.open(frame_path).convert("RGB")
    candidate_labels = list(EVENT_CANDIDATES.values())
    inputs = processor(
        text=candidate_labels,
        images=image,
        return_tensors="pt",
        padding=True,
    )
    inputs = {key: value.to(TORCH_DEVICE) for key, value in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits_per_image

    probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
    best_index = int(np.argmax(probabilities))
    best_label = candidate_labels[best_index]
    best_score = float(probabilities[best_index])

    label_to_event = {label: event for event, label in EVENT_CANDIDATES.items()}
    clip_event = label_to_event[best_label]
    keyword_event = detect_event(description)

    if keyword_event == "poca_vida":
        return keyword_event, max(best_score, 0.75)

    return clip_event, best_score


def compute_frame_difference(current_rgb: np.ndarray, previous_rgb: Optional[np.ndarray]) -> float:
    if previous_rgb is None:
        return 1.0

    current_small = cv2.resize(current_rgb, (160, 90))
    previous_small = cv2.resize(previous_rgb, (160, 90))
    diff = np.mean(np.abs(current_small.astype(np.float32) - previous_small.astype(np.float32))) / 255.0
    return float(diff)


def should_comment(
    current_event: str,
    previous_event: Optional[str],
    difference_score: float,
    seconds_since_last_comment: float,
    description: str,
    previous_description: str,
) -> bool:
    if previous_event is None:
        return True

    if current_event != previous_event and difference_score >= 0.08:
        return True

    description_changed = description.lower() != previous_description.lower()
    if description_changed and difference_score >= 0.18 and seconds_since_last_comment >= 8:
        return True

    return False


def generate_commentary(event: str, description: str) -> str:
    base_comment = COMMENTARY_TEMPLATES.get(event, COMMENTARY_TEMPLATES["escena_general"])
    detail = normalize_description(description)
    prompt = (
        "Narrador de videojuegos en espanol.\n"
        f"Evento detectado: {event}.\n"
        f"Detalle visual: {detail}.\n"
        f"Base: {base_comment}\n"
        "Escribe una sola frase breve y fiel a la escena.\n"
        "Comentario:"
    )

    try:
        text_generator = get_text_pipeline()
        generated = text_generator(
            prompt,
            max_new_tokens=28,
            do_sample=True,
            temperature=0.7,
            top_p=0.85,
            repetition_penalty=1.2,
            truncation=True,
            pad_token_id=text_generator.tokenizer.eos_token_id,
        )[0]["generated_text"]
    except Exception:
        return base_comment

    if "Comentario:" in generated:
        commentary = generated.split("Comentario:")[-1].strip()
    else:
        commentary = base_comment

    commentary = commentary.replace("\n", " ").strip()
    if not commentary:
        commentary = base_comment
    if commentary.count("minecraft") > 2 or len(commentary.split()) < 4:
        commentary = base_comment

    return commentary[:220]


def synthesize_speech(text: str, output_path: str) -> str:
    tokenizer, model = get_tts_components()
    inputs = tokenizer(text=text, return_tensors="pt")
    with torch.no_grad():
        waveform = model(**{key: value.to(TORCH_DEVICE) for key, value in inputs.items()}).waveform

    audio = waveform.squeeze().cpu().numpy()
    audio = np.clip(audio, -1.0, 1.0)
    audio_int16 = (audio * 32767).astype(np.int16)
    write_wav(output_path, rate=model.config.sampling_rate, data=audio_int16)
    return output_path


def synthesize_commentary_track(comments: List[str]) -> Optional[str]:
    if not comments:
        return None

    tokenizer, model = get_tts_components()
    segments = []

    for comment in comments:
        inputs = tokenizer(text=comment, return_tensors="pt")
        with torch.no_grad():
            waveform = model(**{key: value.to(TORCH_DEVICE) for key, value in inputs.items()}).waveform
        segments.append(waveform.squeeze().cpu().numpy())
        segments.append(np.zeros(int(model.config.sampling_rate * 0.35), dtype=np.float32))

    merged = np.concatenate(segments)
    merged = np.clip(merged, -1.0, 1.0)
    audio_path = os.path.join(OUTPUTS_DIR, "narracion_final.wav")
    write_wav(audio_path, rate=model.config.sampling_rate, data=(merged * 32767).astype(np.int16))
    return audio_path


def analyze_video(video_path: str, interval_seconds: int) -> Tuple[str, Optional[str]]:
    if not video_path:
        return "Debes cargar un video o capturar la pantalla antes de analizar.", None

    frames = extract_frames(video_path, interval_seconds=interval_seconds)
    if not frames:
        return "No se pudieron extraer frames del video.", None

    try:
        get_vision_components()
        get_classifier_components()
    except Exception as error:
        return f"No fue posible cargar los modelos de vision: {error}", None

    analyses: List[FrameAnalysis] = []
    previous_frame = None
    previous_event = None
    previous_description = ""
    last_comment_second = -999.0

    for frame_path, second, frame_rgb in frames:
        raw_description = describe_frame(frame_path)
        description = normalize_description(raw_description)
        event, confidence = classify_event(frame_path, description)
        difference = compute_frame_difference(frame_rgb, previous_frame)
        seconds_since_last_comment = second - last_comment_second

        frame_analysis = FrameAnalysis(
            second=second,
            frame_path=frame_path,
            description=description,
            event=event,
            confidence=confidence,
            difference_score=difference,
        )

        if should_comment(
            current_event=event,
            previous_event=previous_event,
            difference_score=difference,
            seconds_since_last_comment=seconds_since_last_comment,
            description=description,
            previous_description=previous_description,
        ):
            try:
                frame_analysis.commentary = generate_commentary(event, description)
            except Exception as error:
                return f"No fue posible generar el comentario NLP: {error}", None
            last_comment_second = second

        analyses.append(frame_analysis)
        previous_frame = frame_rgb
        previous_event = event
        previous_description = description

    triggered_comments = [item.commentary for item in analyses if item.commentary]
    try:
        audio_path = synthesize_commentary_track(triggered_comments)
    except Exception as error:
        return f"Se analizaron los frames, pero fallo la sintesis de voz: {error}", None

    if not triggered_comments:
        return "No se detectaron cambios significativos para narrar.", None

    report_lines = []
    for item in analyses:
        report_lines.append(
            "\n".join(
                [
                    f"Segundo: {item.second:.1f}",
                    f"Frame: {os.path.basename(item.frame_path)}",
                    f"Descripcion: {item.description}",
                    f"Evento: {item.event}",
                    f"Confianza CLIP: {item.confidence:.3f}",
                    f"Cambio visual: {item.difference_score:.3f}",
                    f"Comentario: {item.commentary or 'Sin narracion en este punto'}",
                ]
            )
        )

    return "\n\n------------------------------\n\n".join(report_lines), audio_path


def run_uploaded_video(video_file, interval_seconds: int):
    if video_file is None:
        return "No se recibio ningun archivo.", None
    return analyze_video(video_file, interval_seconds)


def run_screen_capture(duration_seconds: int, fps: int, interval_seconds: int):
    try:
        capture_path = capture_screen_video(duration_seconds=duration_seconds, fps=fps)
        report, audio_path = analyze_video(capture_path, interval_seconds)
        return capture_path, report, audio_path
    except Exception as error:
        return None, f"No fue posible capturar la pantalla: {error}", None


with gr.Blocks(title="Narrador IA para Videojuegos") as interface:
    gr.Markdown(
        """
        # Narrador IA para Videojuegos
        Analiza clips o capturas de pantalla, detecta eventos del juego y genera narracion automatica
        con modelos de vision, lenguaje y voz de Hugging Face.
        """
    )

    with gr.Tab("Analizar clip"):
        upload_video = gr.Video(label="Clip .mp4 del videojuego")
        upload_interval = gr.Slider(1, 10, value=4, step=1, label="Intervalo de analisis por segundos")
        upload_button = gr.Button("Analizar video")
        upload_report = gr.Textbox(label="Reporte de analisis", lines=22)
        upload_audio = gr.Audio(label="Narracion final", type="filepath")

        upload_button.click(
            fn=run_uploaded_video,
            inputs=[upload_video, upload_interval],
            outputs=[upload_report, upload_audio],
        )

    with gr.Tab("Capturar pantalla"):
        capture_duration = gr.Slider(5, 60, value=10, step=1, label="Duracion de captura en segundos")
        capture_fps = gr.Slider(5, 20, value=10, step=1, label="FPS de captura")
        capture_interval = gr.Slider(1, 10, value=4, step=1, label="Intervalo de analisis por segundos")
        capture_button = gr.Button("Grabar pantalla y narrar")
        captured_video = gr.Video(label="Video capturado")
        capture_report = gr.Textbox(label="Reporte de analisis", lines=22)
        capture_audio = gr.Audio(label="Narracion final", type="filepath")

        capture_button.click(
            fn=run_screen_capture,
            inputs=[capture_duration, capture_fps, capture_interval],
            outputs=[captured_video, capture_report, capture_audio],
        )


if __name__ == "__main__":
    interface.launch()
