import os
import urllib.request
import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro

MODEL_BASE_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"

class AudioEngine:
    def __init__(self):
        self.kokoro = None

    def load_model(self):
        if self.kokoro is not None:
            return
        
        model_filename = "kokoro-v1.0.onnx"
        voices_filename = "voices-v1.0.bin"

        for filename in (model_filename, voices_filename):
            if os.path.exists(filename):
                continue
            print(f"[+] Downloading {filename} from GitHub releases...")
            # Download to a temp name so an interrupted run never leaves a broken file
            urllib.request.urlretrieve(f"{MODEL_BASE_URL}/{filename}", filename + ".part")
            os.replace(filename + ".part", filename)

        print("[+] Loading Kokoro ONNX engine...")
        self.kokoro = Kokoro(model_filename, voices_filename)

    def generate_chapter_audio(self, chapter: dict, preset: dict, project_dir: str) -> dict:
        self.load_model()
        voice_id = preset["audio"]["voice_id"]
        speed = float(preset["audio"]["speed"])
        pause_ms = int(preset["audio"].get("sentence_pause_ms", 250))

        for scene in chapter["scenes"]:
            sid = scene["scene_id"]
            wav_path = os.path.join(project_dir, f"scene_{sid:04d}.wav")

            if os.path.exists(wav_path):
                info = sf.info(wav_path)
                scene["audio_duration"] = round(info.duration, 2)
                continue

            text = scene.get("narration_text", "").strip()
            if not text:
                text = "..."

            samples, sample_rate = self.kokoro.create(text, voice=voice_id, speed=speed, lang="en-gb" if voice_id.startswith("b") else "en-us")
            pad_samples = int(sample_rate * (pause_ms / 1000.0))
            padded_audio = np.concatenate([samples, np.zeros(pad_samples, dtype=np.float32)])

            sf.write(wav_path, padded_audio, sample_rate)
            info = sf.info(wav_path)
            scene["audio_duration"] = round(info.duration, 2)

        return chapter
