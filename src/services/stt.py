import os
import json
import io
import wave
from vosk import Model, KaldiRecognizer
from pydub import AudioSegment


class STTService:
    def __init__(self, model_path: str):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Vosk model not found at {model_path}")
        self.model = Model(model_path)

    def transcribe(self, audio_bytes: bytes) -> str:
        # Normalize audio to 16kHz, Mono, 16-bit PCM (Vosk requirements)
        audio = AudioSegment.from_file(io.BytesIO(audio_bytes))
        audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)

        rec = KaldiRecognizer(self.model, 16000)

        # Export to buffer to read as raw frames
        buffer = io.BytesIO()
        audio.export(buffer, format="wav")
        buffer.seek(0)

        with wave.open(buffer, "rb") as wf:
            data = wf.readframes(wf.getnframes())
            rec.AcceptWaveform(data)

        res = json.loads(rec.FinalResult())
        print(res)
        return res.get("text", "")


_stt_instance = None


def init_stt(model_path: str = "services/weights/vosk-model-fa-0.5"):
    global _stt_instance
    global _stt_instance
    if _stt_instance is None:
        _stt_instance = STTService(model_path)
    return _stt_instance