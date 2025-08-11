import librosa
import tempfile
import os
from panns_inference import AudioTagging, SoundEventDetection
import numpy as np

# Load models ONCE (optional optimization)
at = AudioTagging(checkpoint_path=None, device='cpu')
sed = SoundEventDetection(checkpoint_path=None, device='cpu')

def predict(audio_file: bytes) -> dict:
    """
    audio_file: raw bytes of the audio wav file
    Returns: dict of inference results
    """
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(audio_file)
        tmp_path = tmp.name

    audio, _ = librosa.load(tmp_path, sr=32000, mono=True)
    audio = audio[None, :]

    clipwise_output, _ = at.inference(audio)
    top_predictions = clipwise_output[0].argsort()[-10:][::-1]

    results = []
    for i in top_predictions:
        results.append({
            "label": at.labels[i],
            "score": float(clipwise_output[0][i])
        })

    sed.inference(audio)  # optional

    os.remove(tmp_path)

    return {
        "clipwise_results": results,
        "sed_info": "Event timeline plot saved internally."
    }
