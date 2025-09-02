import os
import torch
from TTS.config import load_config
from TTS.tts.models.vits import Vits
from TTS.utils.audio import AudioProcessor
from TTS.tts.utils.text.tokenizer import TTSTokenizer
import soundfile as sf
import numpy as np
from scipy import signal

# Model paths
MODEL_DIR = "tts_model"
CONFIG_PATH = os.path.join(MODEL_DIR, "config.json")
BEST_MODEL = os.path.join(MODEL_DIR, "best_model.pth")

def enhance_audio(audio, sample_rate):
    audio = audio - np.mean(audio)
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val * 0.8
    
    b, a = signal.butter(4, 80, btype='high', fs=sample_rate)
    audio = signal.filtfilt(b, a, audio)
    
    b, a = signal.butter(4, 8000, btype='low', fs=sample_rate)
    audio = signal.filtfilt(b, a, audio)
    
    threshold = 0.3
    ratio = 3.0
    audio_abs = np.abs(audio)
    mask = audio_abs > threshold
    audio[mask] = np.sign(audio[mask]) * (threshold + (audio_abs[mask] - threshold) / ratio)
    
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val * 0.9
    
    return audio

def generate_speech(text, output_file="output.wav"):
    # Load model
    config = load_config(CONFIG_PATH)
    ap = AudioProcessor.init_from_config(config)
    tokenizer, config = TTSTokenizer.init_from_config(config)
    model = Vits(config, ap, tokenizer, speaker_manager=None)
    
    checkpoint = torch.load(BEST_MODEL, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model'])
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    
    with torch.no_grad():
        text_inputs = tokenizer.text_to_ids(text, language="en")
        text_tensor = torch.LongTensor(text_inputs).unsqueeze(0).to(device)
        
        # Try inference methods
        try:
            outputs = model.inference(text_tensor)
            audio = outputs.get('wav', outputs.get('audio', list(outputs.values())[0]) if isinstance(outputs, dict) else outputs)
        except:
            try:
                text_lengths = torch.LongTensor([text_tensor.size(1)]).to(device)
                audio = model(text_tensor, text_lengths)
            except:
                outputs = model.forward(text_tensor)
                audio = outputs if not isinstance(outputs, dict) else outputs.get('wav', list(outputs.values())[0])
        
        if torch.is_tensor(audio):
            audio = audio.cpu().numpy().squeeze()
        
        if audio.ndim > 1:
            audio = audio.flatten()
        
        enhanced_audio = enhance_audio(audio, ap.sample_rate)
        sf.write(output_file, enhanced_audio, ap.sample_rate)
    
    return output_file

# Usage
text = "Hello Udbhav, how are you doing today?"
output_file = generate_speech(text, "speech_output.wav")
