# VITS Text-to-Speech Model

A high-quality Text-to-Speech model trained on LJSpeech dataset using the VITS (Variational Inference with adversarial learning for end-to-end Text-to-Speech) architecture from Coqui-TTS.

## 🎯 Model Overview

This TTS model generates natural-sounding speech from text input using a neural vocoder approach. The model was trained with ultra-conservative settings optimized for stability and reliability.

### Key Features
- **Architecture**: VITS (Variational Inference Text-to-Speech)
- **Dataset**: LJSpeech-1.1 (single female speaker)
- **Sample Rate**: 22,050 Hz
- **Audio Quality**: High-fidelity speech synthesis
- **Language**: English (US)
- **Phoneme Support**: Yes (with phoneme cleaners)

## 📋 Model Specifications

| Parameter | Value |
|-----------|-------|
| Architecture | VITS |
| Hidden Channels | 48 |
| Spectral Channels | 513 |
| Mel Channels | 80 |
| Segment Size | 20 |
| Sample Rate | 22,050 Hz |
| Hop Length | 256 |
| Win Length | 1024 |
| FFT Size | 1024 |

## 🛠️ Installation

### Requirements
```bash
pip install TTS torch soundfile scipy numpy
```

### Additional Dependencies
- `torch` (with CUDA support recommended)
- `TTS` (Coqui-TTS)
- `soundfile`
- `scipy`
- `numpy`

## 📁 File Structure

```
tts_model/
├── README.md                 # This file
├── config.json              # Model configuration
├── best_model.pth           # Trained model weights
├── tts_inference.py         # Inference script
└── tts_working.py          # Training script (reference)
```

## 🎓 Training Details

### Training Configuration
- **Epochs**: 150
- **Batch Size**: 12 (ultra-conservative for stability)
- **Learning Rate**: 2e-4 (conservative)
- **Optimizer**: AdamW
- **Scheduler**: ExponentialLR (γ=0.9998)
- **Mixed Precision**: Disabled (for maximum stability)
- **Workers**: 1 (single worker for reliability)

### Training Features
- **Phoneme-based**: Uses phoneme cleaners for better pronunciation
- **Caching**: Phoneme cache for faster training
- **Gradient Clipping**: [50.0, 50.0] for stability
- **Memory Management**: Ultra-conservative CUDA memory allocation
- **Progress Monitoring**: Real-time training progress tracking

### Loss Configuration
- KL Loss Alpha: 1.0
- Discriminator Loss Alpha: 1.0
- Generator Loss Alpha: 1.0
- Feature Loss Alpha: 1.0
- Mel Loss Alpha: 45.0

## 🚀 Usage

### Quick Start
```python
from tts_inference import generate_speech

# Generate speech from text
text = "Hello, this is a test of the text to speech system."
output_file = generate_speech(text, "output.wav")
print(f"Audio saved to: {output_file}")
```

### Detailed Usage
```python
import os
import torch
from TTS.config import load_config
from TTS.tts.models.vits import Vits
from TTS.utils.audio import AudioProcessor
from TTS.tts.utils.text.tokenizer import TTSTokenizer
import soundfile as sf

# Model paths
MODEL_DIR = "tts_model"
CONFIG_PATH = os.path.join(MODEL_DIR, "config.json")
BEST_MODEL = os.path.join(MODEL_DIR, "best_model.pth")

def load_model():
    config = load_config(CONFIG_PATH)
    ap = AudioProcessor.init_from_config(config)
    tokenizer, config = TTSTokenizer.init_from_config(config)
    model = Vits(config, ap, tokenizer, speaker_manager=None)
    
    checkpoint = torch.load(BEST_MODEL, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model'])
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    
    return model, ap, tokenizer, config

def synthesize(text, model, ap, tokenizer, output_path="output.wav"):
    with torch.no_grad():
        text_inputs = tokenizer.text_to_ids(text, language="en")
        text_tensor = torch.LongTensor(text_inputs).unsqueeze(0)
        
        if torch.cuda.is_available():
            text_tensor = text_tensor.cuda()
        
        # Generate audio
        outputs = model.inference(text_tensor)
        audio = outputs['wav'] if isinstance(outputs, dict) else outputs
        
        if torch.is_tensor(audio):
            audio = audio.cpu().numpy().squeeze()
        
        # Save audio
        sf.write(output_path, audio, ap.sample_rate)
        return output_path

# Usage example
model, ap, tokenizer, config = load_model()
output_file = synthesize("Your text here", model, ap, tokenizer)
```

## 🎵 Audio Enhancement

The model includes built-in audio enhancement features:
- **Normalization**: Automatic volume normalization
- **High-pass Filter**: Removes low-frequency noise (80 Hz cutoff)
- **Low-pass Filter**: Anti-aliasing filter (8 kHz cutoff)
- **Dynamic Range Compression**: Soft compression for consistent levels
- **Final Limiting**: Prevents clipping with 0.9 peak limit

## ⚡ Performance

### Training Performance
- **Training Time**: ~6-7 hours (ultra-conservative settings)
- **Memory Usage**: ~6 GB GPU memory (75% allocation)
- **Stability**: 100% success rate with conservative settings

### Inference Performance
- **Speed**: Real-time+ synthesis on modern GPUs
- **Quality**: High-fidelity natural speech
- **Latency**: Low latency for interactive applications

## 🔧 Troubleshooting

### Common Issues

**CUDA Out of Memory**
```bash
# Reduce batch size or use CPU
export CUDA_VISIBLE_DEVICES=""  # Force CPU usage
```

**Model Loading Issues**
```python
# Ensure correct paths
assert os.path.exists("tts_model/config.json")
assert os.path.exists("tts_model/best_model.pth")
```

**Audio Quality Issues**
- Check input text for special characters
- Ensure proper phoneme processing
- Verify sample rate compatibility

### Environment Variables
```bash
export CUDA_LAUNCH_BLOCKING=1          # For debugging
export TTS_LOG_LEVEL=ERROR            # Reduce logging
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
```

## 📊 Model Metrics

### Training Dataset
- **Dataset**: LJSpeech-1.1
- **Speaker**: Single female speaker (Linda Johnson)
- **Duration**: ~24 hours of audio
- **Samples**: ~13,100 utterances
- **Validation Split**: 1.5% (conservative)

### Model Size
- **Parameters**: ~10M trainable parameters
- **Model File**: ~40 MB
- **Config File**: ~2 KB

## 🎯 Use Cases

- **Voice Assistants**: Natural voice responses
- **Audiobook Narration**: Long-form text reading
- **Accessibility Tools**: Text-to-speech for visually impaired
- **Content Creation**: Voiceovers and narration
- **Language Learning**: Pronunciation examples
- **Interactive Applications**: Real-time speech synthesis

## 📝 Notes

### Training Philosophy
This model was trained with "ultra-conservative" settings prioritizing:
- **Reliability**: 100% success rate over speed
- **Stability**: Conservative memory management
- **Quality**: Thorough convergence over quick results

### Technical Details
- Uses phoneme-based text processing for better pronunciation
- Implements variational inference for diverse speech generation
- Includes adversarial training for realistic audio quality
- Conservative learning rates ensure stable convergence

## 🤝 Contributing

To improve this model:
1. Experiment with different texts and evaluate quality
2. Report issues with specific text inputs
3. Suggest enhancements for audio post-processing
4. Share performance benchmarks on different hardware

## 📄 License

This model implementation uses Coqui-TTS framework and LJSpeech dataset. Please refer to their respective licenses for usage terms.

## 🙏 Acknowledgments

- **Coqui-TTS**: For the excellent TTS framework
- **LJSpeech**: For the high-quality speech dataset
- **VITS Authors**: For the innovative architecture
- **PyTorch**: For the deep learning framework

---

**Model Version**: 1.0  
**Last Updated**: September 2025  
**Framework**: Coqui-TTS with PyTorch  
**Dataset**: LJSpeech-1.1