import whisper
import pyaudio
import numpy as np

# Load the Whisper model
model = whisper.load_model("turbo")

# Audio recording settings
RATE = 16000          # Sample rate (Whisper expects 16 kHz audio)
CHANNELS = 1          # Mono audio
CHUNK = 1024          # Number of frames per buffer
RECORD_SECONDS = 30   # Duration for each recording segment (in seconds)

def record_audio(duration=RECORD_SECONDS):
    """Record audio from the default microphone for a given duration."""
    p = pyaudio.PyAudio()
    stream = p.open(format=pyaudio.paFloat32,
                    channels=CHANNELS,
                    rate=RATE,
                    input=True,
                    frames_per_buffer=CHUNK)
    print(f"Recording for {duration} seconds...")
    frames = []
    num_frames = int(RATE / CHUNK * duration)
    for _ in range(num_frames):
        data = stream.read(CHUNK)
        frames.append(np.frombuffer(data, dtype=np.float32))
    print("Recording finished.")
    stream.stop_stream()
    stream.close()
    p.terminate()
    # Combine the list of numpy arrays into one array
    return np.hstack(frames)

while True:
    # Record live audio from the microphone
    audio = record_audio(RECORD_SECONDS)
    
    # Ensure the audio length fits 30 seconds exactly (pads or trims as needed)
    audio = whisper.pad_or_trim(audio)
    
    # Convert the audio into a log-Mel spectrogram
    mel = whisper.log_mel_spectrogram(audio, n_mels=model.dims.n_mels).to(model.device)
    
    # Detect the spoken language
    _, probs = model.detect_language(mel)
    detected_lang = max(probs, key=probs.get)
    print(f"Detected language: {detected_lang}")
    
    # Decode (transcribe) the audio
    options = whisper.DecodingOptions()
    result = whisper.decode(model, mel, options)
    
    # Print the recognized text
    print("Recognized text:", result.text)
