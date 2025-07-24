import whisper
import pyaudio
import numpy as np
import subprocess
from kokoro import KPipeline
import sounddevice as sd
import soundfile as sf

# ---------------------------
# 1. Set up STT (Whisper)
# ---------------------------
# Load the Whisper model (using "turbo" here)
model = whisper.load_model("turbo")

# Audio recording settings for STT
RATE = 16000          # Sample rate (Whisper expects 16 kHz audio)
CHANNELS = 1          # Mono audio
CHUNK = 1024          # Number of frames per buffer
# For a conversational bot, a shorter duration is preferable (e.g. 5 seconds)
RECORD_SECONDS = 5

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
    # Combine frames into one array
    return np.hstack(frames)

# ---------------------------
# 2. Set up LLM (Ollama)
# ---------------------------
def query_llm(prompt):
    """
    Query the LLM using Ollama.
    Adjust the command and model name as needed.
    """
    try:
        # Example: calling `ollama chat llama2`
        # Ensure that Ollama is installed and properly configured on your system.
        cmd = ["ollama", "run", "vortex/helpingai-9b"]
        process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        # Pass the prompt to the LLM
        output, error = process.communicate(prompt)
        if process.returncode == 0:
            return output.strip()
        else:
            print("Ollama error:", error)
            return "Sorry, I encountered an error processing your request."
    except Exception as e:
        print("Error calling Ollama:", e)
        return "Sorry, I encountered an error processing your request."

# ---------------------------
# 3. Set up TTS (Kokoro)
# ---------------------------
# Initialize the Kokoro TTS pipeline; use lang_code='a' for American English (change as needed)
pipeline = KPipeline(lang_code='a')

# ---------------------------
# 4. Main Conversation Loop
# ---------------------------
print("Starting AI speech bot. Press Ctrl+C to exit.")

while True:
    # Record user speech
    audio = record_audio(RECORD_SECONDS)
    # Whisper expects 30-second chunks, so pad/trim the recorded audio accordingly
    audio = whisper.pad_or_trim(audio)
    
    # Convert audio into a log‑Mel spectrogram and detect language
    mel = whisper.log_mel_spectrogram(audio, n_mels=model.dims.n_mels).to(model.device)
    _, probs = model.detect_language(mel)
    detected_lang = max(probs, key=probs.get)
    print(f"Detected language: {detected_lang}")
    
    # Decode (transcribe) the audio using Whisper
    options = whisper.DecodingOptions()
    result = whisper.decode(model, mel, options)
    user_text = result.text.strip()
    print("User said:", user_text)
    
    if user_text == "":
        print("Didn't catch that. Please speak again.")
        continue

    # Query the LLM (via Ollama) with the transcribed text
    llm_response = query_llm(user_text)
    print("LLM response:", llm_response)
    
    # Convert the LLM response into speech using Kokoro TTS.
    # The pipeline returns a generator of tuples: (graphemes, phonemes, audio)
    generator = pipeline(llm_response, voice='af_heart', speed=1, split_pattern=r'\n+')
    audio_segments = []
    for gs, ps, audio_segment in generator:
        audio_segments.append(audio_segment)
    if audio_segments:
        # Concatenate audio segments if multiple segments are generated
        combined_audio = np.concatenate(audio_segments)
        # Play the generated speech (TTS output)
        print("Speaking...")
        sd.play(combined_audio, 24000)
        sd.wait()
        # Optionally, save the output audio to a file:
        sf.write("output.wav", combined_audio, 24000)
