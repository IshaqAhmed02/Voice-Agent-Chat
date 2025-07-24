import time
import pyaudio
import webrtcvad
import collections
import numpy as np
import whisper

# --------------------------
# Configuration parameters
# --------------------------
RATE = 16000                         # Sample rate for both VAD and Whisper
FRAME_DURATION_MS = 30               # Duration of each audio frame (in milliseconds)
FRAME_SIZE = int(RATE * FRAME_DURATION_MS / 1000)  # Samples per frame
VAD_MODE = 3                         # VAD aggressiveness (0-3; higher = more aggressive)

# Silence detection parameters
SILENCE_DURATION_MS = 500            # 500 ms of silence to mark the end of speech
SILENCE_FRAMES = int(SILENCE_DURATION_MS / FRAME_DURATION_MS)

# Maximum utterance duration: if exceeded, process the utterance regardless of silence
MAX_UTTERANCE_DURATION_MS = 10000    # 10 seconds max utterance length
MAX_UTTERANCE_FRAMES = int(MAX_UTTERANCE_DURATION_MS / FRAME_DURATION_MS)

# --------------------------
# Setup VAD, PyAudio, and Whisper
# --------------------------
vad = webrtcvad.Vad(VAD_MODE)

p = pyaudio.PyAudio()
stream = p.open(format=pyaudio.paInt16,
                channels=1,
                rate=RATE,
                input=True,
                frames_per_buffer=FRAME_SIZE)

# Load Whisper model (e.g., "turbo")
model = whisper.load_model("turbo")

# --------------------------
# Buffers and state variables for speech detection
# --------------------------
silence_buffer = collections.deque(maxlen=SILENCE_FRAMES)
utterance_frames = []  # list to hold raw audio frames
in_speech = False
utterance_frame_count = 0
utterance_start_time = None

print("Listening... Press Ctrl+C to stop.")

try:
    while True:
        # Read one frame from the stream
        frame = stream.read(FRAME_SIZE)
        is_speech = vad.is_speech(frame, RATE)

        if is_speech:
            if not in_speech:
                in_speech = True
                utterance_start_time = time.time()
                print("Speech started...")
            utterance_frames.append(frame)
            utterance_frame_count += 1
            silence_buffer.clear()  # reset silence when speech is detected
        else:
            if in_speech:
                silence_buffer.append(frame)
                # If we've seen enough silence, end the utterance
                if len(silence_buffer) == SILENCE_FRAMES:
                    print("Silence detected, processing utterance...")
                    # Process the current utterance
                    audio_data = b"".join(utterance_frames)
                    audio_np = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0

                    # Ignore very short utterances (less than 0.5 sec)
                    if len(audio_np) < RATE * 0.5:
                        print("Utterance too short, skipping...")
                    else:
                        # Adjust length for Whisper (pad/trim to 30 sec)
                        audio_segment = whisper.pad_or_trim(audio_np)
                        mel = whisper.log_mel_spectrogram(audio_segment, n_mels=model.dims.n_mels).to(model.device)

                        # Language detection
                        _, probs = model.detect_language(mel)
                        detected_lang = max(probs, key=probs.get)
                        print(f"Detected language: {detected_lang}")

                        # Transcription
                        options = whisper.DecodingOptions()
                        result = whisper.decode(model, mel, options)
                        print("Transcription:", result.text)
                    
                    # Reset for next utterance
                    utterance_frames = []
                    silence_buffer.clear()
                    in_speech = False
                    utterance_frame_count = 0

        # If the utterance has been going on too long without silence, process it anyway
        if in_speech and utterance_frame_count >= MAX_UTTERANCE_FRAMES:
            print("Maximum utterance duration reached, processing utterance...")
            audio_data = b"".join(utterance_frames)
            audio_np = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0

            if len(audio_np) < RATE * 0.5:
                print("Utterance too short, skipping...")
            else:
                audio_segment = whisper.pad_or_trim(audio_np)
                mel = whisper.log_mel_spectrogram(audio_segment, n_mels=model.dims.n_mels).to(model.device)

                _, probs = model.detect_language(mel)
                detected_lang = max(probs, key=probs.get)
                print(f"Detected language: {detected_lang}")

                options = whisper.DecodingOptions()
                result = whisper.decode(model, mel, options)
                print("Transcription:", result.text)
            
            # Reset after processing
            utterance_frames = []
            silence_buffer.clear()
            in_speech = False
            utterance_frame_count = 0

except KeyboardInterrupt:
    print("Stopping...")
finally:
    stream.stop_stream()
    stream.close()
    p.terminate()
