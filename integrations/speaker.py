import io
import os
import threading

# We will always try to import the primary and fallback libraries
# and use boolean flags to track which ones are available.
try:
    from google.cloud import texttospeech
    GCLOUD_AVAILABLE = True
except ImportError:
    GCLOUD_AVAILABLE = False

try:
    # These libraries are needed for audio playback from the API
    from pydub import AudioSegment
    from pydub.playback import play
    PYDUB_AVAILABLE = True
except ImportError:
    PYDUB_AVAILABLE = False

try:
    import pyttsx3
    PYTTSX3_AVAILABLE = True
except ImportError:
    PYTTSX3_AVAILABLE = False

# A lock to ensure only one thread can use the TTS engine at a time
tts_lock = threading.Lock()

# --- Initialize Google Cloud Client ---
client = None
if GCLOUD_AVAILABLE and os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
    try:
        client = texttospeech.TextToSpeechClient()
        print("Google Cloud TTS client initialized successfully.")
    except Exception as e:
        print(f"WARNING: Google Cloud TTS client failed to initialize: {e}")
        client = None
else:
    print("WARNING: Google Cloud credentials not found. TTS will use the local fallback voice.")


def speak(text):
    """
    Vocalizes text using the Google Cloud TTS API with an adjusted speaking rate.
    """
    with tts_lock:
        print(f"\n[AXIS]: {text}")

        # --- Primary Method: Try to use Google Cloud TTS ---
        if client and PYDUB_AVAILABLE:
            try:
                synthesis_input = texttospeech.SynthesisInput(text=text)

                # Configure the voice parameters
                voice = texttospeech.VoiceSelectionParams(
                    language_code="en-US", name="en-US-WaveNet-F"
                )

                # MODIFICATION: Configure the audio output, including the speaking rate
                audio_config = texttospeech.AudioConfig(
                    audio_encoding=texttospeech.AudioEncoding.MP3,
                    # Speed is a multiplier. 1.0 is normal, >1.0 is faster.
                    # 1.25 is a good starting point for a faster, but still clear voice.
                    speaking_rate=1.25
                )

                response = client.synthesize_speech(
                    input=synthesis_input, voice=voice, audio_config=audio_config
                )

                # Load the in-memory MP3 data and play it
                audio_segment = AudioSegment.from_file(io.BytesIO(response.audio_content), format="mp3")
                play(audio_segment)
                return

            except Exception as e:
                print(f"Error with Google Cloud TTS API: {e}")
                print("Falling back to local TTS for this response.")

        # --- Fallback Method: Use local pyttsx3 ---
        if PYTTSX3_AVAILABLE:
            try:
                engine = pyttsx3.init(driverName='sapi5')
                engine.say(text)
                engine.runAndWait()
                engine.stop()
            except Exception as e_local:
                print(f"CRITICAL ERROR: Local TTS fallback also failed: {e_local}")
        else:
            print("CRITICAL ERROR: No TTS engine available. Please install pyttsx3.")
