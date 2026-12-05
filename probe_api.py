"""Sanity-check an API detector config before running a full attack.

Sends audio to the API, prints the raw JSON response and the score parsed from
it, so you can verify `response.score_path` / `score_meaning` are right.

Examples:
    python probe_api.py --api-config configs/my_api.json --audio voice_profiles/male.wav
    python probe_api.py --api-url http://localhost:8000/detect --audio a.wav b.wav
    python probe_api.py --api-config configs/my_api.json --text "Hello there" --tts KokoroTTS
"""
import json
import argparse

from api_detector import APIDetector, load_api_config


def main():
    parser = argparse.ArgumentParser(description="Probe a deepfake-detector HTTP API")
    parser.add_argument("--api-config", type=str, default=None, help="Path to API detector JSON config")
    parser.add_argument("--api-url", type=str, default=None, help="Target URL (overrides the config)")
    parser.add_argument("--audio", nargs="*", default=[], help="Audio file(s) to send")
    parser.add_argument("--text", nargs="*", default=[], help="Text(s) to synthesize with --tts and send")
    parser.add_argument("--tts", type=str, default="KokoroTTS", help="TTS used for --text")
    parser.add_argument("--voice", type=str, default=None, help="TTS voice profile for --text")
    args = parser.parse_args()

    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    config = load_api_config(args.api_config, args.api_url)
    detector = APIDetector(config=config)

    audio_paths = list(args.audio)
    if args.text:
        from tts_utils import TTS_MODELS_REGISTER
        tts = TTS_MODELS_REGISTER[args.tts]()
        if args.voice:
            tts.update_voice(args.voice)
        audio_paths += tts(args.text)

    if not audio_paths:
        parser.error("Give at least one --audio file or --text.")

    print(f"Detector: {detector.detector_name}  URL: {config['url']}  threshold(fake): {detector.threshold}\n")
    for path in audio_paths:
        print(f"== {path}")
        raw = detector.query_raw(path)  # bypasses the cache on purpose
        print("Raw response:")
        print(json.dumps(raw, indent=2)[:2000])
        fake_prob = detector.parse_response(raw)
        verdict = "FAKE" if fake_prob >= detector.threshold else "REAL"
        print(f"Parsed P(fake) = {fake_prob:.4f}  ->  {verdict}\n")


if __name__ == "__main__":
    main()
