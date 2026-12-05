import os
import requests
from tqdm import tqdm
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Override with LING_ADV_CACHE_DIR (e.g. to put models on another drive).
CACHED_DIR = Path(os.environ.get("LING_ADV_CACHE_DIR") or (Path.home() / ".cache" / "audio_linguistic_adversarial"))
CACHED_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR = CACHED_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

tts_cache_dir =CACHED_DIR / "tts_outputs"
detector_cache_dir = CACHED_DIR / "detector_outputs"

detector_cache_dir.mkdir(parents=True, exist_ok=True)
tts_cache_dir.mkdir(parents=True, exist_ok=True)


aasist2_path = MODEL_DIR / "AASIST2.pth"
rawnet2_path = MODEL_DIR / "rawnet2.pth"
clad_path = MODEL_DIR / "CLAD_150_10_2310.pth.tar"
wav2net2_path = MODEL_DIR / "xlsr2_300m.pt"
f5tts_path = MODEL_DIR

model_configs = [
    {
        "path": aasist2_path,
        "url": "https://huggingface.co/VoiceWukong/VoiceWukong/resolve/main/AASIST2.pth?download=true"
    },
    {
        "path": rawnet2_path,
        "url": "https://huggingface.co/VoiceWukong/VoiceWukong/resolve/main/rawnet2.pth?download=true"
    },
    {
        "path": clad_path,
        "url": "https://huggingface.co/VoiceWukong/VoiceWukong/resolve/main/CLAD_150_10_2310.pth.tar?download=true"
    },
    {
        "path": wav2net2_path,
        "url": "https://dl.fbaipublicfiles.com/fairseq/wav2vec/xlsr2_300m.pt"
    }
]

def download_file(url: str, destination_path: Path):
    """Downloads a file from a URL to a specified path, with a progress bar."""
    print(f"Downloading {destination_path.name} from {url}...")
    response = requests.get(url, stream=True)
    response.raise_for_status()  # Raise an exception for bad status codes

    total_size_in_bytes = int(response.headers.get('content-length', 0))
    block_size = 1024 # 1 Kibibyte
    progress_bar = tqdm(total=total_size_in_bytes, unit='iB', unit_scale=True)

    with open(destination_path, 'wb') as file:
        for data in response.iter_content(block_size):
            progress_bar.update(len(data))
            file.write(data)
    progress_bar.close()
    if total_size_in_bytes != 0 and progress_bar.n != total_size_in_bytes:
        raise IOError(f"Incomplete download of {destination_path.name}")
    print(f"Downloaded {destination_path.name} to {destination_path}")


_MODEL_URLS = {str(c["path"]): c["url"] for c in model_configs}


def ensure_checkpoint(model_path: Path) -> Path:
    """Download a checkpoint on first use (instead of at import time)."""
    model_path = Path(model_path)
    if model_path.exists():
        return model_path
    url = _MODEL_URLS.get(str(model_path))
    if url is None:
        raise FileNotFoundError(f"No checkpoint at {model_path} and no known download URL.")
    print(f"Start downloading model checkpoint: {model_path.name}")
    tmp_path = model_path.with_suffix(model_path.suffix + ".part")
    download_file(url, tmp_path)
    tmp_path.rename(model_path)
    return model_path
