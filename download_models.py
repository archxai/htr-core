# download_models.py
import json
import os
from huggingface_hub import snapshot_download

def main():
    lang_file = os.getenv("HTR_LANGUAGES_FILE", "languages.json")
    print(f"Loading languages from {lang_file}...")
    
    with open(lang_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    for lang, config in data.items():
        repo = config["repo"] if isinstance(config, dict) else config
        print(f"Downloading model for {lang}: {repo}...")
        try:
            snapshot_download(repo_id=repo)
            print(f"✓ Successfully downloaded {repo}")
        except Exception as e:
            print(f"✗ Failed to download {repo}: {e}")

if __name__ == "__main__":
    main()