from pathlib import Path

UTILS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = UTILS_DIR.parent

KEY_PATH = PROJECT_ROOT.parent / "WSL2.txt"


def get_ali_config(key_path: Path = KEY_PATH) -> tuple[str, str]:
    if not Path(key_path).is_file():
        return "", ""
    try:
        content = Path(key_path).read_text(encoding="utf-8")
        api_key = (
            content.split("ali-api=", 1)[1].splitlines()[0].strip()
            if "ali-api=" in content
            else ""
        )
        api_host = (
            content.split("ali-url=", 1)[1].splitlines()[0].strip()
            if "ali-url=" in content
            else ""
        )
        return api_key, api_host
    except OSError:
        return "", ""
