from pathlib import Path


FORBIDDEN_TEXT = ["<HOME>", "<CLUSTER_HOST>", "<CLUSTER_USER>"]
FORBIDDEN_NAMES = {"wandb_key.txt", "wandb_probe.txt"}
TEXT_SUFFIXES = {".py", ".toml", ".yaml", ".yml", ".md", ".json", ".sh", ".txt"}
# Directories that contain runtime-generated artifacts (gitignored); skip them.
GENERATED_DIRS = {"runs", "activations", "maps", "checkpoints", "replays",
                  "wandb", "wandb_cache", "plots", "publication_plots",
                  "results", "screenshots", ".venv", ".venv2"}


def test_no_machine_specific_paths_or_credentials():
    root = Path(__file__).resolve().parents[1]
    for path in root.rglob("*"):
        if ".git" in path.parts or path.is_dir():
            continue
        if GENERATED_DIRS.intersection(path.parts):
            continue
        assert path.name not in FORBIDDEN_NAMES
        if path.suffix not in TEXT_SUFFIXES:
            continue
        text = path.read_text(errors="ignore")
        for forbidden in FORBIDDEN_TEXT:
            assert forbidden not in text, f"{forbidden} found in {path}"
