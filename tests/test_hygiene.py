"""No machine-specific path, account name or credential in any text file of the repository.

The released tree writes cluster and local paths as placeholders (<WORK>, <CLUSTER_HOME>, <VAULT>, <HOME>,
<CLUSTER_USER>, <CLUSTER_HOST>, <WANDB_ENTITY>). The texts they replaced are not named here: the test compares the
sha256 of every word of every text file with the sha256 of those texts, so the test itself publishes none of them.
"""
import hashlib
import re
from pathlib import Path

# sha256 of the replaced account names, host alias and W&B entity (a word: letters, digits, ".", "_", "-")
FORBIDDEN_WORD_SHA256 = {
    "129e432ca05e42a637c5c9f7b20e486fa1cb9a62ae946df62140e980e559fd55",   # the cluster user name
    "f5b262aeefd3d1cb7056fa6d4b2a4edeae9b01f1553c19a3f290a35488a4801c",   # the cluster login host alias
    "c413eb8a7c9415f5f8ab446ee87b55f6d636d63c1af34c861949d6a300b8f6c7",   # the local user name (home path)
    "d38490333aa18f2823cc70c0f3ed4d38908504dc71e98ee061ee7af8e91d13a6",   # the W&B entity
}
# cluster file systems and home directories, written out instead of a placeholder
FORBIDDEN_PATTERNS = [
    re.compile(r"/home/(woody|vault|hpc|atuin|saturn|titan|janus)/"),
    re.compile(r"/home/[A-Za-z0-9_.-]+/(Uni|Data|Documents|Desktop)/"),
    # credentials: a W&B key is 40 hex characters (a git pin "@<40 hex>" is not one), GitHub and AWS tokens, keys
    re.compile(r"(?<![@0-9a-f])[0-9a-f]{40}(?![0-9a-f])"),
    re.compile(r"\b(ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?i)(api[_-]?key|secret|password)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{20,}"),
]
FORBIDDEN_NAMES = {"wandb_key.txt", "wandb_probe.txt", ".env", ".netrc"}
WORD = re.compile(r"[A-Za-z0-9_.-]+")
# Directories that contain runtime-generated artifacts (gitignored); skip them.
GENERATED_DIRS = {"runs", "activations", "maps", "checkpoints", "replays",
                  "wandb", "wandb_cache", "plots", "publication_plots",
                  "results", "screenshots", ".venv", ".venv2", "__pycache__", ".pytest_cache", ".ruff_cache"}
GENERATED_SUFFIXES = {".pyc"}
# the W&B fields of the run configs hold no account: empty (~ or null), the placeholder or the template's CHANGE_ME
WANDB_FIELD = re.compile(r"^\s*entity:\s*(.*)$", re.M)


def _text_files(root):
    for path in sorted(root.rglob("*")):
        if path.is_dir() or ".git" in path.parts or path.name.endswith(".egg-info"):
            continue
        if GENERATED_DIRS.intersection(path.parts) or any(p.endswith(".egg-info") for p in path.parts):
            continue
        yield path


def test_no_machine_specific_paths_or_credentials():
    root = Path(__file__).resolve().parents[1]
    scanned = 0
    for path in _text_files(root):
        assert path.name not in FORBIDDEN_NAMES, f"credential file {path}"
        if path.suffix in GENERATED_SUFFIXES:
            continue
        data = path.read_bytes()
        if b"\0" in data[:8192]:   # binary (the curriculum pickle)
            continue
        text = data.decode("utf-8", errors="replace")
        scanned += 1
        for word in set(WORD.findall(text)):
            for part in {word, word.strip(".-_")}:
                assert hashlib.sha256(part.encode()).hexdigest() not in FORBIDDEN_WORD_SHA256, \
                    f"a replaced account name, host alias or W&B entity in {path}"
        for pattern in FORBIDDEN_PATTERNS:
            m = pattern.search(text)
            assert m is None, f"{pattern.pattern} matches in {path}: {m.group(0)[:12]}..."
        for value in WANDB_FIELD.findall(text):
            assert value.strip().strip('"\'') in {"<WANDB_ENTITY>", "CHANGE_ME", "null", "~", ""}, \
                f"W&B entity {value!r} in {path}"
    assert scanned > 200, f"only {scanned} text files scanned"
