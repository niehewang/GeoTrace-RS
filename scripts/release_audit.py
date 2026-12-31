"""Check tracked files, distribution metadata and portable Python syntax."""
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
SELF = Path(__file__).relative_to(ROOT).as_posix()
REQUIRED = {
    ".gitignore", ".gitattributes", ".github/workflows/ci.yml", "CITATION.cff",
    "README.md", "SECURITY.md", "requirements.txt", "demo.py", "replay.py",
    "src/trace.py", "src/exact_integer.py", "src/scan.py", "src/boxmax.cpp",
    "scripts/check.py", "tests/test_trace_frozen.py", "build.sh", "reports.sh",
    "plots.sh", "docs/reproduction.md", SELF,
}
HOSTS = {
    "doi.org", "www.kaggle.com", "zenodo.org", "landcover.ai.linuxpolska.com",
    "www.cs.toronto.edu", "github.com", "download.pytorch.org",
}
# BEGIN RULES
PATTERNS = {
    "credential": r"(?i)BEGIN [A-Z ]*PRIVATE KEY|(?:api[_-]?key|password|passwd|secret|token|cookie|authorization|access[_-]?key)[\"' ]*\s*[:=]\s*(?!_(PARENT|ARCHIVE_CONTEXT)\.set\()\S|bearer\s+\S{10,}|(?:gh[pousr]_|github_pat_|hf_|sk-|AKIA|ASIA)[a-z0-9_-]{14,}",
    "identifier": r"(?i)[\w.+-]+@[\w.-]+\.[a-z]{2,}|(?<!\w)(?:\d{1,3}\.){3}\d{1,3}(?!\w)|\b[\w.-]+\.(?:local|internal|lan|intranet|ts\.net)\b|\b(?:ssh|sftp|scp|proxyjump|tailscale|hostname)\b",
    "local directory": r"(?i)\b[a-z]:[\\/]|\\\\[\w.-]+\\|(?<![\w.])/(?:home|data|users|root|mnt|srv|opt|temp|workspace|media|volumes|private|scratch|var|tmp|etc)/|~/",
    "private reference": r"(?i)docs\.google|drive\.google|(?:http|ftp|file)://|[a-z]+://[^/\s]+:[^/\s]+@",
    "project records": r"(?i)research[ _-]?os\b|(?:current_decision|next_action|latest_handoff|project_state|idea_decision|experiment_execution|paper_writing|codex|chatgpt|handoff|return-to-chat|reviewer|approval chain|work order)\b|\.research-(os|runs)",
    "publishing metadata": r"(?i)\b(?:tg[r]s|tpami|tdsc|tifs|tsc|grsl|jstars|submission|rebuttal)\b|submitted to|under review|target (?:venue|journal)|transactions on geoscience|cover letter",
}
URL_RE = r'https://[^\s"<>]+'
# END RULES


def require(ok, message):
    if not ok:
        raise ValueError(message)


def scan(name, data):
    path = PurePosixPath(name)
    require(name and not path.is_absolute() and ".." not in path.parts and
            re.fullmatch(r"[a-zA-Z0-9_.\-/]+", name), "invalid path")
    require(not set(p.lower() for p in path.parts).intersection({
        "data", "assets", "out", "weights", "images", "logs", "checkpoint",
        "cache", "private", "raw", "__pycache__", ".venv", ".keys", "internal"
    }), "unexpected directory in " + name)
    require(path.suffix.lower() in {".py", ".cpp", ".sh", ".md", ".cff", ".yml"} or
            name in {".gitignore", ".gitattributes", "requirements.txt"}, "unexpected file " + name)
    require(not any(p.startswith(".env") for p in path.parts), "environment file " + name)
    require(0 < len(data) <= 512 * 1024 and b"\x00" not in data, "binary or size " + name)
    text = data.decode("utf-8-sig")
    require(text.count("\ufffd") == 0, "decode error " + name)
    if name.endswith(".py"):
        compile(text, name, "exec")
    if name == SELF:
        text = re.sub(r"(?ms)^# BEGIN RULES\n.*?^# END RULES$", "", text)
    for label, pattern in PATTERNS.items():
        require(not re.search(pattern, name+"\n"+text), label + " in " + name)
    for url in re.findall(URL_RE, text):
        parsed = urlsplit(url.rstrip(").'"))
        require(parsed.netloc in HOSTS and not parsed.query and not parsed.fragment,
                "check external URL in " + name)


def paths():
    if (ROOT / ".git").exists():
        names = subprocess.check_output(["git", "ls-files", "-z", "--cached", "--others",
                                         "--exclude-standard"], cwd=ROOT)
        return set(names.decode().rstrip("\0").split("\0"))
    # Archives downloaded without Git metadata can contain locally built kernels.
    generated = {f"{base}.{suffix}" for suffix in ("dll", "so", "dylib")
                 for base in ("src/boxmax_native", "src/softbox_native",
                              "src/libexternal_fast", "tools/libfuzzy_map")}
    def walk(folder):
        for p in folder.iterdir():
            name = p.relative_to(ROOT).as_posix()
            if p.is_symlink():
                yield name
            elif p.is_dir():
                if name not in {"assets", "out", ".venv"} and p.name != "__pycache__":
                    yield from walk(p)
            elif name not in generated:
                yield name
    return set(walk(ROOT))


def audit():
    names = paths()
    require(REQUIRED <= names, "missing scientific or repository files")
    for n in sorted(names):
        p = ROOT / n
        require(p.is_file() and not p.is_symlink() and p.resolve() == p and
                p.stat().st_size <= 512 * 1024, "check file " + n)
        scan(n, p.read_bytes())
    def read(n):
        return (ROOT / n).read_text(encoding="utf-8")
    readme = read("README.md")
    require("CITATION.cff" in readme and "SECURITY.md" in readme and
            "No software license" in readme and not any(x.upper().startswith("LICENSE") for x in names),
            "reconcile citation, license or security information")
    citation = read("CITATION.cff")
    require("type: software" in citation and "GeoTrace-RS" in citation and
            "license:" not in citation, "reconcile citation")
    workflow = read(".github/workflows/ci.yml")
    require(all(x in workflow for x in ("scripts/release_audit.py", "scripts/check.py",
                                          "sh build.sh", "contents: read")), "incomplete CI")
    for n in ("build.sh", "reports.sh", "plots.sh"):
        for source in re.findall(r"\b(?:src|tools)/[\w.-]+\.(?:cpp|py)\b", read(n)):
            require(source in names, "missing command dependency " + source)
    print("Checked", len(names), "text files and repository metadata.")


if __name__ == "__main__":
    try:
        audit()
    except (ValueError, OSError, SyntaxError) as exc:
        sys.exit(str(exc))
