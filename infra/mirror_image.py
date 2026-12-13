"""Copy the engine image from public ECR to ``cr.hf.co`` on a CPU-only Modal container, so the bytes never pass through
a laptop and HF Jobs pull from a registry that does not rate-limit them. Run: ``modal run infra/mirror_image.py``."""

import os
import subprocess
import sys

import modal

SOURCE = "public.ecr.aws/whitecircle/halo:sglang-0.5.22-1.3.0"
DESTINATION = "cr.hf.co/shreyansh6/halo:sglang-0.5.22-1.3.0"
REGISTRY, REGISTRY_USER = "cr.hf.co", "shreyansh6"
CRANE_URL = (
    "https://github.com/google/go-containerregistry/releases/download/v0.20.3/go-containerregistry_Linux_x86_64.tar.gz"
)

app = modal.App("halo-image-mirror")
image = (
    modal.Image.debian_slim()
    .apt_install("curl", "ca-certificates")
    .run_commands(f"curl -fsSL {CRANE_URL} | tar -xz -C /usr/local/bin crane")
)


def crane(*args: str, env: dict[str, str] | None = None) -> str:
    result = subprocess.run(
        ["crane", *args], capture_output=True, text=True, check=False, env={**os.environ, **(env or {})}
    )
    if result.returncode:
        raise RuntimeError(f"crane {args[0]} failed: {result.stderr[-1500:]}")
    return result.stdout


@app.function(
    image=image, timeout=3000, secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})]
)
def mirror() -> str:
    subprocess.run(
        ["crane", "auth", "login", REGISTRY, "-u", REGISTRY_USER, "--password-stdin"],
        input=os.environ["HF_TOKEN"],
        text=True,
        check=True,
        capture_output=True,
    )
    crane("copy", SOURCE, DESTINATION)
    anonymous = {"DOCKER_CONFIG": "/tmp/no-auth"}
    digest = crane("digest", DESTINATION, env=anonymous).strip()
    return f"{DESTINATION}@{digest}"


@app.local_entrypoint()
def main() -> None:
    sys.stdout.write(f"{mirror.remote()}\n")
