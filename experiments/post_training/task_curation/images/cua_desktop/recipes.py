# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared headless desktop leaf-image recipes for the CUA-Gym task families."""

import subprocess
from dataclasses import dataclass
from pathlib import Path

from experiments.post_training.task_curation.environment import Environment

LATEST_PIN_CUTOFF = "2026-12-25"
BASE_IMAGE = "python:3.12.13-bookworm@sha256:3cd9086bdb30f7c9bc08a3fa621d9842e0d3f6f9291aeb4677e0547817c10b12"
"""The bookworm Python 3.12 base, pinned to the tag's 2026-08-05 index digest so a moved tag cannot
change the Python and OS layers under a published recipe."""
WHEELHOUSE_PATH = "/opt/cua-wheelhouse"

SCRIPT_DIRECTORY = Path(__file__).parent
OFFICE_DOCKERFILE = SCRIPT_DIRECTORY / "office.Dockerfile"
FULL_DOCKERFILE = SCRIPT_DIRECTORY / "full.Dockerfile"
CONTEXT_FILES = {
    "/usr/local/bin/cua-desktop-session": SCRIPT_DIRECTORY / "cua-desktop-session",
    "/usr/local/bin/cua-launch": SCRIPT_DIRECTORY / "cua-launch",
}

OFFICE_REQUIREMENTS = (
    "openpyxl==3.1.5",
    "pyautogui==0.9.54",
    "lxml==6.2.1",
    "python-docx==1.2.0",
    "python-pptx==1.0.2",
    "odfpy==1.4.1",
    "fpdf2==2.8.9",
    "reportlab==5.0.1",
    "pymupdf==1.28.2",
    "Pillow==12.3.0",
    "numpy==2.5.4",
    "pandas==3.0.6",
    "pikepdf==10.17.0",
    "mutagen==1.48.1",
    "msoffcrypto-tool==6.0.0",
    # pyexcel-ods3 owns the ezodf module through its pyexcel-ezodf dependency.
    "pyexcel-ods3==0.6.1",
    "pyexcel-ods==0.6.0",
    "PyPDF2==3.0.1",
    "pypdf==6.20.1",
    "pyyaml==6.0.3",
    "scikit-image==0.26.0",
    "requests==2.34.2",
)
FULL_ADDITIONAL_REQUIREMENTS = (
    "gimpformats==2025",
    "opencv-python-headless==4.14.0.94",
    "python-xlib==0.33",
    "pyperclip==1.11.0",
)
OFFICE_APT = (
    "libreoffice-core",
    "libreoffice-calc",
    "libreoffice-writer",
    "libreoffice-impress",
    "poppler-utils",
    "ghostscript",
    "qpdf",
    "unzip",
    "zip",
    "fonts-dejavu-core",
    "fonts-liberation",
    "ca-certificates",
    "xvfb",
    "xauth",
    "evince",
    "openbox",
    "xdotool",
    "imagemagick",
    "x11-utils",
    "scrot",
    "dbus-x11",
    "procps",
    "python3-tk",
    "libgl1-mesa-dri",
    "libegl-mesa0",
    "libgles2",
    "chromium",
    "lsb-release",
    "git",
    "openssh-client",
    "socat",
    "xdg-utils",
)
FULL_ADDITIONAL_APT = (
    "nodejs",
    "npm",
    "vlc",
    "gimp",
    "ffmpeg",
    "xcftools",
    "nautilus",
    "gnome-terminal",
    "gedit",
    "okular",
    "pandoc",
    "sqlite3",
)
CUA_ENV = {
    "HOME": "/home/user",
    "DISPLAY": ":0",
    "XAUTHORITY": "/home/user/.Xauthority",
    "LANG": "C.UTF-8",
    "TZ": "UTC",
    "LIBGL_ALWAYS_SOFTWARE": "1",
    "DBUS_SESSION_BUS_ADDRESS": "unix:path=/tmp/cua-dbus.sock",
    "PIP_NO_INDEX": "1",
    "PIP_FIND_LINKS": WHEELHOUSE_PATH,
    "SAL_USE_VCLPLUGIN": "gen",
}

CUA_DESKTOP_OFFICE = Environment(
    requirements=OFFICE_REQUIREMENTS,
    apt=OFFICE_APT,
    env=CUA_ENV,
    dockerfile=OFFICE_DOCKERFILE,
    context_files=CONTEXT_FILES,
    base_image=BASE_IMAGE,
    wheelhouse=WHEELHOUSE_PATH,
    exclude_newer=LATEST_PIN_CUTOFF,
)
CUA_DESKTOP_FULL = Environment(
    requirements=(*OFFICE_REQUIREMENTS, *FULL_ADDITIONAL_REQUIREMENTS),
    apt=(*OFFICE_APT, *FULL_ADDITIONAL_APT),
    env=CUA_ENV,
    dockerfile=FULL_DOCKERFILE,
    context_files=CONTEXT_FILES,
    base_image=BASE_IMAGE,
    wheelhouse=WHEELHOUSE_PATH,
    exclude_newer=LATEST_PIN_CUTOFF,
)

CUA_DESKTOP_OFFICE_IMPORTS = (
    "openpyxl",
    "docx",
    "pptx",
    "odf",
    "fpdf",
    "fitz",
    "pymupdf",
    "PIL",
    "numpy",
    "pandas",
    "pikepdf",
    "mutagen",
    "msoffcrypto",
    "requests",
    "lxml",
    "ezodf",
    "yaml",
    "skimage",
)
CUA_DESKTOP_FULL_IMPORTS = (
    *CUA_DESKTOP_OFFICE_IMPORTS,
    "gimpformats",
    "cv2",
    "Xlib",
    "pyperclip",
)
CUA_DESKTOP_OFFICE_SIZE_LIMIT_BYTES = 3 * 1024**3
CUA_DESKTOP_FULL_SIZE_LIMIT_BYTES = 5 * 1024**3


@dataclass(frozen=True)
class RecipeCheck:
    """CI gates a published recipe must pass after the secret scan and before the push."""

    max_bytes: int
    smoke_imports: tuple[str, ...]


@dataclass(frozen=True)
class DesktopRecipe:
    """A published desktop image and the gate its build must pass before the push."""

    environment: Environment
    check: RecipeCheck


CUA_DESKTOP_RECIPES: dict[str, DesktopRecipe] = {
    "cua-desktop-office": DesktopRecipe(
        CUA_DESKTOP_OFFICE,
        RecipeCheck(
            max_bytes=CUA_DESKTOP_OFFICE_SIZE_LIMIT_BYTES,
            smoke_imports=CUA_DESKTOP_OFFICE_IMPORTS,
        ),
    ),
    "cua-desktop-full": DesktopRecipe(
        CUA_DESKTOP_FULL,
        RecipeCheck(
            max_bytes=CUA_DESKTOP_FULL_SIZE_LIMIT_BYTES,
            smoke_imports=CUA_DESKTOP_FULL_IMPORTS,
        ),
    ),
}
"""Published desktop recipes, keyed by the image recipe name that carries each one's gate."""


def validate_recipe_image(recipe_name: str, image: str) -> None:
    """Apply the recipe's uncompressed size gate, smoke imports, and desktop startup probe."""
    check = CUA_DESKTOP_RECIPES[recipe_name].check
    size_output = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Size}}", image],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    size = int(size_output)
    if size > check.max_bytes:
        raise RuntimeError(
            f"{image} is {size} bytes, exceeding {recipe_name}'s uncompressed size gate of {check.max_bytes} bytes"
        )
    imports = ", ".join(repr(name) for name in check.smoke_imports)
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            image,
            "python3",
            "-c",
            f"import importlib\nfor name in ({imports},):\n    importlib.import_module(name)",
        ],
        check=True,
    )
    subprocess.run(["docker", "run", "--rm", image, "cua-desktop-session", "start"], check=True)
