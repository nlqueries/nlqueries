"""What the image carries, and which image the compose file runs.

The Dockerfile adds nothing over the base image: the healthcheck is Python,
which the base already has, so an HTTP client such as `curl` would be one more
package to patch for nothing. Its one apt step only upgrades packages the
base already has, to exact versions, while no base digest carries a Debian
security release yet. The compose file and the docs name a released
version of the image rather than `:latest`, so `docker compose up` starts the
release they were written for.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml
from packaging.version import Version

ROOT = Path(__file__).resolve().parent.parent
IMAGE = "nlqueries/core"


def _instructions() -> list[str]:
    """The Dockerfile's instructions, continuation lines joined, comments dropped."""
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if not line.lstrip().startswith("#")]
    return [i.strip() for i in "\n".join(lines).replace("\\\n", " ").splitlines() if i.strip()]


def _compose_image() -> str:
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    image: str = compose["services"]["nlqueries-core"]["image"]
    return image


def test_no_instruction_installs_or_runs_curl() -> None:
    assert not [i for i in _instructions() if re.search(r"\bcurl\b", i)]


def _apt_steps() -> list[str]:
    return [i for i in _instructions() if re.search(r"\b(apt-get|apt|apk|dpkg)\b", i)]


def test_the_only_apt_step_upgrades_and_adds_nothing() -> None:
    """--only-upgrade skips a name the base does not have, so no package is added."""
    (step,) = _apt_steps()
    commands = [c.strip() for c in step.removeprefix("RUN ").split("&&")]
    assert commands[0] == "apt-get update"
    assert commands[-1] == "rm -rf /var/lib/apt/lists/*"
    (install,) = commands[1:-1]
    upgrade = "apt-get install --yes --no-install-recommends --only-upgrade "
    assert install.startswith(upgrade), install


def test_every_upgraded_package_names_its_exact_version() -> None:
    """A bare name would take whatever Debian publishes on the day of the build."""
    (step,) = _apt_steps()
    (install,) = [c for c in step.split("&&") if "apt-get install" in c]
    packages = [w for w in install.split() if not w.startswith("-")][2:]
    assert packages
    pinned = re.compile(r"[a-z0-9][a-z0-9.+-]+=[0-9][A-Za-z0-9.+:~-]*")
    assert all(pinned.fullmatch(p) for p in packages), packages


def test_pip_is_removed_after_its_last_use() -> None:
    """pip's own copies of certifi, urllib3, msgpack and setuptools are what the
    image scan finds behind the lock's; the application never runs pip."""
    uses = [n for n, i in enumerate(_instructions()) if re.search(r"\bpip\b", i)]
    assert uses
    last = _instructions()[uses[-1]]
    assert last.endswith("&& python -m pip uninstall --yes pip"), last


def test_the_healthcheck_is_python() -> None:
    (check,) = [i for i in _instructions() if i.startswith("HEALTHCHECK ")]
    assert " CMD python " in check


def test_the_compose_service_does_not_use_curl() -> None:
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    assert "curl" not in yaml.safe_dump(compose["services"]["nlqueries-core"])


def test_compose_pins_a_final_release_of_the_image() -> None:
    """Not `:latest`, not a bare name, and not a pre-release."""
    name, _, tag = _compose_image().partition(":")
    assert name == IMAGE
    assert re.fullmatch(r"\d+\.\d+\.\d+", tag), tag
    assert not Version(tag).is_prerelease


@pytest.mark.parametrize("doc", ["README.md", "docs/getting-started.md"])
def test_the_docs_name_the_image_compose_runs(doc: str) -> None:
    text = (ROOT / doc).read_text(encoding="utf-8")
    named = set(re.findall(rf"`({re.escape(IMAGE)}:[^`]+)`", text))
    assert named == {_compose_image()}
