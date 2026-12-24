"""Inventory installed runtime dependencies and preserve supplied license texts."""

import argparse
import json
import shutil
import tomllib
from collections import deque
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def inventory(project: Path, output: Path) -> None:
    config = tomllib.loads((project / "pyproject.toml").read_text())["project"]
    direct = [Requirement(value) for value in config["dependencies"]]
    roots = {canonicalize_name(req.name) for req in direct}
    pending = deque((req, "infinigen") for req in direct)
    visited = set()
    packages = {}
    issues = []
    output.mkdir(parents=True)
    while pending:
        requirement, parent = pending.popleft()
        name = canonicalize_name(requirement.name)
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            issues.append({"package": name, "required_by": parent, "issue": "not installed"})
            continue
        if not requirement.specifier.contains(dist.version, prereleases=True):
            issues.append({"package": name, "required_by": parent, "issue": "version mismatch",
                           "required": str(requirement), "installed": dist.version})
        if name not in packages:
            fields = dist.metadata
            documents = []
            declared = {Path(path).name.casefold() for path in fields.get_all("License-File", ())}
            for entry in dist.files or ():
                label = entry.name.casefold()
                if label not in declared and not label.startswith(("license", "licence", "copying", "notice", "copyright")):
                    continue
                source = Path(dist.locate_file(entry))
                if source.is_file():
                    target = Path("third-party") / name / f"{len(documents):03d}-{source.name}"
                    (output / target).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, output / target)
                    documents.append(target.as_posix())
            packages[name] = {
                "version": dist.version, "direct": name in roots, "required_by": [],
                "expression": fields.get("License-Expression"),
                "license_metadata": fields.get("License"),
                "classifiers": [c for c in fields.get_all("Classifier", ()) if c.startswith("License ::")],
                "license_documents": documents,
            }
            if not documents:
                issues.append({"package": name, "issue": "no installed license document"})
        parents = packages[name]["required_by"]
        if parent not in parents:
            parents.append(parent)
        for extra in {"", *requirement.extras}:
            if (name, extra) in visited:
                continue
            visited.add((name, extra))
            for value in dist.requires or ():
                child = Requirement(value)
                if child.marker is None or child.marker.evaluate({"extra": extra}):
                    pending.append((child, name))
    shutil.copyfile(project / "LICENSE", output / "INFINIGEN-LICENSE.txt")
    (output / "dependencies.json").write_text(
        json.dumps({"packages": packages, "issues": issues}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    lines = ["# Third-party notice index", "", "Installed environment snapshot. Distribution review remains separate.", ""]
    for name, record in sorted(packages.items()):
        files = ", ".join(f"[{Path(file).name}]({file})" for file in record["license_documents"])
        lines.append(f"- {name} {record['version']} — {files or 'license document missing'}")
    (output / "THIRD_PARTY_NOTICES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    inventory(Path(__file__).resolve().parents[1], args.output)
