"""Run the frozen room quality matrix and index only physically accepted layouts."""

import json
import subprocess
import sys
from pathlib import Path


CASES = {
    "living_diagonal": ("room_livingroom_rand", "--room-shape", "diagonal"),
    "living_l": ("room_livingroom_rand", "--room-shape", "l"),
    "bedroom": ("room_bedroom_rand", "--bedroom-access"),
    "kitchen": ("room_kitchen_rand", "--equip-kitchen"),
    "dining": ("room_diningroom_rand", "--dining-access"),
    "bathroom": ("room_bathroom_rand", "--bathroom-access"),
    "office": ("room_office_rand",),
}
SPLITS = {"reference": (0, 3), "holdout": (17, 29)}


def audit(root: Path, case: str, split: str, expected: tuple[int, ...]) -> tuple[list, list]:
    folder = root / case / split
    batch = json.loads((folder / "batch.json").read_text())
    accepted = []
    rejected = []
    for seed in expected:
        job = batch["jobs"][str(seed)]
        dest = folder / f"seed_{seed}"
        layout = dest / "layout.json"
        metadata = dest / "metadata.json"
        validation = {}
        if metadata.is_file():
            validation = json.loads(metadata.read_text()).get("layout_validation", {})
        if job["exit_code"] != 0 or validation.get("status") != "PASS":
            assert not layout.exists(), f"Rejected layout was published for {case}/{split}/{seed}"
            rejected.append({"case": case, "split": split, "seed": seed, "exit_code": job["exit_code"],
                             "failed_checks": [check for check in validation.get("checks", [])
                                               if check.get("status") == "FAIL"]})
            continue
        data = json.loads(layout.read_text())
        assert data["seed"] == hex(seed) and data["schema_version"] == 1
        assert data["room"]["boundary_rings"] and data["room"]["wall_instance_ids"]
        categories = sorted({obj["category"] for obj in data["objects"]})
        accepted.append({"case": case, "split": split, "seed": seed, "layout": str(layout.relative_to(root)),
                         "categories": categories})
    return accepted, rejected


def main(root: Path) -> None:
    accepted = []
    rejected = []
    for case, (generator, *options) in CASES.items():
        for split, seeds in SPLITS.items():
            folder = root / case / split
            if not (folder / "batch.json").is_file():
                subprocess.run(
                    [
                        sys.executable, "-m", "infinigen2.layout_batch", generator,
                        "--output", str(folder), "--workers", "2", "--seeds", *map(str, seeds),
                        "--", "--validate-layout", *options,
                    ],
                    check=False,
                )
            good, bad = audit(root, case, split, seeds)
            accepted.extend(good)
            rejected.extend(bad)
    (root / "dataset_manifest.json").write_text(json.dumps({"layouts": accepted}, indent=2) + "\n")
    (root / "rejected.json").write_text(json.dumps(rejected, indent=2) + "\n")
    coverage = {(item["case"], item["split"]) for item in accepted}
    # V2.15 documents these narrow bathrooms as negative reference cases.
    for seed in SPLITS["reference"]:
        assert any(
            item["case"] == "bathroom"
            and item["split"] == "reference"
            and item["seed"] == seed
            and any(check.get("rule") == "required_wet_area" for check in item["failed_checks"])
            for item in rejected
        ), f"Expected V2.15 wet-area rejection for bathroom seed {seed}"
    assert all(
        any(item["case"] == "bathroom" and item["split"] == "holdout" and item["seed"] == seed
            for item in accepted)
        for seed in SPLITS["holdout"]
    ), "Both bathroom holdouts must pass"
    required = {(case, split) for case in CASES for split in SPLITS}
    required.remove(("bathroom", "reference"))
    missing = sorted(required - coverage)
    print(f"Accepted {len(accepted)} layouts, rejected {len(rejected)} layouts", flush=True)
    assert not missing, f"Missing accepted coverage: {missing}"


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
