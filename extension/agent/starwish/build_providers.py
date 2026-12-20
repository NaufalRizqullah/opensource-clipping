"""Assemble an opt-in full Starwish package without copying any secrets or installing anything."""

import argparse
import json
from pathlib import Path
import shutil
import sys

import yaml


if __package__:
    from .prepare_core import SOURCE, check_package, full_files, stage_package
else:
    from prepare_core import SOURCE, check_package, full_files, stage_package


def build_providers(destination, models, vllm_base_url=None):
    sys.path.insert(0, str(SOURCE))
    try:
        from ai_settings import TOKEN_FIELDS
        from provider_api import credentials
    finally:
        sys.path.pop(0)

    manifest = yaml.safe_load((SOURCE / "agent.yaml").read_text(encoding="utf-8"))
    manifest["harness"]["credentials"] = credentials(models, vllm_base_url)
    generated = ["agent.yaml", "provider_routes.json"]
    if "litellm" in models:
        generated.append("requirements-litellm.txt")
        manifest["harness"]["install"] = (
            "python3 -m pip install --no-cache-dir --only-binary=:all: --require-hashes "
            "--target .aideps -r requirements-litellm.txt"
        )
    manifest["private"].append("provider_routes.json")
    params = manifest["inputs"]["params"]
    properties = params["properties"]
    properties["ai_provider"]["enum"] = ["qwen", *models]
    properties["ai_provider"]["description"] = (
        "Local Qwen by default. Remote analysis sends dialogue and prompts to the selected model. Omit on reuse."
    )
    for name, choices in models.items():
        field = name + "_model"
        properties[field] = {"type": "string", "enum": list(dict.fromkeys(choices))}
        fields = [field]
        if limit := TOKEN_FIELDS.get(name):
            properties[limit] = {"type": "integer", "minimum": 1, "maximum": 131072}
            fields.append(limit)
        params["allOf"].append({
            "if": {"anyOf": [{"required": [key]} for key in fields]},
            "then": {"required": ["ai_provider"], "properties": {"ai_provider": {"const": name}}},
        })

    stage_package(destination, full_files(), generated=generated)
    if "litellm" in models:
        shutil.copyfile(SOURCE.parent / "requirements-litellm.txt", destination / "requirements-litellm.txt")
    (destination / "provider_routes.json").write_text(
        json.dumps({"models": models, "vllm_base_url": vllm_base_url}), encoding="utf-8")
    (destination / "agent.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True),
                                            encoding="utf-8", newline="\n")
    check_package(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    for provider in ("gemini", "nvidia", "vllm", "litellm"):
        parser.add_argument("--" + provider + "-model", action="append", dest=provider)
    parser.add_argument("--vllm-base-url")
    args = vars(parser.parse_args())
    output = args.pop("destination")
    endpoint = args.pop("vllm_base_url")
    build_providers(output, {name: entries for name, entries in args.items() if entries}, endpoint)


if __name__ == "__main__":
    main()
