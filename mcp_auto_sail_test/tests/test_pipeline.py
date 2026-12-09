"""End-to-end test: the full perception pipeline on a real sample image.

Slow (loads every model, about 20 s), so it's skipped by default.
Run it with:  .venv/bin/python -m pytest -m slow
"""

from pathlib import Path

import pytest

IMAGE_DIR = Path(__file__).resolve().parent.parent / "training_data" / "images"
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".heic"}

# training_data/images is not in git, so it may be empty on a fresh clone
SAMPLE_IMAGES = (
    sorted(p for p in IMAGE_DIR.glob("*") if p.suffix.lower() in IMAGE_TYPES)
    if IMAGE_DIR.is_dir() else []
)


@pytest.mark.slow
@pytest.mark.skipif(not SAMPLE_IMAGES, reason="no sample images in training_data/images")
def test_full_pipeline_on_sample_image():
    import mcp_server  # imported here so the fast tests don't pay for loading it

    image = SAMPLE_IMAGES[0]
    result = mcp_server.analyze_environment(trigger_yolo=True, image_source=image.name)

    assert result["status"] == "success", result
    stages = result["stages"]
    assert stages["capture"]["status"] == "captured"
    assert stages["capture"]["filename"] == image.name
    for stage in ("segmentation", "rfdetr", "llm_maritime", "yolo"):
        assert stages[stage]["status"] == "success", f"{stage}: {stages[stage]}"
    assert result["navigability"]