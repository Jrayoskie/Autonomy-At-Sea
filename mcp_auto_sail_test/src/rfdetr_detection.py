
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RFDETR_DIR = PROJECT_ROOT / "rf-detr"

if str(RFDETR_DIR) not in sys.path:
    sys.path.insert(0, str(RFDETR_DIR))

_detector = None


def detect_vessels_rfdetr(image_path: str, confidence: float = 0.5) -> dict:
    """Run RF-DETR detection and return structured vessel results."""
    global _detector

    try:
        from detection.detector import MaritimeRFDETR

        if _detector is None:
            _detector = MaritimeRFDETR(
                model_size="nano",
                confidence=confidence,
                device="cpu",
                use_colregs_classes=False,
            )

        detections = _detector.detect(image_path, confidence=confidence)

        return {
            "status": "success",
            "model": "RF-DETR Nano",
            "source_image": str(image_path),
            "detection_count": len(detections),
            "detections": [
                {
                    **d.to_dict(),
                    "bbox_normalized": [
                        float(v) for v in d.to_dict()["bbox_normalized"]
                    ],   
                }
                for d in detections

            ],
        }

    except Exception as e:
        return {"status": "error", "error": str(e)}
