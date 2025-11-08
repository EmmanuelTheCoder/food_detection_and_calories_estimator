"""
YOLO Image Processor for Vision Agents
"""
import logging
from typing import Any, Optional, List, Dict
from ultralytics import YOLO
from PIL import Image
import io
from vision_agents.core.processors import ImageProcessorMixin

logger = logging.getLogger(__name__)


class YOLOImageProcessor(ImageProcessorMixin):
    """
    Image processor that uses YOLO for object detection.
    Processes individual frames at specified FPS.
    """

    def __init__(
        self,
        model: str = "yolov8n.pt",
        conf_threshold: float = 0.3,
        classes: Optional[List[int]] = None,
        *args,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.model_path = model
        self.conf_threshold = conf_threshold
        self.classes = classes
        self.model: Optional[YOLO] = None
        self.latest_detections: List[Dict[str, Any]] = []
        self.frame_count = 0
        logger.info(f"Initializing YOLOImageProcessor with model={model}, conf={conf_threshold}")

    async def process_image(self, image: Image.Image, participant: Any) -> Dict[str, Any]:
        """
        Process a single image frame with YOLO detection.

        Args:
            image: PIL Image to process
            participant: Participant information

        Returns:
            Dictionary containing detection results
        """
        # Load model on first use
        if self.model is None:
            logger.info(f"📦 Loading YOLO model: {self.model_path}")
            self.model = YOLO(self.model_path)
            logger.info("✅ YOLO model loaded successfully")

        self.frame_count += 1

        try:
            # Run YOLO detection
            results = self.model.predict(
                image,
                conf=self.conf_threshold,
                classes=self.classes,
                verbose=False
            )

            # Extract detections
            detections = self._extract_detections(results)
            self.latest_detections = detections

            # Log periodically
            if self.frame_count % 10 == 0:
                if detections:
                    det_str = ", ".join([f"{d['class_name']}:{d['confidence']:.2f}" for d in detections])
                    logger.info(f"🎯 Frame {self.frame_count}: Detected {det_str}")
                else:
                    logger.info(f"📹 Frame {self.frame_count}: No objects detected")

            return {
                "detections": detections,
                "frame_count": self.frame_count
            }

        except Exception as e:
            logger.error(f"Error in YOLO detection: {e}", exc_info=True)
            self.latest_detections = []
            return {"detections": [], "error": str(e)}

    def _extract_detections(self, results) -> List[Dict[str, Any]]:
        """Extract detection information from YOLO results."""
        detections = []
        if results and len(results) > 0:
            result = results[0]

            if result.boxes is not None:
                boxes = result.boxes

                for i in range(len(boxes)):
                    box = boxes.xyxy[i].cpu().numpy()
                    conf = float(boxes.conf[i].cpu().numpy())
                    cls_id = int(boxes.cls[i].cpu().numpy())
                    class_name = result.names.get(cls_id, f"class_{cls_id}")

                    detections.append({
                        "bbox": [float(x) for x in box],
                        "confidence": conf,
                        "class_id": cls_id,
                        "class_name": class_name
                    })

        return detections

    def get_latest_detections(self) -> List[Dict[str, Any]]:
        """Get the latest detection results."""
        return self.latest_detections

    def close(self) -> None:
        """Clean up resources."""
        logger.info("Closing YOLOImageProcessor")
        self.model = None