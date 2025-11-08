from PIL import Image
from vision_agents.core.processors import AudioVideoProcessor, ImageProcessorMixin
from ultralytics import YOLO
import logging
import time
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)


class FoodDetectionProcessor(AudioVideoProcessor, ImageProcessorMixin):
    """
    Detects food items in video frames using YOLO.

    This processor uses ImageProcessorMixin, which means:
    - The agent automatically extracts frames from video
    - The agent calls process_image() for each frame
    - We don't need to handle video tracks directly
    """

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        conf_threshold: float = 0.2,
        interval: int = 1,
        detection_timeout: float = 3.0,
    ):
        """
        Initialize food detection processor.

        Args:
            model_path: Path to YOLO model (default: yolov8n.pt)
            conf_threshold: Confidence threshold for detections
            interval: Process every N seconds (default: 1)
            detection_timeout: Keep last valid detections for this many seconds (default: 3.0)
        """
        super().__init__(
            interval=interval,
            receive_audio=False,
            receive_video=True,
            send_audio=False,
            send_video=False,
        )

        logger.info(f"Initializing FoodDetectionProcessor")
        logger.info(f"  Model: {model_path}")
        logger.info(f"  Confidence threshold: {conf_threshold}")
        logger.info(f"  Processing interval: {interval}s")
        logger.info(f"  Detection timeout: {detection_timeout}s")

        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold

        # COCO food-related classes (expanded beyond just 46–55)
        self.food_classes = [
            40,  # wine glass
            41,  # cup
            42,  # fork
            43,  # knife
            44,  # spoon
            45,  # bowl
            46,  # banana
            47,  # apple
            48,  # sandwich
            49,  # orange
            50,  # broccoli
            51,  # carrot
            52,  # hot dog
            53,  # pizza
            54,  # donut
            55,  # cake
            59,  # potted plant (sometimes used as garnish)
            61,  # dining table
        ]

        self.latest_detections: List[Dict[str, Any]] = []
        self.last_detection_time: float = 0
        self.detection_timeout = detection_timeout
        self.frame_count = 0

        logger.info("✅ Food detection model loaded successfully")

    async def process_image(
        self,
        image: Image.Image,
        user_id: str,
        metadata: Optional[dict] = None,
    ):
        """
        Process individual video frames as PIL Images.

        This method is called automatically by the agent for each video frame.
        """
        if image.size[0] == 0 or image.size[1] == 0:
            logger.warning("Skipping invalid frame (zero size)")
            return

        if not self.should_process():
            logger.debug("Skipping frame due to processing interval")
            return

        self.frame_count += 1
        logger.debug(f"🖼️ Processing frame #{self.frame_count} from user {user_id} (size: {image.size})")

        try:
            # Run YOLO detection
            results = self.model(
                image,
                conf=self.conf_threshold,
                classes=self.food_classes,
                verbose=False,
            )

            detections = self._extract_detections(results)

            if detections:
                self.latest_detections = detections
                self.last_detection_time = time.time()
                detected_items = [
                    f"{d['class_name']} ({d['confidence']:.2f})" for d in detections
                ]
                logger.info(f"✅ Detected {len(detections)} items: {', '.join(detected_items)}")
            else:
                logger.debug("⚠️ No food items detected in this frame")

        except Exception as e:
            logger.error(f"Error processing frame: {e}", exc_info=True)

    def _extract_detections(self, results) -> List[Dict[str, Any]]:
        """Extract detection information from YOLO results."""
        detections = []

        if not results or len(results) == 0:
            return detections

        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return detections

        boxes = result.boxes
        for i in range(len(boxes)):
            box = boxes.xyxy[i].cpu().numpy()
            conf = float(boxes.conf[i].cpu().numpy())
            cls_id = int(boxes.cls[i].cpu().numpy())
            class_name = result.names.get(cls_id, f"class_{cls_id}")

            bbox = [float(x) for x in box]
            width = bbox[2] - bbox[0]
            height = bbox[3] - bbox[1]
            area = width * height

            detections.append({
                "bbox": bbox,
                "bbox_area": area,
                "confidence": conf,
                "class_id": cls_id,
                "class_name": class_name,
            })

        return detections

    def get_latest_detections(self) -> List[Dict[str, Any]]:
        """
        Get the most recent food detections, but only if they are not stale.
        """
        if time.time() - self.last_detection_time <= self.detection_timeout:
            return self.latest_detections.copy()
        return []  # Return empty if detections are stale

    def reset(self):
        """Reset detection state at the start of a new session."""
        self.latest_detections = []
        self.last_detection_time = 0
        self.frame_count = 0
        logger.info("🧹 FoodDetectionProcessor state reset")