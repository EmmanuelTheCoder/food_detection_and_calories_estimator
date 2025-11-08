"""
Custom YOLO Object Detection Processor for Vision Agents
"""
import asyncio
import logging
from typing import Any, Optional, List
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from ultralytics import YOLO
from PIL import Image
from av import VideoFrame
from aiortc import MediaStreamTrack, VideoStreamTrack
from vision_agents.core.processors import VideoProcessorMixin, AudioVideoProcessor

logger = logging.getLogger(__name__)

class YOLOProcessor(AudioVideoProcessor, VideoProcessorMixin):
    def __init__(self, model="yolov8n.pt", conf_threshold=0.3, classes=None):
        super().__init__(
            interval=1.0,
            receive_audio=False,
            receive_video=True,
            send_audio=False,
            send_video=False
        )
        self.model_path = model
        self.conf_threshold = conf_threshold
        self.classes = classes
        self.latest_detections = []
        self._frame_count = 0
        
        logger.info(f"Loading YOLO model: {model}")
        self.model = YOLO(model)
        logger.info(f"✅ YOLO model loaded successfully")
    
    # ADD THIS - Vision Agents is looking for this method!
    async def process_audio(self, track, user_id: str, shared_forwarder=None):
        """Audio processor - we don't use this"""
        logger.info("⚠️ Audio track received but we only process video")
        pass
    
    async def process_video(self, track, user_id: str, shared_forwarder=None):
        """Process raw video track"""
        logger.info("🎥 VIDEO TRACK RECEIVED - Starting YOLO processing")
        
        try:
            async for frame in track:
                self._frame_count += 1
                
                if self._frame_count % 30 == 0:
                    logger.info(f"📹 Processed {self._frame_count} frames")
                
                if not self.should_process():
                    continue
                
                try:
                    img = frame.to_ndarray(format="rgb24")
                    
                    if img is None or img.size == 0:
                        continue
                    
                    pil_image = Image.fromarray(img)
                    results = self.model(
                        pil_image, 
                        conf=self.conf_threshold, 
                        classes=self.classes,
                        verbose=False
                    )
                    
                    detections = []
                    for result in results:
                        boxes = result.boxes
                        if boxes is not None and len(boxes) > 0:
                            for box in boxes:
                                detection = {
                                    "class_name": result.names[int(box.cls[0])],
                                    "confidence": float(box.conf[0]),
                                    "bbox": box.xyxy[0].tolist()
                                }
                                detections.append(detection)
                    
                    self.latest_detections = detections
                    
                    if detections:
                        detected_items = [f"{d['class_name']} ({d['confidence']:.2f})" for d in detections]
                        logger.info(f"🎯 YOLO detected: {', '.join(detected_items)}")
                        
                except Exception as e:
                    logger.error(f"Error processing frame {self._frame_count}: {e}", exc_info=True)
                    continue
                    
        except Exception as e:
            logger.error(f"Fatal error in video processing: {e}", exc_info=True)
    
    def get_latest_detections(self):
        return self.latest_detections.copy()
    
    async def close(self):
        logger.info(f"Closing YOLO processor. Total frames: {self._frame_count}")
        self.latest_detections = []