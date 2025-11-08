"""Quick test to see if YOLO can detect objects from webcam"""
import cv2
from ultralytics import YOLO

# Load YOLO model
print("Loading YOLO model...")
model = YOLO("yolov8n.pt")

# Capture from webcam
print("Opening webcam...")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

print("Capturing frame...")
ret, frame = cap.read()
cap.release()

if not ret:
    print("Error: Could not read frame")
    exit()

print(f"Frame shape: {frame.shape}")

# Run YOLO detection
print("Running YOLO detection...")
results = model.predict(frame, conf=0.3, verbose=True)

# Display results
if results and len(results) > 0:
    result = results[0]
    if result.boxes is not None and len(result.boxes) > 0:
        print(f"\n✅ DETECTED {len(result.boxes)} OBJECTS:")
        for i, box in enumerate(result.boxes):
            cls_id = int(box.cls.cpu().numpy())
            conf = float(box.conf.cpu().numpy())
            class_name = result.names.get(cls_id, f"class_{cls_id}")
            print(f"  {i+1}. {class_name} (confidence: {conf:.2f})")
    else:
        print("\n❌ No objects detected")
        print("Possible reasons:")
        print("  - Poor lighting (try brighter light)")
        print("  - No recognizable objects in view")
        print("  - Objects too far/close")
else:
    print("\n❌ YOLO returned no results")

print("\nYOLO can detect these food items from COCO dataset:")
print("  banana, apple, sandwich, orange, broccoli, carrot,")
print("  hot dog, pizza, donut, cake, bowl, cup, bottle, etc.")