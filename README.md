# Food Portion & Calorie Estimator

A real-time AI-powered food portion and calorie estimation system using computer vision and natural language interaction. Built with Vision Agents by GetStream, YOLO object detection, and OpenAI's Realtime API.

## Features

- **Real-time Food Detection**: Uses YOLOv8 to detect food items in video streams
- **Portion Size Estimation**: Estimates food portions by weight (grams) and volume (ml) based on visual analysis
- **Calorie Calculation**: Automatically looks up nutritional information (calories, protein, carbs, fat) from USDA FoodData Central
- **Voice Interaction**: Natural conversation with the AI assistant through OpenAI's Realtime API
- **Live Video Processing**: Processes video frames in real-time via WebRTC with low latency

## How It Works

1. **Video Capture**: Your camera feed is streamed via GetStream's edge network
2. **YOLO Detection**: Each video frame is analyzed by YOLOv8 to detect food items
3. **Portion Estimation**: Bounding box dimensions are used to estimate portion sizes
4. **Nutritional Lookup**: Food names are queried against the USDA FoodData Central API
5. **AI Response**: The OpenAI Realtime model provides conversational feedback with calorie information

## Prerequisites

- Python 3.12+
- Webcam or camera access
- Internet connection for API calls

## Installation

1. Clone or download this repository

2. Install dependencies using `uv`:
```bash
uv sync
```

3. Set up your API keys in the `.env` file:
   - **STREAM_API_KEY** & **STREAM_API_SECRET**: Get from [GetStream](https://getstream.io/)
   - **OPENAI_API_KEY**: Get from [OpenAI Platform](https://platform.openai.com/)
   - **USDA_API_KEY** (optional): Get from [USDA FoodData Central](https://fdc.nal.usda.gov/api-key-signup.html)
     - The `DEMO_KEY` works for testing but has rate limits

## Usage

1. Run the application:
```bash
uv run python main.py
```

2. A browser window will open with the video interface

3. Show food items to your camera

4. The AI assistant will:
   - Detect food items in the video
   - Estimate portion sizes
   - Calculate calories and nutritional information
   - Provide conversational feedback

## Supported Foods

The system can detect common food items from the COCO dataset including:
- Fruits (apple, banana, orange)
- Vegetables (broccoli, carrot)
- Prepared foods (pizza, hot dog, sandwich, donut, cake)

## Customization

### Adjust Portion Size Calibration

Edit the `estimate_portion_size()` function in `main.py` to calibrate for your camera setup:

```python
portion_multiplier = bbox_area / 50000  # Adjust this baseline
estimated_weight_grams = portion_multiplier * 150  # Adjust average portion weight
```

### Change YOLO Model

In `start_agent()`, modify the YOLO model:

```python
yolo_processor = YOLOProcessor(
    model="yolov8n.pt",  # Options: yolov8n, yolov8s, yolov8m, yolov8l, yolov8x
    conf_threshold=0.5,  # Confidence threshold (0.0-1.0)
)
```

### Add More Food Classes

Expand the `classes` parameter in `YOLOProcessor` to include additional COCO classes. See the [COCO dataset documentation](https://cocodataset.org/#explore) for class IDs.

## Technical Stack

- **Vision Agents**: Framework for building multimodal AI agents
- **GetStream**: Edge network for ultra-low latency video streaming
- **YOLOv8**: State-of-the-art object detection (via Ultralytics)
- **OpenAI Realtime API**: Real-time voice and conversation
- **USDA FoodData Central**: Comprehensive nutritional database
- **httpx**: Async HTTP client for API requests

## Limitations

- Portion size estimates are approximate and depend on camera angle/distance
- Accuracy improves with proper lighting and clear food visibility
- YOLO detection is limited to foods in the COCO dataset
- USDA API may not have all food items (especially regional or brand-specific foods)

## Future Improvements

- Camera calibration for more accurate portion sizing
- Reference object detection (plates, utensils) for better size estimation
- Custom-trained YOLO model on expanded food dataset
- Meal logging and tracking features
- Multi-language support

## License

This project uses:
- Vision Agents (Apache 2.0)
- Ultralytics YOLOv8 (AGPL-3.0)

## Troubleshooting

**YOLO model download**: On first run, YOLOv8 will automatically download the model weights (~6MB for yolov8n)

**USDA API rate limits**: If using DEMO_KEY, you may hit rate limits. Sign up for a free API key for higher limits.

**Camera permissions**: Ensure your browser has camera access enabled

**Python version issues**: If you encounter numpy build errors, ensure you're using Python 3.12 (not 3.14)

## Credits

Built with [Vision Agents by GetStream](https://github.com/GetStream/vision-agents)