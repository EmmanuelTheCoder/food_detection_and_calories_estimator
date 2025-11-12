import asyncio
import logging
import sys
import os
from uuid import uuid4
from typing import Dict, List, Any
import httpx
from dotenv import load_dotenv
from vision_agents.plugins import getstream, openai, deepgram, cartesia
from vision_agents.core import User, Agent
from food_detection import FoodDetectionProcessor
from datetime import datetime
from openpyxl import Workbook, load_workbook

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

load_dotenv()

FOOD_LOG_FILE = "food_log.xlsx"

# USDA FoodData Central API configuration
USDA_API_KEY = os.getenv("USDA_API_KEY")  # Get your free key at https://fdc.nal.usda.gov/api-key-signup.html
USDA_API_BASE = "https://api.nal.usda.gov/fdc/v1"



def log_food_to_excel(food_result: Dict[str, Any], user_id: str = "user"):
    """
    Append the food analysis result to an Excel (.xlsx) log file.

    """
    file_exists = os.path.isfile(FOOD_LOG_FILE)

    if file_exists:
        wb = load_workbook(FOOD_LOG_FILE)
        ws = wb.active
    else:
        wb = Workbook()
        ws = wb.active
        ws.append([
            "Timestamp",
            "User ID",
            "Food Name",
            "Portion (g)",
            "Calories",
            "Protein (g)",
            "Carbs (g)",
            "Fat (g)",
            "Error"
        ])
        # Optional: auto-fit columns (basic)
        for col in ws.columns:
            max_length = 0
            column = col[0].column_letter
            for cell in col:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
            adjusted_width = min(max_length + 2, 50)
            ws.column_dimensions[column].width = adjusted_width

    # Append data row
    ws.append([
        datetime.now().isoformat(),
        user_id,
        food_result.get("food_name", "Unknown"),
        food_result.get("portion_grams", "N/A"),
        food_result.get("calories", "Unknown"),
        food_result.get("protein_g", "N/A"),
        food_result.get("carbs_g", "N/A"),
        food_result.get("fat_g", "N/A"),
        food_result.get("error", "")
    ])

    # Save file
    wb.save(FOOD_LOG_FILE)


# Store detected food items (not strictly needed, but kept for reference)
detected_foods: Dict[str, Any] = {}


async def search_food_calories(food_name: str, portion_grams: float = 100.0) -> Dict[str, Any]:
    """
    Search for food calorie information using USDA FoodData Central API.
    """
    try:
        async with httpx.AsyncClient() as client:
            search_url = f"{USDA_API_BASE}/foods/search"
            params = {
                "api_key": USDA_API_KEY,
                "query": food_name,
                "pageSize": 1,
                "dataType": ["Survey (FNDDS)", "Foundation", "SR Legacy"]
            }

            response = await client.get(search_url, params=params, timeout=10.0)
            response.raise_for_status()
            data = response.json()

            if not data.get("foods"):
                logger.warning(f"No nutritional data found for: {food_name}")
                return {
                    "food_name": food_name,
                    "calories": "Unknown",
                    "error": "Food not found in database"
                }

            food_item = data["foods"][0]
            nutrients = {n["nutrientName"]: n["value"] for n in food_item.get("foodNutrients", [])}

            calories_per_100g = nutrients.get("Energy", 0)
            calories_for_portion = (calories_per_100g * portion_grams) / 100

            result = {
                "food_name": food_item.get("description", food_name),
                "portion_grams": portion_grams,
                "calories": round(calories_for_portion, 1),
                "protein_g": round(nutrients.get("Protein", 0) * portion_grams / 100, 1),
                "carbs_g": round(nutrients.get("Carbohydrate, by difference", 0) * portion_grams / 100, 1),
                "fat_g": round(nutrients.get("Total lipid (fat)", 0) * portion_grams / 100, 1),
            }

            logger.info(f"Found nutritional data for {food_name}: {result}")
            return result

    except Exception as e:
        logger.error(f"Error fetching calorie data for {food_name}: {e}")
        return {
            "food_name": food_name,
            "calories": "Unknown",
            "error": str(e)
        }


def estimate_portion_size(bbox_area: float, reference_object: str = "plate") -> Dict[str, Any]:
    """
    Estimate portion size based on bounding box area.
    """
    portion_multiplier = bbox_area / 50000  # Normalized to standard plate
    estimated_weight_grams = portion_multiplier * 150
    estimated_volume_ml = portion_multiplier * 200

    size_description = "small"
    if portion_multiplier > 1.5:
        size_description = "large"
    elif portion_multiplier > 0.8:
        size_description = "medium"

    result = {
        "estimated_weight_grams": round(estimated_weight_grams, 1),
        "estimated_volume_ml": round(estimated_volume_ml, 1),
        "size_description": size_description,
        "reference": reference_object
    }

    logger.info(f"Estimated portion size: {result}")
    return result


async def analyze_food_and_calories(food_detections: List[Dict[str, Any]]) -> str:
    """
    Analyze detected foods and calculate total calories.
    """
    if not food_detections:
        return "No food items detected in the frame."

    results = []
    total_calories = 0

    for detection in food_detections:
        food_name = detection.get("class_name", "unknown food")
        bbox = detection.get("bbox", [0, 0, 0, 0])
        confidence = detection.get("confidence", 0)

        bbox_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        portion_info = estimate_portion_size(bbox_area)
        calorie_info = await search_food_calories(food_name, portion_info["estimated_weight_grams"])

        # log calorie information to excel spreadsheet
        log_food_to_excel(calorie_info, user_id="demo_user")

        if isinstance(calorie_info.get("calories"), (int, float)):
            total_calories += calorie_info["calories"]

        results.append({
            "food": food_name,
            "confidence": f"{confidence * 100:.1f}%",
            "portion": portion_info,
            "nutrition": calorie_info
        })

    response_parts = [f"I detected {len(food_detections)} food item(s):\n"]

    for i, result in enumerate(results, 1):
        nutrition = result["nutrition"]
        portion = result["portion"]

        response_parts.append(
            f"{i}. {result['food'].title()} "
            f"({portion['size_description']} portion, ~{portion['estimated_weight_grams']}g): "
        )

        if isinstance(nutrition.get("calories"), (int, float)):
            response_parts.append(
                f"{nutrition['calories']} calories, "
                f"{nutrition.get('protein_g', 0)}g protein, "
                f"{nutrition.get('carbs_g', 0)}g carbs, "
                f"{nutrition.get('fat_g', 0)}g fat\n"
            )
        else:
            response_parts.append("Nutritional data unavailable\n")

    if total_calories > 0:
        response_parts.append(f"\nTotal estimated calories: {round(total_calories)} kcal")

    return "".join(response_parts)


async def start_agent() -> None:
    """Initialize and start the video AI agent with food detection."""
    try:
        logger.info("=" * 60)
        logger.info("Starting Food Detection Agent")
        logger.info("=" * 60)

        food_processor = FoodDetectionProcessor(
            model_path="yolov8n.pt",
            conf_threshold=0.2,
            interval=1
        )

        llm = openai.LLM(model="gpt-4o-mini")

        @llm.register_function(
            description="Analyzes food items currently visible in the video feed and provides detailed nutritional information including calories, portion size, and macronutrient"
        )
        async def analyze_food() -> str:
            """
            Analyzes detected food items from the video feed.
            Waits up to 1.5 seconds for a detection if none is immediately available.
            """
            try:
                for _ in range(15):  # 15 * 0.1s = 1.5s max wait
                    detections = food_processor.get_latest_detections()
                    if detections:
                        items = [f"{d['class_name']} ({d['confidence']:.2f})" for d in detections]
                        logger.info(f"🍎 [TOOL] Detected: {', '.join(items)}")
                        result = await analyze_food_and_calories(detections)
                        logger.info(f"Analysis result: {result}")
                        return result
                    await asyncio.sleep(0.1)

                logger.warning("🍎 [TOOL] No detections found after 1.5s wait")
                return "I'm still not seeing any food clearly. Please point your camera at some food and ensure it's well-lit!"

            except Exception as e:
                logger.error(f"Error in analyze_food tool: {e}", exc_info=True)
                return f"Sorry, I had trouble analyzing the food. Please try again."

        agent = Agent(
            edge=getstream.Edge(),
            agent_user=User(name="Food Detection Assistant", id="agent"),
            instructions=(
                "You're a friendly food portion and calorie estimator. "
                "When you detect food items in the video, use the analyze_food tool to get detailed "
                "nutritional information including portion size and calories. "
                "Present the information in a natural, conversational way. "
                "Be encouraging and helpful. Keep responses concise and easy to understand."
            ),
            llm=llm,
            stt=deepgram.STT(),
            tts=cartesia.TTS(),
            processors=[food_processor]
        )

        logger.info("=" * 60)
        logger.info("Agent Configuration:")
        logger.info(f"  Video processors: {len(agent.video_processors)}")
        logger.info(f"  Image processors: {len(agent.image_processors)}")
        if agent.image_processors:
            logger.info(f"  Image processor type: {type(agent.image_processors[0]).__name__}")
        logger.info("=" * 60)

        call_id = str(uuid4())
        logger.info(f"Creating call with ID: {call_id}")

        await agent.create_user()
        call = agent.edge.client.video.call("default", call_id)
        await agent.edge.open_demo(call)
        logger.info("🌐 Demo opened - waiting for browser to connect...")

        await asyncio.sleep(5)
        session = await agent.join(call)

        with session:
            logger.info("=" * 60)
            logger.info("✅ Agent joined call successfully!")
            logger.info("   Food detection is now active")
            logger.info("   Point your camera at food and ask 'What food do you see?'")
            logger.info("=" * 60)

            food_processor.reset()
            frames_seen = False
              # Wait for first frame to be processed (up to 10 seconds)
            for _ in range(50):  # 50 * 0.2s = 10s max
                if food_processor.frame_count > 0:
                    logger.info("✅ Video stream confirmed. Ready for food detection!")
                    frames_seen = True
                    break
                await asyncio.sleep(0.5)
            if not frames_seen:
                logger.warning("⚠️ No video frames after 10s. Proceeding anyway.")
                    

            await agent.llm.simple_response(
                "Hello! I'm your food detection assistant. "
                "Point your camera at some food and ask me what I see!"
            )

            await agent.finish()

    except KeyboardInterrupt:
        logger.info("Agent stopped by user")
    except Exception as e:
        logger.error(f"Error running agent: {e}", exc_info=True)
        raise
    finally:
        logger.info("Agent shutting down...")


def main() -> None:
    """Main entry point."""
    try:
        asyncio.run(start_agent())
    except KeyboardInterrupt:
        logger.info("Application interrupted by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Application failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()