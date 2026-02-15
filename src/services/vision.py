import base64
import io
from typing import Optional
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage


class VisionService:
    def __init__(self, model_name: str = "gemma3:27b"):
        # Gemma 3 4B is excellent for balancing speed and vision accuracy
        self.llm = ChatOllama(model=model_name,
                              temperature=0.2,
                              base_url="http://192.168.50.49:11434",)

        # This acts as our "System Prompt"
        self.SYSTEM_INSTRUCTION = (
            "You are a precise vision-language assistant. "
            "Your task is to analyze the provided image with high accuracy. "
            "Focus on: 1. Identifying objects clearly. 2. Extracting any visible text (OCR). "
            "3. Describing spatial relationships. 4. Being factual and avoiding hallucinations. "
            "If a detail is unclear, state that it cannot be determined from the image."
            # "Always answer in Persian"
        )

    async def analyze_image(self, image_bytes: bytes, user_prompt: str) -> str:
        # 1. Encode image to Base64
        image_b64 = base64.b64encode(image_bytes).decode("utf-8")

        # 2. Combine System Instruction with User Prompt
        # We prepend it so Gemma 3 treats it as its primary directive
        combined_prompt = f"{self.SYSTEM_INSTRUCTION}\n\nUser Question: {user_prompt}"

        # 3. Construct the Multimodal Message
        content = [
            {"type": "text", "text": combined_prompt},
            {
                "type": "image_url",
                "image_url": f"data:image/jpeg;base64,{image_b64}"
            }
        ]

        message = HumanMessage(content=content)

        # 4. Invoke the model
        response = await self.llm.ainvoke([message])
        return response.content


# Singleton for FastAPI dependency
_vision_instance = None


def get_vision_service():
    global _vision_instance
    if _vision_instance is None:
        _vision_instance = VisionService()
    return _vision_instance