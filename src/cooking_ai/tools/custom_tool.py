from crewai.tools import BaseTool
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Type


class SpecialtyMatcherInput(BaseModel):
    top_food: str = Field(..., description="Top food name from Crew A output")
    info_data: List[Dict[str, Any]] = Field(..., description="info.json content")


class SpecialtyMatcherTool(BaseTool):
    name: str = "specialty_matcher"
    description: str = "Matches top food with restaurant specialty and returns restaurant name"

    # ✅ Proper Pydantic v2 typing
    args_schema: Type[BaseModel] = SpecialtyMatcherInput

    def _run(self, top_food: str, info_data: List[Dict[str, Any]]) -> str:
        top_food = top_food.lower().strip()

        for country in info_data:
            for restaurant in country.get("restaurants", []):
                specialty = restaurant.get("specialty", "").lower().strip()

                if top_food in specialty or specialty in top_food:
                    return f"Matched Restaurant: {restaurant['name']} ({restaurant['specialty']})"

        return "No matching restaurant found"
