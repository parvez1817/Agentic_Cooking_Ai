import os
os.environ["LITELLM_LOG"] = "CRITICAL"
os.environ["OTEL_SDK_DISABLED"] = "true"

from pydantic import BaseModel
from crewai.flow import Flow, listen, start
from cooking_ai.crews.poem_crew.poem_crew import CookingCrew
import asyncio


class CookingState(BaseModel):
    country: str = ""
    foods: str = ""
    ingredients: str = ""
    quantities: str = ""
    restaurants: str = ""


class CookingFlow(Flow[CookingState]):

    # -------------------------
    # START
    # -------------------------
    @start()
    def start_flow(self):
        country = input("Enter country name: ")
        self.state.country = country
        print(f"Country Selected: {country}")

    # -------------------------
    # CREW A (SEQUENTIAL)
    # -------------------------
    @listen(start_flow)
    async def run_crew_a(self):
        print("\n--- Running Crew A (Food + Ingredients) ---")

        result = await CookingCrew().crew_a().kickoff_async(
            inputs={"country": self.state.country}
        )

        # Store shared memory
        self.state.foods = result.raw
        self.state.ingredients = result.raw

        print("Crew A Completed")

    # -------------------------
    # PARALLEL EXECUTION
    # -------------------------
    @listen(run_crew_a)
    async def run_parallel_crews(self):
        print("\n--- Running Crew B and Crew C in PARALLEL ---")

        crew = CookingCrew()

        results = await asyncio.gather(
            crew.crew_b().kickoff_async(
                inputs={
                    "foods": self.state.foods,
                    "ingredients": self.state.ingredients
                }
            ),
            crew.crew_c().kickoff_async(
                inputs={
                    "foods": self.state.foods,
                    "country": self.state.country
                }
            )
        )

        # Unpack results
        crew_b_result, crew_c_result = results

        self.state.quantities = crew_b_result.raw
        self.state.restaurants = crew_c_result.raw

        print("Parallel crews completed")

    # -------------------------
    # FINALIZE
    # -------------------------
    @listen(run_parallel_crews)
    def finalize(self):
        print("\n========== FINAL OUTPUT =========\n")

        print("\n--- CREW A OUTPUT ---")
        print(self.state.foods)

        print("\n--- CREW B OUTPUT (Quantities) ---")
        print(self.state.quantities)

        print("\n--- CREW C OUTPUT (Restaurants) ---")
        print(self.state.restaurants)

        print("\n✅ FLOW COMPLETE")


# -------------------------------
# ENTRY POINTS
# -------------------------------

def kickoff():
    flow = CookingFlow()
    flow.kickoff()


def plot():
    flow = CookingFlow()
    flow.plot()


if __name__ == "__main__":
    kickoff()
