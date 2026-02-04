from typing import List

from crewai import Agent, Crew, Process, Task, LLM
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai.project import CrewBase, agent, crew, task
from crewai.knowledge.source.json_knowledge_source import JSONKnowledgeSource
from crewai_tools import RagTool
from crewai.tools import BaseTool

from cooking_ai.tools.custom_tool import SpecialtyMatcherTool


@CrewBase
class CookingCrew:

    """Cooking AI Crew"""

    ollama_llm = LLM(
        model="ollama/llama3.2:1b",
        base_url="http://localhost:11434",
        api_key="ollama",
        temperature=0.3
    )

    agents: List[BaseAgent]
    tasks: List[Task]

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    # -------------------------------
    # KNOWLEDGE BASE (RAG)
    # -------------------------------
    json_source = JSONKnowledgeSource(file_paths="info.json")

    rag_tool = RagTool(
    sources=[json_source],
    embedder={
        "api_key": "ollama",
        "provider": "ollama",
        "config": {
            "model": "nomic-embed-text",
            "base_url": "http://localhost:11434"
        }
    }
)

    

    # -------------------------------
    # AGENTS
    # -------------------------------
    @agent
    def food_searcher(self) -> Agent:
        return Agent(
            config=self.agents_config["food_searcher"],  # type: ignore[index]
            llm=self.ollama_llm
        )

    @agent
    def ingredient_finder(self) -> Agent:
        return Agent(
            config=self.agents_config["ingredient_finder"],  # type: ignore[index]
            llm=self.ollama_llm
        )

    @agent
    def mixing_agent(self) -> Agent:
        return Agent(
            config=self.agents_config["mixing_agent"],  # type: ignore[index]
            llm=self.ollama_llm
        )

    @agent
    def restaurant_finder(self) -> Agent:
        return Agent(
            config=self.agents_config["restaurant_finder"],
            llm=self.ollama_llm,
            tools=[SpecialtyMatcherTool()]
        )

    # -------------------------------
    # TASKS
    # -------------------------------
    @task
    def food_search_task(self) -> Task:
        return Task(
            config=self.tasks_config["food_search_task"],  # type: ignore[index]
        )

    @task
    def ingredient_finding_task(self) -> Task:
        return Task(
            config=self.tasks_config["ingredient_finding_task"],  # type: ignore[index]
        )

    @task
    def mixing_task(self) -> Task:
        return Task(
            config=self.tasks_config["mixing_task"],  # type: ignore[index]
        )

    @task
    def restaurant_search_task(self) -> Task:
        return Task(
            config=self.tasks_config["restaurant_search_task"],  # type: ignore[index]
        )

    # -------------------------------
    # CREWS
    # -------------------------------
    @crew
    def crew_a(self) -> Crew:
        """Crew A: Food Research + Ingredients"""
        return Crew(
            agents=[self.food_searcher(), self.ingredient_finder()],
            tasks=[self.food_search_task(), self.ingredient_finding_task()],
            process=Process.sequential,
            verbose=True,
            remember=True,
        )

    @crew
    def crew_b(self) -> Crew:
        """Crew B: Mixing Agent"""
        return Crew(
            agents=[self.mixing_agent()],
            tasks=[self.mixing_task()],
            process=Process.sequential,
            verbose=True,
            remember=True,
        )

    @crew
    def crew_c(self) -> Crew:
        """Crew C: Restaurant Finder (RAG)"""
        return Crew(
            agents=[self.restaurant_finder()],
            tasks=[self.restaurant_search_task()],
            process=Process.sequential,
            verbose=True,
            remember=True,
        )