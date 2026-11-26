from agent_framework import Message
from agent_framework.foundry import FoundryChatClient
from agent_framework.orchestrations import SequentialBuilder
from azure.identity import InteractiveBrowserCredential
from azure.ai.projects import AIProjectClient
from azure.ai.projects.models import PromptAgentDefinition
import asyncio
import os
from typing import cast
from dotenv import load_dotenv

load_dotenv()

class AgentOrchestration:
    def __init__(self):
        # Agent instructions
        self.summarizer_instructions="""
        Summarize the customer's feedback in one short sentence. Keep it neutral and concise.
        Example output:
        App crashes during photo upload.
        User praises dark mode feature.
        """
        self.classifier_instructions="""
        Classify the feedback as one of the following: Positive, Negative, or Feature request.
        """
        self.action_instructions="""
        Based on the summary and classification, suggest the next action in one short sentence.
        Example output:
        Escalate as a high-priority bug for the mobile team.
        Log as positive feedback to share with design and marketing.
        Log as enhancement request for product backlog.
        """

        self.project_client=FoundryChatClient(
            project_endpoint=os.getenv("PROJECT_ENDPOINT"),
            credential=InteractiveBrowserCredential(),
            model=os.getenv("MODEL_DEPLOYMENT_NAME")
        )

        self.summarizer_agent=self.project_client.as_agent(
            name="summarizer",
            instructions=self.summarizer_instructions
        )
        self.classifier_agent=self.project_client.as_agent(
            name="classifier",
            instructions=self.classifier_instructions
        )
        self.action_agent=self.project_client.as_agent(
            name="action",
            instructions=self.action_instructions
        )
        self.workflow=SequentialBuilder(
            participants=[self.summarizer_agent,self.classifier_agent,self.action_agent],
            output_from="all",
        ).build()

        

    async def send_feedback(self,feedback:str, user_id:str):
        result= await self.workflow.run(f"{user_id} feedback: {feedback}")
        outputs=result.get_outputs()
        responses={}
        i=1
        for response in outputs:
            for msg in cast(list[Message],response.messages):
                name=msg.author_name or ("assistant" if msg.role == "assistant" else "user")
                if name in responses:
                    responses[name].append(msg.text)
                else:
                    responses[name]=[msg.text]
                print(f"{'-' * 60}\n {i:02d} [{name}]\n{msg.text}")
        return responses
