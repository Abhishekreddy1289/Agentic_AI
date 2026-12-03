from azure.identity import InteractiveBrowserCredential
from azure.ai.projects import AIProjectClient
from azure.ai.projects.models import (
    PromptAgentDefinition,
    AzureAISearchTool,
    AzureAISearchToolResource,
    AISearchIndexResource,
    AzureAISearchQueryType,
)
from dotenv import load_dotenv
import os

load_dotenv()

class AgentWithFoundryIQ:
    def __init__(self):
        self.project_endpoint=os.getenv("PROJECT_ENDPOINT")
        self.model_deployment_name=os.getenv("MODEL_DEPLOYMENT_NAME")
        self.project_client=AIProjectClient(
            credential=InteractiveBrowserCredential(),
            endpoint=self.project_endpoint
        )
        self.openai_client=self.project_client.get_openai_client()
        self.agent_name="product-expert-agent1"
        self.search_connection_name=os.getenv("SEARCH_CONNECTION_NAME")
        self.search_index_name=os.getenv("SEARCH_INDEX_NAME")
        self.azs_connection=self.project_client.connections.get(self.search_connection_name)
        self.search_connection_id=self.azs_connection.id
        self.create_agent()
    
    def create_agent(self):
        self.agent=self.project_client.agents.create_version(
            agent_name="product-expert-agent1",
            definition=PromptAgentDefinition(
                model=self.model_deployment_name,
                instructions="""You are a helpful AI assistant for Contoso, specializing in outdoor camping and hiking products. 
You must ALWAYS search the knowledge base to answer questions about our products or product 
catalog. Provide detailed, accurate information and always cite your sources.
If you don't find relevant information in the knowledge base, say so clearly.""",
            temperature=0.2,
            tools=[
                AzureAISearchTool(
                    azure_ai_search=AzureAISearchToolResource(
                        indexes=[
                            AISearchIndexResource(
                                project_connection_id=self.search_connection_id,
                                index_name=self.search_index_name,
                                query_type=AzureAISearchQueryType.SIMPLE
                            )
                        ]
                    )
                )
            ]
            ),
            description="This is Product Export Agent"
        )
        print(f"Created New Agent Version:\nAgent Name:{self.agent.name};\nAgent_ID:{self.agent.id};\nAgent_Version:{self.agent.version}")

        return {"Agent_Name":self.agent.name,"Agent_ID":self.agent.id,"Agent_Version":self.agent.version}

    def chat_with_agent(self,query:str,conversation_id:str | None = None):
        #create new conversation
        if not conversation_id:
            conversation=self.openai_client.conversations.create()
            conversation_id=conversation.id
        response=self.openai_client.responses.create(
            conversation=conversation_id,
            extra_body={
                "agent_reference":{
                    "name":self.agent_name,
                    "type":"agent_reference"
                }
            },
            input=query,
            tool_choice="required"
        )
        return response.output_text,conversation_id


