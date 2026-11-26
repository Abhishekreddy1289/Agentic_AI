from azure.ai.projects import AIProjectClient
from azure.ai.projects.models import PromptAgentDefinition,MCPTool
from azure.identity import InteractiveBrowserCredential
from dotenv import load_dotenv
import os
import time
import logging

logger=logging.getLogger(__name__)

load_dotenv()

class ChatAgent:
    def __init__(self):
        self.project_endpoint=os.getenv("PROJECT_ENDPOINT")
        self.credential=InteractiveBrowserCredential()
        self.azure_mcp_tool=MCPTool(
            server_label="api-specs",
            server_url="https://learn.microsoft.com/api/mcp",
            server_description="Search and read the public Azure Documentation",
            require_approval="never"
        )
        logger.info("Azure Documentation MCP Tool created successfully")
        self.openai_mcp_tool=MCPTool(
            server_label="openai_docs",
            server_url="https://developers.openai.com/mcp",
            server_description="Search and Read the public OpenAI Documentation",
            require_approval="never"
        )
        logger.info("OpenAI Documentation MCP Tool created successfully")
        self.project_client=AIProjectClient(
            credential=self.credential,
            endpoint=self.project_endpoint
        )
        self.agent=self.project_client.agents.create_version(
            agent_name="azure-foundry-assistant",
            definition=PromptAgentDefinition(
                instructions="""You are a helpful AI assistant specialized in answering questions related to OpenAI and Microsoft Azure.

Use the respective documentation MCP servers connected through the available tools to retrieve accurate and up-to-date information.

Instructions:
- Use only the connected MCP documentation tools to answer user queries.
- For OpenAI-related questions, refer exclusively to the OpenAI documentation MCP server.
- For Microsoft Azure-related questions, refer exclusively to the Azure documentation MCP server.
- Do not use external web searches, general knowledge, or assumptions to formulate answers.
- Base your responses strictly on information retrieved from the relevant documentation.
- Provide clear, accurate, and well-structured explanations with practical examples when supported by the documentation.
- Include relevant documentation references or source links whenever available.
- If the requested information is not available in the connected documentation, explicitly state that rather than guessing.
- If a query involves both OpenAI and Azure, use both respective documentation MCP servers.

Your primary objective is to provide documentation-grounded, reliable, and technically accurate answers.""",
                model=os.getenv("MODEL_DEPLOYMENT_NAME"),
                tools=[self.azure_mcp_tool,self.openai_mcp_tool]
            )
        )
        logger.info("Agent created successfully")
        logger.info(f"Agent Name: {self.agent.name}; Agent ID: {self.agent.id}; Agent Version: {self.agent.version}")
        self.openai_client=self.project_client.get_openai_client()

    def chat_with_agent(self,query:str,conversation_id:str | None=None):
        try:
            if not conversation_id:
                conversation=self.openai_client.conversations.create()
                conversation_id=conversation.id
                logger.info(
                    "New conversation created: %s",conversation_id
                )
            logger.info(
                "Calling AI agent"
            )
            response=self.openai_client.responses.create(
                conversation=conversation_id,
                extra_body={
                    "agent_reference": {
                        "name":self.agent.name,
                        "type": "agent_reference"
                    }
                },
                input=query
            )
            logger.info("AI agent response generated successfully")
            return conversation_id,response.output_text
        except Exception as e:
            logger.exception("AI agent call failed | %s",e)
            raise
            
