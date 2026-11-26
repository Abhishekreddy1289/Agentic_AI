from azure.ai.projects import AIProjectClient
from azure.ai.projects.models import PromptAgentDefinition,CodeInterpreterTool,AutoCodeInterpreterToolParam,FileSearchTool
import base64
import os
from pathlib import Path
from azure.identity import InteractiveBrowserCredential
from dotenv import load_dotenv

load_dotenv()

DOCUMENT_DIR=Path("./docs")
class DocumentAgnet:
    def __init__(self):
        self.project_endpoint=os.getenv("PROJECT_ENDPOINT")
        self.model_deployment_name=os.getenv("MODEL_DEPLOYMENT_NAME")

        #discover document paths
        self.document_paths=[path for path in DOCUMENT_DIR.rglob("*")if path.is_file() and path.suffix.lower() in {".txt",".pdf"}]
        self.csv_document_paths=[path for path in DOCUMENT_DIR.rglob("*")if path.is_file() and path.suffix.lower() in {".csv"}]

        #validate paths
        if not self.document_paths:
            raise ValueError("No TXT or PDF documents found")
        if not self.csv_document_paths:
            raise ValueError("No CSV documents found")
        print(f"Found {len(self.document_paths)} & {len(self.csv_document_paths)} documents")

        #connect project
        self.project_client=AIProjectClient(credential=InteractiveBrowserCredential(),endpoint=self.project_endpoint)
        self.openai_client=self.project_client.get_openai_client()

        #create vector store in openai
        self.vector_store=self.openai_client.vector_stores.create(name="DocumentKnowledgeBase")
        print(f"Vector Store ID:{self.vector_store.id}")
        if self.document_paths:
            for document_path in self.document_paths:
                print(f"Uploading: {document_path.name}")

                with document_path.open("rb") as file:
                    uploaded=self.openai_client.vector_stores.files.upload_and_poll(vector_store_id=self.vector_store.id, file=file)
                if uploaded.status != "completed":
                    raise RuntimeError(
                        f"Indexing failed for {document_path.name}: "
                        f"{uploaded.status}"
                    )
                print(f"Indexed Successfully: {document_path.name}")

        #create vector store in openai
        if self.csv_document_paths:
            csv_document_ids=[]
            for csv_path in self.csv_document_paths:
                print(f"Uploading: {csv_path.name}")

                with csv_path.open("rb") as file:
                    uploaded_file=self.openai_client.files.create(file=file,purpose="assistants")
                    if not uploaded_file.id:
                        raise RuntimeError(f"Failed Upload: {csv_path.name}")
                    if uploaded_file.id:
                        csv_document_ids.append(uploaded_file.id)
                print(f"Indexed Successfully: {csv_path.name}")

        #create the tools
        self.file_search_tools=FileSearchTool(vector_store_ids=[self.vector_store.id])
        self.code_interpreter_tool=CodeInterpreterTool(container=AutoCodeInterpreterToolParam(
            file_ids=csv_document_ids
        ))
        self.agent=self.project_client.agents.create_version(
            agent_name="Assistant-Agent",
            definition=PromptAgentDefinition(
                model=self.model_deployment_name,
                instructions="""
You are an intelligent document analysis assistant.

Your responsibility is to answer user queries using
the documents indexed in the connected vector store.

Available tools:

1. File Search:
   - Search TXT and PDF documents.
   - Retrieve relevant document information.
   - Provide answers grounded in retrieved content.

2. Code Interpreter:
   - Execute Python code dynamically when required.
   - Perform mathematical calculations.
   - Analyze datasets and CSV files when available.
   - Perform data transformations.
   - Generate charts and visualizations.
   - Perform complex programmatic analysis.

Tool selection rules:

- Use File Search for document-related questions.
- Use Code Interpreter when Python execution,
  calculations, or data analysis are required.
- Use both tools when document retrieval must be
  followed by additional computation.
- Do not execute Python for simple questions that
  can be answered directly from retrieved documents.
- Do not invoke Code Interpreter unnecessarily.

Important:
- Code Interpreter is available as a general-purpose tool.
- Decide dynamically whether to invoke it.
- Never assume that an arbitrary local file is accessible
  inside the Code Interpreter sandbox.
- Use only information supported by retrieved documents
  and available input data.
- Never fabricate information.
""",
                            temperature=0.2,
                            tools=[self.file_search_tools,self.code_interpreter_tool]

            )
        )
        print(f"Agent Name: {self.agent.name}; Agent ID: {self.agent.id}; Agent Version: {self.agent.version}")


    def chat_with_agent(self,query:str,temperature:float,conversation_id:str | None=None):
        if not conversation_id:
            conversation=self.openai_client.conversations.create()
            print(f"Created New Conversation & ID: {conversation.id}")
            conversation_id=conversation.id
        response=self.openai_client.responses.create(
            conversation=conversation_id,
            input=query,
            extra_body={
                "agent_reference" : {
                    "name": self.agent.name,
                    "type": "agent_reference"
                }
            }
        )

        return conversation_id,response.output_text
        
            