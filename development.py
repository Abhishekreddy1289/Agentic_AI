
import os
from pathlib import Path

from dotenv import load_dotenv
from azure.identity import DefaultAzureCredential
from azure.ai.projects import AIProjectClient

from azure.ai.projects.models import (
    PromptAgentDefinition,
    FileSearchTool,
    CodeInterpreterTool,
)

load_dotenv()

# -----------------------------------------
# Configuration
# -----------------------------------------

PROJECT_ENDPOINT = os.getenv("PROJECT_ENDPOINT")
MODEL_DEPLOYMENT_NAME = os.getenv("MODEL_DEPLOYMENT_NAME")

DOCUMENTS_DIR = Path("./documents")


# -----------------------------------------
# Agent Instructions
# -----------------------------------------

INSTRUCTIONS = """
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
"""


# -----------------------------------------
# Initialize Azure AI Foundry
# -----------------------------------------

credential = DefaultAzureCredential()

project = AIProjectClient(
    endpoint=PROJECT_ENDPOINT,
    credential=credential,
)

openai = project.get_openai_client()


# -----------------------------------------
# Discover PDF and TXT Documents
# -----------------------------------------

document_paths = [
    path
    for path in DOCUMENTS_DIR.rglob("*")
    if path.is_file()
    and path.suffix.lower() in {".txt", ".pdf"}
]

if not document_paths:
    raise ValueError("No PDF or TXT documents found.")

print(f"Found {len(document_paths)} documents.")


# -----------------------------------------
# Create Vector Store
# -----------------------------------------

vector_store = openai.vector_stores.create(
    name="DocumentKnowledgeBase"
)

print(f"Vector Store ID: {vector_store.id}")


# -----------------------------------------
# Upload PDF and TXT into Vector Store
# -----------------------------------------

for document_path in document_paths:

    print(f"Uploading: {document_path.name}")

    with document_path.open("rb") as file:

        uploaded = openai.vector_stores.files.upload_and_poll(
            vector_store_id=vector_store.id,
            file=file,
        )

    if uploaded.status != "completed":
        raise RuntimeError(
            f"Indexing failed for {document_path.name}: "
            f"{uploaded.status}"
        )

    print(f"Successfully indexed: {document_path.name}")


# -----------------------------------------
# Configure Agent Tools
# -----------------------------------------

file_search_tool = FileSearchTool(
    vector_store_ids=[vector_store.id]
)

# No CSV file IDs or other file attachments.
# Code Interpreter is registered as a general tool.

code_interpreter_tool = CodeInterpreterTool()


# -----------------------------------------
# Create Agent
# -----------------------------------------

agent = project.agents.create_version(

    agent_name="DocumentAnalysisAgent",

    description="Document analysis agent with dynamic Python execution.",

    definition=PromptAgentDefinition(

        model=MODEL_DEPLOYMENT_NAME,

        instructions=INSTRUCTIONS,

        tools=[
            file_search_tool,
            code_interpreter_tool,
        ],
    ),
)

print("\nAgent created successfully!")

print(f"Agent Name: {agent.name}")
print(f"Agent Version: {agent.version}")


# -----------------------------------------
# Create Conversation
# -----------------------------------------

conversation = openai.conversations.create()


# -----------------------------------------
# Run Agent
# -----------------------------------------

try:

    while True:

        user_query = input("\nUser: ").strip()

        if user_query.lower() in {"exit", "quit"}:
            break

        if not user_query:
            continue

        response = openai.responses.create(

            conversation=conversation.id,

            input=user_query,

            extra_body={
                "agent_reference": {
                    "name": agent.name,
                    "type": "agent_reference",
                }
            },
        )

        print("\nAssistant:")
        print(response.output_text)

        # Inspect whether Code Interpreter was invoked
        for output in response.output:

            if output.type == "code_interpreter_call":

                print("\n[Code Interpreter invoked]")

                print(output.code)

finally:

    project.close()
    credential.close()
