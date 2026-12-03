from pydantic import BaseModel, Field
from fastapi import FastAPI
import os
import time
import logging
import uuid
from fastapi import APIRouter,HTTPException,status
from fastapi.responses import JSONResponse
from datetime import datetime,timezone
from typing import Dict,List
from orchestration_agent import AgentOrchestration
from mcp_agent import ChatAgent
import asyncio
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
from tool_agent import DocumentAgnet

logger=logging.getLogger(__name__)
thread_executor=ThreadPoolExecutor()
process_executor=ProcessPoolExecutor()

chat_agent=ChatAgent()
agent_orchestration=AgentOrchestration()
document_agent=DocumentAgnet()

app=FastAPI(
    title="Agentic AI Application",
    version="1.0.0"
)

class HealthResponse(BaseModel):
    status:str = Field(
        default="healthy",
        description="Application Health Status"
    )
    timestamp:datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC timestamp when health was checked"
    )

class ChatRequest(BaseModel):
    conversation_id:str | None = Field(
            default=None,
            min_length=1,
            max_length=100
        )
    query:str = Field(
        ...,
        min_length=1,
        max_length=1000
    )
    temperature:float =Field(
        default=0.3,
        ge=0,
        le=1
    )

class ChatResponse(BaseModel):
    response:str = Field(
        ...,
        min_length=1,
        max_length=30000
    )
    conversation_id:str = Field(
            ...,
            min_length=5,
            max_length=100
        )

class FeedbackRequest(BaseModel):
    feedback:str =Field(
        ...,
        min_length=5,
        max_length=1000
    )
    user_id:str = Field(
        ...,
        min_length=5,
        max_length=10,
        pattern=r"^[A-Z0-9]+$"
    )

class FeedbackResponse(BaseModel):
    response:Dict[str,List[str]]


class DocumentChatRequest(BaseModel):
    conversation_id:str =Field(
        default=None,
        min_length=10,
        max_length=100
    )
    query:str = Field(
        ...,
        min_length=1,
        max_length=1000
    )
    temperature:float = Field(
        default=0.2,
        ge=0,
        le=1
    )

class DocumentChatResponse(BaseModel):
    conversation_id:str
    response:str

@app.get("/")
def welocme():
    '''Greetings API'''
    return "Welcome Agentic AI Application"

@app.get("/health")
def health():
    '''Health API'''
    return HealthResponse()


@app.post("/chat")
def chat(request:ChatRequest):
    '''Chat with Agent'''
    request_id=str(uuid.uuid4())
    try:
        logger.info(
            "Chat request received | request_id=%s | conversation_id=%s",request_id,request.conversation_id
        )
        conversation_id,response=chat_agent.chat_with_agent(query=request.query,conversation_id=request.conversation_id)
        logger.info("Chat request completed successfully | request_id=%s",request_id)
        return ChatResponse(
                response=response,
                conversation_id=conversation_id
            )
    except TimeoutError:
        logger.exception(
            "Agent execution timeout | request_id=%s",
            request_id
        )
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail={
                "message":"THe AI Agent request timed out",
                "request_id":request_id
            }
        )
    except ValueError:
        logger.exception(
            "Invalid input or processing error | request_id=%s",request_id
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "message":"Invaild request",
                "request_id":request_id
            }
        )

    except Exception:
        logger.exception(
            "Unexpected error during chat execution | request_id=%s",request_id
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "message":"An internal server error occurred.",
                "request_id":request_id
            }
        )
    


@app.post("/feedback")
async def feedback(request:FeedbackRequest):
    '''User feedback process API'''
    request_id=uuid.uuid4()
    try:
        logger.info("Feedback request recevied | user_id=%s | request_id=%s",request.user_id,request_id)
        response=await agent_orchestration.send_feedback(feedback=request.feedback,user_id=request.user_id)
        logger.info("Feedback request completed successfully | request_id=%s",request_id)
        return FeedbackResponse(
            response=response
        )
    except TimeoutError:
        logger.exception(
            "Feedback Exception Timeout | request_id=%s",request_id
        )
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUTz,
            detail={
                "message":"The Feedback request time out.",
                "request_id":request_id
            }
        )
    except ValueError:
        logger.exception(
            "Invaild input or processing error | request_id=%s",request_id
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "message":"Invaild request",
                "request_id":request_id
            }
        )
    except Exception:
        logger.exception(
            "Unexpected error during feedback execution | request_id=%s",request_id
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "message":"An internal server error occurred."
            }
        )

@app.post("/document-chat")
def document_chat(request:DocumentChatRequest):
    '''Chat with Document Agent'''
    request_id=uuid.uuid4()
    try:
        logger.info("Chat request recevied | request_id=%s | coversation_id=%s",request_id,request.conversation_id)
        conversation_id,response=document_agent.chat_with_agent(query=request.query,temperature=request.temperature,conversation_id=request.conversation_id)
        logger.info("Chat request completed successfully | request_id=%s",request_id)
        return DocumentChatResponse(
            conversation_id=conversation_id,
            response=response
        )
    except TimeoutError:
        logger.exception(
            "Chat request excepting timeout | request_id=%s",request_id
        )
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail={
                "message": "Chat request time out.",
                "request_id":request_id
            }
        )
    except ValueError:
        logger.exception(
            "Invaild input or processing error | request_id=%s",request_id
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "message":"Invaild Input",
                "request_id":request_id
            }
        )
    except Exception:
        logger.exception(
            "Unexpected internal error duing chat execution | request_id=%s",request_id
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR
        )

class FoundryIQRequest(BaseModel):
    query:str = Field(
        ...,
        min_length=1,
        max_length=500
    )
    conversation_id:str =Field(
        default=None,
        min_length=1,
        max_length=100
    )
class FoundryIQResponse(BaseModel):
    response:str
    conversation_id:str

from agent_with_foundry_IQ import AgentWithFoundryIQ
agent_with_foundry_iq=AgentWithFoundryIQ()
@app.post("/foundryIQ")
def foundryIQ(request:FoundryIQRequest):
    '''Chat with Foundry IQ Agent'''
    request_id=uuid.uuid4()
    try:
        logger.info("Chat request recevied | request_id=%s | coversation_id=%s",request_id,request.conversation_id)
        response,conversation_id=agent_with_foundry_iq.chat_with_agent(query=request.query,conversation_id=request.conversation_id)
        logger.info("Chat request completed successfully | request_id=%s",request_id)
        return FoundryIQResponse(
            response=response,
            conversation_id=conversation_id
        )
    except TimeoutError:
        logger.exception(
            "Chat request excepting timeout | request_id=%s",request_id
        )
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail={
                "message":"chat request timeout error",
                "request_id":request_id
            }
        )
    except ValueError:
        logger.exception(
            "Invaild input or processing error | request_id=%s",request_id
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "message":"Invaild Input",
                "request_id":request_id
            }
        )

    except Exception:
        logger.exception(
            "Unexcepted error in processing | request_id=%s",request_id
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "message":"Internal Server",
                "request_id":request_id
            }
        )
