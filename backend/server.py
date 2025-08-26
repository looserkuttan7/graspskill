from fastapi import FastAPI, APIRouter, UploadFile, File, HTTPException
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
from pathlib import Path
from pydantic import BaseModel, Field
from typing import List, Optional
import uuid
from datetime import datetime
import tempfile
import json


ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

# MongoDB connection
mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

# Create the main app without a prefix
app = FastAPI()

# Create a router with the /api prefix
api_router = APIRouter(prefix="/api")


# Define Models
class StatusCheck(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    client_name: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)

class StatusCheckCreate(BaseModel):
    client_name: str

class FlowchartNode(BaseModel):
    id: str
    title: str
    description: str
    x: float
    y: float
    type: str  # "start", "process", "decision", "end"

class FlowchartConnection(BaseModel):
    from_id: str
    to_id: str
    label: Optional[str] = None

class Flowchart(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    title: str
    nodes: List[FlowchartNode]
    connections: List[FlowchartConnection]
    created_at: datetime = Field(default_factory=datetime.utcnow)
    metadata: Optional[dict] = None

class PDFAnalysis(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    filename: str
    title: str
    summary: str
    flowchart: Flowchart
    created_at: datetime = Field(default_factory=datetime.utcnow)

# Add your routes to the router instead of directly to app
@api_router.get("/")
async def root():
    return {"message": "QuickGrasp - PDF to Flowchart Study App"}

@api_router.post("/status", response_model=StatusCheck)
async def create_status_check(input: StatusCheckCreate):
    status_dict = input.dict()
    status_obj = StatusCheck(**status_dict)
    _ = await db.status_checks.insert_one(status_obj.dict())
    return status_obj

@api_router.get("/status", response_model=List[StatusCheck])
async def get_status_checks():
    status_checks = await db.status_checks.find().to_list(1000)
    return [StatusCheck(**status_check) for status_check in status_checks]

@api_router.post("/analyze-pdf-traditional", response_model=PDFAnalysis)
async def analyze_pdf_traditional(file: UploadFile = File(...)):
    """Analyze PDF using traditional ML methods (no LLM required)"""
    try:
        # Validate file type (temporarily allow txt files for testing)
        if not (file.filename.lower().endswith('.pdf') or file.filename.lower().endswith('.txt')):
            raise HTTPException(status_code=400, detail="Only PDF and TXT files are allowed for testing")
        
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=f'.{file.filename.split(".")[-1]}') as temp_file:
            content = await file.read()
            temp_file.write(content)
            temp_file_path = temp_file.name

        try:
            # Import traditional analyzer
            from traditional_ml_analyzer import TraditionalMLAnalyzer
            
            # Initialize analyzer
            analyzer = TraditionalMLAnalyzer()
            
            # Analyze document
            analysis_result = analyzer.analyze_document(temp_file_path, file.filename)
            
            # Create flowchart object
            flowchart_nodes = [
                FlowchartNode(**node) for node in analysis_result['flowchart']['nodes']
            ]
            flowchart_connections = [
                FlowchartConnection(**conn) for conn in analysis_result['flowchart']['connections']
            ]
            
            flowchart = Flowchart(
                title=analysis_result['flowchart']['title'],
                nodes=flowchart_nodes,
                connections=flowchart_connections
            )

            # Create PDF analysis object
            pdf_analysis = PDFAnalysis(
                filename=file.filename,
                title=analysis_result['title'],
                summary=analysis_result['summary'],
                flowchart=flowchart
            )

            # Save to database  
            analysis_dict = pdf_analysis.dict()
            await db.pdf_analyses.insert_one(analysis_dict)

            return pdf_analysis

        finally:
            # Clean up temporary file
            os.unlink(temp_file_path)

    except Exception as e:
        logger.error(f"Error analyzing PDF with traditional ML: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error analyzing PDF: {str(e)}")

@api_router.post("/analyze-pdf-advanced", response_model=PDFAnalysis)
async def analyze_pdf_advanced(file: UploadFile = File(...)):
    """Analyze PDF using most advanced ML techniques (no LLM required)"""
    try:
        # Validate file type (temporarily allow txt files for testing)
        if not (file.filename.lower().endswith('.pdf') or file.filename.lower().endswith('.txt')):
            raise HTTPException(status_code=400, detail="Only PDF and TXT files are allowed for testing")
        
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=f'.{file.filename.split(".")[-1]}') as temp_file:
            content = await file.read()
            temp_file.write(content)
            temp_file_path = temp_file.name

        try:
            # Import advanced analyzer
            from advanced_ml_analyzer import AdvancedMLAnalyzer
            
            # Initialize analyzer
            analyzer = AdvancedMLAnalyzer()
            
            # Analyze document
            analysis_result = analyzer.analyze_document(temp_file_path, file.filename)
            
            # Create flowchart object
            flowchart_nodes = [
                FlowchartNode(**node) for node in analysis_result['flowchart']['nodes']
            ]
            flowchart_connections = [
                FlowchartConnection(**conn) for conn in analysis_result['flowchart']['connections']
            ]
            
            flowchart = Flowchart(
                title=analysis_result['flowchart']['title'],
                nodes=flowchart_nodes,
                connections=flowchart_connections,
                metadata=analysis_result['flowchart'].get('metadata', {})
            )

            # Create PDF analysis object
            pdf_analysis = PDFAnalysis(
                filename=file.filename,
                title=analysis_result['title'],
                summary=analysis_result['summary'],
                flowchart=flowchart
            )

            # Save to database  
            analysis_dict = pdf_analysis.dict()
            await db.pdf_analyses.insert_one(analysis_dict)

            return pdf_analysis

        finally:
            # Clean up temporary file
            os.unlink(temp_file_path)

    except Exception as e:
        logger.error(f"Error analyzing PDF with advanced ML: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error analyzing PDF: {str(e)}")

@api_router.post("/analyze-pdf", response_model=PDFAnalysis)
async def analyze_pdf(file: UploadFile = File(...)):
    try:
        # Validate file type (temporarily allow txt files for testing)
        if not (file.filename.lower().endswith('.pdf') or file.filename.lower().endswith('.txt')):
            raise HTTPException(status_code=400, detail="Only PDF and TXT files are allowed for testing")
        
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as temp_file:
            content = await file.read()
            temp_file.write(content)
            temp_file_path = temp_file.name

        try:
            # Import here to avoid startup issues
            from emergentintegrations.llm.chat import LlmChat, UserMessage, FileContentWithMimeType
            
            # Initialize Gemini chat (supports file attachments)
            api_key = os.environ.get('EMERGENT_LLM_KEY')
            if not api_key:
                raise HTTPException(status_code=500, detail="LLM API key not configured")
            
            chat = LlmChat(
                api_key=api_key,
                session_id=f"pdf_analysis_{uuid.uuid4()}",
                system_message="You are an expert at analyzing documents and creating educational flowcharts. Create clear, study-friendly flowcharts that help students understand complex content easily."
            ).with_model("gemini", "gemini-2.0-flash")

            # Create file content object (use appropriate mime type)
            if file.filename.lower().endswith('.txt'):
                file_content = FileContentWithMimeType(
                    file_path=temp_file_path,
                    mime_type="text/plain"
                )
            else:
                file_content = FileContentWithMimeType(
                    file_path=temp_file_path,
                    mime_type="application/pdf"
                )

            # Create analysis prompt
            analysis_prompt = """
            Analyze this PDF document and create a comprehensive study flowchart. Please provide your response in the following JSON format:

            {
                "title": "Document title or main topic",
                "summary": "Brief 2-3 sentence summary of the document",
                "flowchart": {
                    "title": "Flowchart title",
                    "nodes": [
                        {
                            "id": "unique_id",
                            "title": "Node title (max 40 characters)",
                            "description": "Detailed description",
                            "x": 100.0,
                            "y": 50.0,
                            "type": "start|process|decision|end"
                        }
                    ],
                    "connections": [
                        {
                            "from_id": "source_node_id",
                            "to_id": "target_node_id",
                            "label": "Connection label (optional)"
                        }
                    ]
                }
            }

            Guidelines:
            1. Extract key concepts, processes, and relationships
            2. Create 6-12 nodes for optimal readability
            3. Use proper flowchart types: "start" for beginning, "process" for steps/concepts, "decision" for choices/questions, "end" for conclusions
            4. Position nodes in a logical flow (top to bottom, left to right)
            5. Make titles concise but descriptive
            6. Include detailed descriptions for study purposes
            7. Focus on educational value - what would help a student understand this material?

            Respond ONLY with valid JSON, no additional text.
            """

            # Send message with PDF attachment
            user_message = UserMessage(
                text=analysis_prompt,
                file_contents=[file_content]
            )

            response = await chat.send_message(user_message)
            
            # Parse the response
            try:
                analysis_data = json.loads(response.strip())
            except json.JSONDecodeError:
                # Try to extract JSON from response if it contains extra text
                import re
                json_match = re.search(r'\{.*\}', response, re.DOTALL)
                if json_match:
                    analysis_data = json.loads(json_match.group())
                else:
                    raise HTTPException(status_code=500, detail="Failed to parse LLM response")

            # Create flowchart object
            flowchart_nodes = [
                FlowchartNode(**node) for node in analysis_data['flowchart']['nodes']
            ]
            flowchart_connections = [
                FlowchartConnection(**conn) for conn in analysis_data['flowchart']['connections']
            ]
            
            flowchart = Flowchart(
                title=analysis_data['flowchart']['title'],
                nodes=flowchart_nodes,
                connections=flowchart_connections
            )

            # Create PDF analysis object
            pdf_analysis = PDFAnalysis(
                filename=file.filename,
                title=analysis_data['title'],
                summary=analysis_data['summary'],
                flowchart=flowchart
            )

            # Save to database
            analysis_dict = pdf_analysis.dict()
            await db.pdf_analyses.insert_one(analysis_dict)

            return pdf_analysis

        finally:
            # Clean up temporary file
            os.unlink(temp_file_path)

    except Exception as e:
        logger.error(f"Error analyzing PDF: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error analyzing PDF: {str(e)}")

@api_router.get("/analyses", response_model=List[PDFAnalysis])
async def get_analyses():
    analyses = await db.pdf_analyses.find().sort("created_at", -1).to_list(50)
    return [PDFAnalysis(**analysis) for analysis in analyses]

@api_router.get("/analyses/{analysis_id}", response_model=PDFAnalysis)
async def get_analysis(analysis_id: str):
    analysis = await db.pdf_analyses.find_one({"id": analysis_id})
    if not analysis:
        raise HTTPException(status_code=404, detail="Analysis not found")
    return PDFAnalysis(**analysis)

@api_router.delete("/analyses/{analysis_id}")
async def delete_analysis(analysis_id: str):
    result = await db.pdf_analyses.delete_one({"id": analysis_id})
    if result.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Analysis not found")
    return {"message": "Analysis deleted successfully"}

# Include the router in the main app
app.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()