import React, { useState, useCallback, useEffect } from "react";
import "./App.css";
import { Upload, FileText, Brain, Sparkles, History, Trash2, Download, BookOpen } from "lucide-react";
import { Button } from "./components/ui/button";
import { Card, CardHeader, CardTitle, CardContent } from "./components/ui/card";
import { Badge } from "./components/ui/badge";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "./components/ui/tabs";
import { Alert, AlertDescription } from "./components/ui/alert";
import { Separator } from "./components/ui/separator";
import axios from "axios";

const BACKEND_URL = process.env.REACT_APP_BACKEND_URL;
const API = `${BACKEND_URL}/api`;

const FlowchartVisualization = ({ flowchart }) => {
  if (!flowchart || !flowchart.nodes) return null;

  const getNodeColor = (type) => {
    switch (type) {
      case 'start': return 'from-emerald-400 to-cyan-400';
      case 'process': return 'from-blue-400 to-indigo-500';
      case 'decision': return 'from-amber-400 to-orange-500';
      case 'end': return 'from-rose-400 to-pink-500';
      default: return 'from-gray-400 to-gray-500';
    }
  };

  const getNodeIcon = (type) => {
    switch (type) {
      case 'start': return '🚀';
      case 'process': return '⚙️';
      case 'decision': return '❓';
      case 'end': return '🎯';
      default: return '📋';
    }
  };

  return (
    <div className="flowchart-container">
      <h3 className="text-2xl font-bold text-gray-800 mb-6 text-center">
        {flowchart.title}
      </h3>
      <div className="relative min-h-[600px] bg-gradient-to-br from-slate-50 to-blue-50 rounded-xl p-8 overflow-auto">
        <svg className="absolute inset-0 w-full h-full pointer-events-none">
          {flowchart.connections?.map((connection, index) => {
            const fromNode = flowchart.nodes.find(n => n.id === connection.from_id);
            const toNode = flowchart.nodes.find(n => n.id === connection.to_id);
            if (!fromNode || !toNode) return null;

            return (
              <g key={index}>
                <defs>
                  <marker
                    id={`arrowhead-${index}`}
                    markerWidth="10"
                    markerHeight="7"
                    refX="9"
                    refY="3.5"
                    orient="auto"
                  >
                    <polygon
                      points="0 0, 10 3.5, 0 7"
                      fill="#6b7280"
                    />
                  </marker>
                </defs>
                <line
                  x1={fromNode.x + 100}
                  y1={fromNode.y + 40}
                  x2={toNode.x + 100}
                  y2={toNode.y + 40}
                  stroke="#6b7280"
                  strokeWidth="2"
                  markerEnd={`url(#arrowhead-${index})`}
                  className="drop-shadow-sm"
                />
                {connection.label && (
                  <text
                    x={(fromNode.x + toNode.x) / 2 + 100}
                    y={(fromNode.y + toNode.y) / 2 + 35}
                    textAnchor="middle"
                    className="fill-gray-600 text-sm font-medium"
                    style={{ textShadow: '1px 1px 2px rgba(255,255,255,0.8)' }}
                  >
                    {connection.label}
                  </text>
                )}
              </g>
            );
          })}
        </svg>

        {flowchart.nodes.map((node) => (
          <div
            key={node.id}
            className="absolute transform -translate-x-1/2 -translate-y-1/2 group"
            style={{ left: node.x + 100, top: node.y + 40 }}
          >
            <div className={`
              bg-gradient-to-r ${getNodeColor(node.type)} 
              rounded-xl p-4 shadow-lg hover:shadow-xl
              transition-all duration-300 hover:scale-105
              border border-white/20 backdrop-blur-sm
              min-w-48 max-w-64
            `}>
              <div className="flex items-center gap-2 mb-2">
                <span className="text-lg">{getNodeIcon(node.type)}</span>
                <h4 className="font-semibold text-white text-sm leading-tight">
                  {node.title}
                </h4>
              </div>
              <p className="text-white/90 text-xs leading-relaxed">
                {node.description}
              </p>
              <Badge 
                variant="secondary" 
                className="mt-2 text-xs bg-white/20 text-white border-white/30"
              >
                {node.type}
              </Badge>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};

const PDFUploader = ({ onUpload, loading }) => {
  const [dragActive, setDragActive] = useState(false);
  const [analysisType, setAnalysisType] = useState('advanced');

  const handleDrag = useCallback((e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === "dragenter" || e.type === "dragover") {
      setDragActive(true);
    } else if (e.type === "dragleave") {
      setDragActive(false);
    }
  }, []);

  const handleDrop = useCallback((e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    
    const files = e.dataTransfer.files;
    if (files && files[0]) {
      onUpload(files[0], analysisType);
    }
  }, [onUpload, analysisType]);

  const handleFileInput = (e) => {
    const files = e.target.files;
    if (files && files[0]) {
      onUpload(files[0], analysisType);
    }
  };

  return (
    <div className="w-full max-w-2xl mx-auto space-y-6">
      {/* Analysis Type Selection */}
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-lg">
            <Brain className="w-5 h-5" />
            Choose Analysis Method
          </CardTitle>
        </CardHeader>
        <CardContent>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div 
              className={`p-4 border-2 rounded-lg cursor-pointer transition-all ${
                analysisType === 'advanced' 
                  ? 'border-blue-500 bg-blue-50' 
                  : 'border-gray-200 hover:border-blue-300'
              }`}
              onClick={() => setAnalysisType('advanced')}
            >
              <div className="flex items-center gap-2 mb-2">
                <Sparkles className="w-5 h-5 text-purple-600" />
                <h3 className="font-semibold text-purple-600">Advanced ML</h3>
              </div>
              <p className="text-sm text-gray-600">
                Sophisticated machine learning with neural networks, semantic analysis, and graph algorithms
              </p>
              <Badge className="mt-2 bg-purple-100 text-purple-700">Recommended</Badge>
            </div>
            
            <div 
              className={`p-4 border-2 rounded-lg cursor-pointer transition-all ${
                analysisType === 'traditional' 
                  ? 'border-blue-500 bg-blue-50' 
                  : 'border-gray-200 hover:border-blue-300'
              }`}
              onClick={() => setAnalysisType('traditional')}
            >
              <div className="flex items-center gap-2 mb-2">
                <Brain className="w-5 h-5 text-green-600" />
                <h3 className="font-semibold text-green-600">Traditional ML</h3>
              </div>
              <p className="text-sm text-gray-600">
                Classic NLP with spaCy, NLTK, and scikit-learn for reliable analysis
              </p>
              <Badge className="mt-2 bg-green-100 text-green-700">Fast</Badge>
            </div>
            
            <div 
              className={`p-4 border-2 rounded-lg cursor-pointer transition-all ${
                analysisType === 'llm' 
                  ? 'border-blue-500 bg-blue-50' 
                  : 'border-gray-200 hover:border-blue-300'
              }`}
              onClick={() => setAnalysisType('llm')}
            >
              <div className="flex items-center gap-2 mb-2">
                <Sparkles className="w-5 h-5 text-blue-600" />
                <h3 className="font-semibold text-blue-600">AI-Powered</h3>
              </div>
              <p className="text-sm text-gray-600">
                Large language model analysis with Gemini for comprehensive understanding
              </p>
              <Badge className="mt-2 bg-blue-100 text-blue-700">Smart</Badge>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* File Upload Area */}
      <div 
        className={`
          relative border-2 border-dashed rounded-xl p-12 text-center
          transition-all duration-300 cursor-pointer
          ${dragActive 
            ? 'border-blue-500 bg-blue-50' 
            : 'border-gray-300 bg-gray-50 hover:border-blue-400 hover:bg-blue-50'
          }
          ${loading ? 'pointer-events-none opacity-60' : ''}
        `}
        onDragEnter={handleDrag}
        onDragLeave={handleDrag}
        onDragOver={handleDrag}
        onDrop={handleDrop}
      >
        <input
          type="file"
          accept=".pdf,.txt"
          onChange={handleFileInput}
          className="absolute inset-0 w-full h-full opacity-0 cursor-pointer z-10"
          disabled={loading}
        />
        
        <div className="space-y-4 relative z-0 pointer-events-none">
          <div className="flex justify-center">
            {loading ? (
              <div className="animate-spin">
                <Sparkles className="w-16 h-16 text-blue-500" />
              </div>
            ) : (
              <Upload className="w-16 h-16 text-gray-400" />
            )}
          </div>
          
          <div>
            <h3 className="text-xl font-semibold text-gray-700 mb-2">
              {loading ? 'Analyzing your PDF...' : 'Upload your PDF'}
            </h3>
            <p className="text-gray-500">
              {loading 
                ? `Using ${analysisType === 'advanced' ? 'advanced ML' : analysisType === 'traditional' ? 'traditional ML' : 'AI'} analysis...` 
                : 'Drag and drop your PDF or TXT file here, or click to browse'
              }
            </p>
          </div>
          
          {!loading && (
            <Button variant="outline" className="mt-4 pointer-events-none">
              <FileText className="w-4 h-4 mr-2" />
              Choose PDF or TXT File
            </Button>
          )}
        </div>
      </div>
    </div>
  );
};

const AnalysisHistory = ({ analyses, onSelect, onDelete }) => {
  return (
    <div className="space-y-4">
      <div className="flex items-center gap-2 mb-6">
        <History className="w-5 h-5 text-gray-600" />
        <h2 className="text-xl font-semibold text-gray-800">Analysis History</h2>
      </div>
      
      {analyses.length === 0 ? (
        <Card>
          <CardContent className="p-8 text-center">
            <BookOpen className="w-12 h-12 text-gray-400 mx-auto mb-4" />
            <p className="text-gray-500">No analyses yet. Upload a PDF to get started!</p>
          </CardContent>
        </Card>
      ) : (
        <div className="grid gap-4">
          {analyses.map((analysis) => (
            <Card key={analysis.id} className="hover:shadow-md transition-shadow cursor-pointer">
              <CardContent className="p-4">
                <div className="flex items-start justify-between">
                  <div className="flex-1" onClick={() => onSelect(analysis)}>
                    <h3 className="font-semibold text-gray-800 mb-1">{analysis.title}</h3>
                    <p className="text-sm text-gray-600 mb-2">{analysis.summary}</p>
                    <div className="flex items-center gap-4 text-xs text-gray-500">
                      <span>📄 {analysis.filename}</span>
                      <span>📊 {analysis.flowchart.nodes?.length || 0} nodes</span>
                      <span>📅 {new Date(analysis.created_at).toLocaleDateString()}</span>
                    </div>
                  </div>
                  <Button 
                    variant="ghost" 
                    size="sm"
                    onClick={(e) => {
                      e.stopPropagation();
                      onDelete(analysis.id);
                    }}
                    className="text-red-500 hover:text-red-700 hover:bg-red-50"
                  >
                    <Trash2 className="w-4 h-4" />
                  </Button>
                </div>
              </CardContent>
            </Card>
          ))}
        </div>
      )}
    </div>
  );
};

function App() {
  const [currentAnalysis, setCurrentAnalysis] = useState(null);
  const [analyses, setAnalyses] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [activeTab, setActiveTab] = useState("upload");

  useEffect(() => {
    fetchAnalyses();
  }, []);

  const fetchAnalyses = async () => {
    try {
      const response = await axios.get(`${API}/analyses`);
      setAnalyses(response.data);
    } catch (error) {
      console.error('Error fetching analyses:', error);
    }
  };

  const handleFileUpload = async (file, analysisType = 'llm') => {
    setLoading(true);
    setError(null);
    
    try {
      const formData = new FormData();
      formData.append('file', file);
      
      // Choose endpoint based on analysis type
      let endpoint;
      switch(analysisType) {
        case 'advanced':
          endpoint = `${API}/analyze-pdf-advanced`;
          break;
        case 'traditional':
          endpoint = `${API}/analyze-pdf-traditional`;
          break;
        default:
          endpoint = `${API}/analyze-pdf`;
      }
      
      const response = await axios.post(endpoint, formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      });
      
      setCurrentAnalysis(response.data);
      setActiveTab("result");
      await fetchAnalyses();
    } catch (error) {
      console.error('Error uploading file:', error);
      setError(error.response?.data?.detail || 'Error analyzing PDF. Please try again.');
    } finally {
      setLoading(false);
    }
  };

  const handleSelectAnalysis = (analysis) => {
    setCurrentAnalysis(analysis);
    setActiveTab("result");
  };

  const handleDeleteAnalysis = async (analysisId) => {
    try {
      await axios.delete(`${API}/analyses/${analysisId}`);
      await fetchAnalyses();
      if (currentAnalysis?.id === analysisId) {
        setCurrentAnalysis(null);
        setActiveTab("upload");
      }
    } catch (error) {
      console.error('Error deleting analysis:', error);
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-indigo-50 via-white to-cyan-50">
      <div className="container mx-auto px-4 py-8">
        {/* Header */}
        <div className="text-center mb-12">
          <div className="flex items-center justify-center gap-3 mb-4">
            <div className="p-3 bg-gradient-to-r from-blue-500 to-purple-600 rounded-full">
              <Brain className="w-8 h-8 text-white" />
            </div>
            <h1 className="text-4xl font-bold bg-gradient-to-r from-blue-600 to-purple-600 bg-clip-text text-transparent">
              QuickGrasp
            </h1>
          </div>
          <p className="text-xl text-gray-600 max-w-2xl mx-auto">
            Transform your PDFs into interactive study flowcharts using advanced machine learning. 
            Choose from sophisticated neural networks, traditional ML, or AI-powered analysis.
          </p>
        </div>

        {/* Error Alert */}
        {error && (
          <Alert className="mb-6 border-red-200 bg-red-50">
            <AlertDescription className="text-red-700">
              {error}
            </AlertDescription>
          </Alert>
        )}

        {/* Main Content */}
        <Tabs value={activeTab} onValueChange={setActiveTab} className="w-full">
          <TabsList className="grid w-full grid-cols-3 mb-8">
            <TabsTrigger value="upload" className="flex items-center gap-2">
              <Upload className="w-4 h-4" />
              Upload PDF
            </TabsTrigger>
            <TabsTrigger value="result" disabled={!currentAnalysis}>
              <Sparkles className="w-4 h-4" />
              Study Flowchart
            </TabsTrigger>
            <TabsTrigger value="history">
              <History className="w-4 h-4" />
              History
            </TabsTrigger>
          </TabsList>

          <TabsContent value="upload" className="space-y-8">
            <PDFUploader onUpload={handleFileUpload} loading={loading} />
          </TabsContent>

          <TabsContent value="result" className="space-y-8">
            {currentAnalysis && (
              <Card>
                <CardHeader>
                  <div className="flex items-start justify-between">
                    <div>
                      <CardTitle className="text-2xl text-gray-800 mb-2">
                        {currentAnalysis.title}
                      </CardTitle>
                      <p className="text-gray-600 mb-4">{currentAnalysis.summary}</p>
                      <div className="flex items-center gap-4 text-sm text-gray-500">
                        <span>📄 {currentAnalysis.filename}</span>
                        <span>📅 {new Date(currentAnalysis.created_at).toLocaleDateString()}</span>
                      </div>
                    </div>
                  </div>
                </CardHeader>
                <Separator />
                <CardContent className="p-6">
                  <FlowchartVisualization flowchart={currentAnalysis.flowchart} />
                </CardContent>
              </Card>
            )}
          </TabsContent>

          <TabsContent value="history">
            <AnalysisHistory 
              analyses={analyses}
              onSelect={handleSelectAnalysis}
              onDelete={handleDeleteAnalysis}
            />
          </TabsContent>
        </Tabs>
      </div>
    </div>
  );
}

export default App;