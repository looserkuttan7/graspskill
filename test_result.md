#====================================================================================================
# START - Testing Protocol - DO NOT EDIT OR REMOVE THIS SECTION
#====================================================================================================

# THIS SECTION CONTAINS CRITICAL TESTING INSTRUCTIONS FOR BOTH AGENTS
# BOTH MAIN_AGENT AND TESTING_AGENT MUST PRESERVE THIS ENTIRE BLOCK

# Communication Protocol:
# If the `testing_agent` is available, main agent should delegate all testing tasks to it.
#
# You have access to a file called `test_result.md`. This file contains the complete testing state
# and history, and is the primary means of communication between main and the testing agent.
#
# Main and testing agents must follow this exact format to maintain testing data. 
# The testing data must be entered in yaml format Below is the data structure:
# 
## user_problem_statement: {problem_statement}
## backend:
##   - task: "Task name"
##     implemented: true
##     working: true  # or false or "NA"
##     file: "file_path.py"
##     stuck_count: 0
##     priority: "high"  # or "medium" or "low"
##     needs_retesting: false
##     status_history:
##         -working: true  # or false or "NA"
##         -agent: "main"  # or "testing" or "user"
##         -comment: "Detailed comment about status"
##
## frontend:
##   - task: "Task name"
##     implemented: true
##     working: true  # or false or "NA"
##     file: "file_path.js"
##     stuck_count: 0
##     priority: "high"  # or "medium" or "low"
##     needs_retesting: false
##     status_history:
##         -working: true  # or false or "NA"
##         -agent: "main"  # or "testing" or "user"
##         -comment: "Detailed comment about status"
##
## metadata:
##   created_by: "main_agent"
##   version: "1.0"
##   test_sequence: 0
##   run_ui: false
##
## test_plan:
##   current_focus:
##     - "Task name 1"
##     - "Task name 2"
##   stuck_tasks:
##     - "Task name with persistent issues"
##   test_all: false
##   test_priority: "high_first"  # or "sequential" or "stuck_first"
##
## agent_communication:
##     -agent: "main"  # or "testing" or "user"
##     -message: "Communication message between agents"

# Protocol Guidelines for Main agent
#
# 1. Update Test Result File Before Testing:
#    - Main agent must always update the `test_result.md` file before calling the testing agent
#    - Add implementation details to the status_history
#    - Set `needs_retesting` to true for tasks that need testing
#    - Update the `test_plan` section to guide testing priorities
#    - Add a message to `agent_communication` explaining what you've done
#
# 2. Incorporate User Feedback:
#    - When a user provides feedback that something is or isn't working, add this information to the relevant task's status_history
#    - Update the working status based on user feedback
#    - If a user reports an issue with a task that was marked as working, increment the stuck_count
#    - Whenever user reports issue in the app, if we have testing agent and task_result.md file so find the appropriate task for that and append in status_history of that task to contain the user concern and problem as well 
#
# 3. Track Stuck Tasks:
#    - Monitor which tasks have high stuck_count values or where you are fixing same issue again and again, analyze that when you read task_result.md
#    - For persistent issues, use websearch tool to find solutions
#    - Pay special attention to tasks in the stuck_tasks list
#    - When you fix an issue with a stuck task, don't reset the stuck_count until the testing agent confirms it's working
#
# 4. Provide Context to Testing Agent:
#    - When calling the testing agent, provide clear instructions about:
#      - Which tasks need testing (reference the test_plan)
#      - Any authentication details or configuration needed
#      - Specific test scenarios to focus on
#      - Any known issues or edge cases to verify
#
# 5. Call the testing agent with specific instructions referring to test_result.md
#
# IMPORTANT: Main agent must ALWAYS update test_result.md BEFORE calling the testing agent, as it relies on this file to understand what to test next.

#====================================================================================================
# END - Testing Protocol - DO NOT EDIT OR REMOVE THIS SECTION
#====================================================================================================



#====================================================================================================
# Testing Data - Main Agent and testing sub agent both should log testing data below this section
#====================================================================================================

user_problem_statement: "without using any llm, cant we use python,machinelearning something like sophosticated codes that specifically design to understand the pdf and create flowcharts? use most advanced coding any level of advance or complex is okay"

backend:
  - task: "Advanced Traditional ML PDF Analysis"
    implemented: true
    working: true
    file: "advanced_ml_analyzer.py"
    stuck_count: 0
    priority: "high"
    needs_retesting: false
    status_history:
        - working: true
          agent: "main"
          comment: "Implemented sophisticated ML analyzer with sentence transformers, topic modeling, graph algorithms, semantic clustering, and advanced NLP techniques using spaCy, transformers, networkx, and scikit-learn"
        - working: true
          agent: "testing"
          comment: "✅ COMPREHENSIVE TESTING COMPLETED - Advanced ML system working perfectly! All 4 sophisticated methods confirmed: advanced_nlp, topic_modeling, graph_algorithms, semantic_embeddings. Creates 15 nodes with 7 meaningful connections. Includes comprehensive metadata showing ML techniques used. Fixed gensim compatibility issues and spaCy configuration. System demonstrates sentence transformers, topic modeling (LDA/NMF), graph algorithms (PageRank, spring layout), semantic clustering, advanced NLP with dependency parsing, statistical phrase extraction (TF-IDF), multi-method concept ranking, and sophisticated flowchart generation using graph theory."

  - task: "Backend API Endpoints"
    implemented: true
    working: true
    file: "server.py"
    stuck_count: 0
    priority: "medium"
    needs_retesting: false
    status_history:
        - working: true
          agent: "main"
          comment: "Added new /analyze-pdf-advanced endpoint alongside existing traditional and LLM endpoints"
        - working: true
          agent: "testing"
          comment: "✅ BACKEND API TESTING COMPLETED - Both /api/analyze-pdf-traditional and /api/analyze-pdf-advanced endpoints working perfectly. Traditional ML creates 14 nodes/13 connections, Advanced ML creates 15 nodes/7 connections with sophisticated metadata. Fixed Flowchart model to include metadata field. All CRUD operations working. Status endpoints functional. Database persistence confirmed."

frontend:
  - task: "PDF Upload and Flowchart Visualization"
    implemented: true
    working: true
    file: "App.js"
    stuck_count: 0
    priority: "medium"
    needs_retesting: true
    status_history:
        - working: true
          agent: "main"
          comment: "Enhanced React frontend with analysis method selection (Advanced ML, Traditional ML, AI-Powered) and improved UI for showcasing sophisticated ML capabilities"

metadata:
  created_by: "main_agent"
  version: "1.0"
  test_sequence: 0
  run_ui: false

test_plan:
  current_focus:
    - "Advanced Traditional ML PDF Analysis - COMPLETED ✅"
  stuck_tasks: []
  test_all: false
  test_priority: "high_first"

agent_communication:
    - agent: "main"
      message: "Successfully implemented extremely advanced ML system with: 1) Sentence transformers for semantic embeddings 2) Advanced topic modeling (LDA, NMF) 3) Graph algorithms (PageRank, spring layout) 4) Semantic clustering with UMAP/HDBSCAN 5) Advanced NLP with dependency parsing 6) Statistical phrase extraction 7) Multi-method concept ranking 8) Sophisticated flowchart generation using graph theory. Ready for testing."
    - agent: "testing"
      message: "🎉 ADVANCED ML SYSTEM TESTING COMPLETED SUCCESSFULLY! ✅ All sophisticated ML techniques working perfectly: sentence transformers, topic modeling, graph algorithms, semantic embeddings. ✅ Both traditional (14 nodes/13 connections) and advanced (15 nodes/7 connections) endpoints functional. ✅ Comprehensive metadata included showing all ML methods used. ✅ Fixed dependency issues (gensim/scipy compatibility, spaCy configuration). ✅ Database persistence working. ✅ API responses properly structured. The advanced ML system demonstrates the most sophisticated traditional ML techniques available without LLMs: semantic embeddings, topic modeling (LDA/NMF), graph theory, advanced NLP, statistical analysis, and intelligent flowchart generation. READY FOR PRODUCTION! 🚀"