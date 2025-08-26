import requests
import sys
import json
import tempfile
import os
from datetime import datetime

class QuickGraspAPITester:
    def __init__(self, base_url="https://doc2flowchart.preview.emergentagent.com"):
        self.base_url = base_url
        self.api_url = f"{base_url}/api"
        self.tests_run = 0
        self.tests_passed = 0
        self.created_analysis_id = None

    def run_test(self, name, method, endpoint, expected_status, data=None, files=None):
        """Run a single API test"""
        url = f"{self.api_url}/{endpoint}"
        headers = {}
        if data and not files:
            headers['Content-Type'] = 'application/json'

        self.tests_run += 1
        print(f"\n🔍 Testing {name}...")
        print(f"   URL: {url}")
        
        try:
            if method == 'GET':
                response = requests.get(url, headers=headers)
            elif method == 'POST':
                if files:
                    response = requests.post(url, files=files)
                else:
                    response = requests.post(url, json=data, headers=headers)
            elif method == 'DELETE':
                response = requests.delete(url, headers=headers)

            success = response.status_code == expected_status
            if success:
                self.tests_passed += 1
                print(f"✅ Passed - Status: {response.status_code}")
                try:
                    response_data = response.json()
                    print(f"   Response: {json.dumps(response_data, indent=2)[:200]}...")
                    return True, response_data
                except:
                    return True, {}
            else:
                print(f"❌ Failed - Expected {expected_status}, got {response.status_code}")
                try:
                    error_data = response.json()
                    print(f"   Error: {error_data}")
                except:
                    print(f"   Error: {response.text}")
                return False, {}

        except Exception as e:
            print(f"❌ Failed - Error: {str(e)}")
            return False, {}

    def test_root_endpoint(self):
        """Test the root API endpoint"""
        success, response = self.run_test(
            "Root API Endpoint",
            "GET",
            "",
            200
        )
        return success

    def test_status_endpoints(self):
        """Test status check endpoints"""
        # Test creating a status check
        success, response = self.run_test(
            "Create Status Check",
            "POST",
            "status",
            200,
            data={"client_name": "test_client"}
        )
        
        if not success:
            return False
            
        # Test getting status checks
        success, response = self.run_test(
            "Get Status Checks",
            "GET",
            "status",
            200
        )
        return success

    def create_test_pdf(self):
        """Create a simple test PDF file"""
        try:
            # Create a simple text file that we'll treat as PDF for testing
            test_content = """
            Test Document for QuickGrasp
            
            This is a test document to verify PDF analysis functionality.
            
            Chapter 1: Introduction
            This chapter introduces the main concepts.
            
            Chapter 2: Process
            This chapter explains the step-by-step process.
            
            Chapter 3: Conclusion
            This chapter summarizes the key findings.
            """
            
            # Create temporary file
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.pdf', mode='w')
            temp_file.write(test_content)
            temp_file.close()
            
            return temp_file.name
        except Exception as e:
            print(f"Error creating test PDF: {e}")
            return None

    def test_pdf_analysis(self):
        """Test PDF analysis endpoint"""
        # Create test PDF
        pdf_path = self.create_test_pdf()
        if not pdf_path:
            print("❌ Failed to create test PDF")
            return False
            
        try:
            with open(pdf_path, 'rb') as f:
                files = {'file': ('test.pdf', f, 'application/pdf')}
                success, response = self.run_test(
                    "Analyze PDF",
                    "POST",
                    "analyze-pdf",
                    200,
                    files=files
                )
                
                if success and 'id' in response:
                    self.created_analysis_id = response['id']
                    print(f"   Created analysis with ID: {self.created_analysis_id}")
                    
                return success
        finally:
            # Clean up temp file
            try:
                os.unlink(pdf_path)
            except:
                pass

    def test_get_analyses(self):
        """Test getting all analyses"""
        success, response = self.run_test(
            "Get All Analyses",
            "GET",
            "analyses",
            200
        )
        
        if success and isinstance(response, list):
            print(f"   Found {len(response)} analyses")
            
        return success

    def test_get_specific_analysis(self):
        """Test getting a specific analysis"""
        if not self.created_analysis_id:
            print("⚠️  Skipping specific analysis test - no analysis ID available")
            return True
            
        success, response = self.run_test(
            "Get Specific Analysis",
            "GET",
            f"analyses/{self.created_analysis_id}",
            200
        )
        return success

    def test_delete_analysis(self):
        """Test deleting an analysis"""
        if not self.created_analysis_id:
            print("⚠️  Skipping delete test - no analysis ID available")
            return True
            
        success, response = self.run_test(
            "Delete Analysis",
            "DELETE",
            f"analyses/{self.created_analysis_id}",
            200
        )
        return success

    def test_invalid_file_upload(self):
        """Test uploading invalid file type"""
        try:
            # Create a text file instead of PDF
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.txt', mode='w')
            temp_file.write("This is not a PDF file")
            temp_file.close()
            
            with open(temp_file.name, 'rb') as f:
                files = {'file': ('test.txt', f, 'text/plain')}
                success, response = self.run_test(
                    "Invalid File Upload (should fail)",
                    "POST",
                    "analyze-pdf",
                    400,  # Expecting 400 error
                    files=files
                )
                
            # Clean up
            os.unlink(temp_file.name)
            return success
            
        except Exception as e:
            print(f"Error in invalid file test: {e}")
            return False

    def test_traditional_ml_analysis(self):
        """Test traditional ML PDF analysis endpoint"""
        # Use the provided test document
        test_doc_path = "/app/test_document.txt"
        
        if not os.path.exists(test_doc_path):
            print("❌ Test document not found at /app/test_document.txt")
            return False
            
        try:
            with open(test_doc_path, 'rb') as f:
                files = {'file': ('test_document.txt', f, 'text/plain')}
                success, response = self.run_test(
                    "Traditional ML Analysis",
                    "POST",
                    "analyze-pdf-traditional",
                    200,
                    files=files
                )
                
                if success:
                    # Verify response structure
                    required_fields = ['id', 'filename', 'title', 'summary', 'flowchart']
                    for field in required_fields:
                        if field not in response:
                            print(f"❌ Missing required field: {field}")
                            return False
                    
                    # Verify flowchart structure
                    flowchart = response.get('flowchart', {})
                    if 'nodes' not in flowchart or 'connections' not in flowchart:
                        print("❌ Invalid flowchart structure")
                        return False
                    
                    print(f"✅ Traditional ML analysis created {len(flowchart.get('nodes', []))} nodes")
                    print(f"✅ Traditional ML analysis created {len(flowchart.get('connections', []))} connections")
                    
                return success
                
        except Exception as e:
            print(f"❌ Error in traditional ML test: {e}")
            return False

    def test_advanced_ml_analysis(self):
        """Test advanced ML PDF analysis endpoint with sophisticated features"""
        # Use the provided test document
        test_doc_path = "/app/test_document.txt"
        
        if not os.path.exists(test_doc_path):
            print("❌ Test document not found at /app/test_document.txt")
            return False
            
        try:
            with open(test_doc_path, 'rb') as f:
                files = {'file': ('test_document.txt', f, 'text/plain')}
                success, response = self.run_test(
                    "Advanced ML Analysis",
                    "POST",
                    "analyze-pdf-advanced",
                    200,
                    files=files
                )
                
                if success:
                    # Verify response structure
                    required_fields = ['id', 'filename', 'title', 'summary', 'flowchart']
                    for field in required_fields:
                        if field not in response:
                            print(f"❌ Missing required field: {field}")
                            return False
                    
                    # Verify flowchart structure
                    flowchart = response.get('flowchart', {})
                    if 'nodes' not in flowchart or 'connections' not in flowchart:
                        print("❌ Invalid flowchart structure")
                        return False
                    
                    # Verify advanced ML features in metadata
                    flowchart_metadata = flowchart.get('metadata', {})
                    expected_methods = ['advanced_nlp', 'topic_modeling', 'graph_algorithms', 'semantic_embeddings']
                    analysis_methods = flowchart_metadata.get('analysis_methods', [])
                    
                    print(f"✅ Advanced ML analysis created {len(flowchart.get('nodes', []))} nodes")
                    print(f"✅ Advanced ML analysis created {len(flowchart.get('connections', []))} connections")
                    print(f"✅ Analysis methods used: {analysis_methods}")
                    
                    # Check if advanced methods are present
                    methods_found = 0
                    for method in expected_methods:
                        if method in analysis_methods:
                            methods_found += 1
                            print(f"✅ Advanced method confirmed: {method}")
                    
                    if methods_found < 3:
                        print(f"⚠️  Only {methods_found}/{len(expected_methods)} advanced methods detected")
                    else:
                        print(f"✅ All {methods_found}/{len(expected_methods)} advanced methods confirmed!")
                    
                    # Verify title contains "Advanced ML"
                    if "Advanced ML" not in flowchart.get('title', ''):
                        print("⚠️  Flowchart title doesn't indicate advanced ML analysis")
                    
                    # Check for sophisticated node types
                    nodes = flowchart.get('nodes', [])
                    node_types = set(node.get('type', '') for node in nodes)
                    print(f"✅ Node types found: {list(node_types)}")
                    
                    # Verify connections have relationships
                    connections = flowchart.get('connections', [])
                    connections_with_labels = [c for c in connections if c.get('label')]
                    print(f"✅ Connections with relationship labels: {len(connections_with_labels)}/{len(connections)}")
                    
                    return True
                
                return success
                
        except Exception as e:
            print(f"❌ Error in advanced ML test: {e}")
            return False

    def test_ml_comparison(self):
        """Compare traditional vs advanced ML analysis results"""
        test_doc_path = "/app/test_document.txt"
        
        if not os.path.exists(test_doc_path):
            print("❌ Test document not found for comparison")
            return False
        
        try:
            traditional_result = None
            advanced_result = None
            
            # Test traditional ML
            with open(test_doc_path, 'rb') as f:
                files = {'file': ('test_document.txt', f, 'text/plain')}
                success, traditional_result = self.run_test(
                    "Traditional ML for Comparison",
                    "POST",
                    "analyze-pdf-traditional",
                    200,
                    files=files
                )
                
                if not success:
                    print("❌ Traditional ML analysis failed for comparison")
                    return False
            
            # Test advanced ML
            with open(test_doc_path, 'rb') as f:
                files = {'file': ('test_document.txt', f, 'text/plain')}
                success, advanced_result = self.run_test(
                    "Advanced ML for Comparison",
                    "POST",
                    "analyze-pdf-advanced",
                    200,
                    files=files
                )
                
                if not success:
                    print("❌ Advanced ML analysis failed for comparison")
                    return False
            
            # Compare results
            print("\n🔍 COMPARISON ANALYSIS:")
            print("=" * 50)
            
            # Compare node counts
            trad_nodes = len(traditional_result.get('flowchart', {}).get('nodes', []))
            adv_nodes = len(advanced_result.get('flowchart', {}).get('nodes', []))
            print(f"Nodes - Traditional: {trad_nodes}, Advanced: {adv_nodes}")
            
            # Compare connection counts
            trad_conns = len(traditional_result.get('flowchart', {}).get('connections', []))
            adv_conns = len(advanced_result.get('flowchart', {}).get('connections', []))
            print(f"Connections - Traditional: {trad_conns}, Advanced: {adv_conns}")
            
            # Compare titles
            trad_title = traditional_result.get('flowchart', {}).get('title', '')
            adv_title = advanced_result.get('flowchart', {}).get('title', '')
            print(f"Traditional title: {trad_title}")
            print(f"Advanced title: {adv_title}")
            
            # Check for advanced metadata
            adv_flowchart_metadata = advanced_result.get('flowchart', {}).get('metadata', {})
            if adv_flowchart_metadata:
                print(f"Advanced flowchart metadata keys: {list(adv_flowchart_metadata.keys())}")
                analysis_methods = adv_flowchart_metadata.get('analysis_methods', [])
                if analysis_methods:
                    print(f"Advanced analysis methods: {analysis_methods}")
            
            # Check for overall analysis metadata
            adv_analysis_metadata = advanced_result.get('metadata', {})
            if adv_analysis_metadata:
                print(f"Advanced analysis metadata keys: {list(adv_analysis_metadata.keys())}")
            
            return True
            
        except Exception as e:
            print(f"❌ Error in ML comparison: {e}")
            return False

def main():
    print("🚀 Starting QuickGrasp Advanced ML API Tests")
    print("=" * 50)
    
    # Setup
    tester = QuickGraspAPITester()
    
    # Run all tests
    tests = [
        ("Root Endpoint", tester.test_root_endpoint),
        ("Status Endpoints", tester.test_status_endpoints),
        ("Traditional ML Analysis", tester.test_traditional_ml_analysis),
        ("Advanced ML Analysis", tester.test_advanced_ml_analysis),
        ("ML Methods Comparison", tester.test_ml_comparison),
        ("PDF Analysis (Legacy)", tester.test_pdf_analysis),
        ("Get All Analyses", tester.test_get_analyses),
        ("Get Specific Analysis", tester.test_get_specific_analysis),
        ("Delete Analysis", tester.test_delete_analysis),
        ("Invalid File Upload", tester.test_invalid_file_upload),
    ]
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            test_func()
        except Exception as e:
            print(f"❌ Test {test_name} failed with exception: {e}")
    
    # Print final results
    print(f"\n{'='*50}")
    print(f"📊 Final Results: {tester.tests_passed}/{tester.tests_run} tests passed")
    
    if tester.tests_passed == tester.tests_run:
        print("🎉 All tests passed!")
        return 0
    else:
        print("⚠️  Some tests failed. Check the output above for details.")
        return 1

if __name__ == "__main__":
    sys.exit(main())