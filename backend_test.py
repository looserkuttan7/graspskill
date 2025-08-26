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

def main():
    print("🚀 Starting QuickGrasp API Tests")
    print("=" * 50)
    
    # Setup
    tester = QuickGraspAPITester()
    
    # Run all tests
    tests = [
        ("Root Endpoint", tester.test_root_endpoint),
        ("Status Endpoints", tester.test_status_endpoints),
        ("PDF Analysis", tester.test_pdf_analysis),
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