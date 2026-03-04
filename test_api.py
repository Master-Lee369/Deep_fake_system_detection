import requests
import sys

def test_upload():
    url = "http://127.0.0.1:5000/api/analyze"
    file_path = "dummy_test_vid.mp4"
    
    print(f"Uploading {file_path} to {url}...")
    try:
        with open(file_path, 'rb') as f:
            files = {'file': (file_path, f, 'video/mp4')}
            response = requests.post(url, files=files)
            
        print(f"Status Code: {response.status_code}")
        print("Response JSON:")
        print(response.json())
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_upload()
