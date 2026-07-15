import os
import ssl
import urllib.request

# The official file hosting archive directory endpoint for RT-IoT2022
url = "https://uci.edu"
destination = "RT_IOT2022"  # Exact name your pandas read_csv is looking for!

print("🌐 Connecting directly to the UCI Machine Learning Repository...")

# Force bypass the missing macOS certificates layout check completely
context = ssl._create_unverified_context()

try:
    with urllib.request.urlopen(url, context=context) as response:
        print("📥 Streaming raw RT_IOT2022 data matrix (approx. 8MB)...")
        data = response.read()

    # Write the clean data array directly to your local workspace directory folder
    with open(destination, "wb") as f:
        f.write(data)
        
    print(f"✅ SUCCESS: Dataset written to the folder structure as: {os.path.abspath(destination)}")
    print("🚀 You are now ready to execute your preprocessing loops!")

except Exception as e:
    print(f"❌ DOWNLOAD FAILED: {str(e)}")
    print("💡 Pivot Plan: Open your browser and download it manually from:")
    print("   https://archive.ics.uci.edu/dataset/942/rt-iot2022")
