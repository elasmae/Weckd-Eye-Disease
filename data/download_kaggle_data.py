import os
import subprocess

def download_kaggle_dataset():
    """
    Downloads the Diabetic Retinopathy dataset from Kaggle and unzips it into data/raw/.
    You must have Kaggle API configured (~/.kaggle/kaggle.json).
    """
    os.makedirs("data/raw", exist_ok=True)
    print("📥 Downloading dataset from Kaggle...")
    cmd = (
        "kaggle datasets download -d tanlikesmath/diabetic-retinopathy-resized "
        "-p data/raw --unzip"
    )
    try:
        subprocess.run(cmd, shell=True, check=True)
        print("Dataset downloaded and extracted successfully!")
    except subprocess.CalledProcessError:
        print(" Error downloading dataset.")

if __name__ == "__main__":
    download_kaggle_dataset()
