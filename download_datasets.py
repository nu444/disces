#!/usr/bin/env python3
"""
Standalone script to download and extract DISCES datasets (finance and google).
"""
import zipfile
import shutil
import os
import sys
import datetime

try:
    import requests
except ImportError:
    print("Error: 'requests' package is required. Install with: pip install requests")
    sys.exit(1)

FINANCE_ZIP_LOCATION = "https://github.com/rebesatt/disces/raw/main/datasets/finance/finance.zip"
GOOGLE_ZIP_LOCATION = "https://github.com/rebesatt/disces/raw/main/datasets/google/google.zip"


def log_message(message):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
    print(f"{timestamp}: {message}")


def download_and_extract_dataset(name, location):
    """Download and extract a single dataset."""
    # Ensure datasets directory exists
    os.makedirs(f"datasets/{name}", exist_ok=True)

    # Change to dataset directory
    original_dir = os.getcwd()
    os.chdir(f"datasets/{name}")

    zipped_data = f"{name}.zip"

    try:
        log_message(f"Downloading '{zipped_data}' from {location}...")
        response = requests.get(location)
        if response.status_code != 200:
            log_message(f"Download failed. Status code: {response.status_code}")
            os.chdir(original_dir)
            return False

        # Save the zip file
        with open(zipped_data, 'wb') as file:
            file.write(response.content)
        log_message(f"Successfully downloaded {name} dataset to 'datasets/{name}/{zipped_data}'.")

        # Extract
        log_message(f"Extracting {zipped_data}...")
        with zipfile.ZipFile(zipped_data, 'r') as zip_ref:
            zip_ref.extractall(f".temp_{name}")

        # Copy extracted files to parent datasets directory
        shutil.copytree(f".temp_{name}/", f"../{name}", dirs_exist_ok=True)

        # Clean up
        os.remove(zipped_data)
        shutil.rmtree(f".temp_{name}")
        log_message(f"Successfully extracted {name} dataset and cleaned up temporary files.")

    except Exception as e:
        log_message(f"Error processing {name} dataset: {e}")
        os.chdir(original_dir)
        return False
    finally:
        os.chdir(original_dir)

    return True


def main():
    log_message("======================== Downloading DISCES Datasets ========================")

    # Download finance dataset
    finance_success = download_and_extract_dataset("finance", FINANCE_ZIP_LOCATION)

    # Download google dataset
    google_success = download_and_extract_dataset("google", GOOGLE_ZIP_LOCATION)

    if finance_success and google_success:
        log_message("All datasets downloaded and extracted successfully!")
        log_message("Datasets are available in:")
        log_message("  - datasets/finance/")
        log_message("  - datasets/google/")
    else:
        log_message("Some datasets failed to download. Check the output above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
