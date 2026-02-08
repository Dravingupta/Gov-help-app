#!/bin/bash
# Get the directory where the script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

# Create virtual environment inside ml folder
if [ ! -d "$SCRIPT_DIR/.venv" ]; then
    echo "Creating virtual environment in ml/.venv..."
    python3 -m venv "$SCRIPT_DIR/.venv"
fi

# Activate functionality
source "$SCRIPT_DIR/.venv/bin/activate"

# Upgrade pip to avoid issues
pip install --upgrade pip

# Install requirements
echo "Installing dependencies..."
if [ -f "$SCRIPT_DIR/requirements.txt" ]; then
    pip install -r "$SCRIPT_DIR/requirements.txt"
else
    echo "Could not find requirements.txt"
    exit 1
fi

echo "Setup complete!"
