#!/bin/bash
# Get the directory where the script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

# Activate virtual environment
if [ -d "$SCRIPT_DIR/.venv" ]; then
    source "$SCRIPT_DIR/.venv/bin/activate"
else
    echo "Virtual environment not found at $SCRIPT_DIR/.venv"
    echo "Please run install.sh inside the ml folder first"
    exit 1
fi

# Run the main app
cd "$SCRIPT_DIR"
python main.py
