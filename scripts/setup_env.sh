#!/bin/bash
echo "Setting up environment for AI Memory Store..."

# Install C++ dependencies (macOS)
if [[ "$OSTYPE" == "darwin"* ]]; then
    brew install cmake pybind11
fi

# Install Python dependencies
pip install sentence-transformers fastapi uvicorn numpy pybind11

echo "Environment setup complete."
