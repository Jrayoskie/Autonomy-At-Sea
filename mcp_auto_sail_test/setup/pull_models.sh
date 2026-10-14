#!/bin/bash
# =============================================================================
# Model Download Script for Jetson Orin Nano
# =============================================================================
# Downloads function-calling capable models optimized for 8GB RAM
# =============================================================================

set -e

echo "=============================================="
echo "  Model Download for MCP Function Calling"
echo "=============================================="

# Check if Ollama is running
if ! curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
    echo "Error: Ollama is not running!"
    echo "Start it with: sudo systemctl start ollama"
    exit 1
fi

echo ""
echo "Available models for function calling on 8GB Jetson:"
echo ""
echo "  1. functiongemma     - Google's function-calling specialist (~200MB) ⭐ RECOMMENDED"
echo "  2. qwen2.5:3b        - Good balance of size/capability (~2GB)"
echo "  3. qwen2.5:7b-q4     - More capable, 4-bit quantized (~4GB)"
echo "  4. llama3.2:3b       - Meta's latest small model (~2GB)"
echo "  5. gemma2:2b         - Google's efficient model (~1.5GB)"
echo ""
echo "Note: FunctionGemma is specifically designed for tool/function calling."
echo "      It's tiny (270M params) = lowest power consumption!"
echo ""

read -p "Select model (1-5) or press Enter for recommended [1]: " choice
choice=${choice:-1}

case $choice in
    1)
        MODEL="functiongemma"
        ;;
    2)
        MODEL="qwen2.5:3b"
        ;;
    3)
        MODEL="qwen2.5:7b-instruct-q4_K_M"
        ;;
    4)
        MODEL="llama3.2:3b"
        ;;
    5)
        MODEL="gemma2:2b"
        ;;
    *)
        echo "Invalid choice, using default"
        MODEL="functiongemma"
        ;;
esac

echo ""
echo "Downloading $MODEL..."
echo "This may take several minutes depending on your connection."
echo ""

ollama pull $MODEL

echo ""
echo "=============================================="
echo "  Model Downloaded Successfully!"
echo "=============================================="
echo ""
echo "Model: $MODEL"
echo ""
echo "Test it with:"
echo "  ollama run $MODEL"
echo ""
echo "To use with MCP server, update MODEL_NAME in src/config.py"
echo ""

# Save the model name for other scripts
echo "$MODEL" > /home/jetson/projects/jetson-mcp-maritime/.current_model
echo "Model name saved to .current_model"
