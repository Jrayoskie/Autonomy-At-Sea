#!/bin/bash
# =============================================================================
# Ollama Installation Script for Jetson Orin Nano
# =============================================================================
# This script installs Ollama on the Jetson Orin Nano (ARM64/aarch64)
# Tested on: JetPack 5.x and 6.x
# =============================================================================

set -e

echo "=============================================="
echo "  Ollama Installation for Jetson Orin Nano"
echo "=============================================="

# Check if running on ARM64
ARCH=$(uname -m)
if [ "$ARCH" != "aarch64" ]; then
    echo "Warning: This script is optimized for ARM64 (aarch64)."
    echo "Detected architecture: $ARCH"
    read -p "Continue anyway? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Check for CUDA availability (Jetson-specific)
echo ""
echo "[1/5] Checking CUDA availability..."
if command -v nvcc &> /dev/null; then
    CUDA_VERSION=$(nvcc --version | grep "release" | sed 's/.*release //' | sed 's/,.*//')
    echo "  ✓ CUDA detected: $CUDA_VERSION"
else
    echo "  ⚠ CUDA not found in PATH. Ollama will still work but may not use GPU optimally."
    echo "  Make sure JetPack is properly installed."
fi

# Check available memory
echo ""
echo "[2/5] Checking system resources..."
TOTAL_MEM=$(free -g | awk '/^Mem:/{print $2}')
echo "  Total RAM: ${TOTAL_MEM}GB"
if [ "$TOTAL_MEM" -lt 7 ]; then
    echo "  ⚠ Warning: Less than 8GB RAM detected. Consider using smaller quantized models."
fi

# Install Ollama using official installer
echo ""
echo "[3/5] Installing Ollama..."
curl -fsSL https://ollama.com/install.sh | sh

# Verify installation
echo ""
echo "[4/5] Verifying installation..."
if command -v ollama &> /dev/null; then
    OLLAMA_VERSION=$(ollama --version 2>/dev/null || echo "unknown")
    echo "  ✓ Ollama installed successfully: $OLLAMA_VERSION"
else
    echo "  ✗ Ollama installation failed!"
    exit 1
fi

# Create systemd service override for Jetson optimizations
echo ""
echo "[5/5] Configuring Ollama for Jetson..."

# Create environment file for Ollama
sudo mkdir -p /etc/ollama
sudo tee /etc/ollama/ollama.env > /dev/null << 'EOF'
# Ollama Environment Configuration for Jetson Orin Nano
# Limit parallel requests to conserve memory
OLLAMA_NUM_PARALLEL=1
# Keep models loaded for 5 minutes (saves reload time)
OLLAMA_KEEP_ALIVE=5m
# Bind to all interfaces (for MCP server access)
OLLAMA_HOST=0.0.0.0:11434
EOF

# Create systemd override
sudo mkdir -p /etc/systemd/system/ollama.service.d/
sudo tee /etc/systemd/system/ollama.service.d/override.conf > /dev/null << 'EOF'
[Service]
EnvironmentFile=/etc/ollama/ollama.env
EOF

# Reload and restart Ollama
sudo systemctl daemon-reload
sudo systemctl enable ollama
sudo systemctl restart ollama

echo ""
echo "=============================================="
echo "  Installation Complete!"
echo "=============================================="
echo ""
echo "Ollama is now running as a service."
echo ""
echo "Quick commands:"
echo "  ollama list          - List downloaded models"
echo "  ollama pull <model>  - Download a model"
echo "  ollama run <model>   - Interactive chat"
echo "  ollama serve         - Start server (already running as service)"
echo ""
echo "Next step: Run ./pull_models.sh to download the model"
echo ""
