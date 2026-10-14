# Maritime MCP Server Configuration

# Ollama settings
OLLAMA_HOST = "http://localhost:11434"
MODEL_NAME = "qwen2.5:3b"  # Updated by pull_models.sh

# MCP Server settings
MCP_HOST = "0.0.0.0"
MCP_PORT = 8000

# Simulated sensor defaults (for testing without real hardware)
DEFAULT_LATITUDE = 37.8044  # San Francisco Bay
DEFAULT_LONGITUDE = -122.2712
DEFAULT_HEADING = 45.0  # degrees
DEFAULT_SPEED = 5.0  # knots
