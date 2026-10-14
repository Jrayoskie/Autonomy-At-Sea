#!/bin/bash
# Start the Maritime MCP Web Dashboard

echo "======================================================================"
echo "  MARITIME MCP WEB DASHBOARD - STARTUP"
echo "======================================================================"
echo ""

# Check if Flask is installed
if ! python3 -c "import flask" 2>/dev/null; then
    echo "📦 Installing web dashboard dependencies..."
    pip3 install -r /home/jetson/projects/jetson-mcp-maritime/requirements-web.txt
else
    echo "✓ Flask dependencies already installed"
fi

echo ""
echo "🚀 Starting Maritime MCP Web Dashboard..."
echo ""
echo "📊 Dashboard will be available at:"
echo "   http://localhost:5000"
echo "   http://$(hostname -I | awk '{print $1}'):5000"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

cd /home/jetson/projects/jetson-mcp-maritime/src
python3 web_dashboard.py
