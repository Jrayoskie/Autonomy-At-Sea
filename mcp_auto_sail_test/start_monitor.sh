#!/bin/bash
# Start the Maritime MCP Monitoring Dashboard (Display Only)

echo "======================================================================"
echo "  MARITIME MCP MONITORING DASHBOARD"
echo "======================================================================"
echo ""
echo "📊 This is a PASSIVE MONITORING dashboard"
echo "   It displays what the autonomous agent is doing"
echo ""
echo "🚀 To see activity, run in another terminal:"
echo "   cd ~/projects/jetson-mcp-maritime/src"
echo "   python3 demo_client.py --demo"
echo ""
echo "======================================================================"
echo ""

cd /home/jetson/projects/jetson-mcp-maritime/src
python3 web_monitor.py
