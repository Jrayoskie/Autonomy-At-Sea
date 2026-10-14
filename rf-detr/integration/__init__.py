"""
================================================================================
RF-DETR MCP INTEGRATION MODULE
================================================================================

This module provides MCP (Model Context Protocol) integration for RF-DETR
detection, designed to work alongside the existing Maritime MCP Server.

MCP OVERVIEW:
------------
The Model Context Protocol allows LLMs to call tools/functions. This module
provides detection tools that can be exposed through FastMCP.

INTEGRATION OPTIONS:
-------------------
1. STANDALONE: Run RF-DETR as its own MCP server
2. INTEGRATED: Add RF-DETR tools to existing Maritime MCP Server

The recommended approach is INTEGRATED - adding these tools to the existing
jetson-mcp-maritime server.

USAGE (INTEGRATED):
------------------
In your existing mcp_server.py, add:

    from integration.mcp_tools import (
        detect_with_rfdetr,
        detect_vessels_rfdetr,
        get_rfdetr_status,
    )
    
    # Register tools with FastMCP
    mcp.tool()(detect_with_rfdetr)
    mcp.tool()(detect_vessels_rfdetr)
    mcp.tool()(get_rfdetr_status)

USAGE (STANDALONE):
------------------
    python -m integration.mcp_tools
    # Starts RF-DETR MCP server on port 8001

================================================================================
"""

from .mcp_tools import (
    RFDETRMCPServer,
    detect_with_rfdetr,
    detect_vessels_rfdetr,
    get_rfdetr_status,
    compare_yolo_rfdetr,
    preload_rfdetr_model,
)

__all__ = [
    'RFDETRMCPServer',
    'detect_with_rfdetr',
    'detect_vessels_rfdetr', 
    'get_rfdetr_status',
    'compare_yolo_rfdetr',
    'preload_rfdetr_model',
]
