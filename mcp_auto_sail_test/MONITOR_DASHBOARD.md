# Maritime MCP Monitor Dashboard

## What This Is

A **passive monitoring dashboard** that displays what the autonomous navigation agent is doing in real-time. This is a **DISPLAY ONLY** interface - it shows you what's happening but doesn't control anything.

## Quick Start

### 1. Start the Monitor Dashboard

```bash
cd ~/projects/jetson-mcp-maritime
./start_monitor.sh
```

### 2. Open in Browser

http://localhost:5000

### 3. Run the Autonomous Agent

In another terminal:

```bash
cd ~/projects/jetson-mcp-maritime/src
python3 demo_client.py --demo
```

## What You'll See

The dashboard automatically updates when the agent:

### 📸 Captures Images
- Shows when new images are captured
- Updates capture counter
- Displays filename in activity log

### 🌊 Runs Segmentation
- Displays segmentation overlay image
- Shows navigability status (CLEAR/CAUTION/DANGER)
- Shows min/avg distances
- Indicates if YOLO will be triggered
- Shows urgency level

### 🎯 Runs YOLO Detection
- Displays annotated image with vessel detections
- Updates YOLO run counter
- Logs detection in activity feed

### 🚢 Updates Vessel State
- Current latitude/longitude
- Heading in degrees
- Speed in knots
- Auto-refreshes every 10 seconds

## Dashboard Layout

```
┌──────────────────────────────────────────────────────────┐
│  ⚓ Maritime MCP Monitor              🟢 MONITORING      │
├─────────────┬────────────────────┬─────────────────────┤
│ System      │  Water              │  Vessel            │
│ Status      │  Segmentation       │  Detection         │
│             │                     │                    │
│ Vessel Info │  [Segmentation      │  [YOLO Detection   │
│ • Lat/Lon   │   Image with        │   Image with       │
│ • Heading   │   colored overlay]  │   bounding boxes]  │
│ • Speed     │                     │                    │
│             │  Navigability Data  │  Detection Info    │
│ Metrics     │  • Status           │                    │
│ • Captures  │  • Distances        │                    │
│ • YOLO Runs │  • YOLO trigger     │                    │
│             │  • Urgency          │                    │
│ Activity    │                     │                    │
│ Log         │                     │                    │
│ (Recent     │                     │                    │
│  actions)   │                     │                    │
└─────────────┴────────────────────┴─────────────────────┘
```

## How It Works

The dashboard monitors:

1. **Output Directory** (`/output`) - Watches for new images
   - `seg_overlay_*.jpg` - Segmentation visualizations
   - `yolo_*.jpg` - YOLO detection annotations
   - `seg_*.json` - Segmentation data

2. **Capture Log** (`capture_log.json`) - Tracks image captures

3. **Vessel State** - Polls MCP server for current position/heading/speed

Updates appear **automatically** as the agent works - no interaction needed!

## What Makes This Different

### ❌ NOT This:
- Interactive controls
- Command input
- Mission triggers
- Human intervention

### ✅ YES This:
- **Passive observation** of autonomous behavior
- **Real-time display** of agent's decisions
- **Visual feedback** from perception systems
- **Activity logging** of all actions
- **Status monitoring** of vessel state

## Features

### Real-Time Updates
- New images appear as soon as they're generated
- Activity log shows each action as it happens
- Counters increment automatically
- No refresh needed - uses WebSockets

### Clean Display
- Large, clear images
- Color-coded status information
- Timestamped activity
- Easy-to-read metrics

### Autonomous Monitoring
- Shows **what** the agent is doing
- Shows **when** actions happen
- Shows **results** of perception
- Shows **decisions** being made

## Perfect For

✅ **Demonstrations** - Show people how the system works  
✅ **Debugging** - Visual confirmation of pipeline stages  
✅ **Monitoring** - Watch autonomous operation  
✅ **Documentation** - Record what's happening  
✅ **Verification** - Confirm segmentation/YOLO results  

## Example Scenario

1. You run `python3 demo_client.py --demo`
2. Demo starts executing autonomously
3. **Dashboard shows:**
   - "New Image Captured" appears in activity log
   - Segmentation overlay image loads in middle panel
   - "CLEAR - Open water ahead" status appears
   - "YOLO Trigger: YES" shows in data
   - YOLO detection image loads in right panel
   - "Vessel Detection Complete" appears in activity log
4. You see the complete autonomous pipeline in action!

## Technical Details

- **Backend:** Flask + SocketIO + background monitoring thread
- **Frontend:** HTML + JavaScript + WebSocket
- **Update Rate:** Checks for new files every 2 seconds
- **Image Transfer:** Base64-encoded JPEG via WebSocket
- **No Polling:** Push-based updates for instant display

## Troubleshooting

### No Activity Showing

Make sure you're running the autonomous agent:
```bash
python3 demo_client.py --demo
```

### Images Not Loading

Check that output directory exists and has images:
```bash
ls -lah ~/projects/jetson-mcp-maritime/output/
```

### Dashboard Won't Load

1. Check if server is running: `ps aux | grep web_monitor`
2. Check if port 5000 is available: `netstat -an | grep 5000`
3. Try restarting: `./start_monitor.sh`

## Usage Tips

- **Refresh browser** to see most recent images on first load
- **Activity log** scrolls automatically (newest at top)
- **Images scale** to fit the panel size
- **Works on mobile** if you access via network IP

---

**This is exactly what you wanted:** A dashboard that shows you what the autonomous system is doing, without any human intervention required!
