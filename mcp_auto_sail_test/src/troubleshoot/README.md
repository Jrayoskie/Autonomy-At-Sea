# Three-Model Detection Comparison

`compare_detections.py` helps us review **the same frame** from a test video across three existing perception results:

- **MCP YOLO** — red bounding boxes
- **LLM-Maritime YOLO + ByteTrack** — green bounding boxes (with tracking IDs when available)
- **RF-DETR Nano** — blue bounding boxes

It creates a four-panel comparison (original + three models), a combined bounding-box overlay, and a CSV of possible cross-model matches.

**Important:** This script **does not run the models again**. It reads detections already saved in `pipeline_snapshots.json` and draws their bounding boxes on the matching original video frame.

## Run a frame, one second at a time

Open Terminal in:

```text
Autonomy-At-Sea/mcp_auto_sail_test/src/troubleshoot/
```

Run **0 seconds**:

```bash
../../../LLM-Maritime-Autonomy/.venv/bin/python compare_detections.py 0 --open
```

Change the number to view another second:

```bash
../../../LLM-Maritime-Autonomy/.venv/bin/python compare_detections.py 1 --open
../../../LLM-Maritime-Autonomy/.venv/bin/python compare_detections.py 2 --open
../../../LLM-Maritime-Autonomy/.venv/bin/python compare_detections.py 3 --open
```

Continue through **10 seconds** for our current AdobeStock test video. `--open` opens the four-panel comparison on macOS. The script selects the **nearest saved snapshot** to the requested time, so the timestamp printed in the terminal is the time actually analyzed.

## Where the results go

By default, output is saved in:

```text
mcp_auto_sail_test/src/troubleshoot/results/
```

Each run produces:

| File ending | Contents |
| --- | --- |
| `_comparison.jpg` | Original frame beside the three individually labeled model results |
| `_overlay.jpg` | All three models' bounding boxes on the same frame |
| `_overlaps.csv` | Pairs of boxes that might represent the same object |

The terminal also prints each model's raw detection count. **Detection count is not the same as the number of correctly detected vessels.** Overlapping boxes are potential matches, not proof of a correct match.

## Use a different video

**First**, process the new video through our perception pipeline **and generate its matching `pipeline_snapshots.json`**. The current upload/processing flow does not automatically create those snapshots, so this analysis step must also be completed. A new video by itself is not enough.

**Then**, specify **both** the original video and its matching saved snapshots:

```bash
../../../LLM-Maritime-Autonomy/.venv/bin/python compare_detections.py 0 --open \
  --video "/full/path/to/new_video.mov" \
  --snapshots "/full/path/to/video_results/NEW_VIDEO_ID/pipeline_snapshots.json"
```

Replace both example paths with the real locations. The video and snapshots must belong to the **same recording**, otherwise boxes will be drawn in the wrong places. Change `0` to `1`, `2`, etc. to inspect later seconds.

If your new snapshots are in the normal `mcp_auto_sail_test/video_results/<id>/` directory, you can use `--video-id <id>` **instead of** `--snapshots`; still supply `--video` so the original video matches.

## Optional controls

- `--iou 0.30` — threshold for listing *possible* box overlaps (default: `0.30`).
- `--out /path/to/folder` — choose where output files are saved.
- `--help` — display all command-line options.

## Evaluation notes

Compare each model's boxes with our manually reviewed vessel counts to identify correct detections, missed vessels, and false positives. RF-DETR labels such as `class_9` have **not yet been verified as vessel classes**. This is a limited evaluation using prerecorded footage, **not** a measurement of real-world navigation safety.
