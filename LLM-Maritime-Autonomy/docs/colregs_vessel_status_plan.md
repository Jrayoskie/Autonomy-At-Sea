# COLREGs Vessel Status — Gap Analysis & MVP Plan

*Date: 2026-02-12 · Audience: Sponsor + development team*

---

## 1. COLREGs Right-of-Way — Vessel Type/Status Coverage

Rule 18 establishes a strict hierarchy: when two vessels are in sight of one another, a vessel lower in the hierarchy must keep out of the way of vessels higher in the hierarchy. The full precedence order (highest priority first) is:

> **NUC > RAM > Constrained by Draft > Fishing > Sailing > Power-driven > Seaplane**

Rules 12–15 further govern encounters *between* vessels of the same category (e.g., two sailing vessels, two power-driven vessels crossing/head-on).

### Coverage Table

| COLREGs Ref | Vessel Type / Status | Effect on Right-of-Way | Covered by 5-Class Detector? | MVP Approximation |
|---|---|---|---|---|
| Rule 3(b), Rule 18(a)(iv) | **Power-driven vessel** | Lowest priority in Rule 18 hierarchy; must give way to sailing, fishing, RAM, NUC | **Partial** — `Powerboat` (cls 1) and `Large Commercial Vessel` (cls 2) are both power-driven | Map cls 1 + cls 2 → power-driven in COLREGs layer |
| Rule 3(c), Rules 12, 18(a)(iv) | **Sailing vessel** (under sail, no engine) | Gives way only to fishing, RAM, NUC; special rules between sailing vessels (Rule 12) | **Yes** — `Sailboat` (cls 0) | Default to "sailing" when cls 0 detected; future: confirm sails visible |
| Rule 3(d), Rules 18(a)(ii–iii), 26 | **Vessel engaged in fishing** *(nets/trawls restricting maneuverability)* | Higher priority than sailing and power-driven; others must keep clear | **No** — likely misclassified as Powerboat or Small Craft | **Secondary classifier on detected crops** (high-confidence only); default "unknown" otherwise |
| Rule 3(f), Rule 18(a) | **Vessel not under command (NUC)** | Highest priority; all other vessels keep clear | **No** — identifiable by day shapes (2 black balls) or NUC lights | Camera-only detection infeasible at MVP; **default to "unknown"**; flag for operator if close range |
| Rule 3(g), Rule 18(a)(i–ii) | **Vessel restricted in ability to manoeuvre (RAM)** | Second highest priority; indicated by day shapes (ball-diamond-ball) | **No** — requires detecting day shapes or operational context | Same as NUC: **default to "unknown"**; long-term day-shape detector |
| Rule 3(h), Rule 18(d) | **Vessel constrained by draft (CBD)** | Priority over fishing, sailing, power-driven in narrow channels | **No** — day shape (cylinder); contextual (draft vs. water depth) | **Default to "unknown"**; only applies in narrow waters; low priority for open-water MVP |
| Rule 3(e) | **Seaplane** | Treated as power-driven; must keep clear of all vessels | **No** — rare encounter | Not needed for MVP; treat as power-driven if seen |
| Rule 24 | **Vessel towing** (with tow) | RAM-like restrictions when tow limits maneuverability | **No** — visual cues: tow wire, barge astern | Secondary classifier could detect tow; **default to power-driven** |

### Summary of Gaps

Our 5-class detector provides a **hull-type taxonomy** (Sailboat / Powerboat / Large Commercial Vessel / Small Craft / Non-Vessel Obstacle). This covers the *physical shape* distinction but **not the operational status** that COLREGs actually uses for right-of-way. The critical missing piece the sponsor identified is **fishing vessels** — the most commonly encountered high-priority status that is also visually distinguishable. This Phase 2 effort adds a **second-stage operational status classifier** without touching the existing detector.

**Good news:** Our LLM annotation pipeline ([annotation/Boat.py](../annotation/Boat.py)) already defines the full COLREGs `BoatType` enum (including fishing, NUC, RAM, CBD), and [yolo/config_boat.yaml](../yolo/config_boat.yaml) has 8 COLREGs-aligned classes. The gap is in the **trained YOLO detector**, which collapses these into 5 shape-based classes.

---

## 2. MVP Plan — COLREGs Vessel Status Layer

### Design Principle
> Keep the current 5-class detector unchanged. Add a lightweight **post-detection classification stage** that assigns a COLREGs vessel status to each detected vessel. Default to **"unknown / assume power-driven"** (safest conservative assumption — gives way to higher-priority vessels) when confidence is low.

### Architecture

```
Camera Frame
     │
     ▼
┌──────────────┐
│ YOLO 5-class │ → bounding boxes + {Sailboat, Powerboat, LCV, SmallCraft, Obstacle}
│   detector   │
└──────┬───────┘
       │  crop each detection
       ▼
┌──────────────────────┐
│ COLREGs Status       │ → {NUC, RAM, CBD, fishing, sailing,
│ Classifier (Phase 2) │    power-driven, unknown}
└──────────────────────┘
       │
       ▼
  Right-of-way logic (Rule 18 hierarchy applied)
```

### Phase 1 — Fishing vs. Unknown (next 2 weeks)

| Step | Detail |
|------|--------|
| **Classifier type** | Binary image classifier on YOLO-cropped detections: `fishing` vs. `not_fishing`. A lightweight CNN (ResNet-18 or MobileNetV3-small) fine-tuned on crops. |
| **Confidence threshold** | Only assert `fishing` when P(fishing) ≥ 0.85. Below threshold → `unknown` (treated as power-driven for right-of-way). This avoids false fishing assertions that would incorrectly grant right-of-way. |
| **Integration** | Run classifier on every detection where `class ∈ {Powerboat, SmallCraft}` (cls 1, 3). Sailboats already map to "sailing". LCVs map to "power-driven". Obstacles are excluded. |
| **Fallback** | If classifier unavailable or errors → all vessels default to "power-driven" (conservative: higher-priority vessels still have right-of-way; Rules 13-15 still apply). |

### Phase 2 — Operational Status Layer (this milestone)

- Implement the COLREG operational status mapping as a **second-stage layer** after YOLO detections.
- Preserve the existing detector classes and training pipeline.
- Provide conservative defaults: sailboat → sailing; powerboat/LCV/small craft → power-driven; obstacle → excluded; all other statuses default to unknown until specialized classifiers are added.

### Phase 2 — Sailing Confirmation & Broader Statuses (future)

- Confirm `Sailboat` (cls 0) truly has sails up (vs. a sailboat motoring → should be "power-driven")
- NUC / RAM day-shape detection (requires close-range, high-res imagery; deprioritize)
- Towing detection (barge + towline visual cues)

### Dataset Options for Fishing Vessel Classifier

| Source | Est. Images | Pros | Cons | Recommendation |
|--------|-------------|------|------|----------------|
| **Roboflow "Fishing Boats" datasets** (multiple public sets) | 500–2,000 | Pre-labeled, YOLO format, quick to download | Inconsistent quality; may include trolling (not COLREGs "fishing") | **Use as starting base** — filter for trawlers/netters |
| **SeaShips** (already in our `data_sources/`) | Subset of 6 vessel types | Already integrated | Fishing category may be small; labels are ship-type not COLREGs status | Mine for fishing crops |
| **MARVEL dataset** (maritime vessel recognition) | ~10,000 total, fishing subset ~1,500 | Academic dataset, well-labeled | Requires download + license check | Good supplemental source |
| **Hand-labeled from our own data** | 50–200 | Matches our camera/domain exactly | Labor-intensive | **Essential for validation** — label ≥100 fishing + 100 non-fishing from our own imagery |
| **Synthetic / web-scraped** | Unlimited | Easy to gather | Domain gap | Augmentation only |

**Recommended minimum for prototype:**
- **Training:** 300–500 fishing crops + 500 non-fishing crops (from Roboflow + SeaShips)
- **Validation:** 100 fishing + 100 non-fishing (hand-labeled from our domain or held-out Roboflow)
- A binary classifier at this scale can reach >90% accuracy if the domain gap is managed (data augmentation, color jitter, resolution variation to match our YOLO crop sizes).

---

## 3. Sponsor Response Draft

> Thank you for raising the COLREGs vessel-type gap — fishing vessels specifically are a priority we agree needs addressing. Our current 5-class detector identifies hull shapes (sailboat, powerboat, large commercial vessel, small craft, obstacle) but does not distinguish operational statuses like "engaged in fishing," which Rule 18 grants higher right-of-way priority. We already have the COLREGs vessel-type taxonomy defined in our LLM annotation schema (including fishing, NUC, RAM, and constrained-by-draft), so the data model is ready. Our proposed MVP adds a lightweight post-detection classifier that labels fishing vessels with high confidence and defaults to "unknown / power-driven" otherwise — this is the conservative-safe approach since power-driven vessels yield to all higher-priority categories. We plan to assemble a ~500-image fishing-vessel training set from public datasets (Roboflow, SeaShips) plus ~100 hand-labeled images from our own data, and target a working prototype within two weeks. NUC, RAM, and constrained-by-draft statuses are visually harder to detect (they rely on day shapes that are small and range-dependent) and are deferred to a later phase. We'll share classifier accuracy metrics as soon as the prototype is trained.

---

## 4. Team Todo List — Next Week

- [ ] **Data collection:** Download 2–3 Roboflow fishing-boat datasets; filter for trawlers/netters (not trolling). Extract fishing-vessel crops from SeaShips if available. Target: 500 fishing + 500 non-fishing crops.
- [ ] **Hand-label validation set:** Pull ~100 images containing fishing vessels from our existing data or web sources; label as fishing/not-fishing. Pull 100 non-fishing counterparts.
- [ ] **Implement crop extractor:** Write a script that takes YOLO detections (cls 1, 3) from our detector, crops them from the source image, and saves them as individual images for the classifier.
- [ ] **Train binary classifier:** Fine-tune MobileNetV3-small (or ResNet-18) on {fishing, not_fishing} crops. Use standard augmentation (horizontal flip, color jitter, random resize-crop to 224×224).
- [ ] **Integrate into perception pipeline:** Add a `classify_colregs_status()` function that: (a) takes a detection, (b) runs the fishing classifier, (c) returns `fishing` if confidence ≥ 0.85 else `unknown`. Wire into the inference path after YOLO.
- [ ] **Mapping logic:** Add a `colregs_status_from_detection()` function that maps: cls 0 → sailing, cls 1/3 → classifier result, cls 2 → power-driven, cls 4 → obstacle (excluded from right-of-way).
- [ ] **Evaluate:** Report precision/recall for fishing detection on the hand-labeled validation set. Target: ≥ 90% precision (minimize false fishing assertions), ≥ 70% recall (acceptable to miss some — they default to power-driven).
- [ ] **Document:** Update perception README with COLREGs status layer description and class mapping logic.

---

## Appendix: Mapping — Current Classes → COLREGs Status

```
Detector Class              COLREGs Status (Phase 1)
─────────────────────────── ─────────────────────────────────
0  Sailboat              →  sailing
1  Powerboat             →  fishing (if classifier ≥ 0.85)
                            power-driven (otherwise)
2  Large Commercial Vessel→  power-driven
3  Small Craft           →  fishing (if classifier ≥ 0.85)
                            unknown (otherwise)
4  Non-Vessel Obstacle   →  n/a (excluded from Rule 18)
```

### Rule 18 Priority Used in Right-of-Way Logic

```
Priority (high → low):
  1. NUC           — not detectable at MVP; future phase
  2. RAM           — not detectable at MVP; future phase
  3. CBD           — not detectable at MVP; future phase
  4. Fishing       — ✅ MVP Phase 1
  5. Sailing       — ✅ already covered by cls 0
  6. Power-driven  — ✅ already covered by cls 1, 2
  7. Seaplane      — rare; treat as power-driven
```
