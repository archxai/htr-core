# nafrec → db-core metadata mapping

What htr-core stores in each db-core column since inference moved to nafrec, and what nafrec can't provide.

## Stored from nafrec output

| db-core column | nafrec source |
|----------------|---------------|
| `Texts.original_raw_text` | `page.regions[].lines[].text`, reading order, empty lines dropped |
| `Texts.raw_text_sha256` | SHA-256 of the above (computed by htr-core) |
| `Texts.confidence_score` | Mean of `lines[].conf` (recognition) of the stored lines |
| `Texts.model_version` | `xml_input.text_recognition_model_name` (model(s) actually used, `"A and B"` for mixed pages) |
| `Texts.model_details` | nafrec version; region/line detection, script classification and recognition model names, `ModelType`s and step descriptions; detection settings; `page.stats` (PC, PC25, PC50, PC75, N_LONG_ROWTEXT); `page.language`; per line `line_conf`, `script`, `script_conf`; per region `conf` |
| `Texts.detected_language_code` | langdetect service; fallback `page.language` |
| `Texts.inference_mode` | Request mode (→ nafrec `confidence_threshold`) |
| `Texts.user_chosen_language` | The profile's language (`db_language`, e.g. `finnish` for `finnish_ppocr`) |
| `Texts.model_details.secondary_cyrillic` | Whether the request asked for Cyrillic detection (`cyrillic=true`) |
| `Text_Segments.segment_number`, `polygon_coords`, `bbox_*`, `line_count` | `page.regions[]` in reading order (bbox from the polygon) |
| `Text_Segments.confidence_score` | `regions[].conf` (region **detection** confidence; was the mean line recognition confidence before). NULL for nafrec's full-page fallback region |
| `Text_Lines.line_number`, `line_text`, `polygon_coords`, `bbox_*`, `line_segment_id` | `regions[].lines[]` |
| `Text_Lines.confidence_score` | `lines[].conf` (recognition confidence, used as ALTO `WC` by data-retriever) |

## Not available from nafrec

| db-core column / data | Why | What is stored |
|-----------------------|-----|----------------|
| `Text_Lines.orientation` | nafrec merges RF-DETR classes 2–5 (`class_id >= 2` in `seg_inference.predict_masks`) and drops the class | NULL (pre-nafrec htr-core hard-coded `upright`, it never computed it either). Needs an upstream nafrec change to return line class ids |
| `Text_Segments.category` (specific type) | nafrec names every region `"paragraph"`; with the Paddle detector the PP-DocLayout class (text, paragraph_title, table, ...) is dropped in `predict_single_image` | `text_region` |
| Paddle line orientation | The Paddle DB text detector gives quadrilaterals without orientation either | NULL |
| `Text_Language_Detections` from nafrec | nafrec gives one language code without confidence (column is NOT NULL) | Filled from the langdetect service only |
| Line detection confidence, script, script confidence, PC25/PC50/PC75, N_LONG_ROWTEXT | No dedicated db-core columns | `Texts.model_details` |
| All `Pictures_Metadata` file/EXIF columns | nafrec only knows width/height | Extracted by htr-core from the original upload |
| `Metadata_Entities`, `Metadata_Sensitive`, `Sentiment_Analysis`, `Keywords`, `Document_Keywords`, `Metadata_General` | Downstream NLP / document metadata, not HTR output | Not written by htr-core |
| `Text_Lines.segment_id` | db-core comment: NULL when inserting | NULL |
