# EndoSpatial-VQA

This checkout includes a VLMEvalKit dataset adapter for the EndoSpatial-VQA benchmark. The paper describes 1,087 questions across 12 subtasks:

- Position: Camera-Camera, Camera-Instrument, Camera-Lesion, Instrument-Lesion, Lesion-Region, and Hypothetical relational.
- Attribute: Size, Distance, and Shape.
- Motion: Camera, Lesion, and Instrument.

## Dataset file

Set `ENDOSPATIAL_TSV` to the TSV file before launching an evaluation. On AutoDL/Linux:

```bash
export ENDOSPATIAL_TSV=/root/LMUData/EndoSpatial.tsv
```

PowerShell example:

```powershell
$env:ENDOSPATIAL_TSV = 'D:\内镜数据集\Endo.TSV'
```

If the variable is not set, the adapter looks in `LMUDataRoot` for `EndoSpatial.tsv`, then `Endo.tsv`. The legacy `ENDO_TSV` variable is also accepted.

The loader accepts `question` and `answer`, plus one of `image`, `image_path`, or `images`. Image data can be a base64 string, a JSON list of base64 images, or local image paths supplied singly, as a JSON list, or separated by commas/spaces. A `category` column is optional; its values are retained for category-level reporting.

## Launch

Use a model name registered in `vlmeval/config.py`:

```bash
python run.py --data EndoSpatial --model MODEL_NAME
```

The existing dataset name `Endo` remains available for compatibility. Both names use the same adapter and path settings.

## Scoring

The evaluator extracts the selected option letter and reports overall accuracy plus accuracy for each category label present in the TSV. Unparsed answers count as incorrect. It saves row-level extracted answers and scores beside the prediction file with a `_score` suffix. The evaluator does not call a separate judge API for extraction.

Task labels that exactly match the paper taxonomy, along with unambiguous `Cam`/`Ins` motion and relation abbreviations, are normalized to the paper's names. Other labels remain unchanged so the evaluator does not guess their intended subtask.

## Local data note

The file inspected during this adaptation, `D:\内镜数据集\Endo.TSV`, contains 894 rows and legacy, inconsistent category names. The paper reports 1,087 questions. The loader accepts the local file and warns about the count difference; overall accuracy can be computed, while category scores for those legacy labels should not be interpreted as the paper's 12-subtask results until the TSV is reconciled with the paper dataset.
