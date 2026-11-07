# EndoSpatial-VQA

Evaluation code for EndoSpatial, a benchmark for spatial intelligence in endoscopy.

This repository integrates an EndoSpatial dataset adapter with VLMEvalKit. Dataset files and experiment outputs are not included.

## Quick start

Set the path to your local TSV file, then run an evaluation with a model registered in vlmeval/config.py.

Linux example:

    export ENDOSPATIAL_TSV=/path/to/EndoSpatial.tsv
    python run.py --data EndoSpatial --model MODEL_NAME

For supported TSV fields, image formats, scoring details, and the Windows setup example, see [ENDOSPATIAL.md](ENDOSPATIAL.md).
