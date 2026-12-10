# BANTAI Ultralytics

Machine learning scaffolding for object detection training and inference with Ultralytics YOLO.

## Project structure

- `configs/` – dataset and training configuration files
- `src/bantai_ml/` – Python package for training, validation, inference, and data checks
- `scripts/` – command-line entry points
- `data/` – raw, interim, and processed dataset storage
- `models/` – pretrained and checkpoint weights
- `runs/` – training and prediction artifacts
- `tests/` – project tests

## Quick start

1. Create a virtual environment and activate it.
2. Install dependencies:
   `python -m pip install -r requirements.txt`
3. Train a model:
   `python scripts/train.py`
4. Validate a model:
   `python scripts/validate.py`
5. Run inference:
   `python scripts/predict.py`

## Notes

The default dataset config expects a YOLO-style layout under `data/processed/bantai`:

- `images/train`
- `images/val`
- `images/test`
- `labels/train`
- `labels/val`
- `labels/test`

The direct-frame Docker profile can upload gun/knife detection clips and create
`EDGE_AI` incidents when `EVIDENCE_UPLOAD_ENABLED=true`,
and `EVIDENCE_API_BASE_URL` is configured in `docker/.env`. During a ride, the
runner reads the rider ID, paired device serial, and GPS location from the
Cloudflare Access-protected Pi session-context endpoint. It signs a short-lived
asymmetric service JWT from `EVIDENCE_JWT_PRIVATE_KEY` and sends it as a Bearer
token to `/storage/edge/evidence/multipart/*` and `/incidents/edge`. The JWT
issuer must be `yolo-container`, as expected by BANTAI. Keep the dedicated
private key only in the self-hosted Ultralytics secret environment; BANTAI
must have its matching public key configured as `EDGE_PUBLIC_KEY`.

The rider app does not send its JWT to the Pi. Backend support for validating
the Ultralytics service JWT is available in the backend. Keep uploads disabled
until the matching key is configured and the service JWT flow is verified
against the deployed API.
