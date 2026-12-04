# UNMASKD

UNMASKD is a research prototype for estimating possible deepfake manipulation in uploaded media.

## Implemented

- Video upload and frame-sampling inference using the trained EfficientNet-B0 checkpoint
- FastAPI upload and health endpoints
- Realtime WebSocket endpoint for rolling WebM capture windows
- Detection history stored locally in the browser
- Printable detection report
- Privacy policy and terms pages
- Custom favicon

## Run locally

```powershell
cd backend
python -m pip install -r requirements.txt
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`.

## Pre-launch checklist

Do not launch publicly until all items are complete:

- Configure a custom domain and production DNS
- Configure HTTPS and verify certificate renewal
- Add the final monitored privacy contact
- Verify media retention, deletion, hosting logs, and access controls
- Review the external audio model provider and data processing terms
- Validate the trained video model on representative independent data
- Add automated tests for upload, inference, report, privacy, and terms routes
- Configure production CORS restrictions and upload limits
- Verify FFmpeg installation and audio extraction in the deployment environment

## Contributors

- [**vedanshij310**](https://github.com/vedanshij310)
- [**as8731167-ctrl**](https://github.com/as8731167-ctrl)
