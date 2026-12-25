# Deploying the Pure-NumPy ViT to Google Cloud Run (Always Free)

This service runs your exact pure-NumPy `VisionTransformer` + attention rollout (`src/vit.py`, `src/visualize.py`) with **zero PyTorch/TensorFlow** at runtime, inside a lean ~130 MB Docker container.

## 1. Test Locally First

```bash
pip install -r app/requirements.txt
uvicorn app.main:app --reload --port 8080
```

Open `http://localhost:8080` and upload any dog photo. By default it loads `weights/dogs_checkpoint_best.npy` and `configs/dog_breeds.json`.

## 2. Host the 328 MB Weights File (Free)

Keeping `dogs_checkpoint_best.npy` outside the Docker image keeps your container tiny (well inside GCP Artifact Registry's 0.5 GB free tier). Pick either free option:

- **Cloudflare R2 (recommended, 10 GB free, $0 egress forever):**
  1. Create a public R2 bucket in the Cloudflare dashboard (e.g. `vit-dogs-weights`).
  2. Upload `weights/dogs_checkpoint_best.npy`.
  3. Copy its public URL (e.g. `https://pub-<id>.r2.dev/dogs_checkpoint_best.npy`).
- **Hugging Face Model Repo (free public storage):**
  Upload `weights/dogs_checkpoint_best.npy` to a public model repo and copy its `resolve/main/dogs_checkpoint_best.npy` URL.

## 3. Deploy to Google Cloud Run (Tier 1 Always Free)

Use `us-central1` (Tier 1 Always Free: 180k vCPU-s, 360k GiB-s, 2M requests/month free) and cap `--max-instances 1` for cost safety:

```bash
gcloud run deploy vit-dog-breeds \
  --source . \
  --region us-central1 \
  --allow-unauthenticated \
  --memory 1Gi \
  --cpu 1 \
  --min-instances 0 \
  --max-instances 1 \
  --timeout 120 \
  --set-env-vars "MODEL_URL=https://pub-<id>.r2.dev/dogs_checkpoint_best.npy,ALLOW_ORIGINS=*"
```

`gcloud` prints your live HTTPS URL (e.g. `https://vit-dog-breeds-xxxxx-uc.a.run.app`). Opening it directly serves the built-in upload UI!

## 4. Optional: Host the Frontend on Cloudflare Pages

If you want your own Cloudflare Pages domain in front of Cloud Run:
1. Copy `app/static/index.html` into a Cloudflare Pages project (or point Pages at a folder containing it).
2. Set `data-api-base="https://vit-dog-breeds-xxxxx-uc.a.run.app"` on the `<body>` tag.
3. Optionally lock down `ALLOW_ORIGINS=https://your-domain.pages.dev` on Cloud Run.

## Cost Safety Tip
Set a **$1/month GCP budget alert** and keep `--min-instances 0 --max-instances 1`. At 1 GiB RAM, Cloud Run's Always Free pool covers ~100 hours of active inference time per month (~300k+ dog photos).
