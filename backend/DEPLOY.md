# Deploy Silky on Cloud Run

One Cloud Run service serves the voice workspace, WebSocket and API, and coordinator dashboard over the same HTTPS origin. Deploy it alongside the existing Firestore database. The hackathon database is in Singapore (`asia-southeast1`), and Gemini Live runs in Mumbai (`asia-south1`).

The demo uses a single instance and instance-based billing so the booking worker and Firestore mirror can continue after the HTTP response. Zero minimum instances lets Cloud Run scale to zero. The first visit after a quiet period can take longer while the instance starts and restores its SQLite cache. Firestore holds the mirrored records, with a possible gap if the instance stops before a background write completes. Vertex AI, Cloud Build, and Artifact Registry have separate pricing. [Cloud Run billing](https://docs.cloud.google.com/run/docs/configuring/billing-settings)

## First-time project setup

Run these blocks from the repository root. Use the credited project and the Sheet ID and service account already configured locally.

```sh
gcloud auth login
SILKY_PROJECT="your-project-id"
SILKY_REGION="asia-southeast1"
SILKY_RUNTIME="silky-runtime@${SILKY_PROJECT}.iam.gserviceaccount.com"
SILKY_BUILD="silky-build@${SILKY_PROJECT}.iam.gserviceaccount.com"
SILKY_SHEET_ID="your-sheet-id"
SILKY_SHEET_ACCOUNT="your-existing-sheet-editor-service-account"

gcloud services enable run.googleapis.com cloudbuild.googleapis.com \
  artifactregistry.googleapis.com secretmanager.googleapis.com \
  aiplatform.googleapis.com firestore.googleapis.com sheets.googleapis.com \
  iamcredentials.googleapis.com cloudresourcemanager.googleapis.com \
  --project="$SILKY_PROJECT"
gcloud firestore databases list --project="$SILKY_PROJECT"
```

Use the existing Native mode Firestore database. Create the build and runtime identities once:

```sh
gcloud iam service-accounts create silky-build --project="$SILKY_PROJECT"
gcloud iam service-accounts create silky-runtime --project="$SILKY_PROJECT"

gcloud projects add-iam-policy-binding "$SILKY_PROJECT" \
  --member="serviceAccount:$SILKY_BUILD" --role=roles/run.builder --condition=None
for role in roles/aiplatform.user roles/datastore.user roles/serviceusage.serviceUsageConsumer; do
  gcloud projects add-iam-policy-binding "$SILKY_PROJECT" \
    --member="serviceAccount:$SILKY_RUNTIME" --role="$role" --condition=None
done

gcloud iam service-accounts add-iam-policy-binding "$SILKY_SHEET_ACCOUNT" \
  --project="$SILKY_PROJECT" --member="serviceAccount:$SILKY_RUNTIME" \
  --role=roles/iam.serviceAccountTokenCreator --condition=None
```

Keep Editor access on the Sheet for `SILKY_SHEET_ACCOUNT`. Cloud Run impersonates that account for Sheets access. Store a separate dashboard password in [Secret Manager](https://console.cloud.google.com/security/secret-manager) under `silky-dashboard-password` and grant the runtime account access to that secret:

```sh
gcloud secrets add-iam-policy-binding silky-dashboard-password \
  --project="$SILKY_PROJECT" --member="serviceAccount:$SILKY_RUNTIME" \
  --role=roles/secretmanager.secretAccessor --condition=None
```

## Deploy and check

Review the upload with `gcloud meta list-files-for-upload`. The source upload includes the Dockerfile, dependencies, backend code, and frontend assets. Cloud Run uses its service identity to authenticate. [Deploy from source](https://docs.cloud.google.com/run/docs/deploying-source-code)

```sh
gcloud run deploy silky \
  --project="$SILKY_PROJECT" --region="$SILKY_REGION" --source=. \
  --service-account="$SILKY_RUNTIME" \
  --build-service-account="projects/$SILKY_PROJECT/serviceAccounts/$SILKY_BUILD" \
  --max=1 --min=0 --no-cpu-throttling --timeout=900 \
  --invoker-iam-check --no-allow-unauthenticated \
  --set-env-vars="GCP_PROJECT_ID=$SILKY_PROJECT,GCP_LOCATION=asia-south1,USE_DATABASE=true,FIRESTORE_ENABLED=true,FIRESTORE_REQUIRED=true,LIVE_ROUTES_ENABLED=true,SHEET_ID=$SILKY_SHEET_ID,SHEETS_SERVICE_ACCOUNT_EMAIL=$SILKY_SHEET_ACCOUNT" \
  --set-secrets="DASHBOARD_PASSWORD=silky-dashboard-password:1"

gcloud run services proxy silky --project="$SILKY_PROJECT" --region="$SILKY_REGION" --port=8081
```

Open `http://localhost:8081` and check `/api/health`, then sign into the dashboard. Set the demo office profile if it is missing. Listen through a sandbox quote, approve it aloud, and verify the receipt in the dashboard and Sheets. Check the receipt again after deploying a fresh revision to verify Firestore recovery. [Private service testing](https://docs.cloud.google.com/run/docs/authenticating/developers)

## Open the demo to judges

Use demo office details for pickup and delivery. Anyone with the public URL can use voice and quote requests, with Gemini usage billed to the credited project. Coordinator orders and office settings require the dashboard password. [Cloud Run access settings](https://docs.cloud.google.com/run/docs/authenticating/public)

```sh
gcloud run services update silky --project="$SILKY_PROJECT" \
  --region="$SILKY_REGION" --no-invoker-iam-check
```

Open the service HTTPS URL in a private browser window and check the home page, voice connection, and dashboard sign-in.
