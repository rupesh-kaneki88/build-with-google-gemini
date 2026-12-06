# Deploy the Silky demo to Cloud Run

Use one Cloud Run instance with SQLite and the existing Firestore mirror. Firestore restores the local tables when Cloud Run starts with an empty disk. The SQLite file itself is temporary. The mirror runs background writes, so use instance-based billing with zero minimum instances for this demo. Backups and cloud writes can still be incomplete after a hard stop. Keep the service to one instance and route traffic to one revision.

1. Create a Firestore database in Native mode in your credited project and enable the Firestore and Vertex AI APIs. The Cloud Run runtime service account needs **Cloud Datastore User** and **Vertex AI User**.
2. Save the dashboard password in Secret Manager and grant the runtime identity access to that secret. For Sheets, keep **Editor** access on the existing Sheets service account and grant the runtime identity **Service Account Token Creator** on that account. Enable the Sheets and IAM Service Account Credentials APIs.
3. Deploy from the repository root. Replace sample values before running this command.

```sh
gcloud run deploy silky \
  --source . \
  --project PROJECT_ID \
  --region us-central1 \
  --service-account RUNTIME_SERVICE_ACCOUNT_EMAIL \
  --min-instances 0 --max-instances 1 --no-cpu-throttling --timeout 300 \
  --set-env-vars "GCP_PROJECT_ID=PROJECT_ID,GCP_LOCATION=asia-south1,USE_DATABASE=true,FIRESTORE_ENABLED=true,FIRESTORE_REQUIRED=true,SHEET_ID=SHEET_ID,SHEETS_SERVICE_ACCOUNT_EMAIL=SHEETS_SERVICE_ACCOUNT_EMAIL" \
  --set-secrets "DASHBOARD_PASSWORD=silky-dashboard-password:latest"
```

Cloud Run uses its runtime identity for Google Cloud APIs. Keep local keys and `.env` outside the deployment. Grant invocation to the intended demo users or explicitly choose public access for the judging window. Public access exposes the quote and voice endpoints, which can use your Vertex quota.

On the deployed HTTPS URL, enter the office address and phone in the dashboard. Request a sandbox quote, listen through the itemized readback, give spoken approval, and check the receipt in the dashboard and Sheets. Confirm the dashboard can still read the receipt after deploying a fresh revision.
