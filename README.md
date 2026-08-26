# LAMM Android

Offline Android client for the parity-correct LAMM blob model.

The GitHub Actions build downloads the exact model JSON from the `bastasie/LAMM` Hugging Face Space at build time, then packages it into the APK assets.

## Build

Open the repository in GitHub Actions and run **Build LAMM Android APK**. The workflow produces `app-debug.apk` as a downloadable artifact.
