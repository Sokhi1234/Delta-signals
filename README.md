# Delta Signals

Live Delta Exchange analysis (4H > 1H > 15m) with signal alerts on your phone. Read-only: it never places orders.

## Set up from your phone only (about 15 minutes, free)

### 1. Unzip the files on your phone
- Android: open the zip in the Files (or "My Files") app and tap Extract.
- iPhone: open the zip in the Files app. It unzips automatically.
You should see about 14 files (server.py, render.yaml, index.html and so on). Do not upload the zip itself.

### 2. Put the files on GitHub
1. Open github.com in your browser and sign in (or create a free account).
2. Tap + > New repository. Name it delta-signals, then tap Create repository.
3. Tap "uploading an existing file", or Add file > Upload files.
4. Select all the extracted files and tap Commit changes.
5. Check that server.py and render.yaml are at the top of the repository, not inside a folder.

### 3. Deploy on Render
1. Open render.com in your browser, then sign up with GitHub.
2. Tap New > Blueprint, pick the delta-signals repository, then tap Apply or Deploy.
3. Wait until the status shows "Live". This can take a few minutes.
4. Copy the address at the top, like https://delta-signals.onrender.com

### 4. Install the app on your phone
- Android (Chrome): open the address, then tap the menu (three dots) > "Install app" or "Add to Home screen".
- iPhone (Safari, iOS 16.4 or newer): open the address in Safari, tap Share > "Add to Home Screen". Open the app from its new icon, not from Safari.
- In the app, tap "নোটিফিকেশন চালু করুন" and allow notifications.

## Changing the settings
In Render, open your service > Environment, change CAPITAL, RISK, MIN_ACCURACY (70) or STRONG_ACCURACY (90), then save. Render restarts the app by itself.

## Notes
- The free plan sleeps when unused. The first open after a sleep takes a few seconds.
- Market data comes from Delta's public endpoints. No API key is stored.
- Notification keys are created automatically on the server.
