# Stover candidate review

Run the local review gallery from the repository root:

```powershell
python -m app.tools.stover_review
```

Open `http://127.0.0.1:8765/`. The server binds to loopback only. Decisions are
written atomically to
`datasets/external/stover_moqpa_staging/review_manifest.json`; unreviewed
images remain pending. The gallery reads source images and masks without
editing them. It does not create an active VOC `all.txt`, train a model, or
modify a checkpoint.

Use the arrow keys to navigate, A to approve, R to reject, and P to return an
image to pending. Click any preview to zoom.
