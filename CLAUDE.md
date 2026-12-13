# Notes for Claude

## Git rules (important)
- Commit with the git identity already set in this repo (`git config user.name` / `user.email`). Do not change it.
- Never add `Co-Authored-By` or `Claude-Session` lines, and never mention Claude in commit messages or PR descriptions.
- Make exactly as many commits as the user asks for. The user often limits the commits per day, so check `git log --since=midnight` before committing.
- Push to `main` when the user asks. Do not open pull requests unless asked.

## Project
Credit card fraud detection and risk analysis on synthetic data. Always run scripts from the project root.

```bash
python src/generate_data.py   # data/transactions.csv
python src/eda.py && python src/eda_extra.py
python src/preprocess.py      # data/train.csv, data/test.csv, models/scaler_values.csv
python src/train.py           # models/*.joblib
python src/evaluate.py        # reports/model_comparison.csv and plots
python src/compare_models.py  # per-model figures and the majority-of-metrics conclusion
python src/explain.py         # SHAP summary plots (synthetic and Kaggle)
python src/risk_report.py
python src/predict.py         # three examples, or pass --amount --avg-spending --hour ...
python -m pytest
```

- After retraining, run `python src/export_dashboard.py` to refresh `dashboard/api/_model.json` and `dashboard/public/data.json`, then update the numbers in `README.md`.
- Keep `src/predict.py` and `dashboard/api/_lib.js` in step: `tests/test_pipeline.py` checks that both give the same probabilities on every row, and that `dashboard/api/_shap.js` matches the `shap` library. Do not round split thresholds in `export_dashboard.py`.
- The saved `.joblib` models only load with the scikit-learn version that saved them (1.9.1). If loading fails with a `Tree.__cinit__` error, install that version instead of retraining.
- The train set is oversampled (50% fraud). The test set must stay at 5% fraud.

## Dashboard
- `dashboard/` is deployed on Vercel as `fraud-radar` and deploys from `main`. Vercel Authentication is on, so the site opens only for the owner's Vercel login.
- Settings come from Vercel environment variables: `LOW_LIMIT` (0.30), `HIGH_LIMIT` (0.70), `MAX_AMOUNT`, `MODEL_NAME`, `APP_ENV`. They are not secrets.
- Chart titles on the page are written from the data in `data.json`, so they stay true after retraining.
- Animations use GSAP from `dashboard/public/vendor/` (gsap.min.js, ScrollTrigger.min.js). Everything must still show without GSAP or with reduced motion: the `motion` class on `<html>` only hides `[data-reveal]` items until the intro runs.
- `/api/pay` and `/api/verify` run the OTP step-up check (`dashboard/api/_otp.js`): Low passes, Medium needs an OTP, High needs "Was this you?" and then an OTP. Optional `OTP_SECRET` env var signs the state token. `tests/test_pipeline.py` covers the flow.
- `/api/alert` (`dashboard/api/_alert.js`) writes the bank-style fraud alert SMS for Medium and High risk, with the top two SHAP reasons. Low risk sends nothing. The page shows it on the demo phone next to the form.

## Style
The user writes in Hinglish or Hindi. Reply in the same language, in short plain sentences.
