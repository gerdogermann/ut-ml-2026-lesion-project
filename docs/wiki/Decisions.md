# Decisions

Record each agreed decision with date and reason.

| Date | Decision | Reason |
|------|----------|--------|
| | Train/val/test split is by **patient** | Required by course; avoids leakage |
| 2026-12-10 | Score clear UNCHANGED and MERGING pairs with both centres. Count disappearing lesions separately. | A disappearing lesion has no follow-up centre for a distance metric. |
| 2026-12-10 | Report mean Euclidean centre error in physical mm, accompanied by median, share within 10 mm, and patient and lesion counts. | Large coordinate errors and patients with many lesions can influence the mean. |
| 2026-12-10 | Compare the hybrid with unregistered BL and dataset-propagated centres on the same lesions. Report available-centre and fallback subgroups. | The dataset baseline reuses the BL position when propagation is missing. |
