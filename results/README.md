# Results

| Path | What it is |
|---|---|
| `demo_data.json` | Data behind `demo/index.html`: bundled sample images with **scripted** VLM reads. No benchmark numbers. |
| `smoke/` | Stage 1 outputs from the Colab notebook (40 tune + 100 test questions): `index.html`, `results.json`, `policy.json`, `demo_data.json`, audit files. Add after your run. |
| `full/` | Stage 2 outputs (1,000 test + 200 tune), same files. |

Pages in `smoke/` and `full/` contain ChestAgentBench questions and figures (CC BY-NC-SA 4.0,
non-commercial, attribution, share-alike). See `NOTICE`.

After copying a stage in:

```bash
python scripts/results_table.py results/smoke/results.json --stage smoke
```
