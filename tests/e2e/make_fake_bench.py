"""Build a tiny ChestAgentBench-format dataset from the repo's public sample images.
Pipeline test only: the questions and answer keys are written by us from the source labels."""
import json, os, shutil, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
S = os.path.join(ROOT, "data/samples")
OPTS = ["Pleural effusion", "Pneumothorax", "Cardiomegaly", "No acute abnormality", "Sarcoidosis", "Rib fracture"]

def q(stem, opts):
    return stem + "\n" + "\n".join(f"{'ABCDEF'[i]}) {o}" for i, o in enumerate(opts))

def main(out):
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    items = [
        ("c1", S, "00000001_000.png", "Which finding is present?", OPTS, "C", "detection"),
        ("c1", S, "00000001_000.png", "Is there cardiomegaly?", ["Yes", "No", "Cannot tell", "Only on lateral", "Only on CT", "Not assessable"], "A", "diagnosis"),
        ("c2", S, "post-intubuation-pneumomediastium-and-pneumothorax-background-covid-19-pneumonia-day1.jpg", "Which complication is shown?", OPTS, "B", "detection"),
        ("c2", S, "post-intubuation-pneumomediastium-and-pneumothorax-background-covid-19-pneumonia-day6-1.jpg", "On which side is the pneumothorax?", ["Left", "Right", "Bilateral", "None", "Mediastinal", "Cannot tell"], "B", "localization"),
        ("c3", S, "covid-19-pneumonia-evolution-over-a-week-1-day0-PA.jpg", "Which finding is NOT present?", OPTS, "E", "characterization"),
        ("c3", S, "covid-19-pneumonia-evolution-over-a-week-1-day4.jpg", "What is the most likely diagnosis?", ["Viral pneumonia", "Sarcoidosis", "Lymphoma", "Tuberculosis", "Asbestosis", "Silicosis"], "A", "diagnosis"),
        ("c4", S, "16747_3_1.jpg", "Which finding is present?", OPTS, "D", "detection"),
        ("c5", None, "synthetic_non_cxr.png", "Which finding is present?", OPTS, "A", "detection"),   # not a radiograph: the guard must reject it
    ]
    with open(os.path.join(out, "metadata.jsonl"), "w") as f:
        for i, (cid, d, fn, stem, opts, ans, cat) in enumerate(items):
            os.makedirs(os.path.join(out, "figures", cid), exist_ok=True)
            dst = os.path.join(out, "figures", cid, fn)
            if d is None:      # synthetic non-radiograph (diagonal stripes), so no third-party image is needed
                import numpy as np
                from PIL import Image
                yy, xx = np.mgrid[0:480, 0:480]
                Image.fromarray((((xx + yy) // 24 % 2) * 255).astype("uint8")).save(dst)
            else:
                shutil.copy(os.path.join(d, fn), dst)
            f.write(json.dumps({"case_id": cid, "question_id": f"{cid}_q{i}", "question": q(stem, opts),
                                "answer": ans, "images": [f"figures/{cid}/{fn}"], "categories": cat,
                                "explanation": "", "type": "fake"}) + "\n")
    print(f"{len(items)} fake questions -> {out}")

if __name__ == "__main__":
    main(sys.argv[1])
