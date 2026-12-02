"""Finding vocabulary: maps words a VLM may use onto the labels the specialists know.

Only findings in VERIFIABLE can be checked. Anything else the VLM says is marked
UNVERIFIABLE and never silently passed through as a verified statement.
"""

# canonical finding -> TorchXRayVision pathology label used by the classifier ensemble
VERIFIABLE = {
    "pneumothorax": "Pneumothorax",
    "pleural effusion": "Effusion",
    "consolidation": "Consolidation",
    "lung opacity": "Lung Opacity",
    "atelectasis": "Atelectasis",
    "edema": "Edema",
    "cardiomegaly": "Cardiomegaly",
    "pneumonia": "Pneumonia",
    "nodule": "Nodule",
    "mass": "Mass",
    "emphysema": "Emphysema",
    "fibrosis": "Fibrosis",
    "fracture": "Fracture",
    "enlarged cardiomediastinum": "Enlarged Cardiomediastinum",
}

# surface form (lower-case regex fragment) -> canonical finding. Longest patterns first.
SYNONYMS = [
    (r"pleural effusions?|effusions?|fluid in the pleural", "pleural effusion"),
    (r"pneumothora(?:x|ces)|collapsed lung", "pneumothorax"),
    (r"consolidations?|consolidative", "consolidation"),
    (r"(?:air ?space |lung |pulmonary )?opacit(?:y|ies)|infiltrates?|ground[- ]glass", "lung opacity"),
    (r"atelecta(?:sis|tic)", "atelectasis"),
    (r"(?:pulmonary )?o?edema|vascular congestion", "edema"),
    (r"cardiomegaly|enlarged (?:cardiac silhouette|heart(?: size)?)|(?:heart|cardiac silhouette|heart size) (?:is |appears |remains )?(?:mildly |moderately |markedly )?enlarged|cardiac enlargement", "cardiomegaly"),
    (r"enlarged (?:cardio)?mediastin\w*|mediastinal widening|widened mediastinum", "enlarged cardiomediastinum"),
    (r"pneumonias?", "pneumonia"),
    (r"nodules?|nodular", "nodule"),
    (r"masse?s?\b", "mass"),
    (r"emphysema(?:tous)?|hyperinflat\w*", "emphysema"),
    (r"fibrosis|fibrotic", "fibrosis"),
    (r"fractures?", "fracture"),
    # things a VLM often says that no specialist here can check
    (r"(?:endotracheal |chest |et )?tubes?|lines?|catheters?|pacemaker|drains?", "support device"),
    (r"pneumomediastinum", "pneumomediastinum"),
    (r"covid(?:-19)?", "covid-19"),
]

# a missed one of these is dangerous; the report-level gate is stricter for them
CRITICAL = {"pneumothorax", "pneumomediastinum", "enlarged cardiomediastinum"}
