def _dataset_key(dataset):
    dataset_name = dataset.strip("/")
    if "Pancreas" in dataset:
        return "Pancreas"
    if "BraTS" in dataset:
        return "BraTS"
    if "Lung" in dataset:
        return "Lung"
    if dataset_name == "LA" or "LA_Seg" in dataset or "2018LA" in dataset:
        return "LA"
    if "ACDC_LV" in dataset:
        return "ACDC_LV"
    if "MMWHS_LV500" in dataset:
        return "MMWHS_LV500"
    if "Spleen" in dataset:
        return "Spleen"
    if "KiTS_Kidney" in dataset or "KiTS" in dataset:
        return "KiTS_Kidney"
    raise ValueError("Unsupported dataset: {}".format(dataset))


PROMPT_BANK = {
    "Pancreas": {
        "single": "pancreas",
        "foreground": [
            "pancreas",
            "pancreatic parenchyma",
            "pancreatic gland",
            "retroperitoneal pancreas",
        ],
        "hard_negative": [
            ["stomach", "gastric wall"],
            ["duodenum", "duodenal bowel"],
            ["spleen", "splenic parenchyma"],
            ["left kidney", "renal parenchyma"],
            ["portal vein", "splenic vein", "superior mesenteric vessel"],
        ],
    },
    "BraTS": {
        "single": "brain tumor",
        "foreground": [
            "glioma tumor region",
            "brain tumor lesion",
            "intracranial neoplastic lesion",
            "whole glioma lesion",
            "abnormal brain tumor tissue",
        ],
        "hard_negative": [
            ["normal brain parenchyma", "normal brain tissue"],
            ["cerebral white matter"],
            ["cerebral gray matter"],
            ["cerebrospinal fluid", "ventricular cerebrospinal fluid"],
            ["brain ventricle"],
        ],
    },
    "Lung": {
        "single": "lung cancer lesion",
        "foreground": [
            "lung cancer lesion",
            "pulmonary tumor lesion",
            "pulmonary malignant nodule or mass",
            "lung tumor region",
        ],
        "hard_negative": [
            ["normal lung parenchyma", "healthy pulmonary tissue"],
            ["pulmonary vessel", "vascular structure"],
            ["bronchial airway lumen", "airway lumen"],
        ],
    },
    "ACDC_LV": {
        "single": "left ventricle",
        "foreground": [
            "left ventricle",
            "left ventricular cavity",
            "left ventricular blood pool",
            "cardiac left ventricle chamber",
        ],
        "hard_negative": [
            ["right ventricle"],
            ["myocardium", "cardiac muscle"],
            ["right ventricular cavity"],
            ["left atrium"],
            ["aortic root"],
        ],
    },
    "LA": {
        "single": "left atrial blood pool",
        "foreground": [
            "left atrial blood pool",
            "left atrial cavity",
            "left atrial chamber",
            "left atrial endocardial cavity",
            "cardiac left atrium cavity",
        ],
        "hard_negative": [
            ["right atrial blood pool", "right atrial cavity", "right atrium"],
            ["left ventricular blood pool", "left ventricular cavity", "left ventricle"],
            ["aortic root blood pool", "ascending aorta lumen", "aortic root"],
        ],
    },
    "MMWHS_LV500": {
        "single": "left ventricular blood cavity",
        "foreground": [
            "left ventricular blood cavity",
            "left ventricular blood pool",
            "left ventricular chamber",
            "cardiac LV cavity",
        ],
        "hard_negative": [
            ["left ventricular myocardium"],
            ["right ventricle"],
            ["right ventricular blood pool"],
            ["left atrium"],
            ["aorta"],
        ],
    },
    "Spleen": {
        "single": "spleen",
        "foreground": [
            "spleen",
            "splenic parenchyma",
            "splenic organ",
            "left upper abdominal spleen",
        ],
        "hard_negative": [
            ["left kidney", "renal parenchyma"],
            ["stomach", "gastric wall"],
            ["pancreatic tail"],
            ["liver", "hepatic parenchyma"],
            ["bowel loop", "intestinal loop"],
        ],
    },
    "KiTS_Kidney": {
        "single": "whole kidney region",
        "foreground": [
            "whole kidney region",
            "left and right kidney",
            "renal organ region",
            "kidney parenchyma and renal mass region",
        ],
        "hard_negative": [
            ["liver", "hepatic parenchyma"],
            ["spleen", "splenic parenchyma"],
            ["psoas muscle", "paraspinal muscle"],
            ["bowel loop", "intestinal loop"],
            ["adrenal gland"],
            ["vertebral body", "spine"],
        ],
    },
}


def get_prompt_groups(dataset, prompt_mode="single"):
    spec = PROMPT_BANK[_dataset_key(dataset)]
    if prompt_mode == "medical_multi":
        return [["background"], spec["foreground"]]
    if prompt_mode == "single":
        return ["background", spec["single"]]
    raise ValueError("Unsupported prompt_mode: {}".format(prompt_mode))


def get_hard_negative_prompt_groups(dataset):
    return PROMPT_BANK[_dataset_key(dataset)]["hard_negative"]
